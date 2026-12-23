from Culture_command import C_Culture
import SpecimenDetection
from SpecimenDetection import locate_specimen, draw_detection, detection_steps_image
from FocusSeeker import laplacian_variance
import Routine as R

from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime
from pathlib import Path
from time import sleep, perf_counter
from matplotlib.figure import Figure
import csv
import json
import sys

import cv2
import numpy as np
from vmbpy import PixelFormat


# =====================================================================================
# Settings
# =====================================================================================

SPECIFIED_WELLS = [1, 2, 3, 4, 5, 7, 8, 9, 11, 12]
Z_BASELINE = 12.66              # mm, Z where the ground truth is clicked and the tests start
Z_STEP = 0.05                   # mm, Z tried: baseline, +step, -step, +2 step, -2 step, ... up to +/- Z_MAX_OFFSET
Z_MAX_OFFSET = 0.35             # mm
GT_BOX_SIZE = 340               # full-resolution px, ground-truth box around the click; a detection is "on the cell"
                                # when its center falls inside this box
SAVE_DIR = R.SAVE_DIR           # a ZTolerance_<date>_<time> folder is made here
SAVE_RAW_FRAMES = True          # also save every full-sensor frame as PNG (~10 MB each), so the detection can be
                                # re-run offline later with another detection method
WINDOW_NAME = "Z tolerance"     # stream window where the ground truth is clicked
DISPLAY_SIZE = 700              # px, width and height of that window (the frame is shrunk to it)
# Detection threshold, ROI size, binning, settle time and Z speeds are the routine's (top of Routine.py).
# Every coordinate saved is in full-resolution pixels, whatever the binning (as in the routine).


# =====================================================================================
# Click handler (copy of tako.components.ClickHandler: importing tako needs pythonnet and
# its hardware libraries, which this environment doesn't have)
# =====================================================================================

class ClickHandler:
    """Stores the coordinates of the last left click in a cv2 window."""
    def __init__(self, windowName='Stream') -> None:
        self.click_x = -1
        self.click_y = -1
        self.windowName = windowName
        cv2.setMouseCallback(self.windowName, self.click_event)

    def click_event(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.click_x = x
            self.click_y = y

    def click_happen(self):
        return self.click_x > -1

    def get_click_coordinates(self):
        if self.click_x > -1:
            coordinates = (self.click_x, self.click_y)
            self.click_x = -1   # reset
            self.click_y = -1
            return coordinates
        return None

def _click_handler(window_name: str, timeout: float = 10.0) -> ClickHandler:
    """The click handler, once the stream window exists (it's created by the display thread)."""
    t = perf_counter()
    while True:
        try:
            return ClickHandler(window_name)
        except cv2.error:
            if perf_counter() - t > timeout:
                raise RuntimeError(f"Window '{window_name}' didn't open in {timeout} s")
            sleep(0.1)


# =====================================================================================
# Helpers
# =====================================================================================

def _z_offsets() -> list[float]:
    """0, +step, -step, +2 step, -2 step, ... up to +/- Z_MAX_OFFSET (rounded to avoid float noise)."""
    offsets = [0.0]
    for k in range(1, int(round(Z_MAX_OFFSET / Z_STEP)) + 1):
        offsets += [round(k * Z_STEP, 4), round(-k * Z_STEP, 4)]
    return offsets

def _gt_box(center) -> tuple[int, int, int, int]:
    half = GT_BOX_SIZE // 2
    return (center[0] - half, center[1] - half, GT_BOX_SIZE, GT_BOX_SIZE)

def _iou(a, b) -> float:
    """Intersection over union of two (x, y, w, h) boxes."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union else 0.0

def _focus_in_box(frame, box) -> float:
    """Sharpness (Laplacian variance) inside the ground-truth box: where the cell's real focus is."""
    x, y, w, h = (v // R.DETECTION_BINNING for v in box)       # full-resolution px -> frame px
    crop = frame[max(0, y):y + h, max(0, x):x + w]
    if crop.ndim == 3:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if R.FOCUS_BLUR_KERNEL:
        crop = cv2.GaussianBlur(crop, (R.FOCUS_BLUR_KERNEL, R.FOCUS_BLUR_KERNEL), 0)
    return laplacian_variance(crop.astype(np.float64)) if crop.size else 0.0

def _outcome(above: bool, on_cell: bool) -> str:
    if above and on_cell:
        return "found"                  # accepted, right place
    if above:
        return "wrong spot"             # accepted, but not the cell (the dangerous one)
    if on_cell:
        return "right spot, low score"  # rejected, but it was pointing at the cell
    return "not found"                  # rejected, and not the cell

def _save_try_images(frame, steps, detection, gt_box, label, well_dir: Path) -> None:
    """<label>_frame.jpg: detection (green/red) + ground truth (yellow); <label>_steps.jpg; raw frame (runs in the pool)."""
    annotated = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame.copy()
    b = int(detection.binning)
    x, y, w, h = (v // b for v in gt_box)                       # full-resolution px -> frame px
    cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 255), max(1, 12 // b))
    R._write_frame(well_dir / f"{label}_frame.jpg",
                   draw_detection(annotated, detection.box_in_frame, detection.center_in_frame, detection.confidence,
                                  label, detection.threshold, (R.ROI_WIDTH, R.ROI_HEIGHT), size=R.DETECTION_IMAGE_SIZE, steps=steps))
    R._write_frame(well_dir / f"{label}_steps.jpg",
                   detection_steps_image(frame, steps, detection, label, (R.ROI_WIDTH, R.ROI_HEIGHT)))
    if SAVE_RAW_FRAMES:
        R._write_frame(well_dir / f"{label}_raw.png", frame)

def _tolerance(rows: list[dict]) -> dict:
    """
    How far from the baseline the detection keeps working: the largest offset up and down
    reached with every try in between "found". None = it already fails at the baseline.
    """
    found = {r["offset_mm"]: r["outcome"] == "found" for r in rows}
    if not found.get(0.0):
        return {"up_mm": None, "down_mm": None}
    result = {}
    for name, sign in (("up_mm", 1), ("down_mm", -1)):
        reach = 0.0
        for k in range(1, int(round(Z_MAX_OFFSET / Z_STEP)) + 1):
            if not found.get(round(sign * k * Z_STEP, 4)):
                break
            reach = round(k * Z_STEP, 4)
        result[name] = reach
    return result

def _plot_well(path: Path, well: int, rows: list[dict], tolerance: dict) -> None:
    """Confidence and sharpness against Z (top) and how far the detection is from the cell (bottom)."""
    rows = sorted(rows, key=lambda r: r["z_mm"])
    z = np.array([r["z_mm"] for r in rows])
    conf = np.array([r["confidence"] for r in rows])
    on_cell = np.array([r["on_cell"] for r in rows])
    threshold = rows[0]["threshold"]
    above = conf >= threshold
    focus = np.array([r["focus_in_gt_box"] for r in rows])

    fig = Figure(figsize=(9, 7))
    top, bottom = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [2, 1]})

    # Top: confidence, threshold, markers by outcome
    top.plot(z, conf, color="gray", lw=1, zorder=1)
    top.axhline(threshold, color="black", ls="--", lw=1, label=f"Threshold {threshold}")
    top.axhspan(threshold, max(conf.max(), threshold) * 1.1,
                color="tab:green", alpha=0.06)
    for mask, marker, color, face, label in (
            (above & on_cell, "o", "tab:green", "tab:green", "Found (on the cell)"),
            (above & ~on_cell, "X", "tab:red", "tab:red", "Wrong spot (accepted, not the cell)"),
            (~above & on_cell, "o", "tab:green", "none", "Right spot, score too low"),
            (~above & ~on_cell, "X", "tab:gray", "tab:gray", "Not found")):
        if mask.any():
            top.scatter(z[mask], conf[mask], marker=marker, s=70, edgecolors=color, facecolors=face,
                        linewidths=1.5, label=label, zorder=3)
    top.axvline(Z_BASELINE, color="tab:blue", ls=":", lw=1.5, label=f"Baseline {Z_BASELINE} mm")
    if focus.max() > 0:
        sharpest = z[int(np.argmax(focus))]
        top.axvline(sharpest, color="tab:orange", ls=":", lw=1.5, label=f"Sharpest cell {sharpest:.3f} mm")
        twin = top.twinx()
        twin.plot(z, focus / focus.max(), color="tab:orange", lw=1, alpha=0.6)
        twin.set_ylabel("Cell sharpness (0-1)", color="tab:orange")
        twin.set_ylim(0, 1.15)
    top.set_ylabel("Detection confidence")
    top.grid(alpha=0.3)
    top.legend(fontsize=7, loc="upper left")
    up, down = tolerance["up_mm"], tolerance["down_mm"]
    reach = "fails at the baseline" if up is None else f"works from -{down:.2f} to +{up:.2f} mm"
    top.set_title(f"Well {well}: detection against Z ({reach})")

    # Bottom: distance from the detection center to the click; the cell's box edge as a line
    errors = np.array([r["center_error_px"] for r in rows])
    bottom.plot(z, errors, "o-", color="tab:purple", ms=4)
    bottom.axhline(GT_BOX_SIZE / 2, color="black", ls="--", lw=1, label=f"Edge of the {GT_BOX_SIZE} px box")
    bottom.axvline(Z_BASELINE, color="tab:blue", ls=":", lw=1.5)
    bottom.set_xlabel("Z position (mm)")
    bottom.set_ylabel("Center error (px)")
    bottom.set_yscale("symlog", linthresh=10)   # small and large errors both visible
    bottom.grid(alpha=0.3)
    bottom.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)

def _plot_all(path: Path, results: dict, tolerances: dict) -> None:
    """Every well's confidence against the offset from the baseline (left) and the working range per well (right)."""
    fig = Figure(figsize=(13, 5))
    left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": [3, 2]})
    for well, rows in results.items():
        rows = sorted(rows, key=lambda r: r["offset_mm"])
        offsets = np.array([r["offset_mm"] for r in rows]) * 1000
        left.plot(offsets, [r["confidence"] for r in rows], "o-", ms=3, lw=1, label=f"Well {well}")
        wrong = [r for r in rows if r["outcome"] == "wrong spot"]
        if wrong:
            left.scatter([r["offset_mm"] * 1000 for r in wrong], [r["confidence"] for r in wrong],
                         marker="X", s=60, color="tab:red", zorder=3)
    left.axhline(next(iter(results.values()))[0]["threshold"], color="black", ls="--", lw=1)
    left.set_xlabel("Offset from baseline (µm)   (red X = accepted but not the cell)")
    left.set_ylabel("Detection confidence")
    left.grid(alpha=0.3)
    left.legend(fontsize=7, ncol=2)
    left.set_title("Confidence against defocus, every well")

    wells = list(tolerances)
    for i, well in enumerate(wells):
        t = tolerances[well]
        if t["up_mm"] is None:
            right.plot([0], [i], "x", color="tab:red", ms=10)
        else:
            right.barh(i, (t["up_mm"] + t["down_mm"]) * 1000, left=-t["down_mm"] * 1000, color="tab:green", alpha=0.6)
    right.set_yticks(range(len(wells)))
    right.set_yticklabels([f"Well {w}" for w in wells])
    right.axvline(0, color="tab:blue", ls=":")
    right.set_xlim(-Z_MAX_OFFSET * 1000 * 1.05, Z_MAX_OFFSET * 1000 * 1.05)
    right.set_xlabel("Offset from baseline (µm)   (red x = fails at the baseline)")
    right.set_title("Range where every try is found")
    right.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(path, dpi=120)


# =====================================================================================
# Test
# =====================================================================================

def test_z_range_tolerance(culture: C_Culture, specified_wells: list[int] = None) -> Path:
    """
    How far out of focus the specimen detection still works, per well.
      1. Opens the stream; in every well (at Z_BASELINE) waits for a click on the specimen:
         that's the ground truth, a GT_BOX_SIZE box around the click.
      2. Then well by well, detects at the baseline, +Z_STEP, -Z_STEP, +2 Z_STEP, ... up to +/- Z_MAX_OFFSET,
         and compares every detection with the ground truth.
    Saves in SAVE_DIR/ZTolerance_<date>_<time>: results.csv (every try), ground_truth.json, summary.json,
    console.log, settings.json, all_wells.png, and per well the plot and every try's images.
    Returns that folder.
    """
    wells = specified_wells or SPECIFIED_WELLS
    camera, z_motor = culture.frontal_camera, culture.z_motor
    offsets = _z_offsets()

    out_dir = SAVE_DIR / f"ZTolerance_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    console_file = open(out_dir / "console.log", "w", encoding="utf-8")
    original_stdout, original_stderr = sys.stdout, sys.stderr
    sys.stdout = R._ConsoleLog(console_file, original_stdout)
    sys.stderr = R._ConsoleLog(console_file, original_stderr)
    pool = ThreadPoolExecutor(max_workers=R.SAVE_WORKERS)
    saves = []

    def move_z(z):
        z_motor.move_absolute(z, velocity=R.Z_TRAVEL_VELOCITY, acceleration=R.Z_TRAVEL_ACCELERATION)

    try:
        print(f"Folder: {out_dir}")
        settings = {"CultureTest": R._settings(sys.modules[__name__]), "SpecimenDetection": R._settings(SpecimenDetection),
                    "Routine": {"DETECTION_CONFIDENCE": R.DETECTION_CONFIDENCE, "ROI_WIDTH": R.ROI_WIDTH, "ROI_HEIGHT": R.ROI_HEIGHT,
                                "SETTLE_TIME": R.SETTLE_TIME}, "offsets_mm": offsets}
        (out_dir / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

        # 1. Stream at full field of view (binned as in the routine), 8 bits
        camera.show_stream(WINDOW_NAME, DISPLAY_SIZE, DISPLAY_SIZE)
        if camera.pixel_format != PixelFormat.Mono8:
            camera.pixel_format = PixelFormat.Mono8
        R._camera_full_fov(camera)
        handler = _click_handler(WINDOW_NAME)
        width, height, offset_x, offset_y = camera.ROI

        # 2-3. Ground truth: one click per well, converted from the window to frame pixels
        ground_truth = {}
        move_z(Z_BASELINE)
        for well in wells:
            culture.move_xy_to(culture.dish_front.well[well - 1])
            sleep(R.SETTLE_TIME)
            handler.get_click_coordinates()     # forget clicks made while moving
            print(f"Well {well}: click the center of the specimen in the '{WINDOW_NAME}' window")
            while not handler.click_happen():
                sleep(0.05)
            click_x, click_y = handler.get_click_coordinates()
            # window px -> frame px (binned) -> full-resolution px
            scale_x = width / DISPLAY_SIZE * R.DETECTION_BINNING
            scale_y = height / DISPLAY_SIZE * R.DETECTION_BINNING
            center = (int(round(click_x * scale_x)), int(round(click_y * scale_y)))
            ground_truth[well] = {"click_window_px": [click_x, click_y], "center_px": list(center),
                                  "box_px": list(_gt_box(center)),
                                  "xy_mm": list(culture.dish_front.well[well - 1]), "z_mm": Z_BASELINE}
            print(f"Well {well}: specimen at {center} px (clicked at {click_x}, {click_y} in the window)")
        (out_dir / "ground_truth.json").write_text(json.dumps({str(w): g for w, g in ground_truth.items()}, indent=2),
                                                   encoding="utf-8")

        # 4. Detection at every Z, well by well
        results, tolerances = {}, {}
        csv_file = open(out_dir / "results.csv", "w", newline="", encoding="utf-8")
        writer = None
        try:
            for well in wells:
                print(f"\nWell {well}")
                well_dir = out_dir / f"Well_{well}"
                well_dir.mkdir(exist_ok=True)
                gt = ground_truth[well]
                gt_box = tuple(gt["box_px"])
                culture.move_xy_to(culture.dish_front.well[well - 1])
                rows = []
                for number, offset in enumerate(offsets, start=1):
                    z = round(Z_BASELINE + offset, 4)
                    move_z(z)
                    sleep(R.SETTLE_TIME)
                    frame = camera.get_frame()
                    if frame is None:
                        print(f"  Try {number}, Z {z:.3f}: no frame received")
                        continue
                    steps = {}
                    detection = locate_specimen(frame, steps, R.DETECTION_CONFIDENCE)[0]
                    box, center, confidence = detection.box, detection.center, detection.confidence   # sensor px
                    on_cell = (gt_box[0] <= center[0] <= gt_box[0] + gt_box[2]
                               and gt_box[1] <= center[1] <= gt_box[1] + gt_box[3])
                    above = detection.found
                    label = f"Well{well}_try{number:02d}_Z{z:.3f}"
                    row = {
                        "well": well, "try": number, "offset_mm": offset, "z_mm": z,
                        "confidence": round(float(confidence), 3), "threshold": detection.threshold,
                        "above_threshold": above, "on_cell": on_cell, "outcome": _outcome(above, on_cell),
                        "success": above and on_cell,
                        "detected_center_px": list(center), "detected_box_px": list(box),
                        "gt_center_px": gt["center_px"],
                        "center_error_px": round(float(np.hypot(center[0] - gt["center_px"][0],
                                                                center[1] - gt["center_px"][1])), 1),
                        "iou_with_gt": round(_iou(box, gt_box), 3),
                        "focus_in_gt_box": round(_focus_in_box(frame, gt_box), 3),
                        "runner_up": round(detection.runner_up, 3), "margin": round(detection.margin, 2),
                        "radius_px": round(detection.radius, 1),
                        "detect_ms": round(detection.detect_ms, 1), "images": f"Well_{well}/{label}_frame.jpg",
                    }
                    rows.append(row)
                    saves.append(pool.submit(_save_try_images, frame.copy(), steps, detection,
                                             gt_box, label, well_dir))
                    if writer is None:
                        writer = csv.DictWriter(csv_file, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    csv_file.flush()
                    print(f"  Try {number:2d}, Z {z:.3f} ({offset * 1000:+.0f} µm): confidence {confidence:.2f}, "
                          f"{row['outcome']}, {row['center_error_px']:.0f} px from the click")

                results[well] = rows
                tolerances[well] = _tolerance(rows)
                _plot_well(well_dir / f"Well_{well}_z_tolerance.png", well, rows, tolerances[well])
                t_ = tolerances[well]
                print(f"Well {well}: " + ("fails at the baseline" if t_["up_mm"] is None
                                          else f"works from -{t_['down_mm']:.2f} to +{t_['up_mm']:.2f} mm"))
        finally:
            csv_file.close()

        # Every well together
        if results:
            _plot_all(out_dir / "all_wells.png", results, tolerances)
        summary = {}
        for well, rows in results.items():
            focus = [r["focus_in_gt_box"] for r in rows]
            sharpest = rows[int(np.argmax(focus))]["z_mm"] if rows else None
            summary[str(well)] = {
                **tolerances[well], "sharpest_cell_z_mm": sharpest,
                "baseline_minus_sharpest_mm": round(Z_BASELINE - sharpest, 4) if sharpest is not None else None,
                "found": sum(r["outcome"] == "found" for r in rows),
                "wrong_spot": sum(r["outcome"] == "wrong spot" for r in rows),
                "right_spot_low_score": sum(r["outcome"] == "right spot, low score" for r in rows),
                "not_found": sum(r["outcome"] == "not found" for r in rows),
                "tries": len(rows),
            }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("\nWell   works from    to      sharpest Z   found  wrong spot")
        for well, s in summary.items():
            reach = (f"{-s['down_mm'] or 0.0:+.2f}      {s['up_mm']:+.2f}" if s["up_mm"] is not None
                     else "fails at baseline ")
            print(f"{well:<6} {reach}    {s['sharpest_cell_z_mm']:.3f}       {s['found']:>3}    {s['wrong_spot']:>3}")

    finally:
        try:
            move_z(Z_BASELINE)
            camera.stop_stream()
        except Exception as e:
            print(f"Couldn't restore Z / stop the stream: {e!r}")
        wait(saves)
        failed = [f.exception() for f in saves if f.exception() is not None]
        if failed:
            print(f"{len(failed)} images failed to save, first: {failed[0]!r}")
        pool.shutdown()
        print(f"Results in {out_dir}")
        sys.stdout, sys.stderr = original_stdout, original_stderr
        console_file.close()
    return out_dir

def test_wells(culture: C_Culture):
    culture.frontal_camera.show_stream()
    sleep(2)
    for i in range(culture.dish_front.number_of_wells):
        print(f"Going to well {i+1}")
        
        try:
            culture.x_motor.move_absolute(culture.dish_front.well[i][0])
        except Exception as e:
            print(f"Couldn't move in X axis to well {i+1}: {e}")

        try:
            culture.y_motor.move_absolute(culture.dish_front.well[i][1])
        except Exception as e:
            print(f"Couldn't move in Y axis to well {i+1}: {e}")
        
        sleep(1.5)
    sleep(2)
    culture.frontal_camera.stop_stream()



if __name__ == "__main__":
    c = C_Culture()
    input("Press enter to continue")
    test_wells(c)
