from Culture_command import C_Culture
from AutofocusSystem import AutofocusSystem, _gaussian
from CellDetection import detect_cell, draw_detection, detection_steps_grid
import CellDetection
from FocusSeeker import find_moving_focus_range, laplacian_variance, tenengrad
from Utils import Sweep
from AlviumCamera import bit_depth
from vmbpy import PixelFormat

from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timedelta
from threading import Thread, Event, Lock
from time import sleep, perf_counter
from matplotlib.figure import Figure
from pathlib import Path
import csv
import json
import shutil
import subprocess
import sys
import traceback

import cv2
import numpy as np


# =====================================================================================
# Settings: everything that can be changed is here
# =====================================================================================

# Paths
SAVE_DIR = Path(r"C:\Users\Diana\Documents\Culture")     # every run makes a Run_<date>_<time> folder here
CONFIG_PATH = Path(__file__).with_name("config.json")   # copied into each run's Log folder

# Wells (numbered 1 to 12, as on the dish)
SPECIFIED_WELLS = [1, 2, 3, 4, 5, 7, 8, 9, 11, 12]                    # wells with a specimen; the external agent's list goes here
OPTIMIZED_ORDER = [6, 10, 12, 9, 5, 2, 1, 4, 8, 11, 7, 3]   # order the wells are visited in (shortest path)
SETTLE_TIME = 0.75                                      # s to wait after a move or ROI change before grabbing a frame
FULL_CAPACITY_WELLS = 12                                # wells in a full dish; the times are also projected to this
                                                        # many wells, adding the average well time per missing well
SETTLE_TIME_ROI = 1

# Motion
XY_VELOCITY = 80                # mm/s, X and Y, whole routine
XY_ACCELERATION = 500           # mm/s^2, X and Y, whole routine
Z_TRAVEL_VELOCITY = 50          # mm/s, every Z move that isn't a sweep
Z_TRAVEL_ACCELERATION = 500     # mm/s^2, every Z move that isn't a sweep

# Step 1: autofocus
FOCUS_POSITION = 12.66                          # mm, default focus; used as the base if no specimen is found
SEARCH_OFFSETS = [0, 0.15, -0.15, 0.30, -0.30]  # mm, Z offsets tried in this order until the specimen is found:
                                                # from FOCUS_POSITION in step 1, from the base focus in step 2
AUTOFOCUS_DISTANCE = 0.30                       # mm, the sweep goes from found Z + this to found Z - this
AUTOFOCUS_VELOCITY = 0.15                        # mm/s
AUTOFOCUS_ACCELERATION = 1.0                    # mm/s^2
AUTOFOCUS_METRIC = "laplacian"                  # focus score: "laplacian" (variance) or "tenengrad"

# Steps 1 and 2: specimen detection (CellDetection.py: strongest cell-sized patch of contrast)
DETECTION_CONFIDENCE = 5.5      # detection confidence below this = no specimen, the well is skipped;
                                # cell size and debris filter are set at the top of CellDetection.py
ROI_SIZE = 450                  # px, square camera ROI centered on the detected specimen
DETECTION_PIXEL_FORMAT = PixelFormat.Mono8  # format of every frame outside the sweeps (detection, autofocus)
FULL_ROI_DIR_NAME = "Full ROI"  # Run_x/Full ROI/Well_x.png: one full-sensor 8-bit image per specified well,
                                # found or not (the try that found the specimen, else the best try)

# Step 3: focal plane slicing
SWEEP_DISTANCE = 0.15           # mm, each sweep goes between base focus + this and base focus - this
SWEEP_VELOCITY = 0.35           # mm/s
SWEEP_ACCELERATION = 5.0        # mm/s^2
SAVE_WORKERS = 4                # threads saving frames in the background while the routine moves on
SWEEP_PIXEL_FORMAT = PixelFormat.Mono8     # format of the sweep frames only; more than 8 bits = 16-bit PNG
SCALE_TO_16_BIT = True          # True: 12-bit values saved x16 (0-65520) so viewers show them right, >> 4 gives
                                # the raw value back; False: raw 0-4095 (looks almost black in viewers)

# Step 4: filtering the out-of-focus frames
FOCUS_BLUR_KERNEL = 3           # blur before scoring so camera noise isn't taken as detail (odd number, 0 = off)
WEIGHT_LAPLACIAN = 0.5          # weight of the Laplacian variance in the focus score
WEIGHT_TENENGRAD = 0.5          # weight of the Tenengrad in the focus score (both weights add up to 1)
SLOPE_FRACTION = 0.30           # focus counts as "moving" while the slope is above this share of the steepest slope;
                                # lower keeps more of the out-of-focus frames at both ends
KEEP_DISCARDED_FRAMES = False    # True: out-of-focus frames are moved to Log/Discarded/Well_x; False: deleted

# Step 5: deliverable slices
NUMBER_OF_SLICES = 16                               # images delivered per well, evenly spaced in Z
SLICES_DIR = Path("Deliverable Image")              # created inside each Well_x folder

# Log (Run_x/Log)
LOG_DIR_NAME = "Log"
DETECTION_IMAGE_SIZE = 1128     # px, width of the saved detection frames (full sensor shrunk; 4512 = full size)

# Camera (Alvium G5-2040, full sensor 4512 x 4512)
SENSOR_WIDTH = 4512
SENSOR_HEIGHT = 4512
ROI_SIZE_INC = 8                # ROI width and height must be multiples of this
ROI_OFFSET_INC = 8              # ROI x and y offsets must be multiples of this
ROI_MIN_SIZE = 8                # smallest ROI width / height allowed
FULL_ROI = [SENSOR_WIDTH, SENSOR_HEIGHT, 0, 0]


# =====================================================================================
# Frame capturing and background saving
# =====================================================================================

# One shared pool of saver threads. Every frame is a separate job with its own full path,
# so frames from different wells can't interfere with each other.
_save_pool = ThreadPoolExecutor(max_workers=SAVE_WORKERS, thread_name_prefix="frame_saver")
_pending_saves = []             # futures of the frames not yet confirmed saved
_pending_lock = Lock()

def _capture_frames(camera, stop_event: Event, fps: float, save_dir: Path, records: list) -> None:
    """
    Grabs frames at the given rate until stop_event is set, then queues them to be saved.
    Each frame is named with the date and time it was grabbed (e.g. 20261209_153012_123456.png)
    and (perf_counter time, path) is added to records, to know its Z later.
    """
    frames = []
    period = 1 / fps
    last_frame = None
    next_time = perf_counter()

    while not stop_event.is_set():
        frame = camera.get_frame()
        timestamp = perf_counter()
        # Skip repeats: the camera returns the same frame until a new one arrives
        if frame is not None and frame is not last_frame:
            last_frame = frame
            frames.append((timestamp, frame.copy()))    # copy, the camera reuses its buffers

        # Sleep 1/fps, discounting the time spent grabbing, so the rate stays at fps
        next_time += period
        sleep(max(0.0, next_time - perf_counter()))

    # Name every frame with the date and time it was grabbed, from its perf_counter time
    clock_date, clock_perf = datetime.now(), perf_counter()
    jobs = []
    for timestamp, frame in frames:
        name = (clock_date + timedelta(seconds=timestamp - clock_perf)).strftime("%Y%m%d_%H%M%S_%f")
        path = save_dir / f"{name}.png"
        records.append((timestamp, path))
        jobs.append((path, frame))
    _save_frames_in_background(jobs, save_dir)

def _write_frame(path: Path, frame) -> None:
    """
    Saves a frame; 8-bit frames as 8-bit PNG, 10-16 bit frames (uint16) as 16-bit PNG.
    imencode + tofile instead of imwrite: imwrite fails on paths with accents (e.g. Imágenes).
    """
    if frame.dtype == np.uint16 and SCALE_TO_16_BIT:
        frame = frame << (16 - bit_depth(SWEEP_PIXEL_FORMAT))
    ok, data = cv2.imencode(path.suffix, frame)
    if not ok:
        raise IOError(f"cv2.imencode failed for {path}")
    data.tofile(str(path))

def _read_gray(path: Path) -> np.ndarray:
    """Reads an image at its own bit depth (8 or 16), as one channel. Works on paths with accents."""
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise IOError(f"Can't read {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

def _save_frames_in_background(jobs: list, save_dir: Path) -> None:
    """Queues every (path, frame) to be saved and returns right away. Prints when all are on disk."""
    if not jobs:
        print(f"No frames captured for {save_dir}")
        return
    save_dir.mkdir(parents=True, exist_ok=True)

    remaining = [len(jobs)]
    remaining_lock = Lock()
    t_start = perf_counter()

    def on_frame_done(_):
        with remaining_lock:
            remaining[0] -= 1
            finished = remaining[0] == 0
        if finished:
            print(f"Saved {len(jobs)} frames in {save_dir} ({perf_counter() - t_start:.2f} s)")

    futures = []
    for path, frame in jobs:
        future = _save_pool.submit(_write_frame, path, frame)
        future.add_done_callback(on_frame_done)
        futures.append(future)
    with _pending_lock:
        _pending_saves.extend(futures)

def wait_for_saves() -> int:
    """Blocks until every queued frame is saved. Returns how many failed (their errors are printed)."""
    with _pending_lock:
        futures = list(_pending_saves)
        _pending_saves.clear()
    if not futures:
        return 0

    t_start = perf_counter()
    print(f"Waiting for {sum(not f.done() for f in futures)} frames still being saved...")
    wait(futures)

    failed = [f.exception() for f in futures if f.exception() is not None]
    for error in failed[:10]:
        print(f"Save error: {error}")
    print(f"All frames saved ({perf_counter() - t_start:.2f} s waiting), {len(failed)} failed")
    return len(failed)

def start_capture_of_frames(camera, fps: float, save_dir: Path) -> tuple[Thread, Event, list]:
    """
    Starts the capture thread. Call stop_event.set() and capture_thread.join() to stop it;
    after that, records holds (perf_counter time, path) for every frame, in time order.
    """
    stop_event = Event()
    records = []
    capture_thread = Thread(target=_capture_frames, args=(camera, stop_event, fps, save_dir, records), daemon=False)
    capture_thread.start()
    return capture_thread, stop_event, records


# =====================================================================================
# Specimen detection (CellDetection.py)
# =====================================================================================

def _valid_roi(box) -> list[int]:
    """
    Converts a box (x, y, w, h) into a ROI the camera accepts: [width, height, offset_x, offset_y],
    multiples of the increments and inside the sensor. It only grows, so the specimen is never cut off.
    """
    x, y, w, h = box
    roi = []
    for start, size, sensor in ((x, w, SENSOR_WIDTH), (y, h, SENSOR_HEIGHT)):
        start = max(0, min(start, sensor))
        offset = (start // ROI_OFFSET_INC) * ROI_OFFSET_INC                 # round the start down
        length = -(-(start + size - offset) // ROI_SIZE_INC) * ROI_SIZE_INC  # round the size up
        length = max(ROI_MIN_SIZE, min(length, sensor))
        if offset + length > sensor:                                        # keep it inside the sensor
            offset = ((sensor - length) // ROI_OFFSET_INC) * ROI_OFFSET_INC
        roi.append((offset, length))
    (x_offset, width), (y_offset, height) = roi
    return [width, height, x_offset, y_offset]

def _save_detection_images(frame, steps, box, center, confidence, label, image_dir: Path) -> None:
    """Saves the frame with the detection drawn and the grid of detection steps (runs in the save pool)."""
    image_dir.mkdir(parents=True, exist_ok=True)
    _write_frame(image_dir / f"{label}_frame.jpg",
                 draw_detection(frame, box, center, confidence, label, DETECTION_CONFIDENCE, ROI_SIZE,
                                size=DETECTION_IMAGE_SIZE))
    _write_frame(image_dir / f"{label}_steps.jpg",
                 detection_steps_grid(frame, steps, box, center, confidence, label, DETECTION_CONFIDENCE, ROI_SIZE))

def _save_in_background(path: Path, frame) -> None:
    """Queues one frame to be saved by the saver threads (waited for by wait_for_saves)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    future = _save_pool.submit(_write_frame, path, frame)
    with _pending_lock:
        _pending_saves.append(future)

def _find_specimen(camera, image_dir: Path = None, label: str = "",
                   return_frame: bool = False) -> tuple[float, list[int] | None, dict]:
    """
    Grabs a full-sensor frame and finds the specimen with CellDetection.detect_cell.
    Returns (confidence, camera ROI of ROI_SIZE x ROI_SIZE centered on it, details for the log).
    Confidence 0 = no usable frame. If image_dir is given, the detection images are saved
    there in the background as <label>_frame.jpg and <label>_steps.jpg.
    return_frame: the grabbed frame is also given in details["frame"] (take it out before logging).
    """
    frame = camera.get_frame()
    if frame is None: # or frame.shape[:2] != (SENSOR_HEIGHT, SENSOR_WIDTH):
        shape = None if frame is None else list(frame.shape[:2])
        print(f"No full-sensor frame received from the camera (got {shape})")
        return 0.0, None, {"confidence": 0.0, "passed": False, "error": f"no full-sensor frame (got {shape})"}

    steps = {}
    t = perf_counter()
    box, center, confidence = detect_cell(frame, steps)
    detect_ms = (perf_counter() - t) * 1000
    roi = _valid_roi((center[0] - ROI_SIZE // 2, center[1] - ROI_SIZE // 2, ROI_SIZE, ROI_SIZE))
    peak = [int(round(v / CellDetection.SCALE)) for v in steps["peak"]]

    details = {"confidence": round(confidence, 3), "threshold": DETECTION_CONFIDENCE,
               "passed": confidence >= DETECTION_CONFIDENCE, "peak_px": peak, "center_px": list(center),
               "box_px": list(box), "roi": roi, "detect_ms": round(detect_ms, 1)}
    if return_frame:
        details["frame"] = frame
    if image_dir is not None:
        # Drawing the grid takes ~0.2 s, so it's done by the saver threads; frame copied, the camera reuses it
        future = _save_pool.submit(_save_detection_images, frame.copy(), steps, box, center, confidence,
                                   label, image_dir)
        with _pending_lock:
            _pending_saves.append(future)
        details["images"] = [f"{label}_frame.jpg", f"{label}_steps.jpg"]
    return confidence, roi, details


# =====================================================================================
# Steps 4 and 5: filtering the frames and picking the slices
# =====================================================================================

def _focus_scores(paths: list[Path]) -> np.ndarray:
    """Focus score of every image: Laplacian variance and Tenengrad, each scaled 0-1, weighted."""
    laplacians, tenengrads = [], []
    for path in paths:
        gray = _read_gray(path)         # 16-bit frames are scored at their full depth
        if FOCUS_BLUR_KERNEL:
            gray = cv2.GaussianBlur(gray, (FOCUS_BLUR_KERNEL, FOCUS_BLUR_KERNEL), 0)
        gray = gray.astype(np.float64)
        laplacians.append(laplacian_variance(gray))
        tenengrads.append(tenengrad(gray))

    def scaled(values):
        values = np.array(values)
        span = values.max() - values.min()
        return (values - values.min()) / span if span else np.ones_like(values)

    return WEIGHT_LAPLACIAN * scaled(laplacians) + WEIGHT_TENENGRAD * scaled(tenengrads)

def _evenly_spaced_in_z(z_values: np.ndarray, amount: int) -> list[int]:
    """Indices of the `amount` images closest to evenly spaced Z targets, from the first image to the last."""
    if len(z_values) <= amount:
        return list(range(len(z_values)))
    chosen = []
    for target in np.linspace(z_values[0], z_values[-1], amount):
        for i in np.argsort(np.abs(z_values - target)):     # closest first
            if int(i) not in chosen:
                chosen.append(int(i))
                break
    return sorted(chosen)

def _plot_focus(well_dir: Path, z: np.ndarray, scores: np.ndarray, smoothed: np.ndarray,
                start: int, end: int, slices: list[int]) -> None:
    """Saves Well_x/focus_curve.png: focus score against Z, the kept range and the slices."""

    fig = Figure(figsize=(9, 4.5))
    ax = fig.subplots()
    ax.plot(z, scores, "o", ms=2, color="black", label="Focus score")
    ax.plot(z, smoothed, color="tab:blue", lw=1.5, label="Smoothed")
    ax.axvspan(min(z[start], z[end]), max(z[start], z[end]), color="tab:green", alpha=0.15,
               label=f"Kept: {end - start + 1} of {len(z)} frames")
    ax.plot(z[slices], scores[slices], "o", ms=6, mfc="none", color="tab:orange",
            label=f"{len(slices)} slices")
    ax.set_xlabel("Z position (mm)")
    ax.set_ylabel("Focus score (0-1)")
    ax.set_title(f"{well_dir.name}: focus along the sweep")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(well_dir / "focus_curve.png", dpi=120)

def _filter_and_pick_slices(well_dir: Path, sweep: Sweep, records: list, log_dir: Path) -> dict:
    """
    Step 4: scores every frame of the well, plots it, finds where the focus is moving and moves
    (or deletes) the frames outside that range. Step 5: copies NUMBER_OF_SLICES frames evenly spaced
    in Z to Well_x/Deliverable Image/Slices. Writes Well_x/frames.csv with every frame's time, Z and
    score, and copies it and the plot to Log/Wells/Well_x. Returns the numbers for the log.
    """
    saved = [(t, p) for t, p in records if p.exists()]     # leave out frames that failed to save
    if not saved:
        print(f"{well_dir.name}: no frames to filter")
        return {"frames": 0}
    times = np.array([t for t, _ in saved])
    paths = [p for _, p in saved]
    z = np.array([sweep.position_at(t) for t in times])

    # Step 4: focus score and the range where the focus is moving
    t = perf_counter()
    scores = _focus_scores(paths)
    found = find_moving_focus_range(scores, SLOPE_FRACTION)
    start, end = found["start"], found["end"]
    scoring_s = perf_counter() - t

    # Step 5: slices evenly spaced in Z inside the kept range
    t = perf_counter()
    slices = [start + i for i in _evenly_spaced_in_z(z[start:end + 1], NUMBER_OF_SLICES)]
    slices_dir = well_dir / SLICES_DIR
    slices_dir.mkdir(parents=True, exist_ok=True)
    for i in slices:
        shutil.copy2(paths[i], slices_dir / paths[i].name)
    slices_s = perf_counter() - t

    _plot_focus(well_dir, z, scores, found["smoothed"], start, end, slices)

    # Every frame's time, Z and score, so the association is never lost
    with open(well_dir / "frames.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["file", "time_s", "z_mm", "focus_score", "kept", "slice"])
        for i, path in enumerate(paths):
            writer.writerow([path.name, f"{times[i] - sweep.start_time:.6f}", f"{z[i]:.6f}",
                             f"{scores[i]:.6f}", int(start <= i <= end), int(i in slices)])

    # Copies for the log
    well_log = log_dir / "Wells" / well_dir.name
    well_log.mkdir(parents=True, exist_ok=True)
    shutil.copy2(well_dir / "focus_curve.png", well_log / "focus_curve.png")
    shutil.copy2(well_dir / "frames.csv", well_log / "frames.csv")

    # Frames outside the kept range: moved to the log, or deleted
    discarded_dir = log_dir / "Discarded" / well_dir.name
    for i, path in enumerate(paths):
        if not start <= i <= end:
            if KEEP_DISCARDED_FRAMES:
                discarded_dir.mkdir(parents=True, exist_ok=True)
                shutil.move(str(path), str(discarded_dir / path.name))
            else:
                path.unlink()

    slice_z = sorted(float(z[i]) for i in slices)
    print(f"{well_dir.name}: kept frames {start + 1}-{end + 1} of {len(paths)} "
          f"(Z {z[start]:.4f} to {z[end]:.4f} mm), {len(slices)} slices saved")
    return {
        "frames": len(paths), "kept_first": start + 1, "kept_last": end + 1, "kept": end - start + 1,
        "discarded": len(paths) - (end - start + 1),
        "kept_z_mm": [round(float(z[start]), 5), round(float(z[end]), 5)],
        "sharpest_frame_z_mm": round(float(z[int(np.argmax(scores))]), 5),
        "fwhm_frames": found["fwhm"], "smoothing_sigma_frames": round(float(found["sigma"]), 3),
        "hold_frames": found["hold"], "slices": len(slices),
        "slice_z_mm": [round(v, 5) for v in slice_z],
        "slice_spacing_um": round(float(np.mean(np.diff(slice_z))) * 1000, 2) if len(slice_z) > 1 else None,
        "scoring_s": round(scoring_s, 3), "slices_s": round(slices_s, 3),
    }


# =====================================================================================
# Log helpers
# =====================================================================================

class _ConsoleLog:
    """Sends everything printed to the screen and to Log/console.log, each line with its time."""
    _lock = Lock()

    def __init__(self, file, screen):
        self.file, self.screen = file, screen
        self.line_start = True

    def write(self, text):
        self.screen.write(text)
        with self._lock:
            for part in text.splitlines(keepends=True):
                if self.line_start:
                    self.file.write(datetime.now().strftime("%H:%M:%S.%f")[:-3] + "  ")
                self.file.write(part)
                self.line_start = part.endswith("\n")
            self.file.flush()

    def flush(self):
        self.screen.flush()

    def __getattr__(self, name):        # anything else (encoding, isatty...) comes from the screen
        return getattr(self.screen, name)

def _since(t: float) -> float:
    """Seconds since perf_counter() time t, rounded for the log."""
    return round(perf_counter() - t, 4)

def _git_commit() -> str:
    """Current git commit of this code, + ' (uncommitted changes)' if there are any."""
    try:
        folder = Path(__file__).parent
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=folder,
                                capture_output=True, text=True, timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=folder,
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return commit + (" (uncommitted changes)" if dirty else "") if commit else "unknown"
    except Exception as e:
        return f"unknown ({e})"

def _free_gb(folder: Path) -> float:
    return round(shutil.disk_usage(folder).free / 1e9, 2)

def _settings(module) -> dict:
    """Every UPPERCASE setting of a module, as text-safe values."""
    return {name: value if isinstance(value, (int, float, str, bool, list)) else str(value)
            for name, value in vars(module).items() if name.isupper() and not name.startswith("_")}

def _camera_state(camera) -> dict:
    """ROI, exposure and frame rate as the camera reports them."""
    state = {}
    for name in ("ROI", "exposure_time", "framerate", "pixel_format"):
        try:
            value = getattr(camera, name)
            if isinstance(value, (list, tuple)):
                state[name] = list(value)
            elif isinstance(value, (int, float)) and not hasattr(value, "name"):   # PixelFormat is an int enum
                state[name] = round(float(value), 3)
            else:
                state[name] = str(value)
        except Exception as e:
            state[name] = f"unreadable ({e})"
    return state

def _log_error(log: dict, where: str, error: Exception) -> None:
    """Prints the full traceback (it goes to console.log too) and adds it to the log."""
    text = traceback.format_exc()
    print(f"ERROR in {where}: {error!r}\n{text}")
    log["errors"].append({"where": where, "error": repr(error), "traceback": text})

def _to_json(value):
    """json.dump fallback for numpy values and paths."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)

def _write_summary_txt(path: Path, log: dict) -> None:
    """The readable version of summary.json."""
    run, times, af = log["run"], log["times"], log["autofocus"]
    lines = [
        f"Run {run['folder']}  ({run['started']} -> {run.get('finished', '?')})",
        f"Approach: {run.get('approach', '?')}",
        f"Code: {run['git_commit']}",
        f"Specified wells: {run['specified_wells']}   visiting order: {run['order']}",
        f"Swept: {run['swept']}",
        "Skipped: " + (", ".join(f"well {w} ({why})" for w, why in run["skipped"].items()) or "none"),
        f"Base focus: {run.get('base_focus_mm')} mm",
        f"Free disk: {run['disk_free_gb_before']} GB before, {run.get('disk_free_gb_after')} GB after",
        f"Errors: {len(log['errors'])}" + "".join(f"\n  {e['where']}: {e['error']}" for e in log["errors"]),
        "",
        "TIMES (s)",
    ]
    for name, value in times.items():
        lines.append(f"  {name:<42}{value}")

    lines += ["", "STEP 1: AUTOFOCUS"]
    for name, value in af.items():
        if name != "tries":
            lines.append(f"  {name:<42}{value}")
    for tried in af.get("tries", []):
        lines.append(f"  try Z {tried['z_mm']:.3f} mm: confidence {tried['confidence']}, "
                     f"{'found' if tried['passed'] else 'not found'}, {tried['total_s']} s")

    lines += ["", "PER WELL (s)",
              f"  {'well':<6}{'step 2 total':>14}{'step 3 total':>14}{'2 + 3':>10}{'sweep':>9}"
              f"{'planned':>9}{'frames':>8}{'fps':>7}{'kept':>6}{'slices':>8}  result"]
    for well in run["order"]:
        w = log["wells"].get(str(well), {})
        s2, s3, f = w.get("step2", {}), w.get("step3", {}), w.get("filter", {})
        lines.append(f"  {well:<6}{s2.get('total_s', '-'):>14}{s3.get('total_s', '-'):>14}"
                     f"{w.get('step2_plus_step3_s', '-'):>10}{s3.get('sweep_s', '-'):>9}"
                     f"{s3.get('sweep_planned_s', '-'):>9}{s3.get('frames', '-'):>8}{s3.get('real_fps', '-'):>7}"
                     f"{f.get('kept', '-'):>6}{f.get('slices', '-'):>8}  {w.get('result', '-')}")

    lines += ["", "DETECTIONS"]
    for d in log["detections"]:
        lines.append(f"  step {d['step']} well {d['well']} Z {d['z_mm']:.3f} mm: confidence {d['confidence']}"
                     f" ({'found' if d['passed'] else 'NOT found'}), center {d.get('center_px')}, "
                     f"ROI {d.get('roi')}, {d.get('detect_ms')} ms" + (f", {d['error']}" if "error" in d else ""))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# =====================================================================================
# Routines
# =====================================================================================

class _Run:
    """Everything one run shares: folders, log, motors, camera and the start time."""
    def __init__(self, culture: C_Culture, specified_wells: list[int], approach: str):
        if specified_wells is None:
            specified_wells = SPECIFIED_WELLS
        self.order = [well for well in OPTIMIZED_ORDER if well in specified_wells]
        if not self.order:
            raise ValueError(f"None of the specified wells {specified_wells} is in OPTIMIZED_ORDER")
        self.culture = culture
        self.camera, self.z_motor = culture.camera, culture.z_motor
        self.autofocus = AutofocusSystem(self.camera, self.z_motor, Z_TRAVEL_VELOCITY, Z_TRAVEL_ACCELERATION)

        # One folder per run: Well_x folders with the frames, and Log with everything else
        self.run_dir = SAVE_DIR / f"Run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.log_dir = self.run_dir / LOG_DIR_NAME
        self.detection_dir = self.log_dir / "Detection"
        self.full_roi_dir = self.run_dir / FULL_ROI_DIR_NAME
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Everything printed from here on also goes to Log/console.log
        self.console_file = open(self.log_dir / "console.log", "w", encoding="utf-8")
        self.original_stdout, self.original_stderr = sys.stdout, sys.stderr
        sys.stdout = _ConsoleLog(self.console_file, self.original_stdout)
        sys.stderr = _ConsoleLog(self.console_file, self.original_stderr)

        self.log = {
            "run": {"folder": self.run_dir.name, "approach": approach,
                    "started": datetime.now().isoformat(timespec="seconds"),
                    "git_commit": _git_commit(), "specified_wells": list(specified_wells), "order": self.order,
                    "swept": [], "skipped": {}, "disk_free_gb_before": _free_gb(SAVE_DIR)},
            "times": {},            # s, whole-routine times
            "autofocus": {},        # step 1
            "wells": {},            # "well number" -> step 2 (detection), step 3 (sweep) and filter details
            "detections": [],       # every detection, every Z tried
            "errors": [],
        }
        self.times = self.log["times"]
        self.sweeps = {}            # well number -> (Sweep, capture records), filtered at the end
        self.original_xy = None
        self.t_first_move = None
        self.t0 = perf_counter()

    def well_log(self, well: int) -> dict:
        return self.log["wells"].setdefault(str(well), {})

def _prepare(run: _Run) -> None:
    """Settings and positions to the log, XY speeds for the routine, camera streaming at full sensor in 8 bits."""
    culture, camera, log = run.culture, run.camera, run.log
    x_motor, y_motor = culture.x_motor, culture.y_motor
    print(f"Run folder: {run.run_dir}")
    print(f"Approach: {log['run']['approach']}")
    print(f"Wells, in visiting order: {run.order}")

    # Settings and config of this run
    settings = {"Routine": _settings(sys.modules[__name__]), "CellDetection": _settings(CellDetection)}
    (run.log_dir / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    if CONFIG_PATH.exists():
        shutil.copy2(CONFIG_PATH, run.log_dir / "config.json")

    # Positions before anything moves (read while the motors are idle)
    log["run"]["start_position_mm"] = {"x": x_motor.get_position(), "y": y_motor.get_position(),
                                       "z": run.z_motor.get_position()}
    log["run"]["well_positions_mm"] = {str(i + 1): list(xy) for i, xy in enumerate(culture.dish.well)}

    # XY velocity and acceleration for the whole routine (the original ones are restored at the end)
    run.original_xy = (x_motor.get_max_speed(), y_motor.get_max_speed(),
                       x_motor.get_acceleration(), y_motor.get_acceleration())
    x_motor.set_max_speed(XY_VELOCITY)
    y_motor.set_max_speed(XY_VELOCITY)
    x_motor.set_acceleration(XY_ACCELERATION)
    y_motor.set_acceleration(XY_ACCELERATION)

    # Camera streaming at full sensor, 8 bits
    t = perf_counter()
    if not camera.is_streaming:
        camera.show_stream()
    if camera.pixel_format != DETECTION_PIXEL_FORMAT:
        camera.pixel_format = DETECTION_PIXEL_FORMAT
    camera.ROI = FULL_ROI
    run.times["camera_start_s"] = _since(t)

def _step1_autofocus(run: _Run) -> float:
    """
    Step 1: in the first well, finds the specimen (SEARCH_OFFSETS around FOCUS_POSITION), puts the ROI
    on it and autofocuses. Returns the base focus (FOCUS_POSITION if the specimen isn't found or it fails).
    Ends with the camera back at full sensor.
    """
    culture, camera, z_motor, log, times = run.culture, run.camera, run.z_motor, run.log, run.times
    first = run.order[0]
    print("\nStep 1: autofocus")
    t_step1 = run.t_first_move = perf_counter()
    af = log["autofocus"]
    af["well"] = first
    af["tries"] = []
    base_focus = FOCUS_POSITION
    try:
        t = perf_counter()
        z_motor.move_absolute(FOCUS_POSITION, velocity=Z_TRAVEL_VELOCITY, acceleration=Z_TRAVEL_ACCELERATION)
        times["initial_z_move_s"] = _since(t)
        t = perf_counter()
        culture.move_xy_to(culture.dish.well[first - 1])
        times["initial_xy_move_s"] = _since(t)

        # Look for the specimen at the default focus, then a bit above and below it
        found_z, found_roi = None, None
        for offset in SEARCH_OFFSETS:
            t_try = perf_counter()
            z_try = FOCUS_POSITION + offset
            z_motor.move_absolute(z_try, velocity=Z_TRAVEL_VELOCITY, acceleration=Z_TRAVEL_ACCELERATION)
            sleep(SETTLE_TIME)
            confidence, roi, details = _find_specimen(camera, run.detection_dir, f"Step1_Well{first}_Z{z_try:.3f}")
            details.update(step=1, well=first, z_mm=z_try, offset_mm=offset, total_s=_since(t_try))
            log["detections"].append(details)
            af["tries"].append(details)
            print(f"Well {first}, Z {z_try:.3f} mm: detection confidence {confidence:.2f}")
            if confidence >= DETECTION_CONFIDENCE:
                found_z, found_roi = z_try, roi
                print("SPECIMEN FOUND")
                break

        if found_z is None:
            af["result"] = "no specimen found at any Z tried, base focus = FOCUS_POSITION"
            print(f"No specimen found in well {first}, base focus = default {base_focus:.4f} mm")
        else:
            # ROI on the specimen, then sweep found Z +/- AUTOFOCUS_DISTANCE and go to the best focus
            t = perf_counter()
            camera.ROI = found_roi
            sleep(SETTLE_TIME)
            af["camera"] = _camera_state(camera)
            t_sweep = perf_counter()
            base_focus = run.autofocus.standard_autofocus(
                found_z + AUTOFOCUS_DISTANCE, found_z - AUTOFOCUS_DISTANCE,
                velocity=AUTOFOCUS_VELOCITY, acceleration=AUTOFOCUS_ACCELERATION,
                metric=AUTOFOCUS_METRIC, plot_path=run.log_dir / "Autofocus" / "autofocus.png",
            )
            af["autofocus_s"] = _since(t_sweep)
            camera.ROI = FULL_ROI
            sleep(SETTLE_TIME_ROI)
            af["roi_and_settle_s"] = round(t_sweep - t, 4)

            # Fit details and every scored frame
            result = run.autofocus.last_result
            sweep = result["sweep"]
            af.update(result="autofocus done", found_z_mm=found_z, roi=found_roi,
                      sweep_mm=[round(sweep.start, 5), round(sweep.end, 5)], sweep_planned_s=round(sweep.duration, 4),
                      frames_scored=len(result["scores"]), method=result["method"],
                      metric=result["metric"], best_focus_mm=round(base_focus, 5))
            if result["fit"] is not None:
                amplitude, mu, sigma, offset = (float(v) for v in result["fit"])
                predicted = _gaussian(result["timestamps"], *result["fit"])
                residual = np.sum((result["scores"] - predicted) ** 2)
                total = np.sum((result["scores"] - result["scores"].mean()) ** 2)
                af.update(fit_amplitude=round(amplitude, 4), fit_offset=round(offset, 4),
                          fit_center_mm=round(sweep.position_at(mu), 5),
                          fit_width_s=round(abs(sigma), 5),
                          fit_r_squared=round(1 - residual / total, 4) if total else None)
            (run.log_dir / "Autofocus").mkdir(parents=True, exist_ok=True)
            with open(run.log_dir / "Autofocus" / "autofocus_frames.csv", "w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(["time_s", "z_mm", "score"])
                for timestamp, z_value, score in zip(result["timestamps"], result["positions"], result["scores"]):
                    writer.writerow([f"{timestamp - sweep.start_time:.6f}", f"{z_value:.6f}", f"{score:.6f}"])
            print(f"Base focus = {base_focus:.4f} mm")
    except Exception as e:
        _log_error(log, "Step 1 (autofocus)", e)
        base_focus = FOCUS_POSITION
        af["result"] = f"error, base focus = FOCUS_POSITION: {e!r}"
        camera.ROI = FULL_ROI
    log["run"]["base_focus_mm"] = round(base_focus, 5)
    times["step1_total_s"] = _since(t_step1)
    return base_focus

def _locate_specimen(run: _Run, well: int, base_focus: float) -> list[int] | None:
    """
    Step 2 for one well: XY to the well, then SEARCH_OFFSETS around the base focus until the specimen
    is found (camera at full sensor). Saves Full ROI/Well_x.png, found or not.
    Returns the camera ROI on the specimen, or None (not found or error: the well is logged as skipped).
    """
    culture, camera, log = run.culture, run.camera, run.log
    w = run.well_log(well)
    s2 = w["step2"] = {"tries": []}
    t_well = perf_counter()
    found_roi = None
    best_frame, best_confidence = None, -1.0     # full-sensor image kept for Full ROI/Well_x.png
    try:
        t = perf_counter()
        culture.move_xy_to(culture.dish.well[well - 1])
        s2["xy_move_s"] = _since(t)

        for offset in SEARCH_OFFSETS:
            t_try = perf_counter()
            z_try = base_focus + offset
            t = perf_counter()
            run.z_motor.move_absolute(z_try, velocity=Z_TRAVEL_VELOCITY, acceleration=Z_TRAVEL_ACCELERATION)
            z_move_s = _since(t)
            sleep(SETTLE_TIME)
            confidence, roi, details = _find_specimen(camera, run.detection_dir, f"Step2_Well{well}_Z{z_try:.3f}",
                                                      return_frame=True)
            frame = details.pop("frame", None)
            if frame is not None and confidence > best_confidence:
                best_frame, best_confidence = frame, confidence
            details.update(step=2, well=well, z_mm=z_try, offset_mm=offset, z_move_s=z_move_s,
                           settle_s=SETTLE_TIME, total_s=_since(t_try))
            log["detections"].append(details)
            s2["tries"].append(details)
            if confidence >= DETECTION_CONFIDENCE:
                found_roi = roi
                s2.update(found_at_z_mm=z_try, roi=roi)
                print(f"Well {well}: specimen found at Z {z_try:.3f} mm, confidence {confidence:.2f}, ROI {roi}")
                break
            print(f"Well {well}, Z {z_try:.3f} mm: confidence {confidence:.2f} below {DETECTION_CONFIDENCE}")

        if found_roi is None:
            best = max(d["confidence"] for d in s2["tries"])
            reason = f"specimen not found at any of {len(SEARCH_OFFSETS)} Z tried (best confidence {best})"
            log["run"]["skipped"][str(well)] = reason
            w["result"] = "skipped: specimen not found"
            print(f"Well {well}: {reason}, skipped")
    except Exception as e:
        _log_error(log, f"Step 2, well {well}", e)
        found_roi = None
        log["run"]["skipped"][str(well)] = f"error in step 2: {e!r}"
        w["result"] = "skipped: error in step 2"

    # One full-sensor image per well, found or not: the try that found it (the best one), else the best try
    if best_frame is not None:
        _save_in_background(run.full_roi_dir / f"Well_{well}.png", best_frame)
        s2["full_roi_image"] = f"{FULL_ROI_DIR_NAME}/Well_{well}.png (confidence {best_confidence:.3f})"
    else:
        s2["full_roi_image"] = "none: no frame was grabbed"
        print(f"Well {well}: no full-sensor frame to save")
    s2["total_s"] = _since(t_well)
    return found_roi

def _sweep_well(run: _Run, well: int, roi: list[int], sweep_start: float, sweep_end: float,
                move_xy: bool) -> bool:
    """
    Step 3 for one well: (XY to the well if move_xy), Z to sweep_start, ROI on the specimen,
    SWEEP_PIXEL_FORMAT, then sweeps to sweep_end while the frames are captured and saved in Well_x.
    The camera is left at the ROI and the sweep format. Returns True if swept (False: logged as skipped).
    """
    culture, camera, z_motor, log = run.culture, run.camera, run.z_motor, run.log
    w = run.well_log(well)
    s3 = w["step3"] = {}
    t_well = perf_counter()
    try:
        if move_xy:
            t = perf_counter()
            culture.move_xy_to(culture.dish.well[well - 1])
            s3["xy_move_s"] = _since(t)
        # Z to the start of the sweep (if it's already there, it doesn't move)
        t = perf_counter()
        z_motor.move_absolute(sweep_start, velocity=Z_TRAVEL_VELOCITY, acceleration=Z_TRAVEL_ACCELERATION)
        s3["z_to_start_s"] = _since(t)
        t = perf_counter()
        camera.ROI = roi
        s3["roi_change_s"] = _since(t)
        if camera.pixel_format != SWEEP_PIXEL_FORMAT:
            # After the ROI change, so the camera is never at full sensor in 12 bits
            t = perf_counter()
            camera.pixel_format = SWEEP_PIXEL_FORMAT
            s3["pixel_format_change_s"] = _since(t)
        sleep(SETTLE_TIME)
        s3["camera"] = _camera_state(camera)
        # Z read while the motor is idle, before the sweep starts (never during it)
        s3["z_before_mm"] = round(z_motor.get_position(), 5)

        # Capture while sweeping; the sweep's start time turns each frame's time into its Z
        sweep = Sweep(sweep_start, sweep_end, SWEEP_VELOCITY, SWEEP_ACCELERATION)
        capture_thread, stop_event, records = start_capture_of_frames(
            camera, camera.framerate, run.run_dir / f"Well_{well}")
        try:
            sweep.begin()
            z_motor.move_absolute(sweep_end, velocity=SWEEP_VELOCITY, acceleration=SWEEP_ACCELERATION)
            s3["sweep_s"] = _since(sweep.start_time)
        finally:
            # Stop capturing even if the sweep fails; saving goes on in the background
            stop_event.set()
            capture_thread.join()
        s3["z_after_mm"] = round(z_motor.get_position(), 5)
        run.sweeps[well] = (sweep, records)

        # Frame timing
        stamps = np.array([t for t, _ in records])
        gaps = np.diff(stamps) if len(stamps) > 1 else np.array([0.0])
        fps = s3["camera"].get("framerate")
        s3.update(sweep_mm=[round(sweep.start, 5), round(sweep.end, 5)], sweep_planned_s=round(sweep.duration, 4),
                  frames=len(records),
                  real_fps=round((len(stamps) - 1) / (stamps[-1] - stamps[0]), 2) if len(stamps) > 1 else 0,
                  largest_gap_ms=round(float(gaps.max()) * 1000, 2),
                  expected_frames=int(sweep.duration * fps) if isinstance(fps, float) else None)
        s3["frames_missed"] = (max(0, s3["expected_frames"] - len(records))
                               if s3["expected_frames"] is not None else None)
        log["run"]["swept"].append(well)
        w["result"] = "swept"
        print(f"Well {well}: swept {sweep_start:.3f} -> {sweep_end:.3f} mm, {len(records)} frames, "
              f"{s3['real_fps']} fps, largest gap {s3['largest_gap_ms']} ms")
        swept = True
    except Exception as e:
        _log_error(log, f"Step 3, well {well}", e)
        log["run"]["skipped"][str(well)] = f"error in step 3: {e!r}"
        w["result"] = "skipped: error in step 3"
        swept = False
    s3["total_s"] = _since(t_well)
    return swept

def _camera_to_detection(run: _Run) -> float:
    """Camera back to DETECTION_PIXEL_FORMAT (first, so it's never full sensor in 12 bits) and full sensor. Returns s."""
    t = perf_counter()
    if run.camera.pixel_format != DETECTION_PIXEL_FORMAT:
        run.camera.pixel_format = DETECTION_PIXEL_FORMAT
    run.camera.ROI = FULL_ROI
    return _since(t)

def _finish(run: _Run) -> None:
    """
    Always runs at the end: restores motors and camera, waits for the saves, Steps 4 and 5 on every
    swept well, the projection to FULL_CAPACITY_WELLS, then summary.json / summary.txt.
    """
    log, times, culture = run.log, run.times, run.culture
    try:
        if run.original_xy is not None:
            culture.x_motor.set_max_speed(run.original_xy[0])
            culture.y_motor.set_max_speed(run.original_xy[1])
            culture.x_motor.set_acceleration(run.original_xy[2])
            culture.y_motor.set_acceleration(run.original_xy[3])
        _camera_to_detection(run)
        run.camera.stop_stream()
    except Exception as e:
        _log_error(log, "restoring motors and camera", e)

    try:
        # Time of the moves and captures, without the saving tail
        times["routine_s"] = _since(run.t0)
        t = perf_counter()
        failed_saves = wait_for_saves()
        times["waiting_for_saves_s"] = _since(t)
        log["run"]["failed_saves"] = failed_saves

        # ------------------------------------------------------------------
        # Steps 4 and 5: keep the frames where the focus moves, pick the slices
        # ------------------------------------------------------------------
        print("\nSteps 4 and 5: filtering and slices")
        t = perf_counter()
        for well, (sweep, records) in run.sweeps.items():
            w = log["wells"][str(well)]
            w["step3"]["frames_not_saved"] = sum(not p.exists() for _, p in records)
            t_well = perf_counter()
            try:
                w["filter"] = _filter_and_pick_slices(run.run_dir / f"Well_{well}", sweep, records, run.log_dir)
            except Exception as e:
                _log_error(log, f"Steps 4 and 5, well {well}", e)
                w["filter"] = {"error": repr(e)}
                w["result"] = "swept, but filtering failed"
            w["filter"]["total_s"] = _since(t_well)
        times["filter_and_slices_s"] = _since(t)
        times["total_s"] = _since(run.t0)

        print(f"Routine finished in {times['routine_s']:.2f} s ({times['total_s']:.2f} s including saving "
              f"and filtering), results in {run.run_dir}")

        # Projection to a full dish: each well missing from this run (e.g. out of travel) is
        # counted at the average time of the wells that were swept
        missing = FULL_CAPACITY_WELLS - len(run.order)
        per_well = [log["wells"][str(well)]["step2_plus_step3_s"] for well in log["run"]["swept"]
                    if "step2_plus_step3_s" in log["wells"][str(well)]]
        per_well_filter = [log["wells"][str(well)]["filter"]["total_s"] for well in run.sweeps]
        if per_well:
            average = float(np.mean(per_well))
            average_filter = float(np.mean(per_well_filter)) if per_well_filter else 0.0
            times["average_per_well_s"] = round(average, 4)
            times["average_filter_per_well_s"] = round(average_filter, 4)
            times["wells_missing_to_full"] = missing
            times[f"routine_projected_{FULL_CAPACITY_WELLS}_wells_s"] = round(
                times["routine_s"] + missing * average, 2)
            times[f"total_projected_{FULL_CAPACITY_WELLS}_wells_s"] = round(
                times["total_s"] + missing * (average + average_filter), 2)
            print(f"Projected to {FULL_CAPACITY_WELLS} wells ({missing} missing x {average:.2f} s per well): "
                  f"{times[f'routine_projected_{FULL_CAPACITY_WELLS}_wells_s']:.2f} s "
                  f"({times[f'total_projected_{FULL_CAPACITY_WELLS}_wells_s']:.2f} s including saving and filtering)")
    except Exception as e:
        _log_error(log, "saving, filtering and slices", e)
    finally:
        # Summary files, then console back to normal
        log["run"]["finished"] = datetime.now().isoformat(timespec="seconds")
        log["run"]["disk_free_gb_after"] = _free_gb(SAVE_DIR)
        try:
            (run.log_dir / "summary.json").write_text(json.dumps(log, indent=2, default=_to_json), encoding="utf-8")
            _write_summary_txt(run.log_dir / "summary.txt", log)
        except Exception as e:
            _log_error(log, "writing the summary", e)
        sys.stdout, sys.stderr = run.original_stdout, run.original_stderr
        run.console_file.close()

def test_sweep_two_cycles(culture: C_Culture, specified_wells: list[int] = None):
    """
    Full routine, two cycles over the dish. Settings are at the top of this file.
      Step 1  Autofocus: find the specimen in the first well and focus on it -> base focus.
      Step 2  Specimen location: in every specified well, find the specimen and keep its ROI.
      Step 3  Focal plane slicing: back through the wells with a specimen, sweep Z while saving frames
              (each well sweeps the opposite way to the one before).
      Step 4  Filter: remove the frames where the focus isn't moving (before/after the specimen).
      Step 5  Slices: copy NUMBER_OF_SLICES frames evenly spaced in Z to Deliverable Image/Slices.
    A well where the specimen isn't found at any Z tried, or where something fails, is skipped
    and the routine goes on. Everything is logged in Run_x/Log.
    specified_wells: well numbers (1-12) with a specimen. None = SPECIFIED_WELLS.
    Returns the run folder.
    """

    run = _Run(culture, specified_wells, "two-pass: detection in every well first, then the sweep in every well")
    # culture.move_xy_to(culture.dish.well[run.order[0]])
    try:
        _prepare(run)
        base_focus = _step1_autofocus(run)
        base_focus = FOCUS_POSITION
        culture.z_motor.move_absolute(base_focus)

        # Step 2: find the specimen in every specified well
        print("\nStep 2: specimen location")
        t_step2 = perf_counter()
        rois = {}       # well number -> camera ROI around its specimen
        for well in run.order:
            roi = _locate_specimen(run, well, base_focus)
            if roi is not None:
                rois[well] = roi
        run.times["step2_total_s"] = _since(t_step2)

        # Step 3: sweep Z in every well with a specimen, saving the frames
        print("\nStep 3: focal plane slicing")
        t_step3 = perf_counter()
        sweep_start, sweep_end = base_focus + SWEEP_DISTANCE, base_focus - SWEEP_DISTANCE
        for well in reversed(run.order):            # backwards: starts at the well where step 2 ended
            if well not in rois:
                continue
            if _sweep_well(run, well, rois[well], sweep_start, sweep_end, move_xy=True):
                sweep_start, sweep_end = sweep_end, sweep_start   # next well sweeps the other way
            w = run.well_log(well)
            # The pixel format changes only once in this approach, so it isn't counted per well
            w["step2_plus_step3_s"] = round(w["step2"]["total_s"] + w["step3"]["total_s"]
                                            - w["step3"].get("pixel_format_change_s", 0), 4)
            if "pixel_format_change_s" in w["step3"]:
                run.times["pixel_format_to_sweep_s"] = w["step3"]["pixel_format_change_s"]

        # Back to 8 bits and full sensor after the sweeps
        run.times["camera_back_to_detection_s"] = _camera_to_detection(run)
        run.times["step3_total_s"] = _since(t_step3)
        run.times["first_to_last_move_s"] = _since(run.t_first_move)

    except Exception as e:
        # Anything outside a well (camera, motors, settings): logged, then the routine stops
        _log_error(run.log, "routine", e)
        raise
    finally:
        _finish(run)
    return run.run_dir

def test_sweep_one_cycle(culture: C_Culture, specified_wells: list[int] = None):
    """
    Full routine, one cycle over the dish: everything is done well by well. Settings are at the top of this file.
      Step 1  Autofocus: find the specimen in the first well and focus on it -> base focus (as in two cycles).
      Then in every specified well, in OPTIMIZED_ORDER:
        Detection  XY to the well, find the specimen at SEARCH_OFFSETS around the base focus (full sensor, 8 bits).
        Sweep      ROI on the specimen, SWEEP_PIXEL_FORMAT, Z up to base focus + SWEEP_DISTANCE, start
                   capturing, Z down to base focus - SWEEP_DISTANCE, stop capturing.
        Back       Camera to full sensor and 8 bits, Z back to the base focus, next well.
      Steps 4 and 5 (filter and slices) run at the end, as in two cycles.
    A well where the specimen isn't found at any Z tried, or where something fails, is skipped
    and the routine goes on. Everything is logged in Run_x/Log, in the same format as two cycles
    (step2 = detection, step3 = sweep, step2_plus_step3_s = the whole well, including going back).
    specified_wells: well numbers (1-12) with a specimen. None = SPECIFIED_WELLS.
    Returns the run folder.
    """
    run = _Run(culture, specified_wells, "single-pass: detection and sweep together, well by well")
    try:
        _prepare(run)
        base_focus = _step1_autofocus(run)
        base_focus = FOCUS_POSITION
        culture.z_motor.move_absolute(base_focus)
        z_up, z_down = base_focus + SWEEP_DISTANCE, base_focus - SWEEP_DISTANCE

        print("\nWell by well: detection, sweep, back to the base focus")
        t_wells = perf_counter()
        for well in run.order:
            t_well = perf_counter()
            w = run.well_log(well)

            # Detection (the XY move to the well is in here)
            roi = _locate_specimen(run, well, base_focus)

            # Sweep, then camera back to detection and Z back to the base focus for the next well
            if roi is not None:
                _sweep_well(run, well, roi, z_up, z_down, move_xy=False)
                try:
                    w["step3"]["camera_back_s"] = _camera_to_detection(run)
                    t = perf_counter()
                    run.z_motor.move_absolute(base_focus, velocity=Z_TRAVEL_VELOCITY,
                                              acceleration=Z_TRAVEL_ACCELERATION)
                    w["step3"]["z_to_base_s"] = _since(t)
                except Exception as e:
                    _log_error(run.log, f"Going back to detection after well {well}", e)
            w["step2_plus_step3_s"] = _since(t_well)
            print(f"Well {well}: {w['step2_plus_step3_s']:.2f} s")

        run.times["wells_total_s"] = _since(t_wells)
        run.times["first_to_last_move_s"] = _since(run.t_first_move)

    except Exception as e:
        # Anything outside a well (camera, motors, settings): logged, then the routine stops
        _log_error(run.log, "routine", e)
        raise
    finally:
        _finish(run)
    return run.run_dir


# Only runs when this file is executed directly, not when it's imported (e.g. by Culture_UI.py)
if __name__ == "__main__":
    culture = C_Culture()
    input("Press enter to begin")
    test_sweep_one_cycle(culture)
