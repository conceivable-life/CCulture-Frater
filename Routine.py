from Culture_command import C_Culture
from AutofocusSystem import AutofocusSystem, _gaussian
from SpecimenDetection import locate_specimen, draw_detection, detection_steps_image
import SpecimenDetection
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
from types import SimpleNamespace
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
SPECIFIED_WELLS = [6, 10, 12]                    # wells with a specimen; the external agent's list goes here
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
#   The default focus of each dish (its "focus position", used as the base if no specimen is found) is in
#   config.json: front_dish_focus_position_z / back_dish_focus_position_z (culture.dish_front / dish_back)
SEARCH_OFFSETS = [0, 0.15, -0.15, 0.30, -0.30]  # mm, Z offsets tried in this order until the specimen is found:
                                                # from the dish's focus position in step 1, from the base focus in step 2
AUTOFOCUS_DISTANCE = 0.30                       # mm, the sweep goes from found Z + this to found Z - this
AUTOFOCUS_VELOCITY = 0.15                        # mm/s
AUTOFOCUS_ACCELERATION = 1.0                    # mm/s^2
AUTOFOCUS_METRIC = "laplacian"                  # focus score: "laplacian" (variance) or "tenengrad"

# Steps 1 and 2: specimen detection (SpecimenDetection.py: cell-sized patch with a closed outline)
DETECTION_CONFIDENCE = None     # confidence below this = no specimen, the well is skipped. None = the threshold
                                # of SpecimenDetection's settings for the frame (BINNED 7.0, FULL_RES 2.1)
ROI_WIDTH = 608                 # px, camera ROI centered on the detected specimen (autofocus and sweeps, 1 or more
ROI_HEIGHT = 600                # specimens). 608 is the narrowest region the camera takes in multiple ROI
DETECTION_PIXEL_FORMAT = PixelFormat.Mono8  # format of every frame outside the sweeps (detection, autofocus)
FULL_ROI_DIR_NAME = "Full ROI"  # Run_x/Full ROI/Well_x.png: one full-FOV 8-bit image (binned) per specified well,
                                # found or not (the try that found the specimen, else the best try)
SPECIMENS_PER_WELL = 2          # routine_two_passes_two_specimen: specimens looked for in every well, each
                                # with its own ROI, all in the same sweep (every other routine looks for 1).
                                # The camera's multiple ROI takes up to 4

# Step 3: focal plane slicing
SWEEP_DISTANCE = 0.45           # mm, each sweep goes between base focus + this and base focus - this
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
ROI_INC = 32                    # ROI offsets and the shared ROI's size are multiples of this, so the camera
                                # doesn't have to round them (it takes widths in steps larger than 8 px)
DETECTION_BINNING = 4           # binning at full field of view (detection, Full ROI images):
                                # 4 = the 4512 px sensor read as 1128 x 1128
SWEEP_BINNING = 1               # binning of the ROI on the specimen (autofocus, sweeps): 1 = full resolution
FULL_ROI = [SENSOR_WIDTH // DETECTION_BINNING, SENSOR_HEIGHT // DETECTION_BINNING, 0, 0]   # full FOV, binned

# Dual camera (routine_dual_camera_two_passes): the 2 dishes and the 2 microscopes are at exactly the same
# offsets, so one XYZ position is the same well in both dishes; only the ROIs are different per camera
DUAL_CAMERAS = {"Frontal": "frontal_camera", "Backward": "backward_camera"}   # folder / log name: C_Culture attribute

# Dual camera, front and back (routine_dual_camera_two_passes_front_and_back): each camera has its own dish
# origin, so every step is done twice, front dish first, then back dish, each with its own XY and base focus
DUAL_DISHES = {"Frontal": "dish_front", "Backward": "dish_back"}    # camera name: C_Culture attribute of its dish
DISHES = "both"                 # dishes that routine visits: "front", "back" or "both" (front first, then back)
DISH_CAMERAS = {"front": ["Frontal"], "back": ["Backward"], "both": ["Frontal", "Backward"]}   # DISHES: its cameras, in order


# =====================================================================================
# Frame capturing and background saving
# =====================================================================================

# One shared pool of saver threads. Every frame is a separate job with its own full path,
# so frames from different wells can't interfere with each other.
_save_pool = ThreadPoolExecutor(max_workers=SAVE_WORKERS, thread_name_prefix="frame_saver")
_pending_saves = []             # futures of the frames not yet confirmed saved
_pending_lock = Lock()
_detection_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="detection")   # both cameras at once

def _capture_frames(camera, stop_event: Event, fps: float, save_dirs: list, records: list, cut=None) -> None:
    """
    Grabs frames at the given rate until stop_event is set, then queues them to be saved.
    Each frame is named with the date and time it was grabbed (e.g. 20261209_153012_123456.png)
    and (perf_counter time, path) is added to records, to know its Z later.
    save_dirs / records: one folder and one list per image of the frame. cut = function that cuts a frame
    into those images (several specimens in one frame); None = the whole frame is the only image.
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
            frames.append((timestamp, cut(frame) if cut else [frame.copy()]))   # copies, the camera reuses its buffers

        # Sleep 1/fps, discounting the time spent grabbing, so the rate stays at fps
        next_time += period
        sleep(max(0.0, next_time - perf_counter()))

    # Name every frame with the date and time it was grabbed, from its perf_counter time
    clock_date, clock_perf = datetime.now(), perf_counter()
    for i, save_dir in enumerate(save_dirs):
        jobs = []
        for timestamp, images in frames:
            name = (clock_date + timedelta(seconds=timestamp - clock_perf)).strftime("%Y%m%d_%H%M%S_%f")
            path = save_dir / f"{name}.png"
            records[i].append((timestamp, path))
            jobs.append((path, images[i]))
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

def start_capture_of_frames(camera, fps: float, save_dir, cut=None) -> tuple[Thread, Event, list]:
    """
    Starts the capture thread. Call stop_event.set() and capture_thread.join() to stop it;
    after that, records holds (perf_counter time, path) for every frame, in time order.
    cut: function that cuts each frame into several images; save_dir is then a list with the folder of each
    image, and records a list with the records of each image.
    """
    stop_event = Event()
    save_dirs = save_dir if cut else [save_dir]
    records = [[] for _ in save_dirs]
    capture_thread = Thread(target=_capture_frames, args=(camera, stop_event, fps, save_dirs, records, cut), daemon=False)
    capture_thread.start()
    return capture_thread, stop_event, records if cut else records[0]


# =====================================================================================
# Specimen detection (SpecimenDetection.py)
# =====================================================================================

def _frame_stats(records: list, sweep: Sweep, fps) -> dict:
    """Frames captured during a sweep: how many, real fps, largest gap, expected and missed."""
    stamps = np.array([t for t, _ in records])
    gaps = np.diff(stamps) if len(stamps) > 1 else np.array([0.0])
    expected = int(sweep.duration * fps) if isinstance(fps, float) else None
    return {"frames": len(records),
            "real_fps": round((len(stamps) - 1) / (stamps[-1] - stamps[0]), 2) if len(stamps) > 1 else 0,
            "largest_gap_ms": round(float(gaps.max()) * 1000, 2),
            "expected_frames": expected,
            "frames_missed": max(0, expected - len(records)) if expected is not None else None}

def _roi_around(center) -> list[int]:
    """
    ROI of ROI_WIDTH x ROI_HEIGHT centered on center (x, y): [width, height, offset_x, offset_y], in sensor
    pixels. Near the edge of the sensor it's moved inside, so the size is always the same.
    """
    offsets = []
    for middle, size, sensor in ((center[0], ROI_WIDTH, SENSOR_WIDTH), (center[1], ROI_HEIGHT, SENSOR_HEIGHT)):
        offset = max(0, min(int(middle) - size // 2, sensor - size))
        offsets.append(offset // ROI_INC * ROI_INC)
    return [ROI_WIDTH, ROI_HEIGHT, *offsets]

def _save_detection_images(frame, steps, detections: list, labels: list, label: str, image_dir: Path) -> None:
    """
    Saves, for every detection, the frame with it drawn (<labels[i]>_frame.jpg), and the grid of detection
    steps of the best one (<label>_steps.jpg). Runs in the save pool.
    """
    image_dir.mkdir(parents=True, exist_ok=True)
    for detection, frame_label in zip(detections, labels):
        _write_frame(image_dir / f"{frame_label}_frame.jpg",
                     draw_detection(frame, detection.box_in_frame, detection.center_in_frame, detection.confidence,
                                    frame_label, detection.threshold, (ROI_WIDTH, ROI_HEIGHT), size=DETECTION_IMAGE_SIZE, steps=steps))
    _write_frame(image_dir / f"{label}_steps.jpg", detection_steps_image(frame, steps, detections[0], label,
                                                                      (ROI_WIDTH, ROI_HEIGHT)))

def _camera_full_fov(camera) -> list[int]:
    """Camera at full field of view for detection: DETECTION_BINNING, offsets 0. Returns the ROI it took."""
    return camera.set_binning_and_roi(DETECTION_BINNING, FULL_ROI)

def _camera_on_specimen(camera, roi: list[int]) -> list[int]:
    """
    Camera on the specimen for autofocus / sweeps: SWEEP_BINNING and the ROI. roi is in full-resolution
    pixels (what _find_specimen gives), converted here to SWEEP_BINNING pixels. Returns the ROI it took.
    """
    return camera.set_binning_and_roi(SWEEP_BINNING, [v // SWEEP_BINNING for v in roi])

def _camera_on_specimens(camera, rois: list) -> tuple:
    """
    Camera on every specimen of a well at the same time, at full resolution (binning 1). Returns (cut, mode,
    ROIs taken): cut(frame) gives one image per ROI, in the same order. mode is one of:
      "single ROI"    only 1 specimen: normal ROI.
      "multiple ROI"  the camera's multiple ROI (set_multi_roi), one region per specimen.
      "shared ROI"    ROIs that overlap (multiple ROI doesn't allow it), or multiple ROI failed: one bigger
                      ROI around all of them, each specimen cropped from it. Slower the farther apart they are.
    """
    if len(rois) == 1:
        taken = camera.set_binning_and_roi(1, rois[0])
        return (lambda frame: [frame.copy()]), "single ROI", [taken]

    overlap = any(a[2] < b[2] + b[0] and b[2] < a[2] + a[0] and a[3] < b[3] + b[1] and b[3] < a[3] + a[1]
                  for i, a in enumerate(rois) for b in rois[i + 1:])
    if overlap:
        print("The specimens' ROIs overlap: one shared ROI around them")
    else:
        try:
            taken = camera.set_multi_roi(rois)
            if camera.can_split_frame:
                return camera.split_frame, "multiple ROI", taken
            print("Multiple ROI: unexpected frame layout, one shared ROI around the specimens instead")
        except Exception as e:
            print(f"Multiple ROI failed ({e!r}), one shared ROI around the specimens instead")

    # One ROI from the first to the last pixel of all the ROIs
    left, top = min(r[2] for r in rois), min(r[3] for r in rois)
    right, bottom = max(r[2] + r[0] for r in rois), max(r[3] + r[1] for r in rois)
    right, bottom = -(-right // ROI_INC) * ROI_INC, -(-bottom // ROI_INC) * ROI_INC     # rounded up: nothing cut off
    _, _, x0, y0 = camera.set_binning_and_roi(1, [right - left, bottom - top, left, top])
    def cut(frame):
        return [frame[y - y0:y - y0 + h, x - x0:x - x0 + w].copy() for w, h, x, y in rois]
    return cut, "shared ROI", [list(r) for r in rois]

def _grab(camera):
    """A frame from the camera; an error that says so if it isn't giving any (instead of a None further on)."""
    frame = camera.get_frame()
    if frame is None:
        raise RuntimeError("the camera isn't giving frames")
    return frame

def _stop_if_camera_lost(camera) -> None:
    """After an error in a well: stops the routine if the camera doesn't answer, as every other well would fail too."""
    if camera.framerate is None:        # the camera can't be read
        raise RuntimeError("The camera stopped responding: routine stopped. Unplug and replug the camera (or its "
                           "power) and restart the program before the next run")

def _save_in_background(path: Path, frame) -> None:
    """Queues one frame to be saved by the saver threads (waited for by wait_for_saves)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    future = _save_pool.submit(_write_frame, path, frame)
    with _pending_lock:
        _pending_saves.append(future)

def _find_specimens(camera, image_dir: Path = None, label: str = "", return_frame: bool = False,
                    specimens: int = 1) -> list[tuple[float, list[int] | None, dict]]:
    """
    Grabs a full-FOV frame (binned DETECTION_BINNING) and finds `specimens` specimens in it with
    SpecimenDetection.locate_specimen. Returns one (confidence, ROI of ROI_WIDTH x ROI_HEIGHT centered on it,
    details for the log; details["passed"] says if it was found) per specimen, best first. The detections'
    coordinates and the ROIs are in full-resolution (sensor) pixels. Confidence 0 = no usable frame.
    If image_dir is given, the detection images are saved there in the background: <label>_frame.jpg and
    <label>_steps.jpg (1 specimen), or <label>_S1_frame.jpg, <label>_S2_frame.jpg... and <label>_steps.jpg.
    return_frame: the grabbed frame is also given in the first details["frame"] (take it out before logging).
    """
    frame = camera.get_frame()
    expected = (SENSOR_HEIGHT // DETECTION_BINNING, SENSOR_WIDTH // DETECTION_BINNING)
    if frame is None or frame.shape[:2] != expected:
        # e.g. a frame still at the specimen ROI: detecting on it would give wrong coordinates
        shape = None if frame is None else list(frame.shape[:2])
        print(f"No full-FOV frame received from the camera (expected {list(expected)}, got {shape})")
        return [(0.0, None, {"confidence": 0.0, "passed": False,
                             "error": f"no full-FOV frame (expected {list(expected)}, got {shape})"})
                for _ in range(specimens)]

    steps = {}
    detections = locate_specimen(frame, steps, DETECTION_CONFIDENCE, specimens=specimens)
    labels = [label] if specimens == 1 else [f"{label}_S{d.specimen}" for d in detections]
    results = []
    for detection, frame_label in zip(detections, labels):
        center = detection.center
        roi = _roi_around(center)
        details = detection.to_log()
        details["roi"] = roi
        if image_dir is not None:
            details["images"] = [f"{frame_label}_frame.jpg", f"{label}_steps.jpg"]
        results.append((detection.confidence, roi, details))
    if return_frame:
        results[0][2]["frame"] = frame
    if image_dir is not None:
        # Drawing takes time, so it's done by the saver threads; frame copied, the camera reuses it
        future = _save_pool.submit(_save_detection_images, frame.copy(), steps, detections, labels, label, image_dir)
        with _pending_lock:
            _pending_saves.append(future)
    return results

def _find_specimen(camera, image_dir: Path = None, label: str = "",
                   return_frame: bool = False) -> tuple[float, list[int] | None, dict]:
    """_find_specimens for 1 specimen (the best): (confidence, ROI, details)."""
    return _find_specimens(camera, image_dir, label, return_frame)[0]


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

def _filter_and_pick_slices(well_dir: Path, sweep: Sweep, records: list, log_dir: Path, name: str = None) -> dict:
    """
    Step 4 (name = what's printed, default the folder name): scores every frame of the well, plots it, finds where the focus is moving and moves
    (or deletes) the frames outside that range. Step 5: copies NUMBER_OF_SLICES frames evenly spaced
    in Z to Well_x/Deliverable Image/Slices. Writes Well_x/frames.csv with every frame's time, Z and
    score, and copies it and the plot to Log/Wells/Well_x. Returns the numbers for the log.
    """
    saved = [(t, p) for t, p in records if p.exists()]     # leave out frames that failed to save
    if not saved:
        print(f"{name or well_dir.name}: no frames to filter")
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
    print(f"{name or well_dir.name}: kept frames {start + 1}-{end + 1} of {len(paths)} "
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
    for name in ("ROI", "binning", "exposure_time", "framerate", "pixel_format"):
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

    # Front and back: one autofocus per camera; every other routine: one autofocus
    autofocuses = [(f" ({name})", af[name]) for name in run.get("cameras", []) if name in af] or [("", af)]
    for title, a in autofocuses:
        lines += ["", f"STEP 1: AUTOFOCUS{title}"]
        for name, value in a.items():
            if name != "tries":
                lines.append(f"  {name:<42}{value}")
        for tried in a.get("tries", []):
            lines.append(f"  try Z {tried['z_mm']:.3f} mm: confidence {tried['confidence']}, "
                         f"{'found' if tried['passed'] else 'not found'}, {tried['total_s']} s")

    lines += ["", "PER WELL (s)",
              f"  {'well':<12}{'step 2 total':>14}{'step 3 total':>14}{'2 + 3':>10}{'sweep':>9}"
              f"{'planned':>9}{'frames':>8}{'fps':>7}{'kept':>6}{'slices':>8}  result"]
    for well in run["order"]:
        w = log["wells"].get(str(well), {})
        # Dual camera: one row per camera (same moves: step 2 / step 3 times shared; front and back: per camera).
        # Several specimens per well: one row per specimen ("12 S2" = well 12, specimen 2; step 2 shared)
        if "cameras" in run:
            rows = [(f"{well} {name}", w.get(name, {})) for name in run["cameras"]]
        elif "specimens" in run:
            rows = [(f"{well} {name.replace('Specimen ', 'S')}", w.get(name, {})) for name in run["specimens"]]
        else:
            rows = [(well, w)]
        for title, c in rows:
            s3 = {**w.get("step3", {}), **c.get("step3", {})} if c is w or "step3" in c else {}   # not swept: no times
            s2, f = {**w.get("step2", {}), **c.get("step2", {})}, c.get("filter", {})
            lines.append(f"  {title:<12}{s2.get('total_s', '-'):>14}{s3.get('total_s', '-'):>14}"
                         f"{c.get('step2_plus_step3_s', w.get('step2_plus_step3_s', '-')):>10}{s3.get('sweep_s', '-'):>9}"
                         f"{s3.get('sweep_planned_s', '-'):>9}{s3.get('frames', '-'):>8}{s3.get('real_fps', '-'):>7}"
                         f"{f.get('kept', '-'):>6}{f.get('slices', '-'):>8}  {c.get('result', '-')}")

    lines += ["", "DETECTIONS"]
    for d in log["detections"]:
        specimen = f" S{d['specimen']}" if "specimens" in run and "specimen" in d else ""
        lines.append(f"  step {d['step']} well {d['well']}{specimen}{' ' + d['camera'] if 'camera' in d else ''} Z {d['z_mm']:.3f} mm: confidence {d['confidence']}"
                     f" ({'found' if d['passed'] else 'NOT found'}), center {d.get('center_px')}, "
                     f"ROI {d.get('roi')}, {d.get('detect_ms')} ms" + (f", {d['error']}" if "error" in d else ""))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# =====================================================================================
# Routine's pre-tasks / stage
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
        self.camera, self.z_motor = culture.frontal_camera, culture.z_motor   # autofocus (step 1) uses the frontal camera
        self.cameras = {"Frontal": culture.frontal_camera}  # every camera streaming in this run (dual: both)
        self.dishes = {"Frontal": culture.dish_front}       # dish of each camera (front and back routine: both)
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
        self.sweeps = []            # one dict per (camera, well) swept: Sweep, capture records, folders; filtered at the end
        self.original_xy = None
        self.t_first_move = None
        self.t0 = perf_counter()

    def well_log(self, well: int) -> dict:
        return self.log["wells"].setdefault(str(well), {})

def _side(run: _Run, well: int, name: str = None) -> SimpleNamespace:
    """
    One camera and its dish, for steps 1, 2 and 3. name None = the single-camera routines: frontal camera,
    front dish, folders and log as always. name = a camera of run.cameras (front and back routine): that
    camera and its dish, saved in Run_x/<name>, logged under its name.
    """
    w = run.well_log(well)
    if name is None:
        return SimpleNamespace(camera=run.camera, dish=run.culture.dish_front, entry=w, out_dir=run.run_dir,
                               detection_dir=run.detection_dir, log_dir=run.log_dir, key=str(well),
                               label="", tag="", swept=run.log["run"]["swept"])
    return SimpleNamespace(camera=run.cameras[name], dish=run.dishes[name], entry=w.setdefault(name, {}),
                           out_dir=run.run_dir / name, detection_dir=run.detection_dir / name,
                           log_dir=run.log_dir / name, key=f"{well} {name}", label=f"{name}_", tag=f" {name}",
                           swept=run.log["run"]["swept"][name])

def _prepare(run: _Run) -> None:
    """Settings and positions to the log, XY speeds for the routine, every camera streaming at full sensor in 8 bits."""
    culture, log = run.culture, run.log
    x_motor, y_motor = culture.x_motor, culture.y_motor
    print(f"Run folder: {run.run_dir}")
    print(f"Approach: {log['run']['approach']}")
    print(f"Wells, in visiting order: {run.order}")

    # Settings and config of this run
    settings = {"Routine": _settings(sys.modules[__name__]), "SpecimenDetection": _settings(SpecimenDetection)}
    (run.log_dir / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    if CONFIG_PATH.exists():
        shutil.copy2(CONFIG_PATH, run.log_dir / "config.json")

    # Positions before anything moves (read while the motors are idle)
    log["run"]["start_position_mm"] = {"x": x_motor.get_position(), "y": y_motor.get_position(),
                                       "z": run.z_motor.get_position()}
    positions = {name: {str(i + 1): list(xy) for i, xy in enumerate(dish.well)} for name, dish in run.dishes.items()}
    log["run"]["well_positions_mm"] = next(iter(positions.values())) if len(positions) == 1 else positions
    focus = {name: dish.focus_position for name, dish in run.dishes.items()}       # from config.json
    log["run"]["focus_position_mm"] = next(iter(focus.values())) if len(focus) == 1 else focus

    # XY velocity and acceleration for the whole routine (the original ones are restored at the end)
    run.original_xy = (x_motor.get_max_speed(), y_motor.get_max_speed(),
                       x_motor.get_acceleration(), y_motor.get_acceleration())
    x_motor.set_max_speed(XY_VELOCITY)
    y_motor.set_max_speed(XY_VELOCITY)
    x_motor.set_acceleration(XY_ACCELERATION)
    y_motor.set_acceleration(XY_ACCELERATION)

    # Cameras streaming at full sensor, 8 bits (each camera in its own window when there are 2)
    t = perf_counter()
    for name, camera in run.cameras.items():
        if not camera.is_streaming:
            camera.show_stream("Preview" if len(run.cameras) == 1 else f"{name} camera")
        if camera.pixel_format != DETECTION_PIXEL_FORMAT:
            camera.pixel_format = DETECTION_PIXEL_FORMAT
        _camera_full_fov(camera)
    run.times["camera_start_s"] = _since(t)

def _step1_autofocus(run: _Run, name: str = None) -> float:
    """
    Step 1: in the first well, finds the specimen (SEARCH_OFFSETS around the dish's focus position, from
    config.json), puts the ROI on it and autofocuses. Returns the base focus (the dish's focus position if
    the specimen isn't found or it fails).
    Ends with the camera back at full sensor.
    name: None = frontal camera and front dish; a camera name = that camera, in its own dish (see _side),
    logged in log["autofocus"][name] and Log/Autofocus/<name>.
    """
    culture, z_motor, log, times = run.culture, run.z_motor, run.log, run.times
    first = run.order[0]
    side = _side(run, first, name)
    camera = side.camera
    autofocus = run.autofocus if name is None else AutofocusSystem(camera, z_motor, Z_TRAVEL_VELOCITY,
                                                                   Z_TRAVEL_ACCELERATION)
    af = log["autofocus"] if name is None else log["autofocus"].setdefault(name, {})
    af_dir = run.log_dir / "Autofocus" if name is None else run.log_dir / "Autofocus" / name
    move_times = times if name is None else af       # front and back: the moves are logged per camera
    print(f"\nStep 1: autofocus{side.tag}")
    t_step1 = perf_counter()
    if run.t_first_move is None:
        run.t_first_move = t_step1
    focus_position = side.dish.focus_position       # config.json: front_ / back_dish_focus_position_z
    af["well"] = first
    af["focus_position_mm"] = focus_position
    af["tries"] = []
    base_focus = focus_position
    try:
        t = perf_counter()
        z_motor.move_absolute(focus_position, velocity=Z_TRAVEL_VELOCITY, acceleration=Z_TRAVEL_ACCELERATION)
        move_times["initial_z_move_s"] = _since(t)
        t = perf_counter()
        culture.move_xy_to(side.dish.well[first - 1])
        move_times["initial_xy_move_s"] = _since(t)

        # Look for the specimen at the default focus, then a bit above and below it
        found_z, found_roi = None, None
        for offset in SEARCH_OFFSETS:
            t_try = perf_counter()
            z_try = focus_position + offset
            z_motor.move_absolute(z_try, velocity=Z_TRAVEL_VELOCITY, acceleration=Z_TRAVEL_ACCELERATION)
            sleep(SETTLE_TIME)
            confidence, roi, details = _find_specimen(camera, side.detection_dir,
                                                      f"Step1_{side.label}Well{first}_Z{z_try:.3f}")
            details.update(step=1, well=first, z_mm=z_try, offset_mm=offset, total_s=_since(t_try))
            if name is not None:
                details["camera"] = name
            log["detections"].append(details)
            af["tries"].append(details)
            print(f"Well {first}{side.tag}, Z {z_try:.3f} mm: detection confidence {confidence:.2f}")
            if details["passed"]:
                found_z, found_roi = z_try, roi
                print("SPECIMEN FOUND")
                break

        if found_z is None:
            af["result"] = "no specimen found at any Z tried, base focus = the dish's focus position"
            print(f"No specimen found in well {first}{side.tag}, base focus = default {base_focus:.4f} mm")
        else:
            # ROI on the specimen, then sweep found Z +/- AUTOFOCUS_DISTANCE and go to the best focus
            t = perf_counter()
            _camera_on_specimen(camera, found_roi)      # binning 1 (SWEEP_BINNING) for the autofocus
            sleep(SETTLE_TIME)
            af["camera"] = _camera_state(camera)
            t_sweep = perf_counter()
            base_focus = autofocus.standard_autofocus(
                found_z + AUTOFOCUS_DISTANCE, found_z - AUTOFOCUS_DISTANCE,
                velocity=AUTOFOCUS_VELOCITY, acceleration=AUTOFOCUS_ACCELERATION,
                metric=AUTOFOCUS_METRIC, plot_path=af_dir / "autofocus.png",
            )
            af["autofocus_s"] = _since(t_sweep)
            _camera_full_fov(camera)
            sleep(SETTLE_TIME_ROI)
            af["roi_and_settle_s"] = round(t_sweep - t, 4)

            # Fit details and every scored frame
            result = autofocus.last_result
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
            af_dir.mkdir(parents=True, exist_ok=True)
            with open(af_dir / "autofocus_frames.csv", "w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(["time_s", "z_mm", "score"])
                for timestamp, z_value, score in zip(result["timestamps"], result["positions"], result["scores"]):
                    writer.writerow([f"{timestamp - sweep.start_time:.6f}", f"{z_value:.6f}", f"{score:.6f}"])
            print(f"Base focus{side.tag} = {base_focus:.4f} mm")
    except Exception as e:
        _log_error(log, f"Step 1 (autofocus){side.tag}", e)
        base_focus = focus_position
        af["result"] = f"error, base focus = the dish's focus position: {e!r}"
        _camera_full_fov(camera)
    if name is None:
        log["run"]["base_focus_mm"] = round(base_focus, 5)
        times["step1_total_s"] = _since(t_step1)
    else:
        log["run"]["base_focus_mm"][name] = round(base_focus, 5)
        af["total_s"] = _since(t_step1)
    return base_focus

def _locate_specimen(run: _Run, well: int, base_focus: float, name: str = None) -> list[int] | None:
    """
    Step 2 for one well: XY to the well, then SEARCH_OFFSETS around the base focus until the specimen
    is found (camera at full sensor). Saves Full ROI/Well_x.png, found or not.
    Returns the camera ROI on the specimen, or None (not found or error: the well is logged as skipped).
    name: None = frontal camera and front dish; a camera name = that camera in its own dish (see _side).
    """
    culture, log = run.culture, run.log
    side = _side(run, well, name)
    camera, w = side.camera, side.entry
    s2 = w["step2"] = {"tries": []}
    t_well = perf_counter()
    found_roi = None
    best_frame, best_confidence = None, -1.0     # full-sensor image kept for Full ROI/Well_x.png
    try:
        t = perf_counter()
        culture.move_xy_to(side.dish.well[well - 1])
        s2["xy_move_s"] = _since(t)

        for offset in SEARCH_OFFSETS:
            t_try = perf_counter()
            z_try = base_focus + offset
            t = perf_counter()
            run.z_motor.move_absolute(z_try, velocity=Z_TRAVEL_VELOCITY, acceleration=Z_TRAVEL_ACCELERATION)
            z_move_s = _since(t)
            sleep(SETTLE_TIME)
            confidence, roi, details = _find_specimen(camera, side.detection_dir,
                                                      f"Step2_{side.label}Well{well}_Z{z_try:.3f}", return_frame=True)
            frame = details.pop("frame", None)
            if frame is not None and confidence > best_confidence:
                best_frame, best_confidence = frame, confidence
            details.update(step=2, well=well, z_mm=z_try, offset_mm=offset, z_move_s=z_move_s,
                           settle_s=SETTLE_TIME, total_s=_since(t_try))
            if name is not None:
                details["camera"] = name
            log["detections"].append(details)
            s2["tries"].append(details)
            if details["passed"]:
                found_roi = roi
                s2.update(found_at_z_mm=z_try, roi=roi)
                print(f"Well {well}{side.tag}: specimen found at Z {z_try:.3f} mm, confidence {confidence:.2f}, "
                      f"ROI {roi}")
                break
            print(f"Well {well}{side.tag}, Z {z_try:.3f} mm: confidence {confidence:.2f} "
                  f"below {details.get('threshold')}")

        if found_roi is None:
            best = max(d["confidence"] for d in s2["tries"])
            reason = f"specimen not found at any of {len(SEARCH_OFFSETS)} Z tried (best confidence {best})"
            log["run"]["skipped"][side.key] = reason
            w["result"] = "skipped: specimen not found"
            print(f"Well {well}{side.tag}: {reason}, skipped")
    except Exception as e:
        _log_error(log, f"Step 2, well {well}{side.tag}", e)
        found_roi = None
        log["run"]["skipped"][side.key] = f"error in step 2: {e!r}"
        w["result"] = "skipped: error in step 2"

    # One full-sensor image per well, found or not: the try that found it (the best one), else the best try
    if best_frame is not None:
        image_path = side.out_dir / FULL_ROI_DIR_NAME / f"Well_{well}.png"
        _save_in_background(image_path, best_frame)
        s2["full_roi_image"] = f"{image_path.relative_to(run.run_dir).as_posix()} (confidence {best_confidence:.3f})"
    else:
        s2["full_roi_image"] = "none: no frame was grabbed"
        print(f"Well {well}{side.tag}: no full-FOV frame to save")
    s2["total_s"] = _since(t_well)
    return found_roi

def _sweep_well(run: _Run, well: int, roi: list[int], sweep_start: float, sweep_end: float,
                move_xy: bool, name: str = None) -> bool:
    """
    Step 3 for one well: (XY to the well if move_xy), Z to sweep_start, ROI on the specimen,
    SWEEP_PIXEL_FORMAT, then sweeps to sweep_end while the frames are captured and saved in Well_x.
    The camera is left at the ROI and the sweep format. Returns True if swept (False: logged as skipped).
    name: None = frontal camera and front dish; a camera name = that camera in its own dish (see _side).
    """
    culture, z_motor, log = run.culture, run.z_motor, run.log
    side = _side(run, well, name)
    camera, w = side.camera, side.entry
    well_dir, log_dir, key, tag, swept_list = (side.out_dir / f"Well_{well}", side.log_dir, side.key, side.tag,
                                               side.swept)
    s3 = w["step3"] = {}
    t_well = perf_counter()
    try:
        if move_xy:
            t = perf_counter()
            culture.move_xy_to(side.dish.well[well - 1])
            s3["xy_move_s"] = _since(t)
        # Z to the start of the sweep (if it's already there, it doesn't move)
        t = perf_counter()
        z_motor.move_absolute(sweep_start, velocity=Z_TRAVEL_VELOCITY, acceleration=Z_TRAVEL_ACCELERATION)
        s3["z_to_start_s"] = _since(t)
        t = perf_counter()
        _camera_on_specimen(camera, roi)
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
        capture_thread, stop_event, records = start_capture_of_frames(camera, camera.framerate, well_dir)
        try:
            sweep.begin()
            z_motor.move_absolute(sweep_end, velocity=SWEEP_VELOCITY, acceleration=SWEEP_ACCELERATION)
            s3["sweep_s"] = _since(sweep.start_time)
        finally:
            # Stop capturing even if the sweep fails; saving goes on in the background
            stop_event.set()
            capture_thread.join()
        s3["z_after_mm"] = round(z_motor.get_position(), 5)
        run.sweeps.append({"sweep": sweep, "records": records, "well_dir": well_dir, "entry": w, "log_dir": log_dir,
                           "name": f"{side.label}Well_{well}"})
        s3.update(sweep_mm=[round(sweep.start, 5), round(sweep.end, 5)], sweep_planned_s=round(sweep.duration, 4),
                  **_frame_stats(records, sweep, s3["camera"].get("framerate")))
        swept_list.append(well)
        w["result"] = "swept"
        print(f"Well {well}{tag}: swept {sweep_start:.3f} -> {sweep_end:.3f} mm, {len(records)} frames, "
              f"{s3['real_fps']} fps, largest gap {s3['largest_gap_ms']} ms")
        swept = True
    except Exception as e:
        _log_error(log, f"Step 3, well {well}{tag}", e)
        log["run"]["skipped"][key] = f"error in step 3: {e!r}"
        w["result"] = "skipped: error in step 3"
        swept = False
        _stop_if_camera_lost(camera)
    s3["total_s"] = _since(t_well)
    return swept

def _camera_to_detection(run: _Run, camera=None) -> float:
    """
    Camera (None = run.camera) back to DETECTION_PIXEL_FORMAT (first, so it's never full sensor in 12 bits)
    and full sensor. Returns s.
    """
    camera = run.camera if camera is None else camera
    t = perf_counter()
    if camera.pixel_format != DETECTION_PIXEL_FORMAT:
        camera.pixel_format = DETECTION_PIXEL_FORMAT
    _camera_full_fov(camera)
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
    except Exception as e:
        _log_error(log, "restoring the motors", e)
    for name, camera in run.cameras.items():
        for restore in (lambda: _camera_to_detection(run, camera), camera.stop_stream):
            try:                        # one by one: the stream is stopped even if the first fails
                restore()
            except Exception as e:
                _log_error(log, f"restoring the {name} camera", e)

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
        for done in run.sweeps:
            w, records = done["entry"], done["records"]     # w: the well's log (dual: that camera's part of it)
            w["step3"]["frames_not_saved"] = sum(not p.exists() for _, p in records)
            t_well = perf_counter()
            try:
                w["filter"] = _filter_and_pick_slices(done["well_dir"], done["sweep"], records, done["log_dir"],
                                                      done["name"])
            except Exception as e:
                _log_error(log, f"Steps 4 and 5, {done['name']}", e)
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
        swept = log["run"]["swept"]         # list of wells; dual camera: {camera: list of wells}
        swept_wells = swept if isinstance(swept, list) else sorted({w for wells in swept.values() for w in wells})
        per_well = [log["wells"][str(well)]["step2_plus_step3_s"] for well in swept_wells
                    if "step2_plus_step3_s" in log["wells"][str(well)]]
        filter_s = sum(done["entry"]["filter"]["total_s"] for done in run.sweeps)
        if per_well:
            average = float(np.mean(per_well))
            average_filter = filter_s / len(swept_wells)    # dual camera: both cameras' filtering of a well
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


# =====================================================================================
# Routine Single camera, one specimen
# =====================================================================================

def routine_two_passes(culture: C_Culture, specified_wells: list[int] = None):
    """
    Full routine, two passes over the dish. Settings are at the top of this file.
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
    # culture.move_xy_to(culture.dish_front.well[run.order[0]])
    try:
        _prepare(run)
        base_focus = _step1_autofocus(run)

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

def routine_one_pass(culture: C_Culture, specified_wells: list[int] = None):
    """
    Full routine, one pass over the dish: everything is done well by well. Settings are at the top of this file.
      Step 1  Autofocus: find the specimen in the first well and focus on it -> base focus (as in two passes).
      Then in every specified well, in OPTIMIZED_ORDER:
        Detection  XY to the well, find the specimen at SEARCH_OFFSETS around the base focus (full sensor, 8 bits).
        Sweep      ROI on the specimen, SWEEP_PIXEL_FORMAT, Z up to base focus + SWEEP_DISTANCE, start
                   capturing, Z down to base focus - SWEEP_DISTANCE, stop capturing.
        Back       Camera to full sensor and 8 bits, Z back to the base focus, next well.
      Steps 4 and 5 (filter and slices) run at the end, as in two passes.
    A well where the specimen isn't found at any Z tried, or where something fails, is skipped
    and the routine goes on. Everything is logged in Run_x/Log, in the same format as two passes
    (step2 = detection, step3 = sweep, step2_plus_step3_s = the whole well, including going back).
    specified_wells: well numbers (1-12) with a specimen. None = SPECIFIED_WELLS.
    Returns the run folder.
    """
    run = _Run(culture, specified_wells, "single-pass: detection and sweep together, well by well")
    try:
        _prepare(run)
        base_focus = _step1_autofocus(run)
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


# =====================================================================================
# Routine Single camera, several specimens per well
# =====================================================================================

def _locate_specimens(run: _Run, well: int, base_focus: float, specimens: int) -> list[list[int]]:
    """
    Step 2 for one well with several specimens: XY to the well, then SEARCH_OFFSETS around the base focus
    until `specimens` are found (camera at full sensor). At every Z the detection looks for `specimens`; a
    detection that passes and is farther than its radius from every specimen already found is a new one
    (so a specimen in focus at another Z is still found). Saves Full ROI/Well_x.png (the try that found
    the most, then the highest confidence). Returns the ROIs found, in the order found (0 to `specimens`);
    the ones not found are logged as skipped ("<well> Specimen <n>").
    """
    culture, camera, log = run.culture, run.camera, run.log
    w = run.well_log(well)
    s2 = w["step2"] = {"tries": [], "specimens": []}
    found = s2["specimens"]                      # details of every specimen found: ROI, center, radius, Z
    t_well = perf_counter()
    best_frame, best_score = None, (-1, -1.0)    # full-FOV frame for Full ROI/Well_x.png, (passed, confidence)
    error = None
    try:
        t = perf_counter()
        culture.move_xy_to(culture.dish_front.well[well - 1])
        s2["xy_move_s"] = _since(t)

        for offset in SEARCH_OFFSETS:
            t_try = perf_counter()
            z_try = base_focus + offset
            t = perf_counter()
            run.z_motor.move_absolute(z_try, velocity=Z_TRAVEL_VELOCITY, acceleration=Z_TRAVEL_ACCELERATION)
            z_move_s = _since(t)
            sleep(SETTLE_TIME)
            results = _find_specimens(camera, run.detection_dir, f"Step2_Well{well}_Z{z_try:.3f}",
                                      return_frame=True, specimens=specimens)
            frame = results[0][2].pop("frame", None)
            score = (sum(d["passed"] for _, _, d in results), results[0][0])
            if frame is not None and score > best_score:
                best_frame, best_score = frame, score

            for confidence, roi, details in results:
                details.update(step=2, well=well, z_mm=z_try, offset_mm=offset, z_move_s=z_move_s,
                               settle_s=SETTLE_TIME, total_s=_since(t_try))
                log["detections"].append(details)
                s2["tries"].append(details)
                new = details["passed"] and len(found) < specimens and all(
                    np.hypot(details["center_px"][0] - f["center_px"][0], details["center_px"][1] - f["center_px"][1])
                    >= max(details["radius_px"], f["radius_px"]) for f in found)
                if new:
                    found.append({"specimen": len(found) + 1, "roi": roi, "center_px": details["center_px"],
                                  "radius_px": details["radius_px"], "confidence": details["confidence"],
                                  "found_at_z_mm": z_try})
                    print(f"Well {well}: specimen {len(found)} found at Z {z_try:.3f} mm, "
                          f"confidence {confidence:.2f}, ROI {roi}")
            if len(found) == specimens:
                break
            print(f"Well {well}, Z {z_try:.3f} mm: {len(found)} of {specimens} specimens found so far")
    except Exception as e:
        _log_error(log, f"Step 2, well {well}", e)
        error = e

    # Specimens not found: skipped (the others are still swept)
    for number in range(len(found) + 1, specimens + 1):
        if error is not None:
            reason = f"error in step 2: {error!r}"
        else:
            reason = f"only {len(found)} of {specimens} specimens found at the {len(SEARCH_OFFSETS)} Z tried"
        log["run"]["skipped"][f"{well} Specimen {number}"] = reason
        w.setdefault(f"Specimen {number}", {})["result"] = "skipped: " + (
            "error in step 2" if error is not None else "specimen not found")
        print(f"Well {well} specimen {number}: {reason}, skipped")
    w["result"] = f"{len(found)} of {specimens} specimens found"

    # One full-FOV image per well, found or not
    if best_frame is not None:
        _save_in_background(run.full_roi_dir / f"Well_{well}.png", best_frame)
        s2["full_roi_image"] = f"{FULL_ROI_DIR_NAME}/Well_{well}.png ({best_score[0]} found)"
    else:
        s2["full_roi_image"] = "none: no frame was grabbed"
        print(f"Well {well}: no full-FOV frame to save")
    s2["total_s"] = _since(t_well)
    return [f["roi"] for f in found]

def _sweep_well_specimens(run: _Run, well: int, rois: list, sweep_start: float, sweep_end: float) -> bool:
    """
    Step 3 for one well with several specimens: XY to the well, Z to sweep_start, camera on every specimen at
    once (_camera_on_specimens), SWEEP_PIXEL_FORMAT, then ONE Z sweep to sweep_end. Every frame is cut into one
    image per specimen, saved in Specimen_<n>/Well_x (n = position in rois, 1 = the first).
    The camera is left at those ROIs and the sweep format. Returns True if swept.
    """
    culture, camera, z_motor, log = run.culture, run.camera, run.z_motor, run.log
    w = run.well_log(well)
    s3 = w["step3"] = {}                                    # shared: moves, camera and the sweep
    parts = [f"Specimen {number}" for number in range(1, len(rois) + 1)]
    folders = [part.replace(" ", "_") for part in parts]
    t_well = perf_counter()
    try:
        t = perf_counter()
        culture.move_xy_to(culture.dish_front.well[well - 1])
        s3["xy_move_s"] = _since(t)
        t = perf_counter()
        z_motor.move_absolute(sweep_start, velocity=Z_TRAVEL_VELOCITY, acceleration=Z_TRAVEL_ACCELERATION)
        s3["z_to_start_s"] = _since(t)

        t = perf_counter()
        cut, s3["roi_mode"], taken = _camera_on_specimens(camera, rois)
        s3["roi_change_s"] = _since(t)
        if camera.pixel_format != SWEEP_PIXEL_FORMAT:
            # After the ROI change, so the camera is never at full sensor in 12 bits
            t = perf_counter()
            camera.pixel_format = SWEEP_PIXEL_FORMAT
            s3["pixel_format_change_s"] = _since(t)
        sleep(SETTLE_TIME)
        s3["camera"] = _camera_state(camera)
        cut(_grab(camera))              # fails here, before the sweep, if there are no frames or they can't be cut
        s3["z_before_mm"] = round(z_motor.get_position(), 5)

        # One sweep, every specimen in every frame
        sweep = Sweep(sweep_start, sweep_end, SWEEP_VELOCITY, SWEEP_ACCELERATION)
        well_dirs = [run.run_dir / folder / f"Well_{well}" for folder in folders]
        capture_thread, stop_event, records = start_capture_of_frames(camera, camera.framerate, well_dirs, cut)
        try:
            sweep.begin()
            z_motor.move_absolute(sweep_end, velocity=SWEEP_VELOCITY, acceleration=SWEEP_ACCELERATION)
            s3["sweep_s"] = _since(sweep.start_time)
        finally:
            # Stop capturing even if the sweep fails; saving goes on in the background
            stop_event.set()
            capture_thread.join()
        s3["z_after_mm"] = round(z_motor.get_position(), 5)
        s3.update(sweep_mm=[round(sweep.start, 5), round(sweep.end, 5)], sweep_planned_s=round(sweep.duration, 4),
                  **_frame_stats(records[0], sweep, s3["camera"].get("framerate")))   # same frames for every specimen

        for part, folder, well_dir, part_records, roi in zip(parts, folders, well_dirs, records, taken):
            c = w.setdefault(part, {})
            c["step3"] = {"roi": roi}
            c["result"] = "swept"
            run.sweeps.append({"sweep": sweep, "records": part_records, "well_dir": well_dir, "entry": c,
                               "log_dir": run.log_dir / folder, "name": f"Well_{well} {part.lower()}"})
            log["run"]["swept"][part].append(well)
        print(f"Well {well}: {len(rois)} specimen(s) swept together ({s3['roi_mode']}) {sweep_start:.3f} -> "
              f"{sweep_end:.3f} mm, {s3['frames']} frames, {s3['real_fps']} fps, largest gap {s3['largest_gap_ms']} ms")
        swept = True
    except Exception as e:
        _log_error(log, f"Step 3, well {well}", e)
        for part in parts:
            log["run"]["skipped"][f"{well} {part}"] = f"error in step 3: {e!r}"
            w.setdefault(part, {})["result"] = "skipped: error in step 3"
        swept = False
        _stop_if_camera_lost(camera)
    s3["total_s"] = _since(t_well)
    return swept

def routine_two_passes_two_specimen(culture: C_Culture, specified_wells: list[int] = None):
    """
    routine_two_passes with SPECIMENS_PER_WELL specimens in every well, one camera (frontal) and the front dish.
      Step 1  Autofocus: as in routine_two_passes (on the best specimen of the first well) -> base focus.
      Step 2  In every specified well, find SPECIMENS_PER_WELL specimens (SEARCH_OFFSETS around the base focus,
              until all are found) and keep one ROI per specimen.
      Step 3  Back through the wells: camera on every specimen found at the same time (multiple ROI) and ONE
              Z sweep per well. Each sweep goes the opposite way to the one before. If the ROIs overlap, or
              multiple ROI fails, one bigger ROI around all of them is used and cropped (_camera_on_specimens).
      Steps 4 and 5 (filter, slices) for every specimen and well, as in routine_two_passes.
    A specimen not found in a well is skipped; the others of that well are still swept.
    Specimens are numbered in the order found (1 = the first one found, the best at the first Z it was seen).
    Folders: Run_x/Specimen_1/Well_x, Run_x/Specimen_2/Well_x..., Run_x/Full ROI/Well_x.png, Log shared
    (Log/Specimen_<n>/Wells/Well_x). ROIs of every well and specimen: summary.json "rois".
    specified_wells: well numbers (1-12) with specimens. None = SPECIFIED_WELLS.
    Returns the run folder.
    """
    specimens = SPECIMENS_PER_WELL
    parts = [f"Specimen {number}" for number in range(1, specimens + 1)]
    run = _Run(culture, specified_wells, f"two-pass, {specimens} specimens per well: detection in every well first, "
                                         "then one sweep per well with all its specimens (multiple ROI)")
    run.log["run"]["specimens_per_well"] = specimens
    run.log["run"]["specimens"] = parts
    run.log["run"]["swept"] = {part: [] for part in parts}
    run.log["rois"] = {}            # "well" -> [ROI of specimen 1, ROI of specimen 2...]
    try:
        _prepare(run)
        base_focus = _step1_autofocus(run)

        # Step 2: find the specimens in every specified well
        print(f"\nStep 2: specimen location, {specimens} per well")
        t_step2 = perf_counter()
        rois = {}       # well number -> [camera ROI around each specimen found]
        for well in run.order:
            found = _locate_specimens(run, well, base_focus, specimens)
            run.log["rois"][str(well)] = found
            if found:
                rois[well] = found
        run.times["step2_total_s"] = _since(t_step2)

        # Step 3: one sweep per well, saving the frames of every specimen found
        print("\nStep 3: focal plane slicing, one sweep per well, all its specimens at once")
        t_step3 = perf_counter()
        sweep_start, sweep_end = base_focus + SWEEP_DISTANCE, base_focus - SWEEP_DISTANCE
        for well in reversed(run.order):            # backwards: starts at the well where step 2 ended
            if well not in rois:
                continue
            if _sweep_well_specimens(run, well, rois[well], sweep_start, sweep_end):
                sweep_start, sweep_end = sweep_end, sweep_start     # next sweep goes the other way
            # The pixel format changes only once in this approach, so it isn't counted per well
            w = run.well_log(well)
            format_change_s = w["step3"].get("pixel_format_change_s", 0)
            w["step2_plus_step3_s"] = round(w["step2"]["total_s"] + w["step3"]["total_s"] - format_change_s, 4)
            if format_change_s:
                run.times["pixel_format_to_sweep_s"] = round(format_change_s, 4)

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


# =====================================================================================
# Routine Dual camera
# =====================================================================================

def _locate_specimen_dual(run: _Run, well: int, base_focus: float) -> dict:
    """
    Step 2 for one well with every camera: XY to the well, then SEARCH_OFFSETS around the base focus until
    every camera has found its specimen. At each Z both cameras grab and detect at the same time; a camera
    that already found it stops looking (its ROI doesn't depend on Z). Saves <Camera>/Full ROI/Well_x.png
    for every camera, found or not. Returns {camera name: ROI} for the cameras that found it.
    """
    culture, log = run.culture, run.log
    w = run.well_log(well)
    s2 = w["step2"] = {"z_tried_mm": []}                   # shared: XY move, Z tried, total time
    for name in run.cameras:
        w.setdefault(name, {})["step2"] = {"tries": []}     # per camera: detections, ROI, Full ROI image
    rois = {}
    best = {name: (None, -1.0) for name in run.cameras}     # best full-FOV frame and confidence per camera
    error = None
    t_well = perf_counter()
    try:
        t = perf_counter()
        culture.move_xy_to(culture.dish_front.well[well - 1])
        s2["xy_move_s"] = _since(t)

        for offset in SEARCH_OFFSETS:
            looking = [name for name in run.cameras if name not in rois]
            if not looking:
                break
            t_try = perf_counter()
            z_try = base_focus + offset
            run.z_motor.move_absolute(z_try, velocity=Z_TRAVEL_VELOCITY, acceleration=Z_TRAVEL_ACCELERATION)
            z_move_s = _since(t_try)
            sleep(SETTLE_TIME)
            s2["z_tried_mm"].append(round(z_try, 5))

            # Every camera still looking grabs a frame and detects, at the same time
            futures = {name: _detection_pool.submit(_find_specimen, run.cameras[name], run.detection_dir / name,
                                                    f"Step2_{name}_Well{well}_Z{z_try:.3f}", True)
                       for name in looking}
            for name, future in futures.items():
                confidence, roi, details = future.result()
                frame = details.pop("frame", None)
                if frame is not None and confidence > best[name][1]:
                    best[name] = (frame, confidence)
                details.update(step=2, camera=name, well=well, z_mm=z_try, offset_mm=offset, z_move_s=z_move_s,
                               settle_s=SETTLE_TIME, total_s=_since(t_try))
                log["detections"].append(details)
                w[name]["step2"]["tries"].append(details)
                if details["passed"]:
                    rois[name] = roi
                    w[name]["step2"].update(found_at_z_mm=z_try, roi=roi)
                    print(f"Well {well} {name}: specimen found at Z {z_try:.3f} mm, confidence {confidence:.2f}, "
                          f"ROI {roi}")
                else:
                    print(f"Well {well} {name}, Z {z_try:.3f} mm: confidence {confidence:.2f} "
                          f"below {details.get('threshold')}")
    except Exception as e:
        _log_error(log, f"Step 2, well {well}", e)
        error = e

    # Per camera: skipped or not, and one full-FOV image per well, found or not
    for name in run.cameras:
        c2 = w[name]["step2"]
        if name not in rois:
            if error is not None:
                reason = f"error in step 2: {error!r}"
            else:
                best_conf = max((d["confidence"] for d in c2["tries"]), default=None)
                reason = f"specimen not found at any of {len(SEARCH_OFFSETS)} Z tried (best confidence {best_conf})"
            log["run"]["skipped"][f"{well} {name}"] = reason
            w[name]["result"] = "skipped: " + ("error in step 2" if error is not None else "specimen not found")
            print(f"Well {well} {name}: {reason}, skipped")
        frame, confidence = best[name]
        if frame is not None:
            _save_in_background(run.run_dir / name / FULL_ROI_DIR_NAME / f"Well_{well}.png", frame)
            c2["full_roi_image"] = f"{name}/{FULL_ROI_DIR_NAME}/Well_{well}.png (confidence {confidence:.3f})"
        else:
            c2["full_roi_image"] = "none: no frame was grabbed"
            print(f"Well {well} {name}: no full-FOV frame to save")
    s2["total_s"] = _since(t_well)
    return rois

def _sweep_well_dual(run: _Run, well: int, rois: dict, sweep_start: float, sweep_end: float) -> bool:
    """
    Step 3 for one well with every camera that found its specimen: XY to the well, Z to sweep_start, each
    camera on its own ROI and SWEEP_PIXEL_FORMAT, then ONE Z sweep to sweep_end while every camera captures
    into <Camera>/Well_x. Both use the same Sweep, so each frame's time gives its Z for either camera.
    The cameras are left at their ROI and the sweep format. Returns True if swept.
    """
    culture, z_motor, log = run.culture, run.z_motor, run.log
    w = run.well_log(well)
    s3 = w["step3"] = {}                                    # shared: moves and the sweep
    t_well = perf_counter()
    try:
        t = perf_counter()
        culture.move_xy_to(culture.dish_front.well[well - 1])
        s3["xy_move_s"] = _since(t)
        t = perf_counter()
        z_motor.move_absolute(sweep_start, velocity=Z_TRAVEL_VELOCITY, acceleration=Z_TRAVEL_ACCELERATION)
        s3["z_to_start_s"] = _since(t)

        # Each camera on its own specimen (per camera: ROI, then pixel format, as in _sweep_well)
        for name, roi in rois.items():
            camera, c3 = run.cameras[name], w[name].setdefault("step3", {})
            t = perf_counter()
            c3["roi"] = _camera_on_specimen(camera, roi)
            c3["roi_change_s"] = _since(t)
            if camera.pixel_format != SWEEP_PIXEL_FORMAT:
                t = perf_counter()
                camera.pixel_format = SWEEP_PIXEL_FORMAT
                c3["pixel_format_change_s"] = _since(t)
        sleep(SETTLE_TIME)
        for name in rois:
            w[name]["step3"]["camera"] = _camera_state(run.cameras[name])
        s3["z_before_mm"] = round(z_motor.get_position(), 5)

        # One sweep, every camera capturing during it
        sweep = Sweep(sweep_start, sweep_end, SWEEP_VELOCITY, SWEEP_ACCELERATION)
        captures = {}
        try:
            for name in rois:
                camera = run.cameras[name]
                captures[name] = start_capture_of_frames(camera, camera.framerate, run.run_dir / name / f"Well_{well}")
            sweep.begin()
            z_motor.move_absolute(sweep_end, velocity=SWEEP_VELOCITY, acceleration=SWEEP_ACCELERATION)
            s3["sweep_s"] = _since(sweep.start_time)
        finally:
            # Stop every capture that started, even if the sweep fails; saving goes on in the background
            for _, stop_event, _ in captures.values():
                stop_event.set()
            for capture_thread, _, _ in captures.values():
                capture_thread.join()
        s3["z_after_mm"] = round(z_motor.get_position(), 5)
        s3.update(sweep_mm=[round(sweep.start, 5), round(sweep.end, 5)], sweep_planned_s=round(sweep.duration, 4))

        for name, (_, _, records) in captures.items():
            c = w[name]
            c["step3"].update(_frame_stats(records, sweep, c["step3"]["camera"].get("framerate")))
            run.sweeps.append({"sweep": sweep, "records": records, "well_dir": run.run_dir / name / f"Well_{well}",
                               "entry": c, "log_dir": run.log_dir / name, "name": f"{name} Well_{well}"})
            log["run"]["swept"][name].append(well)
            c["result"] = "swept"
            print(f"Well {well} {name}: swept {sweep_start:.3f} -> {sweep_end:.3f} mm, {len(records)} frames, "
                  f"{c['step3']['real_fps']} fps, largest gap {c['step3']['largest_gap_ms']} ms")
        swept = True
    except Exception as e:
        _log_error(log, f"Step 3, well {well}", e)
        for name in rois:
            log["run"]["skipped"][f"{well} {name}"] = f"error in step 3: {e!r}"
            w[name]["result"] = "skipped: error in step 3"
        swept = False
        for name in rois:
            _stop_if_camera_lost(run.cameras[name])
    s3["total_s"] = _since(t_well)
    return swept

def routine_dual_camera_two_passes(culture: C_Culture, specified_wells: list[int] = None):
    """
    routine_two_passes with both cameras. The 2 dishes and the 2 microscopes are at exactly the same
    offsets, so every XYZ move is done once and is the same well and Z in both dishes; only the ROIs
    differ: each camera finds its own specimen and sweeps on its own ROI, both during the same Z sweep.
      Step 1  Autofocus with the frontal camera in the first well -> base focus (shared by both dishes).
      Step 2  In every specified well, both cameras look for their specimen at the same time (SEARCH_OFFSETS
              around the base focus, until both found it) and each keeps its ROI.
      Step 3  Back through the wells where at least one camera found it: each camera on its ROI, one Z
              sweep, both capturing.
      Steps 4 and 5 (filter, slices) for each camera and well, as in routine_two_passes.
    A camera that doesn't find its specimen in a well is skipped for that well; the other still sweeps.
    Folders: Run_x/Frontal/Well_x, Run_x/Backward/Well_x (and Full ROI in each), Log shared
    (Log/Detection/<Camera>, Log/<Camera>/Wells/Well_x). ROIs of every well and camera: summary.json "rois".
    specified_wells: well numbers (1-12) with a specimen in either dish. None = SPECIFIED_WELLS.
    Returns the run folder.
    """
    cameras = {name: getattr(culture, attribute) for name, attribute in DUAL_CAMERAS.items()}
    missing = [name for name, camera in cameras.items() if camera is None]
    if missing:
        raise ValueError(f"Camera(s) not connected: {missing} (check their cam_id in config.json)")

    run = _Run(culture, specified_wells, "dual camera, two-pass: detection in every well first, then the sweep "
                                         "in every well, both cameras on the same moves")
    run.cameras = cameras
    run.log["run"]["cameras"] = list(cameras)
    run.log["run"]["swept"] = {name: [] for name in cameras}
    run.log["rois"] = {}            # "well" -> {camera: ROI}
    try:
        _prepare(run)
        base_focus = _step1_autofocus(run)

        # Step 2: both cameras find their specimen in every specified well
        print("\nStep 2: specimen location, both cameras")
        t_step2 = perf_counter()
        rois = {}       # well number -> {camera name: camera ROI around its specimen}
        for well in run.order:
            found = _locate_specimen_dual(run, well, base_focus)
            run.log["rois"][str(well)] = found
            if found:
                rois[well] = found
        run.times["step2_total_s"] = _since(t_step2)

        # Step 3: one sweep per well, every camera that found its specimen capturing on its own ROI
        print("\nStep 3: focal plane slicing, both cameras")
        t_step3 = perf_counter()
        sweep_start, sweep_end = base_focus + SWEEP_DISTANCE, base_focus - SWEEP_DISTANCE
        for well in reversed(run.order):            # backwards: starts at the well where step 2 ended
            if well not in rois:
                continue
            if _sweep_well_dual(run, well, rois[well], sweep_start, sweep_end):
                sweep_start, sweep_end = sweep_end, sweep_start   # next well sweeps the other way
            w = run.well_log(well)
            # The pixel format changes only once per camera in this approach, so it isn't counted per well
            format_change_s = sum(w[name].get("step3", {}).get("pixel_format_change_s", 0) for name in cameras)
            w["step2_plus_step3_s"] = round(w["step2"]["total_s"] + w["step3"]["total_s"] - format_change_s, 4)
            if format_change_s:
                run.times["pixel_format_to_sweep_s"] = round(format_change_s, 4)

        # Back to 8 bits and full sensor after the sweeps
        t = perf_counter()
        for camera in cameras.values():
            _camera_to_detection(run, camera)
        run.times["camera_back_to_detection_s"] = _since(t)
        run.times["step3_total_s"] = _since(t_step3)
        run.times["first_to_last_move_s"] = _since(run.t_first_move)

    except Exception as e:
        # Anything outside a well (camera, motors, settings): logged, then the routine stops
        _log_error(run.log, "routine", e)
        raise
    finally:
        _finish(run)
    return run.run_dir

def routine_dual_camera_two_passes_front_and_back(culture: C_Culture, specified_wells: list[int] = None,
                                                  dishes: str = None):
    """
    routine_two_passes in the front dish, the back dish or both, each dish with its own camera and positions
    (DUAL_DISHES: culture.dish_front for the frontal camera, culture.dish_back for the backward one).
    With one dish, only its steps are done. With both, every step is done twice, front dish first, then back dish:
      Step 1  Autofocus in the first well: front dish (frontal camera) -> front base focus, then back dish
              (backward camera) -> back base focus.
      Step 2  In every specified well: front dish, find the specimen and keep its ROI, then back dish, same.
      Step 3  Back through the wells: front dish sweep (if found there), then back dish sweep (if found there),
              each around its own dish's base focus. Each sweep goes the opposite way to the one before.
      Steps 4 and 5 (filter, slices) for each camera and well, as in routine_two_passes.
    Only the camera of the dish being visited is used in each step; the other keeps streaming.
    A well where a camera doesn't find its specimen is skipped for that camera only.
    Folders: Run_x/Frontal/Well_x, Run_x/Backward/Well_x (and Full ROI in each), Log shared
    (Log/Detection/<Camera>, Log/Autofocus/<Camera>, Log/<Camera>/Wells/Well_x).
    summary.json: "rois" (every well and camera), base_focus_mm and autofocus per camera.
    specified_wells: well numbers (1-12) with a specimen in either dish. None = SPECIFIED_WELLS.
    dishes: "front", "back" or "both". None = DISHES. Only the cameras of those dishes are used.
    Returns the run folder.
    """
    dishes = DISHES if dishes is None else dishes
    if dishes not in DISH_CAMERAS:
        raise ValueError(f"dishes must be one of {list(DISH_CAMERAS)}, not {dishes!r}")
    cameras = {name: getattr(culture, DUAL_CAMERAS[name]) for name in DISH_CAMERAS[dishes]}
    missing = [name for name, camera in cameras.items() if camera is None]
    if missing:
        raise ValueError(f"Camera(s) not connected: {missing} (check their cam_id in config.json)")

    if dishes == "both":
        approach = ("dual camera, two-pass, front and back: every step in the front dish "
                    "with the frontal camera, then in the back dish with the backward camera")
    else:
        approach = f"two-pass, {dishes} dish only, with the {DISH_CAMERAS[dishes][0].lower()} camera"
    run = _Run(culture, specified_wells, approach)
    run.cameras = cameras
    run.dishes = {name: getattr(culture, DUAL_DISHES[name]) for name in cameras}
    run.log["run"]["dishes"] = dishes
    dish_order = "front dish then back dish" if dishes == "both" else f"{dishes} dish"
    run.log["run"]["cameras"] = list(cameras)
    run.log["run"]["swept"] = {name: [] for name in cameras}
    run.log["run"]["base_focus_mm"] = {}
    run.log["rois"] = {}            # "well" -> {camera: ROI}
    try:
        _prepare(run)

        # Step 1: autofocus in the first well of every dish of the run (both: front dish then back dish)
        t_step1 = perf_counter()
        base_focus = {}             # camera name -> base focus of its dish
        for name in cameras:
            base_focus[name] = _step1_autofocus(run, name)
        run.times["step1_total_s"] = _since(t_step1)

        # Step 2: in every specified well, front dish then back dish
        print(f"\nStep 2: specimen location, {dish_order} in every well")
        t_step2 = perf_counter()
        rois = {}       # well number -> {camera name: camera ROI around its specimen}
        for well in run.order:
            found = {}
            for name in cameras:
                roi = _locate_specimen(run, well, base_focus[name], name)
                if roi is not None:
                    found[name] = roi
            run.log["rois"][str(well)] = found
            if found:
                rois[well] = found
        run.times["step2_total_s"] = _since(t_step2)

        # Step 3: in every well with a specimen, front dish sweep then back dish sweep
        print(f"\nStep 3: focal plane slicing, {dish_order} in every well")
        t_step3 = perf_counter()
        downward = True             # first sweep goes from base focus + SWEEP_DISTANCE down; then it alternates
        for well in reversed(run.order):            # backwards: starts at the well where step 2 ended
            if well not in rois:
                continue
            w = run.well_log(well)
            for name in cameras:
                if name in rois[well]:
                    up, down = base_focus[name] + SWEEP_DISTANCE, base_focus[name] - SWEEP_DISTANCE
                    sweep_start, sweep_end = (up, down) if downward else (down, up)
                    if _sweep_well(run, well, rois[well][name], sweep_start, sweep_end, move_xy=True, name=name):
                        downward = not downward     # next sweep goes the other way
                # Time of this dish's well (step 2, plus step 3 if swept). The pixel format changes only once
                # per camera in this approach, so it isn't counted per well
                c = w[name]
                s3 = c.get("step3", {})
                format_change_s = s3.get("pixel_format_change_s", 0)
                c["step2_plus_step3_s"] = round(c["step2"]["total_s"] + s3.get("total_s", 0) - format_change_s, 4)
                if format_change_s:
                    run.times[f"pixel_format_to_sweep_{name}_s"] = format_change_s
            # Whole well position (both dishes), for the projection to FULL_CAPACITY_WELLS
            w["step2_plus_step3_s"] = round(sum(w[name]["step2_plus_step3_s"] for name in cameras), 4)

        # Back to 8 bits and full sensor after the sweeps
        t = perf_counter()
        for camera in cameras.values():
            _camera_to_detection(run, camera)
        run.times["camera_back_to_detection_s"] = _since(t)
        run.times["step3_total_s"] = _since(t_step3)
        run.times["first_to_last_move_s"] = _since(run.t_first_move)

    except Exception as e:
        # Anything outside a well (camera, motors, settings): logged, then the routine stops
        _log_error(run.log, "routine", e)
        raise
    finally:
        _finish(run)
    return run.run_dir


