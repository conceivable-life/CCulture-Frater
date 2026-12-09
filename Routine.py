from Culture_command import C_Culture
from AutofocusSystem import AutofocusSystem
from CellDetection import detect_cell
from FocusSeeker import find_moving_focus_range, laplacian_variance, tenengrad
from Utils import Sweep

from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timedelta
from threading import Thread, Event, Lock
from time import sleep, perf_counter
from pathlib import Path
import csv
import shutil

import cv2
import numpy as np


# =====================================================================================
# Settings: everything that can be changed is here
# =====================================================================================

# Paths
SAVE_DIR = Path(r"C:\Users\rober\Pictures\Culture")     # every run makes a Run_<date>_<time> folder here

# Wells (numbered 1 to 12, as on the dish)
SPECIFIED_WELLS = list(range(1, 13))                    # wells with a specimen; the external agent's list goes here
OPTIMIZED_ORDER = [6, 10, 12, 9, 5, 2, 1, 4, 8, 11, 7, 3]   # order the wells are visited in (shortest path)
SETTLE_TIME = 0.75                                      # s to wait after a move or ROI change before grabbing a frame

# Motion
XY_VELOCITY = 80                # mm/s, X and Y, whole routine
XY_ACCELERATION = 500           # mm/s^2, X and Y, whole routine
Z_TRAVEL_VELOCITY = 50          # mm/s, every Z move that isn't a sweep
Z_TRAVEL_ACCELERATION = 500     # mm/s^2, every Z move that isn't a sweep

# Step 1: autofocus
FOCUS_POSITION = 12.06                          # mm, default focus; used as the base if no specimen is found
SEARCH_OFFSETS = [0, 0.15, -0.15, 0.30, -0.30]  # mm from FOCUS_POSITION, tried in this order until a specimen is found
AUTOFOCUS_DISTANCE = 0.30                       # mm, the sweep goes from found Z + this to found Z - this
AUTOFOCUS_VELOCITY = 1.0                        # mm/s
AUTOFOCUS_ACCELERATION = 2.0                    # mm/s^2
AUTOFOCUS_METRIC = "laplacian"                  # focus score: "laplacian" (variance) or "tenengrad"

# Steps 1 and 2: specimen detection (CellDetection.py: strongest cell-sized patch of contrast)
DETECTION_CONFIDENCE = 3.0      # detection confidence below this = no specimen, the well is skipped;
                                # cell size and debris filter are set at the top of CellDetection.py
ROI_SIZE = 450                  # px, square camera ROI centered on the detected specimen

# Step 3: focal plane slicing
SWEEP_DISTANCE = 0.30           # mm, each sweep goes between base focus + this and base focus - this
SWEEP_VELOCITY = 0.15           # mm/s
SWEEP_ACCELERATION = 1.0        # mm/s^2
SAVE_WORKERS = 4                # threads saving frames in the background while the routine moves on

# Step 4: filtering the out-of-focus frames
FOCUS_BLUR_KERNEL = 3           # blur before scoring so camera noise isn't taken as detail (odd number, 0 = off)
WEIGHT_LAPLACIAN = 0.5          # weight of the Laplacian variance in the focus score
WEIGHT_TENENGRAD = 0.5          # weight of the Tenengrad in the focus score (both weights add up to 1)
SLOPE_FRACTION = 0.30           # focus counts as "moving" while the slope is above this share of the steepest slope;
                                # lower keeps more of the out-of-focus frames at both ends
DELETE_OUT_OF_FOCUS = True      # delete the frames outside the moving-focus range (False leaves them on disk)

# Step 5: deliverable slices
NUMBER_OF_SLICES = 16                               # images delivered per well, evenly spaced in Z
SLICES_DIR = Path("Deliverable Image") / "Slices"   # created inside each Well_x folder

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
    if not cv2.imwrite(str(path), frame):
        raise IOError(f"cv2.imwrite failed for {path}")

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

def _find_specimen(camera) -> tuple[float, list[int] | None]:
    """
    Grabs a full-sensor frame and finds the specimen with CellDetection.detect_cell.
    Returns (confidence, camera ROI of ROI_SIZE x ROI_SIZE centered on it). Confidence 0 = no usable frame.
    """
    frame = camera.get_frame()
    if frame is None or frame.shape[:2] != (SENSOR_HEIGHT, SENSOR_WIDTH):
        print("No full-sensor frame received from the camera")
        return 0.0, None
    _, (cx, cy), confidence = detect_cell(frame)
    roi = _valid_roi((cx - ROI_SIZE // 2, cy - ROI_SIZE // 2, ROI_SIZE, ROI_SIZE))
    return confidence, roi


# =====================================================================================
# Steps 4 and 5: filtering the frames and picking the slices
# =====================================================================================

def _focus_scores(paths: list[Path]) -> np.ndarray:
    """Focus score of every image: Laplacian variance and Tenengrad, each scaled 0-1, weighted."""
    laplacians, tenengrads = [], []
    for path in paths:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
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
    from matplotlib.figure import Figure     # no window, safe from any thread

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

def _filter_and_pick_slices(well_dir: Path, sweep: Sweep, records: list) -> None:
    """
    Step 4: scores every frame of the well, plots it, finds where the focus is moving and
    deletes the frames outside that range. Step 5: copies NUMBER_OF_SLICES frames evenly spaced in Z
    to Well_x/Deliverable Image/Slices. Writes Well_x/frames.csv with every frame's time, Z and score.
    """
    records = [(t, p) for t, p in records if p.exists()]     # leave out frames that failed to save
    if not records:
        print(f"{well_dir.name}: no frames to filter")
        return
    times = np.array([t for t, _ in records])
    paths = [p for _, p in records]
    z = np.array([sweep.position_at(t) for t in times])

    # Step 4: focus score and the range where the focus is moving
    scores = _focus_scores(paths)
    found = find_moving_focus_range(scores, SLOPE_FRACTION)
    start, end = found["start"], found["end"]

    # Step 5: slices evenly spaced in Z inside the kept range
    slices = [start + i for i in _evenly_spaced_in_z(z[start:end + 1], NUMBER_OF_SLICES)]
    slices_dir = well_dir / SLICES_DIR
    slices_dir.mkdir(parents=True, exist_ok=True)
    for i in slices:
        shutil.copy2(paths[i], slices_dir / paths[i].name)

    _plot_focus(well_dir, z, scores, found["smoothed"], start, end, slices)

    # Every frame's time, Z and score, so the association is never lost
    with open(well_dir / "frames.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["file", "time_s", "z_mm", "focus_score", "kept", "slice"])
        for i, path in enumerate(paths):
            writer.writerow([path.name, f"{times[i] - sweep.start_time:.6f}", f"{z[i]:.6f}",
                             f"{scores[i]:.6f}", int(start <= i <= end), int(i in slices)])

    if DELETE_OUT_OF_FOCUS:
        for i, path in enumerate(paths):
            if not start <= i <= end:
                path.unlink()

    print(f"{well_dir.name}: kept frames {start + 1}-{end + 1} of {len(paths)} "
          f"(Z {z[start]:.4f} to {z[end]:.4f} mm), {len(slices)} slices saved")


# =====================================================================================
# Routines
# =====================================================================================

def test_sweep_two_cycles(culture: C_Culture, specified_wells: list[int] = None):
    """
    Full routine. Settings are at the top of this file.
      Step 1  Autofocus: find the specimen in the first well and focus on it -> base focus.
      Step 2  Specimen location: in every specified well, find the specimen and keep its ROI.
      Step 3  Focal plane slicing: in every well with a specimen, sweep Z while saving frames.
      Step 4  Filter: delete the frames where the focus isn't moving (before/after the specimen).
      Step 5  Slices: copy NUMBER_OF_SLICES frames evenly spaced in Z to Deliverable Image/Slices.
    specified_wells: nominal well numbers (1-12) with a specimen. None = SPECIFIED_WELLS.
    Returns the run folder.
    """
    if specified_wells is None:
        specified_wells = SPECIFIED_WELLS
    order = [well for well in OPTIMIZED_ORDER if well in specified_wells]
    if not order:
        raise ValueError(f"None of the specified wells {specified_wells} is in OPTIMIZED_ORDER")
    print(f"Wells, in visiting order: {order}")

    camera, x_motor, y_motor, z_motor = culture.camera, culture.x_motor, culture.y_motor, culture.z_motor
    autofocus = AutofocusSystem(camera, z_motor, Z_TRAVEL_VELOCITY, Z_TRAVEL_ACCELERATION)

    # One folder per run, with one Well_x folder per well inside
    run_dir = SAVE_DIR / f"Run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Calibrate the well positions: the stage must start on well 1
    culture.dish.calibrate_wells([x_motor.get_position(), y_motor.get_position()])

    # XY velocity and acceleration for the whole routine (the original ones are restored at the end)
    original_xy = (x_motor.get_max_speed(), y_motor.get_max_speed(),
                   x_motor.get_acceleration(), y_motor.get_acceleration())
    x_motor.set_max_speed(XY_VELOCITY)
    y_motor.set_max_speed(XY_VELOCITY)
    x_motor.set_acceleration(XY_ACCELERATION)
    y_motor.set_acceleration(XY_ACCELERATION)

    # Camera streaming at full sensor
    if not camera.is_streaming:
        camera.show_stream()
    camera.ROI = FULL_ROI

    rois = {}       # well number -> camera ROI around its specimen
    sweeps = {}     # well number -> (Sweep, capture records)
    t0 = perf_counter()

    try:
        # ------------------------------------------------------------------
        # Step 1: autofocus on the specimen of the first well
        # ------------------------------------------------------------------
        print("\nStep 1: autofocus")
        z_motor.move_absolute(FOCUS_POSITION, velocity=Z_TRAVEL_VELOCITY, acceleration=Z_TRAVEL_ACCELERATION)
        culture.move_xy_to(culture.dish.well[order[0] - 1])

        # Look for the specimen at the default focus, then a bit above and below it
        found_z, found_roi = None, None
        for offset in SEARCH_OFFSETS:
            z_try = FOCUS_POSITION + offset
            z_motor.move_absolute(z_try, velocity=Z_TRAVEL_VELOCITY, acceleration=Z_TRAVEL_ACCELERATION)
            sleep(SETTLE_TIME)
            confidence, roi = _find_specimen(camera)
            print(f"Well {order[0]}, Z {z_try:.3f} mm: detection confidence {confidence:.2f}")
            if confidence >= DETECTION_CONFIDENCE:
                found_z, found_roi = z_try, roi
                break

        if found_z is None:
            base_focus = FOCUS_POSITION
            print(f"No specimen found in well {order[0]}, base focus = default {base_focus:.4f} mm")
        else:
            # ROI on the specimen, then sweep found Z +/- AUTOFOCUS_DISTANCE and go to the best focus
            camera.ROI = found_roi
            sleep(SETTLE_TIME)
            base_focus = autofocus.standard_autofocus(
                found_z + AUTOFOCUS_DISTANCE, found_z - AUTOFOCUS_DISTANCE,
                velocity=AUTOFOCUS_VELOCITY, acceleration=AUTOFOCUS_ACCELERATION,
                metric=AUTOFOCUS_METRIC, plot_path=run_dir / "autofocus.png",
            )
            camera.ROI = FULL_ROI
            print(f"Base focus = {base_focus:.4f} mm")

        # ------------------------------------------------------------------
        # Step 2: find the specimen in every specified well, at the base focus
        # ------------------------------------------------------------------
        print("\nStep 2: specimen location")
        z_motor.move_absolute(base_focus, velocity=Z_TRAVEL_VELOCITY, acceleration=Z_TRAVEL_ACCELERATION)
        for well in order:
            culture.move_xy_to(culture.dish.well[well - 1])
            sleep(SETTLE_TIME)
            confidence, roi = _find_specimen(camera)
            if confidence >= DETECTION_CONFIDENCE:
                rois[well] = roi
                print(f"Well {well}: specimen found, confidence {confidence:.2f}, ROI {roi}")
            else:
                print(f"Well {well}: confidence {confidence:.2f} below {DETECTION_CONFIDENCE}, skipped")

        # ------------------------------------------------------------------
        # Step 3: sweep Z in every well with a specimen, saving the frames
        # ------------------------------------------------------------------
        print("\nStep 3: focal plane slicing")
        z_up, z_down = base_focus + SWEEP_DISTANCE, base_focus - SWEEP_DISTANCE
        z_motor.move_absolute(z_up, velocity=Z_TRAVEL_VELOCITY, acceleration=Z_TRAVEL_ACCELERATION)
        sweep_start, sweep_end = z_up, z_down

        for well in reversed(order):            # backwards: starts at the well where step 2 ended
            if well not in rois:
                continue
            culture.move_xy_to(culture.dish.well[well - 1])
            camera.ROI = rois[well]
            sleep(SETTLE_TIME)

            # Capture while sweeping; the sweep's start time turns each frame's time into its Z
            sweep = Sweep(sweep_start, sweep_end, SWEEP_VELOCITY, SWEEP_ACCELERATION)
            capture_thread, stop_event, records = start_capture_of_frames(
                camera, camera.framerate, run_dir / f"Well_{well}")
            try:
                sweep.begin()
                z_motor.move_absolute(sweep_end, velocity=SWEEP_VELOCITY, acceleration=SWEEP_ACCELERATION)
            finally:
                # Stop capturing even if the sweep fails; saving goes on in the background
                stop_event.set()
                capture_thread.join()
            sweeps[well] = (sweep, records)
            print(f"Well {well}: swept {sweep_start:.3f} -> {sweep_end:.3f} mm, {len(records)} frames")

            sweep_start, sweep_end = sweep_end, sweep_start   # next well sweeps the other way

    finally:
        x_motor.set_max_speed(original_xy[0])
        y_motor.set_max_speed(original_xy[1])
        x_motor.set_acceleration(original_xy[2])
        y_motor.set_acceleration(original_xy[3])
        camera.ROI = FULL_ROI
        camera.stop_stream()

    # Time of the moves and captures, without the saving tail
    routine_time = perf_counter() - t0
    failed_saves = wait_for_saves()

    # ------------------------------------------------------------------
    # Steps 4 and 5: keep the frames where the focus moves, pick the slices
    # ------------------------------------------------------------------
    print("\nSteps 4 and 5: filtering and slices")
    for well, (sweep, records) in sweeps.items():
        _filter_and_pick_slices(run_dir / f"Well_{well}", sweep, records)

    total_time = perf_counter() - t0
    minutes, seconds = divmod(routine_time, 60)
    with open(run_dir / "routine_time.txt", "w", encoding="utf-8") as file:
        file.write(f"Base focus: {base_focus:.4f} mm\n")
        file.write(f"Elapsed time (moves and captures): {routine_time:.2f} s ({int(minutes)} min {seconds:.2f} s)\n")
        file.write(f"Elapsed time including saving, filtering and slices: {total_time:.2f} s\n")
        file.write(f"Frames that failed to save: {failed_saves}\n")
    print(f"Routine finished in {routine_time:.2f} s ({total_time:.2f} s including saving and filtering), "
          f"results in {run_dir}")
    return run_dir

def test_sweep_one_cycle(
        culture: C_Culture,
        focus_position: float = None,
        distance: float = None,
        templates_path: str = None,
        velocity_for_xy: float = None,
        acceleration_for_xy: float = None,
        velocity_for_z: float = None,
        acceleration_for_z: float = None
        ):
    """
    For each well: move there at the focus position, detect the oocyte on a full-sensor
    frame, set the ROI around it, move to z_up, sweep to z_down while a thread captures
    the frames, then go back to the focus position (full ROI) and move to the next well.
    templates_path is not used anymore (detection is CellDetection.py); it stays so the UI's call works.
    """

    # Initialize variables
    if focus_position is None:
        focus_position = 12.06
    if distance is None:
        distance = 0.3
    if velocity_for_z is None:
        velocity_for_z = 0.15
    if acceleration_for_z is None:
        acceleration_for_z = 1

    # Get ups and downs
    z_up = focus_position + distance
    z_down = focus_position - distance

    # Full sensor ROI, used for the detection
    full_roi = [SENSOR_WIDTH, SENSOR_HEIGHT, 0, 0]

    # Mapping of optimized movement vs real numbering
    optimized_order = [5, 9, 11, 8, 4, 1, 0, 3, 7, 10, 6, 2]

    # Calibrate well positions with current position
    culture.dish.calibrate_wells([culture.x_motor.get_position(), culture.y_motor.get_position()])

    # If vel settings were given, set them
    if velocity_for_xy is not None:
        original_speed_x = culture.x_motor.get_max_speed()
        original_speed_y = culture.y_motor.get_max_speed()
        culture.x_motor.set_max_speed(velocity_for_xy)
        culture.y_motor.set_max_speed(velocity_for_xy)
    if acceleration_for_xy is not None:
        original_accel_x = culture.x_motor.get_acceleration()
        original_accel_y = culture.y_motor.get_acceleration()
        culture.x_motor.set_acceleration(acceleration_for_xy)
        culture.y_motor.set_acceleration(acceleration_for_xy)

    # Save the original z velocity and acceleration: they are used for the moves between
    # focus and z_up, and restored at the end. The sweep values are only used for the sweep.
    original_speed_z = culture.z_motor.get_max_speed()
    original_accel_z = culture.z_motor.get_acceleration()

    # Start stream if not already streamed
    if not culture.camera.is_streaming:
        culture.camera.show_stream()

    # One folder per run (named with the date and time it started), with one subfolder per well inside
    run_dir = SAVE_DIR / f"Run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    # Start time
    t0 = perf_counter()

    try:
        # Make sure the detection starts with the full sensor
        culture.camera.ROI = full_roi

        for index in optimized_order:

            # 1. Move to the focus position and to the well at the same time
            culture.z_motor.move_absolute(focus_position)
            culture.move_xy_to(culture.dish.well[index])
            sleep(0.75)  # let the stage settle and the full-sensor frames arrive

            # 2. Detect the oocyte on a full-sensor frame; skip the well if there's none
            confidence, roi = _find_specimen(culture.camera)
            if confidence < DETECTION_CONFIDENCE:
                print(f"Well {index + 1}: confidence {confidence:.2f} below {DETECTION_CONFIDENCE}, skipping")
                continue

            # 3. The ROI around the detected oocyte: [width, height, x offset, y offset]
            print(f"Well {index + 1}: specimen found, confidence {confidence:.2f}, ROI {roi}")

            try:
                culture.camera.ROI = roi

                # 4. Move to the up position (normal z speed) while the new ROI starts streaming
                culture.z_motor.move_absolute(z_up)
                sleep(0.5)

                # 5. Start the thread that captures the frames, one folder per well inside this run's folder
                well_dir = run_dir / f"Well_{index + 1}"
                capture_thread, stop_event, _ = start_capture_of_frames(culture.camera, culture.camera.framerate, well_dir)

                try:
                    # Sweep from z_up to z_down with the sweep velocity and acceleration
                    culture.z_motor.set_max_speed(velocity_for_z)
                    culture.z_motor.set_acceleration(acceleration_for_z)
                    culture.z_motor.move_absolute(z_down)
                finally:
                    # Stop the capturing of frames, even if the sweep fails (otherwise the capture
                    # thread would run forever). join() returns right away: saving is in the background
                    stop_event.set()
                    capture_thread.join()
                    culture.z_motor.set_max_speed(original_speed_z)
                    culture.z_motor.set_acceleration(original_accel_z)

            finally:
                # 6. Back to the full sensor for the detection in the next well
                #    (the move to the focus position happens at the start of the next iteration)
                culture.camera.ROI = full_roi

        # Leave z at the focus position when done
        culture.z_motor.move_absolute(focus_position)

    finally:
        if velocity_for_xy is not None:
            culture.x_motor.set_max_speed(original_speed_x)
            culture.y_motor.set_max_speed(original_speed_y)
        if acceleration_for_xy is not None:
            culture.x_motor.set_acceleration(original_accel_x)
            culture.y_motor.set_acceleration(original_accel_y)
        culture.z_motor.set_max_speed(original_speed_z)
        culture.z_motor.set_acceleration(original_accel_z)
        culture.camera.stop_stream()

    # Time of the routine itself (all the moves and captures), without the saving tail
    routine_time = perf_counter() - t0

    # Wait for the frames still being saved in the background before reporting
    failed_saves = wait_for_saves()
    total_time = perf_counter() - t0

    # Log time in a txt file inside this run's folder
    minutes, seconds = divmod(routine_time, 60)
    run_dir.mkdir(parents=True, exist_ok=True)  # in case no well was swept and the folder doesn't exist yet
    with open(run_dir / "routine_time.txt", "w", encoding="utf-8") as file:
        file.write(f"Elapsed time: {routine_time:.2f} s ({int(minutes)} min {seconds:.2f} s)\n")
        file.write(f"Elapsed time including the last saves: {total_time:.2f} s\n")
        file.write(f"Frames that failed to save: {failed_saves}\n")
    print(f"Routine finished in {routine_time:.2f} s ({total_time:.2f} s including the last saves), "
          f"saved in {run_dir / 'routine_time.txt'}")



# Only runs when this file is executed directly, not when it's imported (e.g. by Culture_UI.py)
if __name__ == "__main__":
    culture = C_Culture()
    specified_wells = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    input("Press enter to begin")
    test_sweep_two_cycles(
        culture,
        )
