from Culture_command import C_Culture

from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime
from itertools import count
from threading import Thread, Event, Lock
from time import sleep, perf_counter
from pathlib import Path
import cv2


METHOD = cv2.TM_CCOEFF_NORMED   # score from -1 to 1, 1 = perfect match
SCALE = 0.25                    # 0.5 or 0.25 makes matching 4x / 16x faster
PREVIEW_WIDTH = 1500            # width of the saved annotated images (full 4512 px PNGs are ~20 MB each)
IOU_CORRECT = 0.5               # a detection counts as correct when IoU with the reference box >= this
SCORE_THRESH = 0.55             # threshold to discard any detections with scores lower than this

# Alvium G5-2040 ROI rules (full sensor 4512 x 4512). Check the real increments in
# Vimba X Viewer (select Width / OffsetX in the features panel, the info shows Increment)
SENSOR_WIDTH = 4512
SENSOR_HEIGHT = 4512
ROI_SIZE_INC = 8                # Width and Height must be multiples of this
ROI_OFFSET_INC = 8              # OffsetX and OffsetY must be multiples of this
ROI_MIN_SIZE = 8                # smallest Width / Height allowed

# Paths
SAVE_DIR = Path(r"C:\Users\rober\Pictures\Culture")
# TEMPLATES_DIR = Path(r"C:\Users\rober\Pictures\Culture\Test Dataset\Templates-ROI-Embryos")



# Frame capturing
def _capture_frames(camera, stop_event: Event, fps: float = 82.0, save_dir: Path = SAVE_DIR) -> None:
    """
    Grabs frames through camera.frame at the given rate until stop_event is set,
    then queues them to be saved as PNG files in save_dir without waiting for it.
    Meant to run in its own thread (see start_capture).
    """
    frames = []
    period = 1 / fps
    next_time = perf_counter()

    # Unique name for this capture, taken when it starts: date and time with milliseconds
    # plus a batch number, so two captures saving into the same folder never collide
    with _batch_lock:
        batch_number = next(_batch_counter)
    prefix = f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]}_b{batch_number:03d}"

    while not stop_event.is_set():
        # get_frame() updates camera.frame; copy it so later frames don't overwrite it
        camera.get_frame()
        if camera.frame is not None:
            frames.append(camera.frame.copy())

        # Sleep 1/fps, discounting the time spent grabbing, so the rate stays at fps
        next_time += period
        sleep(max(0.0, next_time - perf_counter()))

    # Hand the frames to the background savers and finish right away
    _save_frames_in_background(frames, save_dir, prefix)


# Background saving
# One shared pool of saver threads for the whole program. Every frame is a separate job
# that carries its own full file path, so frames from different captures (even ones
# that overlap in time or share a folder) can't interfere with each other.
SAVE_WORKERS = 4                # cv2.imwrite releases the GIL, so several savers do run in parallel
_save_pool = ThreadPoolExecutor(max_workers=SAVE_WORKERS, thread_name_prefix="frame_saver")
_pending_saves = []             # futures of the frames not yet confirmed saved
_pending_lock = Lock()
_batch_counter = count(1)
_batch_lock = Lock()

def _write_frame(path: Path, frame) -> None:
    if not cv2.imwrite(str(path), frame):
        raise IOError(f"cv2.imwrite failed for {path}")

def _save_frames_in_background(frames: list, save_dir: Path, prefix: str) -> None:
    """
    Queues every frame to be saved as a PNG in save_dir and returns immediately.
    Prints a line when the whole batch is on disk. Use wait_for_saves() to wait for them.
    """
    if not frames:
        print(f"No frames captured for {save_dir}")
        return
    save_dir.mkdir(parents=True, exist_ok=True)

    # Counts the frames of this batch still being saved, to print once when it's done
    remaining = [len(frames)]
    remaining_lock = Lock()
    t_start = perf_counter()

    def on_frame_done(_):
        with remaining_lock:
            remaining[0] -= 1
            finished = remaining[0] == 0
        if finished:
            print(f"Saved {len(frames)} frames in {save_dir} ({perf_counter() - t_start:.2f} s)")

    futures = []
    for index, frame in enumerate(frames):
        future = _save_pool.submit(_write_frame, save_dir / f"{prefix}_{index:05d}.png", frame)
        future.add_done_callback(on_frame_done)
        futures.append(future)

    with _pending_lock:
        _pending_saves.extend(futures)

def wait_for_saves() -> int:
    """
    Blocks until every queued frame is saved. Returns the number of frames that failed
    to save (their errors are printed). Call it at the end of a routine; it is not
    needed between wells.
    """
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

def start_capture_of_frames(camera, fps: float = 82.0, save_dir: Path = SAVE_DIR) -> tuple[Thread, Event]:
    """
    Starts the capture thread. Call stop_event.set() to stop capturing and
    capture_thread.join() to wait until the capture has ended; that returns right away
    because the frames are saved in the background. Call wait_for_saves() to wait
    until they are all on disk.
    """
    stop_event = Event()
    capture_thread = Thread(target=_capture_frames, args=(camera, stop_event, fps, save_dir), daemon=False)
    capture_thread.start()
    return capture_thread, stop_event



# Preparation, matching and operations on frames
def _match(image, template):
    """Returns (score, box) of the best match. box = (x, y, w, h) in full-resolution pixels."""
    result = cv2.matchTemplate(image, template, METHOD)
    _, max_score, _, max_loc = cv2.minMaxLoc(result)
    h, w = template.shape[:2]
    box = tuple(int(round(v / SCALE)) for v in (max_loc[0], max_loc[1], w, h))
    return max_score, box

def _load_gray(path: Path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not read {path}")
    if SCALE != 1.0:
        image = cv2.resize(image, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    return image

def _prepare_frame(frame):
    """Converts a camera frame to grayscale and the same SCALE as the templates."""
    if frame.ndim == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if SCALE != 1.0:
        frame = cv2.resize(frame, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    return frame

def _valid_roi(box) -> list[int]:
    """
    Converts a template-matching box (x, y, w, h) into a ROI the camera accepts:
    [width, height, offset_x, offset_y], all multiples of the increments and inside the sensor.
    The box is expanded outward to the nearest valid values (never shrunk), so the
    detected embryo is never cut off. Each edge moves less than one increment.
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


# Tests
def test_sweep_simple(culture: C_Culture):
    dict_of_focus = {
        0: 12.62,
        1: 12.52,
        2: 12.52,
        3: 12.52,
        4: 12.52,
        5: 12.52,
        6: 12.52,
        7: 12.52,
        8: 12.52,
        9: 12.42,
        10: 12.42,
        11: 12.42
    }

    steps = 0.01
    amount_of_steps_down = 7
    amount_of_steps_up = 7

    culture.camera.show_stream()
    sleep(1)

    input("Press enter to move")
    save_dir = r"C:\Users\rober\Pictures\Culture"
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    for well in range(culture.dish.number_of_wells):
        focus = dict_of_focus[well]
        print(f"Moving to well {well+1} (focus {focus})")
        culture.move_xy_to(culture.dish.well[well])

        # Sweep from (focus - steps down) to (focus + steps up), one picture per step
        for step in range(-amount_of_steps_down, amount_of_steps_up + 1):
            culture.z_motor.move_absolute(focus + step * steps)
            sleep(0.75)
            z = round(culture.z_motor.get_position(), 3)
            cv2.imwrite(f"{save_dir}\\Well_{well+1}_step_{step:+d}_z_{z}.png", culture.camera.get_frame().copy())

    culture.move_xy_to(culture.dish.well[0])
    sleep(0.5)
    culture.camera.stop_stream()

def test_sweep_two_cycles(
        culture: C_Culture,
        focus_position: float = None,
        distance: float = None,
        templates_path: str = None,
        velocity_for_xy: float = None,
        acceleration_for_xy: float = None,
        velocity_for_z: float = None,
        acceleration_for_z: float = None
        ):

    # Initialize template matching variables (every PNG in the folder is a template)
    if templates_path is None:
        templates_path = r"C:\Users\rober\Pictures\Culture\Test Dataset\Templates-ROI-Embryos"
    TEMPLATES_DIR = Path(templates_path)
    template_paths = sorted(TEMPLATES_DIR.glob("*.png"))
    template_names = [p.stem for p in template_paths]
    templates = [_load_gray(p) for p in template_paths]
    amount_of_templates = len(templates)
    if amount_of_templates == 0:
        raise FileNotFoundError(f"No templates found in {TEMPLATES_DIR}")
    print(f"{amount_of_templates} templates loaded")

    # Dictionary to store the width, height, xoffset and yoffset of each well
    dict_of_ROIs = {
            0: None,
            1: None,
            2: None,
            3: None,
            4: None,
            5: None,
            6: None,
            7: None,
            8: None,
            9: None,
            10: None,
            11: None
        }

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

    # Mapping of optimized movement vs real numbering
    optimized_order_forward = [5, 9, 11, 8, 4, 1, 0, 3, 7, 10, 6, 2]
    optimized_order_backward = optimized_order_forward[::-1]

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

    # Start stream if not already streamed
    if not culture.camera.is_streaming:
        culture.camera.show_stream()

    # Move to  focus position and first well
    culture.z_motor.move_absolute(focus_position, False)
    culture.move_xy_to(culture.dish.well[0])
    sleep(1)

    # Start time
    t0 = perf_counter()

    # Start loop forward to get the ROIs only
    for index in optimized_order_forward:
        culture.move_xy_to(culture.dish.well[index])
        sleep(0.75)  # let the stage settle so the frame isn't from during the move

        frame = culture.camera.get_frame()
        if frame is None:
            raise RuntimeError(f"No frame received from the camera at well {index + 1}")
        frame = _prepare_frame(frame)

        # Run every template and keep the one with the highest score
        best_score, best_box, best_name = -1.0, None, None
        for template, name in zip(templates, template_names):
            score, box = _match(frame, template)
            if score > best_score:
                best_score, best_box, best_name = score, box, name

        # No detection, or best one below the threshold: leave this well's ROI as None
        if best_box is None or best_score < SCORE_THRESH:
            print(f"Well {index + 1}: no detection above {SCORE_THRESH} (best score {best_score:.3f}), ROI unchanged")
            continue

        # Store the best box as a valid camera ROI: [width, height, x offset, y offset]
        dict_of_ROIs[index] = _valid_roi(best_box)
        print(f"Well {index + 1}: best template {best_name}, score {best_score:.3f}, "
              f"box {best_box}, ROI {dict_of_ROIs[index]}")

    # Move to the up position
    culture.z_motor.move_absolute(z_up)
    sweep_target = z_down

    # One folder per run (named with the date and time it started), with one subfolder per well inside
    run_dir = SAVE_DIR / f"Run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    # Save the original velocity and acceleration to restore them at the end
    original_speed_z = culture.z_motor.get_max_speed()
    original_accel_z = culture.z_motor.get_acceleration()

    try:
        # Set acceleration and velocity for the sweeps
        culture.z_motor.set_max_speed(velocity_for_z)
        culture.z_motor.set_acceleration(acceleration_for_z)

        # Start backward loop to change ROIs and perform the sweeps
        for index in optimized_order_backward:

            # Check if there's a ROI in the current well, if not skip entirely to the next well
            roi = dict_of_ROIs[index]
            if roi is None:
                print(f"Well {index + 1}: no ROI, skipping")
                continue

            # Move to well
            culture.move_xy_to(culture.dish.well[index])

            # Perform ROI
            culture.camera.ROI = roi
            sleep(0.75)  # let the stage settle and the new ROI start streaming
            print(f"Well {index + 1}: ROI set to {roi}")

            # Start thread to capture frames, saved in one folder per well inside this run's folder
            well_dir = run_dir / f"Well_{index + 1}"
            capture_thread, stop_event = start_capture_of_frames(culture.camera, culture.camera.framerate, well_dir)

            try:
                # Sweep from the current end to the other end, then flip for the next well
                culture.z_motor.move_absolute(sweep_target)
                sweep_target = z_up if sweep_target == z_down else z_down
            finally:
                # Stop the capturing of frames, even if the sweep fails (otherwise the capture
                # thread would run forever). join() returns right away: saving is in the background
                stop_event.set()
                capture_thread.join()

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
    """

    # Initialize template matching variables (every PNG in the folder is a template)
    if templates_path is None:
        templates_path = r"C:\Users\rober\Pictures\Culture\Test Dataset\Templates-ROI-Embryos"
    TEMPLATES_DIR = Path(templates_path)
    template_paths = sorted(TEMPLATES_DIR.glob("*.png"))
    template_names = [p.stem for p in template_paths]
    templates = [_load_gray(p) for p in template_paths]
    amount_of_templates = len(templates)
    if amount_of_templates == 0:
        raise FileNotFoundError(f"No templates found in {TEMPLATES_DIR}")
    print(f"{amount_of_templates} templates loaded")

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

    # Full sensor ROI, used for the detection (the template boxes are in full-sensor pixels)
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

            # 2. Detect the oocyte on a full-sensor frame
            frame = culture.camera.get_frame()
            if frame is None:
                raise RuntimeError(f"No frame received from the camera at well {index + 1}")
            if frame.shape[:2] != (SENSOR_HEIGHT, SENSOR_WIDTH):
                print(f"Well {index + 1}: frame is {frame.shape[1]}x{frame.shape[0]}, not full sensor, skipping")
                continue
            frame = _prepare_frame(frame)

            # Run every template and keep the one with the highest score
            best_score, best_box, best_name = -1.0, None, None
            for template, name in zip(templates, template_names):
                score, box = _match(frame, template)
                if score > best_score:
                    best_score, best_box, best_name = score, box, name

            # No detection, or best one below the threshold: skip this well
            if best_box is None or best_score < SCORE_THRESH:
                print(f"Well {index + 1}: no detection above {SCORE_THRESH} (best score {best_score:.3f}), skipping")
                continue

            # 3. Make the ROI around the detected oocyte: [width, height, x offset, y offset]
            roi = _valid_roi(best_box)
            print(f"Well {index + 1}: best template {best_name}, score {best_score:.3f}, "
                  f"box {best_box}, ROI {roi}")

            try:
                culture.camera.ROI = roi

                # 4. Move to the up position (normal z speed) while the new ROI starts streaming
                culture.z_motor.move_absolute(z_up)
                sleep(0.5)

                # 5. Start the thread that captures the frames, one folder per well inside this run's folder
                well_dir = run_dir / f"Well_{index + 1}"
                capture_thread, stop_event = start_capture_of_frames(culture.camera, culture.camera.framerate, well_dir)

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
    input("Press enter to begin")
    test_sweep_one_cycle(culture)
