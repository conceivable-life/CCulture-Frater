"""
Tests each device on its own: the camera, and the 3 Zaber motors.
Settings (camera id, motor serial numbers, host) come from config.json.

Run it with the cculture conda env:
    python Tests.py
"""
from __future__ import annotations

# The device drivers (vmbpy, zaber) aren't installed in sam2_env, so sam_segmentation can still run there.
try:
    from AlviumCamera import CameraAlvium
    from ZaberMotors import LinearZaber, ZaberController
except ImportError as error:
    print(f"Device tests unavailable ({error}).")

from pathlib import Path
from time import sleep
import json

import cv2
from ultralytics import SAM


CONFIG_PATH = Path(__file__).with_name("config.json")
IMAGES_DIR = Path(r"C:\Users\rober\Downloads\CultureImgs")
OOCYTES_DIR = Path(r"C:\Users\rober\Pictures\Oocytes")
SAM_SUFFIX = "_sam"  # Saved segmentations are named <image>_sam.png and skipped as inputs.

# Positions (mm) each motor moves to in test_zaber_movement. Edit these.
TARGET_X = 48
TARGET_Y = 17
TARGET_Z = 15

MOTOR_NAMES = ("zaber_x", "zaber_y", "zaber_z")


def _load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return json.load(file)

def _connect_zabers(config: dict) -> tuple[ZaberController, dict[str, LinearZaber]]:
    """Opens one connection to the Zaber gateway and returns the 3 motors by name."""
    controller = ZaberController(
        host=config["zaber_x"]["host"],
        tcp_port=int(config["zaber_x"]["port"]),
    )
    motors = {}
    for name in MOTOR_NAMES:
        axes = controller.get_axes(config[name]["serial_number"])
        motors[name] = LinearZaber(axes[0], name=name)
    return controller, motors

def test_camera(seconds: float = 5):
    """Connects to the camera, shows the stream for a few seconds, then stops it."""
    config = _load_config()
    camera = CameraAlvium(**config["camera"])
    camera.framerate = 5
    sleep(0.5)
    camera.show_stream()
    sleep(seconds)
    camera.stop_stream()
    print("Camera test done")

def test_zaber_positions():
    """Connects to the 3 motors and prints their positions. Nothing moves."""
    config = _load_config()
    controller, motors = _connect_zabers(config)
    try:
        for name, motor in motors.items():
            print(f"{name} (SN {config[name]['serial_number']}): {motor.get_position():.3f} mm")
    finally:
        controller.close()
    print("Zaber positions test done")

def test_zaber_movement():
    """Moves each motor, one at a time, to TARGET_X / TARGET_Y / TARGET_Z."""
    config = _load_config()
    targets = {"zaber_x": TARGET_X, "zaber_y": TARGET_Y, "zaber_z": TARGET_Z}
    controller, motors = _connect_zabers(config)
    try:
        for name, motor in motors.items():
            print(f"{name}: moving from {motor.get_position():.3f} to {targets[name]:.3f} mm...")
            motor.move_absolute(targets[name])  # waits until the motor stops
            print(f"{name}: now at {motor.get_position():.3f} mm")
    finally:
        controller.close()
    print("Zaber movement test done")

def test_autofocus(distance: float = 0.2):
    """
    Opens the camera stream and looks for the specimen where the stage is now (CellDetection,
    settings from Routine.py). If found, sets the ROI on it and autofocuses from
    current Z - distance to current Z + distance. Closes the stream at the end.
    """
    # Imported here so the other tests don't need the Routine / autofocus dependencies
    import Routine as R
    from AutofocusSystem import AutofocusSystem

    config = _load_config()
    camera = CameraAlvium(**config["camera"])
    controller, motors = _connect_zabers(config)
    z_motor = motors["zaber_z"]
    try:
        camera.show_stream()
        sleep(R.SETTLE_TIME)

        confidence, roi, _ = R._find_specimen(camera)
        if confidence < R.DETECTION_CONFIDENCE:
            print(f"Specimen not found (confidence {confidence:.2f})")
            return
        print(f"Specimen found: confidence {confidence:.2f}, ROI {roi}")

        camera.ROI = roi
        sleep(R.SETTLE_TIME)
        print(f"FPS: {camera.framerate}fps")
        current_z = z_motor.get_position()
        autofocus = AutofocusSystem(camera, z_motor, R.Z_TRAVEL_VELOCITY, R.Z_TRAVEL_ACCELERATION)
        best_z = autofocus.standard_autofocus(
            current_z - distance, current_z + distance,
            velocity=R.AUTOFOCUS_VELOCITY, acceleration=R.AUTOFOCUS_ACCELERATION,
            metric=R.AUTOFOCUS_METRIC,
        )
        print(f"Autofocus done: best focus {best_z:.4f} mm (started at {current_z:.4f} mm)")
        sleep(4)

    finally:
        camera.ROI = R.FULL_ROI
        camera.stop_stream()
        controller.close()
    print("Autofocus test done")

def _png_header(path: Path) -> tuple[int, int, int, int]:
    """Reads width, height, bit depth and color type straight from the PNG IHDR chunk."""
    with open(path, "rb") as file:
        head = file.read(26)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path.name} is not a PNG")
    width = int.from_bytes(head[16:20], "big")
    height = int.from_bytes(head[20:24], "big")
    return width, height, head[24], head[25]  # color type: 0 gray, 2 RGB, 4 gray+alpha, 6 RGBA

def _describe_image(path: Path) -> dict:
    """Bit depth in the file vs. bits actually used by the pixel values."""
    import cv2
    import numpy as np

    width, height, png_bits, color_type = _png_header(path)
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    values = image.astype(np.uint32)
    used = int(np.bitwise_or.reduce(values, axis=None))  # every bit set in any pixel
    low_zero_bits = (used & -used).bit_length() - 1 if used else 0  # trailing zero bits shared by all pixels
    unique = np.unique(values)
    channels = 1 if image.ndim == 2 else image.shape[2]
    same_channels = channels > 1 and all((image[..., 0] == image[..., c]).all() for c in range(1, channels))
    raw_bytes = image.nbytes
    file_bytes = path.stat().st_size
    return {
        "name": path.name, "size": (width, height), "png_bits": png_bits, "color_type": color_type,
        "channels": channels, "same_channels": same_channels,
        "dtype": str(image.dtype), "min": int(values.min()), "max": int(values.max()),
        "unique": len(unique), "low_zero_bits": low_zero_bits,
        "effective_bits": int(values.max() >> low_zero_bits).bit_length(),
        "file_kb": file_bytes / 1024, "raw_kb": raw_bytes / 1024, "ratio": raw_bytes / file_bytes,
    }

def test_image_bit_depth(images_dir: Path = IMAGES_DIR):
    """
    Explains why the Mono8 and Mono12 PNGs are about the same size: for each folder in images_dir,
    prints the PNG bit depth, the range of values, how many distinct values there are and how many
    bits really carry information, and how well PNG compressed them.
    """
    import numpy as np

    folders = sorted(p for p in images_dir.iterdir() if p.is_dir()) or [images_dir]
    summaries = {}
    for folder in folders:
        images = sorted(folder.glob("*.png"))
        if not images:
            continue
        print(f"\n=== {folder.name} ({len(images)} images) ===")
        print(f"{'file':<28}{'WxH':>11}{'png':>5}{'ch':>4}{'dtype':>8}{'min':>7}{'max':>7}{'unique':>8}"
              f"{'0-LSB':>7}{'eff.bits':>9}{'file KB':>9}{'raw KB':>8}{'ratio':>7}")
        rows = [_describe_image(p) for p in images]
        for r in rows:
            print(f"{r['name']:<28}{r['size'][0]:>5}x{r['size'][1]:<5}{r['png_bits']:>5}{r['channels']:>4}{r['dtype']:>8}"
                  f"{r['min']:>7}{r['max']:>7}{r['unique']:>8}{r['low_zero_bits']:>7}{r['effective_bits']:>9}"
                  f"{r['file_kb']:>9.0f}{r['raw_kb']:>8.0f}{r['ratio']:>7.2f}")
        summaries[folder.name] = rows

    print("\n=== Summary ===")
    for name, rows in summaries.items():
        r = rows[0]
        mean_kb = np.mean([x["file_kb"] for x in rows])
        mean_unique = np.mean([x["unique"] for x in rows])
        print(f"{name}: {r['png_bits']}-bit PNG, {r['channels']} channel(s), {r['dtype']}, values use {r['effective_bits']} bits "
              f"(lowest {r['low_zero_bits']} always 0), ~{mean_unique:.0f} distinct values, "
              f"~{mean_kb:.0f} KB/file, raw {r['raw_kb']:.0f} KB -> compressed x{np.mean([x['ratio'] for x in rows]):.1f}")
        if r["same_channels"]:
            print(f"  -> {r['channels']} identical channels: a gray image saved as color, "
                  f"{r['channels']}x the data of a 1-channel PNG (frame was Bgr8, not Mono8).")
        if r["png_bits"] == 16 and r["unique"] <= 256:
            print("  -> 16-bit file but <= 256 distinct values: the data is really 8-bit.")
        if r["png_bits"] == 16 and r["max"] < 2 ** 12:
            print("  -> values stay under 4096: raw 12-bit, not scaled to 16 bits.")

def sam_segmentation(folder: Path = OOCYTES_DIR, model_name: str = "sam2_s.pt", show: bool = True):
    """
    Runs SAM2 in "segment everything" mode (no points, boxes or labels) on every PNG in folder,
    using the model file in the same folder. Shows each result in a window (any key = next,
    Esc = stop showing) and saves it next to the original as <name>_sam.png.

    Needs ultralytics, so run it with the sam2_env conda env:
        C:\\Users\\rober\\miniconda3\\envs\\sam2_env\\python.exe Tests.py
    """

    model = SAM(str(folder / model_name))
    images = sorted(p for p in folder.glob("*.png") if not p.stem.endswith(SAM_SUFFIX))
    print(f"Segmenting {len(images)} images in {folder} with {model_name}")

    for path in images:
        result = model(str(path), verbose=False)[0]  # No prompts -> automatic mask generation.
        count = 0 if result.masks is None else len(result.masks)
        overlay = result.plot(labels=False, boxes=False)  # BGR image with colored masks.
        out_path = path.with_name(f"{path.stem}{SAM_SUFFIX}.png")
        cv2.imwrite(str(out_path), overlay)
        print(f"{path.name}: {count} masks -> {out_path.name}")

        if show:
            cv2.imshow(path.name, overlay)
            # Wait for a key, or for the window to be closed with its X button (which counts as "next").
            key = -1
            while key == -1 and cv2.getWindowProperty(path.name, cv2.WND_PROP_VISIBLE) >= 1:
                key = cv2.waitKey(100)
            if cv2.getWindowProperty(path.name, cv2.WND_PROP_VISIBLE) >= 1:
                cv2.destroyWindow(path.name)
            if key == 27:  # Esc: keep saving but stop opening windows.
                show = False
    cv2.destroyAllWindows()


# Only runs when this file is executed directly. Comment out the tests you don't want.
if __name__ == "__main__":
    sam_segmentation()
    # test_image_bit_depth()
    # input("Press enter to test camera")
    # test_camera()
    # input("Press enter to print zaber positions")
    # test_zaber_positions()
    # print("Press enter to test zaber movement")
    # test_zaber_movement()
    # input("Press enter to start autofocus test")
    # test_autofocus()
