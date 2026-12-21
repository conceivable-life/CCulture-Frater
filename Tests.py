"""
Tests each device on its own (the camera, the 3 Zaber motors), the specimen detection on folders
of images (test_detection, compare_resolutions, bin_dataset), and SAM segmentation.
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
from time import sleep, perf_counter
import json
import re

import cv2
import numpy as np

from SpecimenDetection import detect_specimen, draw_detection, to_full_res, FULL_RES, BINNED


CONFIG_PATH = Path(__file__).with_name("config.json")
IMAGES_DIR = Path(r"C:\Users\rober\Downloads\CultureImgs")
OOCYTES_DIR = Path(r"C:\Users\rober\Pictures\Oocytes")
SAM_SUFFIX = "_sam"  # Saved segmentations are named <image>_sam.png and skipped as inputs.

# Positions (mm) each motor moves to in test_zaber_movement. Edit these.
TARGET_X = 48
TARGET_Y = 17
TARGET_Z = 15

MOTOR_NAMES = ("zaber_x", "zaber_y", "zaber_z")

# Specimen detection tests (test_detection, compare_resolutions, bin_dataset)
TEST_FOLDER = Path(r"C:\Users\rober\Downloads\CultureImgs\Full ROI")
DISPLAY_SIZE = 775              # size of the cv2 window in test_detection
# AI dataset: full-resolution frames binned in software to look like camera-binned ones
DATASET_FULL_RES = Path(r"C:\Users\rober\Downloads\Culture\AI Dataset\FullRes")
DATASET_BINNED = Path(r"C:\Users\rober\Downloads\Culture\AI Dataset")
BINNING_FACTOR = 4              # 4512 x 4512 -> 1128 x 1128
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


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

def test_camera(seconds: float = 5, camera_name: str = "frontal_camera"):
    """Connects to one camera ("frontal_camera" or "backward_camera"), shows the stream for a few seconds, then stops it."""
    config = _load_config()
    camera = CameraAlvium(**config[camera_name])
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
    Opens the camera stream and looks for the specimen where the stage is now (SpecimenDetection,
    settings from Routine.py). If found, sets the ROI on it and autofocuses from
    current Z - distance to current Z + distance. Closes the stream at the end.
    """
    # Imported here so the other tests don't need the Routine / autofocus dependencies
    import Routine as R
    from AutofocusSystem import AutofocusSystem

    config = _load_config()
    camera = CameraAlvium(**config["frontal_camera"])
    controller, motors = _connect_zabers(config)
    z_motor = motors["zaber_z"]
    try:
        camera.show_stream()
        R._camera_full_fov(camera)
        sleep(R.SETTLE_TIME)

        confidence, roi, details = R._find_specimen(camera)
        if not details["passed"]:
            print(f"Specimen not found (confidence {confidence:.2f})")
            return
        print(f"Specimen found: confidence {confidence:.2f}, ROI {roi}")

        R._camera_on_specimen(camera, roi)     # binning 1 (R.SWEEP_BINNING) on the specimen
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
        R._camera_full_fov(camera)             # back to the binned full field of view
        camera.stop_stream()
        controller.close()
    print("Autofocus test done")

# Every camera feature that can limit which binning is allowed (missing ones are shown as n/a)
BINNING_FEATURES = ("BinningSelector", "BinningHorizontalMode", "BinningVerticalMode", "BinningHorizontal",
                    "BinningVertical", "DecimationHorizontal", "DecimationVertical", "Width", "Height", "OffsetX",
                    "OffsetY", "WidthMax", "HeightMax", "SensorWidth", "SensorHeight", "PixelFormat",
                    "AcquisitionFrameRateEnable", "AcquisitionFrameRate", "ExposureTime",
                    "DeviceLinkThroughputLimitMode", "DeviceLinkThroughputLimit")

def test_binning(camera_name: str = "frontal_camera"):
    """
    Finds out why the camera refuses binning 1 (error "1 is not within [2, 8]" when the routine sets the ROI).
    Puts the camera at binning 4, full FOV (as for detection), prints every feature that can limit the
    binning, then changes ONE thing at a time and prints the BinningHorizontal range after each: the change
    after which binning 1 is allowed is the cause. Ends with the routine's real switch, streaming and not.
    Copy the whole output.
    """
    import Routine as R
    from vmbpy import VmbSystem

    config = _load_config()
    camera = CameraAlvium(**config[camera_name])
    cam = camera._CameraAlvium__camera          # the vmbpy camera inside CameraAlvium

    def show_features():
        for name in BINNING_FEATURES:
            try:
                feat = cam.get_feature_by_name(name)
                value = feat.get()
            except Exception:
                print(f"  {name:<32}n/a")
                continue
            extra = ""
            try:
                extra = f"range {feat.get_range()}"
            except Exception:
                try:
                    extra = f"options {[str(e) for e in feat.get_available_entries()]}"
                except Exception:
                    pass
            try:
                extra += "" if feat.is_writeable() else "  (not writable now)"
            except Exception:
                pass
            print(f"  {name:<32}{str(value):<22}{extra}")

    def binning_range(after: str):
        try:
            low, high = cam.get_feature_by_name("BinningHorizontal").get_range()
            print(f"After {after}: BinningHorizontal range [{low}, {high}]"
                  + ("   <-- binning 1 allowed" if low <= 1 else ""))
        except Exception as e:
            print(f"After {after}: can't read the binning range ({e!r})")

    def try_change(after: str, change):
        try:
            change()
        except Exception as e:
            print(f"After {after}: the change itself failed ({e!r})")
            return
        binning_range(after)

    with VmbSystem.get_instance(), cam:
        print(f"\n=== {camera_name}: binning 4, full FOV (as for detection)")
        camera.set_binning_and_roi(R.DETECTION_BINNING, R.FULL_ROI)
        show_features()
        binning_range("the detection setup")

        print("\n=== One change at a time (they add up)")
        feature = cam.get_feature_by_name
        try_change("frame rate limit off (AcquisitionFrameRateEnable = False)",
                   lambda: feature("AcquisitionFrameRateEnable").set(False))
        try_change("throughput limit off", lambda: feature("DeviceLinkThroughputLimitMode").set("Off"))
        try_change("size 456 x 456", lambda: (feature("Width").set(456), feature("Height").set(456)))
        try_change("exposure 1000 us", lambda: feature("ExposureTime").set(1000.0))
        try:
            entries = [str(e) for e in feature("BinningSelector").get_available_entries()]
        except Exception:
            entries = []
        for entry in entries:
            try_change(f"BinningSelector = {entry}", lambda entry=entry: feature("BinningSelector").set(entry))
        for mode in ("Average", "Sum"):
            try_change(f"BinningHorizontalMode = {mode}", lambda mode=mode: feature("BinningHorizontalMode").set(mode))
        print("\nFeatures now:")
        show_features()

    # The routine's real switch, from a fresh camera (config.json settings), not streaming then streaming
    camera = CameraAlvium(**config[camera_name])
    roi = [R.ROI_SIZE + 6, R.ROI_SIZE + 6, 2032, 2032]
    for streaming in (False, True):
        print(f"\n=== Routine switch, {'streaming' if streaming else 'not streaming'}: binning 4 full FOV -> binning 1 ROI {roi}")
        try:
            if streaming:
                camera.start_streaming()
            print("  binning 4:", camera.set_binning_and_roi(R.DETECTION_BINNING, R.FULL_ROI))
            print("  binning 1:", camera.set_binning_and_roi(R.SWEEP_BINNING, roi), "<-- worked")
            print("  binning 4:", camera.set_binning_and_roi(R.DETECTION_BINNING, R.FULL_ROI))
        except Exception as e:
            print(f"  failed: {e!r}")
        finally:
            if streaming:
                camera.stop_stream()


# Multiple ROI test layouts, [[width, height, offset_x, offset_y], ...] in sensor pixels (4512 x 4512)
MULTI_ROI_LAYOUTS = {
    "side by side": [[456, 456, 1000, 2000], [456, 456, 3000, 2000]],
    "stacked":      [[456, 456, 2000, 800], [456, 456, 2000, 3000]],
    "diagonal":     [[456, 456, 800, 800], [456, 456, 3000, 3000]],
    "diagonal, different sizes": [[456, 456, 800, 800], [600, 304, 2800, 3200]],
}
MULTI_ROI_FEATURES = ("MultipleRegionEnable", "MultipleRegionArrangement", "SubRegionSelector", "SubRegionMode",
                      "SubRegionWidth", "SubRegionHeight", "SubRegionOffsetX", "SubRegionOffsetY",
                      "Width", "Height", "OffsetX", "OffsetY", "BinningHorizontal", "ReverseX", "ReverseY")
MULTI_ROI_MATCH = 10.0          # mean |difference| (8-bit levels) under which a split region matches its single-ROI shot

def test_multi_roi(camera_name: str = "frontal_camera", cycles: int = 20,
                   save_dir: Path = IMAGES_DIR / "MultiROI"):
    """
    Tests multiple ROI (set_multi_roi / split_frame / exit_multi_roi) on the real camera. Keep the scene still.
      1. Prints the camera's multi-ROI features (missing = this model has no multiple ROI, the test stops).
      2. For each layout in MULTI_ROI_LAYOUTS: shoots every region alone (single ROI, binning 1) as a reference,
         then all regions in multi-ROI, splits the merged frame and compares each piece with its reference.
         A small difference = split_frame cuts the right pixels. Frames are saved to save_dir.
      3. Switch reliability: `cycles` times binning 4 full FOV -> 2 ROIs -> 2 ROIs moved -> back, checking
         every frame's size.
      4. The same switch once while streaming.
    Copy the whole output.
    """
    import Routine as R
    from vmbpy import VmbSystem

    config = _load_config()
    camera = CameraAlvium(**config[camera_name])
    cam = camera._CameraAlvium__camera          # the vmbpy camera inside CameraAlvium
    save_dir.mkdir(parents=True, exist_ok=True)

    # 1. Features
    print(f"\n=== {camera_name}: multiple ROI features")
    with VmbSystem.get_instance(), cam:
        for name in MULTI_ROI_FEATURES:
            try:
                feat = cam.get_feature_by_name(name)
                value = feat.get()
            except Exception:
                print(f"  {name:<28}n/a")
                continue
            extra = type(feat).__name__
            try:
                extra += f"  range {feat.get_range()}  increment {feat.get_increment()}"
            except Exception:
                try:
                    extra += f"  options {[str(e) for e in feat.get_available_entries()]}"
                except Exception:
                    pass
            print(f"  {name:<28}{str(value):<16}{extra}")
        try:
            cam.get_feature_by_name("MultipleRegionEnable")
        except Exception:
            print("This camera has no multiple ROI: test stopped")
            return

    def merged_frame() -> np.ndarray:
        frame = camera.get_direct_frame()
        if camera.is_multi_roi and camera._multi_layout is not None:
            w, h, _ = camera._multi_layout
            if frame.shape[:2] != (h, w):
                raise AssertionError(f"frame {frame.shape[1]} x {frame.shape[0]}, expected {w} x {h}")
        return frame

    # 2. Layouts: split pieces against single-ROI references
    results = {}
    for label, regions in MULTI_ROI_LAYOUTS.items():
        print(f"\n=== Layout '{label}': {regions}")
        tag = label.replace(" ", "_").replace(",", "")
        try:
            camera.set_binning_and_roi(R.DETECTION_BINNING, R.FULL_ROI)
            references = []
            for i, region in enumerate(regions):
                took = camera.set_binning_and_roi(1, region)
                references.append(camera.get_direct_frame())
                print(f"  reference Region{i}: single ROI {took}, frame {references[-1].shape}")
                cv2.imwrite(str(save_dir / f"{tag}_reference{i}.png"), references[-1])

            camera.set_binning_and_roi(R.DETECTION_BINNING, R.FULL_ROI)
            start = perf_counter()
            taken = camera.set_multi_roi(regions)
            print(f"  set_multi_roi took {taken} in {perf_counter() - start:.2f} s, "
                  f"merged frame {camera.ROI[0]} x {camera.ROI[1]}")
            frame = camera.get_direct_frame()
            cv2.imwrite(str(save_dir / f"{tag}_merged.png"), frame)
            print(f"  merged frame {frame.shape}")
            if camera._multi_layout is None:
                print("  split_frame disabled: the camera's merged layout isn't what it assumes. Look at the "
                      "saved merged frame against the references")
                results[label] = "layout mismatch"
                continue
            pieces = camera.split_frame(frame)
            ok = True
            for i, (piece, ref) in enumerate(zip(pieces, references)):
                cv2.imwrite(str(save_dir / f"{tag}_split{i}.png"), piece)
                if piece.shape != ref.shape:
                    print(f"  Region{i}: piece {piece.shape} vs reference {ref.shape}  <-- size differs")
                    ok = False
                    continue
                diff = float(np.mean(np.abs(piece.astype(np.int16) - ref.astype(np.int16))))
                # Baseline: the same piece against the other references of its size (should be far larger)
                others = [float(np.mean(np.abs(piece.astype(np.int16) - o.astype(np.int16))))
                          for j, o in enumerate(references) if j != i and o.shape == piece.shape]
                match = diff < MULTI_ROI_MATCH
                ok &= match
                print(f"  Region{i}: |split - reference| = {diff:.1f}"
                      + (f"  (vs other regions {', '.join(f'{o:.1f}' for o in others)})" if others else "")
                      + ("  match" if match else "  <-- NO MATCH"))
            results[label] = "ok" if ok else "pieces don't match"
        except Exception as e:
            print(f"  failed: {e!r}")
            results[label] = f"error {e!r}"
        finally:
            try:
                camera.exit_multi_roi()
            except Exception as e:
                print(f"  exit_multi_roi failed: {e!r}")

    # 3. Switch reliability: binning 4 full FOV -> 2 ROIs -> 2 ROIs moved -> back, `cycles` times
    print(f"\n=== {cycles} switch cycles: binning 4 full FOV -> diagonal -> side by side -> exit")
    camera.set_binning_and_roi(R.DETECTION_BINNING, R.FULL_ROI)
    full_shape = camera.get_direct_frame().shape
    failures, times = 0, []
    for cycle in range(cycles):
        try:
            start = perf_counter()
            camera.set_multi_roi(MULTI_ROI_LAYOUTS["diagonal"])
            merged_frame()
            camera.set_multi_roi(MULTI_ROI_LAYOUTS["side by side"])
            camera.split_frame(merged_frame())
            camera.exit_multi_roi()
            back = camera.get_direct_frame().shape
            times.append(perf_counter() - start)
            if back != full_shape:
                raise AssertionError(f"back to {back}, expected {full_shape}")
        except Exception as e:
            failures += 1
            print(f"  cycle {cycle}: failed {e!r}")
            try:
                camera.set_binning_and_roi(R.DETECTION_BINNING, R.FULL_ROI)
            except Exception as e2:
                print(f"  cycle {cycle}: recovery failed {e2!r}, test stopped")
                break
    if times:
        print(f"  {cycles - failures}/{cycles} cycles ok, {np.mean(times):.2f} s per cycle "
              f"(max {max(times):.2f} s)")
    results["switch cycles"] = f"{failures} failed of {cycles}"

    # 4. The same switch while streaming
    print("\n=== Streaming: binning 4 full FOV -> diagonal -> moved -> exit")
    try:
        camera.start_streaming()
        sleep(1)
        print("  full FOV frame", camera.get_display_frame(blocking=True, timeout=2).shape)
        for label in ("diagonal", "diagonal, different sizes"):
            camera.set_multi_roi(MULTI_ROI_LAYOUTS[label])
            frame = camera.get_display_frame(blocking=True, timeout=2)
            print(f"  {label}: frame {None if frame is None else frame.shape}, pieces "
                  f"{[p.shape for p in camera.split_frame(frame)]}")
        camera.exit_multi_roi()
        sleep(0.5)
        print("  back:", camera.get_display_frame(blocking=True, timeout=2).shape)
        results["streaming"] = "ok"
    except Exception as e:
        print(f"  failed: {e!r}")
        results["streaming"] = f"error {e!r}"
    finally:
        camera.stop_stream()
        try:
            camera.exit_multi_roi()
        except Exception:
            pass

    print("\n=== Summary")
    for label, result in results.items():
        print(f"  {label:<28}{result}")
    print(f"Frames saved in {save_dir}")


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
    return
    from ultralytics import SAM     # only here: ultralytics is in sam2_env, not in cculture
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

# =====================================================================================
# Specimen detection: the routine's method (SpecimenDetection.py) on folders of images.
# To test a method of SpecimenDetTestMethods.py, change the import at the top of this file.
# =====================================================================================

def _natural_key(p: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]

def _image_paths(folder: Path) -> list:
    paths = sorted([p for p in Path(folder).iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES], key=_natural_key)
    if not paths:
        raise FileNotFoundError(f"No images found in {folder}")
    return paths

def test_detection(path: Path = TEST_FOLDER, save_dir: str = None):
    """
    Runs detect_specimen on every image of the folder (full-res or binned), ONE image at a
    time, and shows each result. Any key = next image, Esc or q = quit. If save_dir is
    given, the annotated images are saved there instead of shown.
    """
    paths = _image_paths(path)
    if save_dir is not None:
        Path(save_dir).mkdir(parents=True, exist_ok=True)

    for p in paths:
        image = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        steps = {}
        start = perf_counter()
        box, center, confidence = detect_specimen(image, steps)[0]
        elapsed = (perf_counter() - start) * 1000
        cfg = steps["settings"]
        found = confidence >= cfg.confidence_thresh
        print(f"{p.name} [{cfg.name}]: center {center}, box {box}, confidence {confidence:.1f} "
              f"(runner-up {steps['runner_up']:.1f}), {elapsed:.0f} ms"
              f"{'' if found else '  -> NOT FOUND'}")

        if save_dir is not None:
            preview = draw_detection(image, box, center, confidence, p.stem, size=1500, steps=steps)
            cv2.imwrite(str(Path(save_dir) / f"{p.stem}_specimen.jpg"), preview)
            continue
        cv2.imshow("Specimen detection",
                   draw_detection(image, box, center, confidence, p.stem, size=DISPLAY_SIZE, steps=steps))
        if cv2.waitKey(0) & 0xFF in (27, ord("q")):
            break
    cv2.destroyAllWindows()

def compare_resolutions(full_res_dir: Path = DATASET_FULL_RES, binned_dir: Path = DATASET_BINNED,
                        save_dir: str = None, ground_truth: dict = None, repeats: int = 3):
    """
    Runs the detection on the same frames at full resolution (FULL_RES settings) and binned
    (BINNED settings); images are paired by file name. Everything is reported in sensor
    pixels. Per image: both centers, how far apart they are, confidence, margin
    (confidence / best rejected candidate: how close a distractor came) and time (best of
    `repeats` runs, detection only, not counting reading the file).
    ground_truth: optional {file stem: (x, y) sensor px} -> also the error of each.
    save_dir: saves a zoom of both detections side by side for every image.
    Returns the list of per-image result dicts.
    """
    binned_by_stem = {p.stem: p for p in _image_paths(binned_dir)}
    pairs = [(p, binned_by_stem[p.stem]) for p in _image_paths(full_res_dir) if p.stem in binned_by_stem]
    if not pairs:
        raise FileNotFoundError(f"No file names in common between {full_res_dir} and {binned_dir}")
    if save_dir is not None:
        Path(save_dir).mkdir(parents=True, exist_ok=True)

    def run(image, cfg):
        times = []
        for _ in range(max(1, repeats)):
            steps = {}
            t = perf_counter()
            box, center, conf = detect_specimen(image, steps, cfg)[0]
            times.append((perf_counter() - t) * 1000)
        found = conf >= cfg.confidence_thresh
        margin = conf / max(steps["runner_up"], 1e-6)
        if cfg.binning != 1:
            box, center = to_full_res(box, center, cfg)
        return dict(box=box, center=center, conf=conf, found=found, margin=margin,
                    ms=min(times), steps=steps)

    rows = []
    print(f"{'image':28s} | {'full res 4512':^34s} | {'binned 1128':^34s} | apart")
    print(f"{'':28s} | {'center':>12s} {'conf':>5s} {'margin':>6s} {'ms':>5s} {'err':>3s}"
          f" | {'center':>12s} {'conf':>5s} {'margin':>6s} {'ms':>5s} {'err':>3s} |   px")
    for full_path, binned_path in pairs:
        full = cv2.imread(str(full_path), cv2.IMREAD_GRAYSCALE)
        binned = cv2.imread(str(binned_path), cv2.IMREAD_GRAYSCALE)
        a, b = run(full, FULL_RES), run(binned, BINNED)
        gt = (ground_truth or {}).get(full_path.stem)
        for r in (a, b):
            r["err"] = float(np.hypot(r["center"][0] - gt[0], r["center"][1] - gt[1])) if gt else None
        apart = float(np.hypot(a["center"][0] - b["center"][0], a["center"][1] - b["center"][1]))
        rows.append(dict(image=full_path.stem, full_res=a, binned=b, apart=apart))

        def cols(r):
            err = f"{r['err']:3.0f}" if r["err"] is not None else "  -"
            flag = "" if r["found"] else "!"
            return (f"{str(r['center']):>12s} {r['conf']:5.1f}{flag:1s}{r['margin']:5.1f}x "
                    f"{r['ms']:5.0f} {err}")
        print(f"{full_path.stem:28s} | {cols(a)} | {cols(b)} | {apart:4.0f}")

        if save_dir is not None:
            tiles = []
            for image, r, cfg in ((full, a, FULL_RES), (binned, b, BINNED)):
                bx, ce = r["box"], r["center"]
                if cfg.binning != 1:                  # draw in the binned frame's own pixels
                    bx = tuple(int(round(v / cfg.binning)) for v in bx)
                    ce = tuple(int(round((v + 0.5) / cfg.binning - 0.5)) for v in ce)
                annotated = draw_detection(image, bx, ce, r["conf"], cfg.name, steps=r["steps"])
                half = int(450 / cfg.binning)         # 900 sensor px wide zoom
                x0 = int(np.clip(ce[0] - half, 0, image.shape[1] - 2 * half))
                y0 = int(np.clip(ce[1] - half, 0, image.shape[0] - 2 * half))
                crop = annotated[y0:y0 + 2 * half, x0:x0 + 2 * half]
                crop = cv2.resize(crop, (600, 600), interpolation=cv2.INTER_AREA)
                cv2.putText(crop, f"{cfg.name}  conf {r['conf']:.1f}  margin {r['margin']:.1f}x",
                            (8, 590), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                tiles.append(crop)
            cv2.imwrite(str(Path(save_dir) / f"{full_path.stem}_compare.jpg"), np.hstack(tiles))

    # Summary
    print()
    for key, cfg in (("full_res", FULL_RES), ("binned", BINNED)):
        res = [r[key] for r in rows]
        line = (f"{cfg.name:14s}: found {sum(r['found'] for r in res)}/{len(res)}, "
                f"lowest confidence {min(r['conf'] for r in res):.1f} (threshold {cfg.confidence_thresh}), "
                f"lowest margin {min(r['margin'] for r in res):.1f}x, "
                f"median time {np.median([r['ms'] for r in res]):.0f} ms")
        errs = [r["err"] for r in res if r["err"] is not None]
        if errs:
            line += f", center error median {np.median(errs):.0f} px / max {max(errs):.0f} px"
        print(line)
    print(f"centers apart: median {np.median([r['apart'] for r in rows]):.0f} px, "
          f"max {max(r['apart'] for r in rows):.0f} px (sensor px)")
    return rows


def bin_image(image: np.ndarray, factor: int = BINNING_FACTOR) -> np.ndarray:
    """
    Same as the camera's binning in AVERAGE mode: every factor x factor block of pixels
    becomes their mean. Rows / columns that don't fill a whole block are dropped (the camera
    does the same). Color images are converted to gray first (the camera is monochrome).
    """
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = (image.shape[0] // factor) * factor, (image.shape[1] // factor) * factor
    blocks = image[:h, :w].reshape(h // factor, factor, w // factor, factor)
    binned = blocks.mean(axis=(1, 3), dtype=np.float64)
    if np.issubdtype(image.dtype, np.integer):
        binned = np.clip(np.rint(binned), np.iinfo(image.dtype).min, np.iinfo(image.dtype).max)
    return binned.astype(image.dtype)

def bin_dataset(src_dir: Path = DATASET_FULL_RES, dst_dir: Path = DATASET_BINNED,
                factor: int = BINNING_FACTOR):
    """
    Bins every image of src_dir (see bin_image) and saves it in dst_dir as PNG with the same
    name, so full-resolution frames look like frames taken with the camera's binning set to
    factor (4512 x 4512 -> 1128 x 1128 for factor 4). Existing files in dst_dir with the
    same name are overwritten; src_dir is never modified.
    """
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    paths = _image_paths(src_dir)
    if dst_dir.resolve() == src_dir.resolve():
        raise ValueError("dst_dir must be different from src_dir (the originals would be overwritten)")
    dst_dir.mkdir(parents=True, exist_ok=True)

    for p in paths:
        image = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if image is None:
            print(f"{p.name}: could not be read, skipped")
            continue
        binned = bin_image(image, factor)
        out = dst_dir / f"{p.stem}.png"
        if not cv2.imwrite(str(out), binned):
            raise IOError(f"Could not write {out}")
        print(f"{p.name}: {image.shape[1]}x{image.shape[0]} -> {binned.shape[1]}x{binned.shape[0]}  {out}")
    print(f"{len(paths)} images binned {factor}x{factor} into {dst_dir}")


if __name__ == "__main__":
    test_multi_roi()
    # test_multi_roi()
    # test_binning()
    # test_detection()
    # bin_dataset()
    # compare_resolutions()
    # test_image_bit_depth()
    # input("Press enter to test camera")
    # test_camera()
    # input("Press enter to print zaber positions")
    # test_zaber_positions()
    # print("Press enter to test zaber movement")
    # test_zaber_movement()
    # input("Press enter to start autofocus test")
    # test_autofocus()
