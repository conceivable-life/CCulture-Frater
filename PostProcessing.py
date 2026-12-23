"""
Does a 12-bit image give anything over an 8-bit one after post-processing?

Takes the aligned 8-bit and 12-bit images of the same oocyte (made by Oocyte8b12b.align_oocytes) and
applies the exact same operations to both: contrast stretch, CLAHE, denoise + stretch, unsharp mask,
gradients / focus metrics. A third image, "simulated 8-bit" (the 12-bit frame cut to 8 bits, 12-bit >> 4),
gets them too: it has the same exposure, focus and noise as the 12-bit frame, so any difference between
those two comes from the bit depth alone. The real 8-bit frame is a different shot, so its differences
also include different noise and a slightly different focal plane.

Saves a comparison figure per operation in Processing Comparison/ and prints the numbers.

Run it with the cculture conda env:
    python BitDepthProcessing.py
"""
import shutil
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from Oocyte8b12b import read_image, write_image


IMAGES_DIR = Path(r"C:\Users\rober\Downloads\CultureImgs\BitDepthTest")
ALIGNED_DIR = IMAGES_DIR / "Aligned"
OUTPUT_DIR = IMAGES_DIR / "Processing Comparison"

# Regions in the aligned images, (x0, y0, x1, y1) in pixels
BACKGROUND_BOX = (10, 10, 110, 110)     # empty medium, top left: noise is measured here
CYTOPLASM_BOX = (200, 230, 310, 350)    # inside the oocyte
ZOOM_BOX = (95, 170, 235, 310)          # left edge of the oocyte (zona + cytoplasm), shown enlarged

# Operation settings (same for every image)
CLAHE_CLIP_LIMIT = 3.0
CLAHE_TILES = (8, 8)
DENOISE_SIGMA = 2.0                     # px, Gaussian blur before the stretch
UNSHARP_SIGMA = 2.0
UNSHARP_AMOUNT = 3.0
BACKGROUND_STRETCH_SIGMAS = 4           # background stretch window: background mean +- this many noise std


# ---------- inputs: every image as float in 8-bit units (0-255), so they're directly comparable ----------

def load_images() -> dict[str, np.ndarray]:
    """Real 8-bit, simulated 8-bit (12-bit >> 4) and real 12-bit, all as float in 8-bit units."""
    path_8 = next(ALIGNED_DIR.glob("*8bit*.png"))
    path_12 = next(ALIGNED_DIR.glob("*12bit*.png"))
    image_8 = read_image(path_8)
    stored_12 = read_image(path_12)
    if image_8.dtype != np.uint8 or stored_12.dtype != np.uint16:
        raise ValueError(f"Expected uint8 and uint16, got {image_8.dtype} and {stored_12.dtype}")
    value_12 = stored_12 >> 4                    # saved x16 (SCALE_TO_16_BIT), >> 4 gives the 0-4095 value back
    return {
        "Real 8-bit": image_8.astype(np.float64),
        "Simulated 8-bit": (value_12 >> 4).astype(np.float64),   # what Mono8 would have given for this frame
        "Real 12-bit": value_12.astype(np.float64) / 16,         # 0-255 with 1/16 steps
    }

def _box(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    return image[y0:y1, x0:x1]

def _plane_residual(patch: np.ndarray) -> np.ndarray:
    """Patch minus its best-fit plane, so slow illumination gradients don't count as noise."""
    yy, xx = np.mgrid[:patch.shape[0], :patch.shape[1]]
    a = np.c_[yy.ravel(), xx.ravel(), np.ones(patch.size)]
    coefficients = np.linalg.lstsq(a, patch.ravel(), rcond=None)[0]
    return patch - (a @ coefficients).reshape(patch.shape)

def noise_std(image: np.ndarray) -> float:
    return float(_plane_residual(_box(image, BACKGROUND_BOX)).std())


# ---------- operations: all take and give float images; the same parameters for every input ----------

def stretch(image: np.ndarray, low: float, high: float) -> np.ndarray:
    """Linear contrast stretch: low -> 0, high -> 255, clipped."""
    return np.clip((image - low) / (high - low) * 255, 0, 255)

def clahe(image: np.ndarray) -> np.ndarray:
    """
    CLAHE in 16 bits for every input (x256: 8-bit values become exact multiples of 256), so it is the same
    OpenCV call on the same type; only the input's precision differs.

    The clip limit is set per 8-bit gray level, as in ordinary 8-bit CLAHE (CLAHE_CLIP_LIMIT x average count
    of a 256-bin histogram). OpenCV clips each of its 65536 bins instead: an 8-bit input puts each gray level
    in 1 bin, a 12-bit one spreads it over 16, a smooth (denoised) one over up to 256. So the per-bin clip is
    divided by the bins a gray level uses here; with OpenCV's own clipLimit the 12-bit image would be clipped
    16x less, i.e. get a much stronger CLAHE, and the comparison wouldn't be the same change.
    """
    as_16 = np.clip(np.round(image * 256), 0, 65535).astype(np.uint16)
    levels = np.unique(as_16)
    min_step = int(np.diff(levels).min()) if len(levels) > 1 else 256
    bins_per_gray_level = 256 // min(max(min_step, 1), 256)   # 1 for 8-bit, 16 for 12-bit, up to 256

    # OpenCV pads the image to a multiple of the tiles; per-bin clip = int(clipLimit * tile area / 65536)
    rows, cols = as_16.shape
    tiles_x, tiles_y = CLAHE_TILES
    tile_area = -(-rows // tiles_y) * -(-cols // tiles_x)
    # Pixels allowed per gray level, rounded to a multiple of 16 so it splits evenly over a 12-bit level's 16 bins
    # (OpenCV's per-bin clip is a whole number); the same for every input
    clip_per_gray_level = max(round(CLAHE_CLIP_LIMIT * tile_area / 256 / 16), 1) * 16
    per_bin_clip = max(clip_per_gray_level // bins_per_gray_level, 1)
    opencv_clip_limit = (per_bin_clip + 0.5) * 65536 / tile_area  # +0.5 so int() lands on per_bin_clip

    out = cv2.createCLAHE(clipLimit=opencv_clip_limit, tileGridSize=CLAHE_TILES).apply(as_16)
    return out.astype(np.float64) / 256

def denoise(image: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), DENOISE_SIGMA)

def unsharp(image: np.ndarray) -> np.ndarray:
    return image + UNSHARP_AMOUNT * (image - cv2.GaussianBlur(image, (0, 0), UNSHARP_SIGMA))

def gradient_magnitude(image: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    return np.hypot(gx, gy)

def focus_metrics(image: np.ndarray) -> tuple[float, float]:
    """Laplacian variance and Tenengrad (mean squared Sobel), on the oocyte."""
    region = _box(image, (ZOOM_BOX[0], ZOOM_BOX[1], CYTOPLASM_BOX[2], CYTOPLASM_BOX[3]))
    return float(cv2.Laplacian(region, cv2.CV_64F).var()), float((gradient_magnitude(region) ** 2).mean())


# ---------- measurements on an output ----------

def distinct_levels(image: np.ndarray, box) -> int:
    """How many different values the output has in a region (more = smoother tones, less posterization)."""
    return len(np.unique(np.round(_box(image, box), 6)))

def empty_bin_fraction(image: np.ndarray, box) -> float:
    """
    Share of empty bins in a 256-bin histogram between the region's 1st and 99th percentile: an 8-bit input
    stretched a lot leaves gaps (only some output levels are reachable), which shows as banding.
    """
    values = _box(image, box).ravel()
    low, high = np.percentile(values, (1, 99))
    counts, _ = np.histogram(values, bins=256, range=(low, high))
    return float((counts == 0).mean())

def rms(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


# ---------- figures ----------

def save_figure(title: str, outputs: dict[str, np.ndarray], box, file_name: str, scale=(0, 255)) -> None:
    """Full image, zoom on the oocyte edge, and histogram of the measured region, for each input."""
    fig, axes = plt.subplots(3, len(outputs), figsize=(5 * len(outputs), 14))
    for column, (name, image) in enumerate(outputs.items()):
        shown = np.clip(image, *scale)
        axes[0, column].imshow(shown, cmap="gray", vmin=scale[0], vmax=scale[1])
        axes[0, column].set_title(name)
        x0, y0, x1, y1 = ZOOM_BOX
        axes[0, column].add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, color="yellow"))
        bx0, by0, bx1, by1 = box
        axes[0, column].add_patch(plt.Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, color="cyan"))
        axes[1, column].imshow(_box(shown, ZOOM_BOX), cmap="gray", vmin=scale[0], vmax=scale[1],
                               interpolation="nearest")
        axes[1, column].set_title("Zoom (yellow box)")
        values = _box(image, box).ravel()
        low, high = np.percentile(values, (1, 99))
        axes[2, column].hist(values, bins=256, range=(low, high), color="gray")
        axes[2, column].set_title(f"Histogram of cyan box: {distinct_levels(image, box)} levels, "
                                  f"{empty_bin_fraction(image, box):.0%} empty bins", fontsize=9)
        for ax in axes[:2, column]:
            ax.axis("off")
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / file_name, dpi=110)
    plt.close(fig)


# ---------- the comparison ----------

def compare_bit_depths() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    inputs = load_images()
    real_12 = inputs["Real 12-bit"]

    print("Background noise (std, in 8-bit gray levels):")
    for name, image in inputs.items():
        print(f"  {name:<16} {noise_std(image):.2f}")
    print(f"  8-bit rounding alone adds {1 / np.sqrt(12):.2f} (std of a uniform 1-level step), which raises "
          f"a {noise_std(real_12):.2f} noise to {np.hypot(noise_std(real_12), 1 / np.sqrt(12)):.2f}\n")

    # Same windows for every input, taken from the real 12-bit image
    background = _box(real_12, BACKGROUND_BOX)
    background_window = (background.mean() - BACKGROUND_STRETCH_SIGMAS * noise_std(real_12),
                         background.mean() + BACKGROUND_STRETCH_SIGMAS * noise_std(real_12))
    cytoplasm_window = tuple(np.percentile(_box(real_12, CYTOPLASM_BOX), (1, 99)))

    operations = [
        ("Contrast stretch on the cytoplasm range", "1_stretch_cytoplasm.png", CYTOPLASM_BOX,
         lambda im: stretch(im, *cytoplasm_window)),
        (f"Extreme stretch on the background (mean +- {BACKGROUND_STRETCH_SIGMAS} noise std)",
         "2_stretch_background.png", BACKGROUND_BOX, lambda im: stretch(im, *background_window)),
        (f"CLAHE (clip {CLAHE_CLIP_LIMIT}, tiles {CLAHE_TILES})", "3_clahe.png", CYTOPLASM_BOX, clahe),
        (f"Gaussian denoise (sigma {DENOISE_SIGMA}) + extreme background stretch", "4_denoise_stretch.png",
         BACKGROUND_BOX, lambda im: stretch(denoise(im), *background_window)),
        (f"Gaussian denoise (sigma {DENOISE_SIGMA}) + CLAHE", "5_denoise_clahe.png", CYTOPLASM_BOX,
         lambda im: clahe(denoise(im))),
        (f"Unsharp mask (sigma {UNSHARP_SIGMA}, amount {UNSHARP_AMOUNT}) + cytoplasm stretch", "6_unsharp.png",
         CYTOPLASM_BOX, lambda im: stretch(unsharp(im), *cytoplasm_window)),
    ]

    header = f"{'':<16}{'levels':>8}{'empty bins':>12}{'out noise':>11}{'RMS vs 12-bit':>15}"
    for title, file_name, box, operation in operations:
        outputs = {name: operation(image) for name, image in inputs.items()}
        save_figure(title, outputs, box, file_name)
        print(f"{title}  -> {file_name}")
        print(header)
        for name, out in outputs.items():
            difference = "-" if name == "Real 12-bit" else f"{rms(out, outputs['Real 12-bit']):.2f}"
            print(f"  {name:<14}{distinct_levels(out, box):>8}{empty_bin_fraction(out, box):>12.0%}"
                  f"{noise_std(out):>11.2f}{difference:>15}")
        print()

    # Gradients and focus metrics (used by the autofocus / focus filtering)
    gradients = {name: gradient_magnitude(image) for name, image in inputs.items()}
    save_figure("Sobel gradient magnitude", gradients, CYTOPLASM_BOX, "7_gradient.png",
                scale=(0, np.percentile(gradients["Real 12-bit"], 99.5)))
    print("Focus metrics on the oocyte (Laplacian variance, Tenengrad):")
    for name, image in inputs.items():
        laplacian, tenengrad = focus_metrics(image)
        print(f"  {name:<16} {laplacian:>9.1f} {tenengrad:>11.1f}")
    print(f"\nFigures saved to {OUTPUT_DIR}")


# ---------- dataset for the AI team: every image at 1128 x 1128 ----------

FULL_RES_SIZE = 4512
BINNED_SIZE = 1128
FULL_RES_FOLDER_NAME = "FullResImg"
IMAGE_EXTENSIONS = {".png", ".tif", ".tiff", ".bmp", ".jpg", ".jpeg"}

def convert_to_1128(folder: str | Path) -> None:
    """
    Makes every image in a folder 1128 x 1128 for the AI dataset.

    A 4512 x 4512 (full resolution) image is binned 4 x 4 (each output pixel is the mean of a 4 x 4 block,
    INTER_AREA, same bit depth and channels as the input) and saved under its own name in the folder. The
    full-resolution original is moved to <folder>/FullResImg. 1128 x 1128 images are left as they are; any
    other size is reported and left alone.
    """
    folder = Path(folder)
    full_res_dir = folder / FULL_RES_FOLDER_NAME
    image_paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)

    already_binned, full_res, other_size = [], [], []
    for path in image_paths:
        # IMREAD_UNCHANGED keeps the bit depth (uint8 / uint16) and channels; np.fromfile handles accents
        image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None:
            print(f"  Can't read {path.name}, skipped")
            continue
        height, width = image.shape[:2]
        if (height, width) == (BINNED_SIZE, BINNED_SIZE):
            already_binned.append(path)
        elif (height, width) == (FULL_RES_SIZE, FULL_RES_SIZE):
            binned = cv2.resize(image, (BINNED_SIZE, BINNED_SIZE), interpolation=cv2.INTER_AREA)
            # Saved under a temporary name first, so the original is never lost if something fails midway
            temp_path = path.with_name(f"{path.stem}.binning_tmp{path.suffix}")
            write_image(temp_path, binned)
            full_res.append((path, temp_path))
        else:
            other_size.append((path, width, height))

    # At the end: move the full-resolution originals to FullResImg, and put the binned images in their place
    if full_res:
        full_res_dir.mkdir(exist_ok=True)
    for path, temp_path in full_res:
        destination = full_res_dir / path.name
        if destination.exists():
            raise FileExistsError(f"{destination} already exists, not overwriting it")
        path.rename(destination)
        temp_path.rename(path)

    print(f"{folder}:")
    print(f"  {len(already_binned)} already {BINNED_SIZE} x {BINNED_SIZE}")
    print(f"  {len(full_res)} binned from {FULL_RES_SIZE} x {FULL_RES_SIZE} (originals moved to {full_res_dir})")
    for path, width, height in other_size:
        print(f"  Other size, left as is: {path.name} ({width} x {height})")


# ---------- focus sweeps: every run's well files in one folder ----------

FLATTENED_FOLDER_NAME = "All Runs"

def flatten_focus_sweeps(root: str | Path) -> None:
    """
    Copies every file of <root>/Run_<timestamp>/Well <n>/ into <root>/All Runs/, named
    <timestamp>_Well<n>_<file name>, e.g. Run_20261209_164610/Well 1/focus_curve.png ->
    All Runs/20261209_164610_Well1_focus_curve.png. The original folders are left as they are.
    """
    root = Path(root)
    output_dir = root / FLATTENED_FOLDER_NAME
    output_dir.mkdir(exist_ok=True)

    copied = 0
    for run_dir in sorted(root.glob("Run_*")):
        if not run_dir.is_dir():
            continue
        timestamp = run_dir.name.removeprefix("Run_")
        for well_dir in sorted(run_dir.glob("Well *")):
            if not well_dir.is_dir():
                continue
            well = well_dir.name.replace(" ", "")          # "Well 1" -> "Well1"
            for file in sorted(well_dir.iterdir()):
                if not file.is_file():
                    continue
                destination = output_dir / f"{timestamp}_{well}_{file.name}"
                if destination.exists():
                    raise FileExistsError(f"{destination} already exists, not overwriting it")
                shutil.copy2(file, destination)
                copied += 1
    print(f"Copied {copied} files to {output_dir}")


# ---------- focus sweeps: does the oocyte fall in the acceleration or the constant-velocity part? ----------

MOTION_VELOCITY = 0.35          # mm/s, sweep velocity
MOTION_ACCELERATION = 5.0       # mm/s^2, sweep acceleration (and deceleration)
MOTION_DISTANCE = 0.30          # mm, whole sweep (base focus + 0.15 to base focus - 0.15)
MOTION_ANALYSIS_DIR_NAME = "Motion Phase Analysis"

def _motion_profile(velocity: float = MOTION_VELOCITY, acceleration: float = MOTION_ACCELERATION,
                    distance: float = MOTION_DISTANCE) -> dict:
    """Times (s) and distances (um) where the trapezoidal (or triangular) move changes phase."""
    accel_time = velocity / acceleration
    accel_distance = 0.5 * acceleration * accel_time ** 2
    if 2 * accel_distance > distance:                    # triangular: never reaches the velocity
        accel_time = (distance / acceleration) ** 0.5
        accel_distance = distance / 2
        velocity = acceleration * accel_time
    cruise_time = (distance - 2 * accel_distance) / velocity
    return {
        "velocity": velocity, "acceleration": acceleration, "distance_um": distance * 1000,
        "accel_time": accel_time, "cruise_time": cruise_time, "total_time": 2 * accel_time + cruise_time,
        "accel_end_um": accel_distance * 1000,                    # acceleration: 0 -> here
        "decel_start_um": (distance - accel_distance) * 1000,     # deceleration: here -> distance
    }

def _phase_at(travelled_um: float, profile: dict) -> str:
    if travelled_um < profile["accel_end_um"]:
        return "acceleration"
    if travelled_um > profile["decel_start_um"]:
        return "deceleration"
    return "constant velocity"

def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))

def analyze_sweep_motion(folder: str | Path) -> list[dict]:
    """
    For every <timestamp>_Well<n>_frames.csv in a folder (made by flatten_focus_sweeps):

    1. Finds the oocyte with the routine's own Step 4 and 5 (Routine._filter_and_pick_slices): the focus
       range from FocusSeeker.find_moving_focus_range with Routine.SLOPE_FRACTION, and the
       Routine.NUMBER_OF_SLICES slices evenly spaced in Z inside it. The kept range is the oocyte, its middle
       the oocyte's center. The scores are the ones in the CSV (what the routine computed from the images).
    2. Places it on the motion profile of the sweep (MOTION_VELOCITY, MOTION_ACCELERATION, MOTION_DISTANCE):
       how much of the oocyte, and which slices, were taken while accelerating, at constant velocity or
       decelerating, and in which phase the center is. Distances are counted along the sweep from where
       it starts, from each frame's time (time_s is measured from the move command, as in Routine).

    Saves, in <folder>/Motion Phase Analysis: motion_phase_summary.csv, overview.png (every oocyte on the
    motion profile), focus_curves.png (each well's focus curve with the phases) and prints a table.
    """
    import csv
    import Routine
    from FocusSeeker import find_moving_focus_range
    from Utils import position_at_time

    folder = Path(folder)
    out_dir = folder / MOTION_ANALYSIS_DIR_NAME
    out_dir.mkdir(exist_ok=True)
    profile = _motion_profile()
    distance_mm = profile["distance_um"] / 1000

    results = []
    for csv_path in sorted(folder.glob("*_frames.csv")):
        with open(csv_path, newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        times = np.array([float(r["time_s"]) for r in rows])
        z = np.array([float(r["z_mm"]) for r in rows])
        scores = np.array([float(r["focus_score"]) for r in rows])
        csv_kept = np.array([int(r["kept"]) for r in rows])
        csv_slices = np.array([int(r["slice"]) for r in rows])

        # Step 4 and 5, exactly as in Routine._filter_and_pick_slices
        found = find_moving_focus_range(scores, Routine.SLOPE_FRACTION)
        start, end = found["start"], found["end"]
        slices = [start + i for i in Routine._evenly_spaced_in_z(z[start:end + 1], Routine.NUMBER_OF_SLICES)]
        kept = np.zeros(len(rows), int)
        kept[start:end + 1] = 1
        same_as_routine = bool((kept == csv_kept).all() and set(slices) == set(np.flatnonzero(csv_slices)))

        # Distance travelled along the sweep (um) at each frame, from its time
        travelled = np.array([position_at_time(t, 0, distance_mm, MOTION_VELOCITY, MOTION_ACCELERATION)
                              for t in times]) * 1000
        cell_from, cell_to = travelled[start], travelled[end]
        center = (cell_from + cell_to) / 2
        cell_length = cell_to - cell_from
        in_accel = _overlap(cell_from, cell_to, 0, profile["accel_end_um"])
        in_decel = _overlap(cell_from, cell_to, profile["decel_start_um"], profile["distance_um"])
        slice_phases = [_phase_at(travelled[i], profile) for i in slices]

        name = csv_path.name.removesuffix("_frames.csv")
        result = {
            "name": name, "frames": len(rows), "same_as_routine_csv": same_as_routine,
            "kept_first": start + 1, "kept_last": end + 1,
            "z_from_mm": z[start], "z_to_mm": z[end],
            "cell_from_um": cell_from, "cell_to_um": cell_to, "cell_length_um": cell_length,
            "center_um": center, "center_z_mm": (z[start] + z[end]) / 2,
            "base_focus_z_mm": (z.max() + z.min()) / 2,      # the sweep is base focus +- half its length
            # + = oocyte center above the base focus (higher Z), - = below it
            "center_offset_um": ((z[start] + z[end]) / 2 - (z.max() + z.min()) / 2) * 1000,
            "center_phase": _phase_at(center, profile),
            "sharpest_um": travelled[int(np.argmax(scores))],
            "cell_in_accel_um": in_accel, "cell_in_decel_um": in_decel,
            "cell_in_constant_um": cell_length - in_accel - in_decel,
            "cell_in_accel_pct": 100 * in_accel / cell_length if cell_length else 0,
            "cell_in_decel_pct": 100 * in_decel / cell_length if cell_length else 0,
            "margin_to_accel_um": cell_from - profile["accel_end_um"],     # < 0: overlaps the acceleration
            "margin_to_decel_um": profile["decel_start_um"] - cell_to,     # < 0: overlaps the deceleration
            "slices": len(slices),
            "slices_in_accel": slice_phases.count("acceleration"),
            "slices_in_decel": slice_phases.count("deceleration"),
            "slices_in_constant": slice_phases.count("constant velocity"),
            "sweep_length_um": abs(z.max() - z.min()) * 1000,
            # for the plots
            "_travelled": travelled, "_scores": scores, "_smoothed": found["smoothed"], "_slices": slices,
            "_start": start, "_end": end,
        }
        results.append(result)

    if not results:
        print(f"No *_frames.csv in {folder}")
        return results

    # Summary CSV
    columns = [k for k in results[0] if not k.startswith("_")]
    with open(out_dir / "motion_phase_summary.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        for r in results:
            writer.writerow([f"{r[c]:.3f}" if isinstance(r[c], float) else r[c] for c in columns])

    _plot_motion_overview(results, profile, out_dir / "overview.png")
    _plot_motion_focus_curves(results, profile, out_dir / "focus_curves.png")

    # Printed table
    print(f"Motion profile: {MOTION_VELOCITY} mm/s, {MOTION_ACCELERATION} mm/s^2, {MOTION_DISTANCE} mm -> "
          f"acceleration 0-{profile['accel_end_um']:.2f} um ({profile['accel_time'] * 1000:.0f} ms), "
          f"constant velocity {profile['accel_end_um']:.2f}-{profile['decel_start_um']:.2f} um "
          f"({profile['cruise_time'] * 1000:.0f} ms), deceleration {profile['decel_start_um']:.2f}-"
          f"{profile['distance_um']:.0f} um ({profile['accel_time'] * 1000:.0f} ms)\n")
    print(f"{'Sweep':<26}{'oocyte (um along sweep)':>26}{'length':>8}{'center':>8}  {'center phase':<18}"
          f"{'in accel':>9}{'in decel':>9}{'margins (um)':>15}{'slices a/c/d':>14}  routine match")
    for r in results:
        print(f"{r['name']:<26}{r['cell_from_um']:>12.1f} - {r['cell_to_um']:<11.1f}{r['cell_length_um']:>8.1f}"
              f"{r['center_um']:>8.1f}  {r['center_phase']:<18}{r['cell_in_accel_um']:>8.1f}u"
              f"{r['cell_in_decel_um']:>8.1f}u{r['margin_to_accel_um']:>7.1f} /{r['margin_to_decel_um']:>6.1f}"
              f"{r['slices_in_accel']:>6}/{r['slices_in_constant']}/{r['slices_in_decel']:<4}"
              f"  {'yes' if r['same_as_routine_csv'] else 'NO'}")
    touching = [r["name"] for r in results if r["cell_in_accel_um"] > 0 or r["cell_in_decel_um"] > 0]
    print(f"\n{len(results) - len(touching)} of {len(results)} oocytes entirely at constant velocity"
          + (f"; partly in a ramp: {', '.join(touching)}" if touching else ""))
    print()
    cell_z_statistics(results, out_dir, profile)
    print(f"Saved to {out_dir}")
    return results

def _describe(values) -> dict:
    """Descriptive statistics of a list of numbers (std is the sample one, n - 1)."""
    v = np.asarray(values, dtype=float)
    q1, median, q3 = np.percentile(v, (25, 50, 75))
    return {"n": len(v), "mean": v.mean(), "std": v.std(ddof=1) if len(v) > 1 else 0.0, "median": median,
            "min": v.min(), "max": v.max(), "range": v.max() - v.min(), "q1": q1, "q3": q3, "iqr": q3 - q1,
            "mad": float(np.median(np.abs(v - median)))}

def cell_z_statistics(results: list[dict], out_dir: Path, profile: dict = None) -> dict:
    """
    How much the oocyte's Z position changes between samples (results of analyze_sweep_motion).

    Three quantities, for all samples and per run (day):
      - center offset (um): oocyte center minus the base focus the sweep was centered on. This is how far
        off-center the oocyte is in the sweep, i.e. how well the autofocus / base focus lands on it.
      - absolute center Z (mm): where the oocyte is on the Z axis (depends on the dish and the well).
      - oocyte length (um): the kept (in focus) range.
    Saves cell_z_statistics.csv and cell_z_spread.png in out_dir, prints a table and returns the stats.
    """
    import csv
    profile = profile or _motion_profile()
    runs = sorted({r["name"].split("_Well")[0] for r in results})
    quantities = {"center_offset_um": "Center offset from base focus (um)",
                  "center_z_mm": "Absolute center Z (mm)",
                  "cell_length_um": "Oocyte length (um)"}

    stats = {}
    for key in quantities:
        stats[(key, "All")] = _describe([r[key] for r in results])
        for run in runs:
            stats[(key, run)] = _describe([r[key] for r in results if r["name"].startswith(run)])

    # CSV
    fields = ["n", "mean", "std", "median", "min", "max", "range", "q1", "q3", "iqr", "mad"]
    with open(out_dir / "cell_z_statistics.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["quantity", "group"] + fields)
        for (key, group), s in stats.items():
            digits = 5 if key.endswith("_mm") else 2
            writer.writerow([key, group] + [s["n"]] + [f"{s[f]:.{digits}f}" for f in fields[1:]])

    # Printed table
    for key, label in quantities.items():
        digits = 4 if key.endswith("_mm") else 1
        print(label)
        print(f"  {'group':<18}{'n':>3}{'mean':>10}{'std':>9}{'median':>10}{'min':>10}{'max':>10}"
              f"{'range':>9}{'IQR':>9}")
        for group in ["All"] + runs:
            s = stats[(key, group)]
            print(f"  {group:<18}{s['n']:>3}{s['mean']:>10.{digits}f}{s['std']:>9.{digits}f}"
                  f"{s['median']:>10.{digits}f}{s['min']:>10.{digits}f}{s['max']:>10.{digits}f}"
                  f"{s['range']:>9.{digits}f}{s['iqr']:>9.{digits}f}")
    # Room the sweep leaves: the oocyte's far edge vs the ramps, if the offset grew
    half_cruise = (profile["decel_start_um"] - profile["accel_end_um"]) / 2
    worst_half_length = max(r["cell_length_um"] for r in results) / 2
    print(f"Constant velocity covers +-{half_cruise:.1f} um around the base focus: with the longest oocyte "
          f"({2 * worst_half_length:.0f} um), its center can be up to +-{half_cruise - worst_half_length:.1f} um "
          f"off before it touches a ramp\n")

    _plot_cell_z_spread(results, runs, stats, profile, out_dir / "cell_z_spread.png")
    return stats

def _plot_cell_z_spread(results: list[dict], runs: list[str], stats: dict, profile: dict, save_path: Path) -> None:
    colors = {run: plt.cm.tab10(i) for i, run in enumerate(runs)}
    run_of = lambda r: r["name"].split("_Well")[0]
    well_of = lambda r: r["name"].split("_")[-1]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # (a) every oocyte's span and center, as offset from the base focus, on the sweep's phases
    ax = axes[0, 0]
    half = profile["distance_um"] / 2
    ax.axhspan(half - profile["accel_end_um"], half, color="tab:red", alpha=0.18, label="Acceleration")
    ax.axhspan(-half, -half + profile["accel_end_um"], color="tab:purple", alpha=0.18, label="Deceleration")
    s = stats[("center_offset_um", "All")]
    ax.axhspan(s["mean"] - s["std"], s["mean"] + s["std"], color="gray", alpha=0.15, label="Mean +- 1 std")
    ax.axhline(s["mean"], color="gray", lw=1)
    ax.axhline(0, color="black", lw=0.8, ls=":", label="Base focus")
    for x, r in enumerate(results):
        offset_from = (r["z_from_mm"] - r["base_focus_z_mm"]) * 1000
        offset_to = (r["z_to_mm"] - r["base_focus_z_mm"]) * 1000
        ax.plot([x, x], [offset_from, offset_to], color=colors[run_of(r)], lw=5, alpha=0.5, solid_capstyle="butt")
        ax.plot(x, r["center_offset_um"], "D", color=colors[run_of(r)], ms=6)
    ax.set_xticks(range(len(results)), [well_of(r) for r in results], rotation=90, fontsize=7)
    ax.set_xlim(-0.7, len(results) - 0.3)
    ax.set_ylim(-half - 5, half + 5)
    ax.set_ylabel("Z relative to base focus (µm), + = higher")
    ax.set_title("Oocyte span (bar) and center (◆) in each sweep, colored by run")
    run_handles = [plt.Line2D([], [], color=colors[run], marker="D", lw=5, alpha=0.6, label=run) for run in runs]
    ax.legend(handles=ax.get_legend_handles_labels()[0] + run_handles, fontsize=7, loc="lower left", ncol=2)
    ax.grid(axis="y", alpha=0.3)

    # (b) histogram of the center offset
    ax = axes[0, 1]
    offsets = [r["center_offset_um"] for r in results]
    ax.hist([[r["center_offset_um"] for r in results if run_of(r) == run] for run in runs], bins=10,
            stacked=True, color=[colors[run] for run in runs], label=runs, alpha=0.8)
    ax.axvline(s["mean"], color="black", lw=1.5, label=f"Mean {s['mean']:.1f} µm")
    ax.axvline(s["median"], color="black", lw=1.5, ls="--", label=f"Median {s['median']:.1f} µm")
    ax.axvspan(s["mean"] - s["std"], s["mean"] + s["std"], color="gray", alpha=0.15, label=f"± std {s['std']:.1f} µm")
    ax.set_xlabel("Center offset from base focus (µm)")
    ax.set_ylabel("Samples")
    ax.set_title(f"Center offset: n {s['n']}, range {s['min']:.1f} to {s['max']:.1f} µm, IQR {s['iqr']:.1f} µm")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    # (c) box plot of the center offset per run and all together, with the samples on top
    ax = axes[1, 0]
    groups = runs + ["All"]
    data = [[r["center_offset_um"] for r in results if run_of(r) == run] for run in runs] + [offsets]
    ax.boxplot(data, widths=0.5, showmeans=True, showfliers=False, meanprops={"marker": "^", "markerfacecolor": "white",
                                                            "markeredgecolor": "black"})
    rng = np.random.default_rng(0)
    for i, (group, values) in enumerate(zip(groups, data), start=1):
        color = colors.get(group, "gray")
        ax.plot(i + rng.uniform(-0.12, 0.12, len(values)), values, "o", color=color, alpha=0.7, ms=5)
        st = stats[("center_offset_um", group)]
        ax.text(i, max(offsets) + 8, f"std {st['std']:.1f}", ha="center", fontsize=8)
    ax.set_ylim(min(offsets) - 8, max(offsets) + 16)
    ax.axhline(0, color="black", lw=0.8, ls=":")
    ax.set_xticks(range(1, len(groups) + 1), groups, fontsize=8)
    ax.set_ylabel("Center offset from base focus (µm)")
    ax.set_title("Center offset per run (box: quartiles, line: median, △: mean)")
    ax.grid(axis="y", alpha=0.3)

    # (d) absolute Z of the oocyte (span and center) per well, per run
    ax = axes[1, 1]
    wells = sorted({int(well_of(r).removeprefix("Well")) for r in results})
    for i, run in enumerate(runs):
        shift = (i - (len(runs) - 1) / 2) * 0.22
        for r in (r for r in results if run_of(r) == run):
            x = wells.index(int(well_of(r).removeprefix("Well"))) + shift
            ax.plot([x, x], [r["z_from_mm"], r["z_to_mm"]], color=colors[run], lw=4, alpha=0.5)
            ax.plot(x, r["center_z_mm"], "D", color=colors[run], ms=5)
    sz = stats[("center_z_mm", "All")]
    mean_line = ax.axhline(sz["mean"], color="gray", lw=1,
                           label=f"Mean {sz['mean']:.4f} mm, std {sz['std'] * 1000:.1f} µm")
    ax.set_xticks(range(len(wells)), [f"Well {w}" for w in wells], fontsize=8)
    ax.set_ylabel("Z (mm)")
    ax.set_title("Absolute oocyte Z per well (bar: span, ◆: center), colored by run")
    ax.legend(handles=[*run_handles, mean_line], fontsize=7)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("How much the oocyte's Z position changes between samples", fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)

def _shade_phases(ax, profile: dict, label: bool = True) -> None:
    ax.axvspan(0, profile["accel_end_um"], color="tab:red", alpha=0.18,
               label="Acceleration" if label else None)
    ax.axvspan(profile["decel_start_um"], profile["distance_um"], color="tab:purple", alpha=0.18,
               label="Deceleration" if label else None)

def _plot_motion_overview(results: list[dict], profile: dict, save_path: Path) -> None:
    """Top: velocity along the sweep. Bottom: every oocyte's span, center and slices on the same axis."""
    fig, (ax_v, ax) = plt.subplots(2, 1, figsize=(12, 3 + 0.38 * len(results)), sharex=True,
                                   gridspec_kw={"height_ratios": [1, max(2.5, 0.38 * len(results) / 1.5)]})

    # Velocity against distance travelled: v = sqrt(2 a d) in the ramps
    d = np.linspace(0, profile["distance_um"], 2000)
    a_um = profile["acceleration"] * 1000
    v = np.minimum.reduce([np.sqrt(2 * a_um * d), np.sqrt(2 * a_um * (profile["distance_um"] - d)),
                           np.full_like(d, profile["velocity"] * 1000)]) / 1000
    ax_v.plot(d, v, color="black")
    _shade_phases(ax_v, profile)
    ax_v.set_ylabel("Velocity (mm/s)")
    ax_v.set_ylim(0, profile["velocity"] * 1.25)
    ax_v.set_title(f"Sweep motion profile: {MOTION_VELOCITY} mm/s, {MOTION_ACCELERATION} mm/s², "
                   f"{MOTION_DISTANCE} mm (ramps are {profile['accel_end_um']:.2f} µm / "
                   f"{profile['accel_time'] * 1000:.0f} ms each)")
    ax_v.legend(fontsize=8, loc="lower center")
    ax_v.grid(alpha=0.3)

    _shade_phases(ax, profile, label=False)
    for row, r in enumerate(results):
        y = len(results) - 1 - row
        color = "tab:red" if r["cell_in_accel_um"] > 0 or r["cell_in_decel_um"] > 0 else "tab:green"
        ax.plot([r["cell_from_um"], r["cell_to_um"]], [y, y], color=color, lw=6, alpha=0.6, solid_capstyle="butt")
        ax.plot(r["_travelled"][r["_slices"]], [y] * len(r["_slices"]), "|", color="black", ms=9, mew=1)
        ax.plot(r["center_um"], y, "D", color="tab:blue", ms=6)
        ax.plot(r["sharpest_um"], y, "*", color="tab:orange", ms=10)
        ax.text(profile["distance_um"] + 3, y, f"{r['cell_length_um']:.0f} µm, center {r['center_um']:.0f}",
                va="center", fontsize=7)
    ax.set_yticks(range(len(results)), [r["name"] for r in reversed(results)], fontsize=7)
    ax.set_xlabel("Distance travelled along the sweep (µm from its start)")
    ax.set_xlim(-5, profile["distance_um"] + 60)
    ax.set_ylim(-0.8, len(results) - 0.2)
    ax.grid(axis="x", alpha=0.3)
    handles = [plt.Line2D([], [], color="tab:green", lw=6, alpha=0.6, label="Oocyte (kept frames), constant velocity"),
               plt.Line2D([], [], color="tab:red", lw=6, alpha=0.6, label="Oocyte touching a ramp"),
               plt.Line2D([], [], marker="D", color="tab:blue", ls="", label="Center"),
               plt.Line2D([], [], marker="*", color="tab:orange", ls="", ms=10, label="Sharpest frame"),
               plt.Line2D([], [], marker="|", color="black", ls="", ms=9, label="Delivered slices")]
    ax.legend(handles=handles, fontsize=7, loc="upper left", ncol=5, bbox_to_anchor=(0, 1.0 + 0.6 / len(results)))
    fig.tight_layout()
    fig.savefig(save_path, dpi=130)
    plt.close(fig)

def _plot_motion_focus_curves(results: list[dict], profile: dict, save_path: Path) -> None:
    """Each sweep's focus score against distance travelled, with the ramps, the oocyte and the slices."""
    columns = 4
    rows = -(-len(results) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, 2.9 * rows), sharex=True, squeeze=False)
    for ax, r in zip(axes.flat, results):
        _shade_phases(ax, profile, label=False)
        ax.axvspan(r["cell_from_um"], r["cell_to_um"], color="tab:green", alpha=0.15)
        ax.plot(r["_travelled"], r["_scores"], "o", ms=1.5, color="black")
        ax.plot(r["_travelled"], r["_smoothed"], color="tab:blue", lw=1)
        ax.plot(r["_travelled"][r["_slices"]], r["_scores"][r["_slices"]], "o", ms=4, mfc="none", color="tab:orange")
        ax.axvline(r["center_um"], color="tab:blue", ls="--", lw=1)
        ax.set_title(f"{r['name']}\ncenter {r['center_um']:.0f} µm ({r['center_phase']})", fontsize=8)
        ax.set_ylim(-0.05, 1.1)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(results):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Distance along sweep (µm)", fontsize=8)
    fig.suptitle("Focus score along each sweep. Red: acceleration, purple: deceleration, green: oocyte "
                 "(kept frames), dashed: center, orange: slices", fontsize=10)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


# ---------- sensor dust: spots that are in the same place in every image ----------
DUST_THRESHOLD = 0.04        # a pixel is dust if the empty image is this much darker than its smoothed self (4 %)
DUST_MIN_AREA = 15           # px, smaller spots are noise
DUST_GROW = 9                # px, the mask is grown by this much so the faint edge of each spot is included
DUST_MAX_DEFICIT = 0.7       # the spot never takes away more than 70 % of the light, so the division can't blow up
DUST_BLURS = (0, 2, 4, 6, 8, 10, 14, 18)        # px, blurs tried per spot (a spot can be softer in the image)
DUST_STRENGTHS = (0.6, 0.8, 1.0, 1.2, 1.5, 2.0)  # strengths tried per spot (and darker or lighter)

def _dust_flat_field(empty: np.ndarray) -> np.ndarray:
    """
    The empty image divided by its own smooth version: 1 everywhere, below 1 where a dust spot takes light away.
    The smooth version (the vignetting) is a median on a 1/8 copy, so the spots don't pull it down.
    """
    empty = empty.astype(np.float32)
    small = cv2.resize(empty, None, fx=1 / 8, fy=1 / 8, interpolation=cv2.INTER_AREA)
    low, high = float(small.min()), float(small.max())
    small_8 = np.round((small - low) / max(high - low, 1e-6) * 255).astype(np.uint8)  # medianBlur > 5 px needs uint8
    small = cv2.medianBlur(small_8, 15).astype(np.float32) / 255 * (high - low) + low
    small = cv2.GaussianBlur(small, (0, 0), 2)                                       # smooths the 8-bit steps
    background = cv2.resize(small, (empty.shape[1], empty.shape[0]), interpolation=cv2.INTER_CUBIC)
    return empty / np.maximum(background, 1e-6)

def _fit_dust_spot(image: np.ndarray, deficit: np.ndarray) -> np.ndarray:
    """
    Best version of one spot's light loss for this image: the spot in the empty image can be softer or darker in
    the image (different focus or light). Tries every blur x strength and keeps the one that leaves the flattest
    background, measured as the smoothed high-pass of the corrected crop where the spot is.
    """
    best_cost, best = np.inf, deficit
    for blur in DUST_BLURS:
        blurred = cv2.GaussianBlur(deficit, (0, 0), blur) if blur else deficit
        support = cv2.GaussianBlur(blurred, (0, 0), 3) > 0.005
        if not support.any():
            continue
        for strength in DUST_STRENGTHS:
            candidate = np.clip(strength * blurred, 0, DUST_MAX_DEFICIT)
            corrected = image / (1 - candidate)
            high_pass = corrected - cv2.GaussianBlur(corrected, (0, 0), 25)
            cost = float(np.mean(np.abs(cv2.GaussianBlur(high_pass, (0, 0), 4)[support])))
            if cost < best_cost:
                best_cost, best = cost, candidate
    return best

def remove_sensor_dust(image: np.ndarray, empty: np.ndarray, fit_each_spot: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """
    Removes the dust on the sensor from an image, using an empty image (nothing in the field of view, same camera)
    taken with the same dust on it. The dust is what is in the same place in both images.

    1. Finds the dust in the empty image: spots more than DUST_THRESHOLD darker than the empty image's smooth
       background, at least DUST_MIN_AREA px. Only these spots are touched: the rest of the image (and its
       vignetting) is left as it is.
    2. Dust takes away a fraction of the light, so each spot is undone by dividing the image by how much light the
       spot lets through there (the flat-field correction, only on the dust). The texture under the spot stays.
    3. With fit_each_spot, each spot's blur and strength are fitted to the image, since dust that is sharp in the
       empty image can be softer in another one (e.g. the big spot in the data matrix image).

    image and empty: same size, one channel, uint8 or uint16 (read_image gives that).
    Returns the cleaned image (same dtype) and the dust mask (uint8, 255 = dust).

        image = read_image(Path(r"...\\DataMatrixFullFOV.png"))
        empty = read_image(Path(r"...\\EmptyImage.png"))
        cleaned, mask = remove_sensor_dust(image, empty)
    """
    if image.shape != empty.shape:
        raise ValueError(f"The image {image.shape} and the empty image {empty.shape} must be the same size")
    flat = _dust_flat_field(empty)
    deficit = np.clip(1 - flat, 0, None)

    # Dust spots: the flat field smoothed a bit, so pixel noise doesn't count as dust
    is_dust = (cv2.GaussianBlur(flat, (0, 0), 2) < 1 - DUST_THRESHOLD).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(is_dust)
    keep = np.zeros(count, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= DUST_MIN_AREA
    mask = cv2.dilate(keep[labels].astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (DUST_GROW, DUST_GROW)))
    # Light loss only on the dust, faded out at the edge of the mask so there's no seam
    deficit *= cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 3)

    values = image.astype(np.float32)
    loss = np.clip(deficit, 0, DUST_MAX_DEFICIT)
    if fit_each_spot:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        margin = 3 * max(DUST_BLURS) + 25
        for i in range(1, count):
            x, y, w, h = stats[i, :4]
            x0, y0 = max(x - margin, 0), max(y - margin, 0)
            x1, y1 = min(x + w + margin, image.shape[1]), min(y + h + margin, image.shape[0])
            spot = deficit[y0:y1, x0:x1] * (labels[y0:y1, x0:x1] == i)
            spot = cv2.GaussianBlur(spot, (0, 0), 1)
            fitted = _fit_dust_spot(values[y0:y1, x0:x1], spot)
            loss[y0:y1, x0:x1] = np.maximum(np.where(spot > 0, 0, loss[y0:y1, x0:x1]), fitted)

    cleaned = values / (1 - loss)
    top = np.iinfo(image.dtype).max if np.issubdtype(image.dtype, np.integer) else None
    cleaned = np.clip(np.round(cleaned), 0, top).astype(image.dtype) if top else cleaned.astype(image.dtype)
    return cleaned, mask * 255

if __name__ == "__main__":
    folder = Path(r"C:\Users\rober\Downloads\Utils\CleaningofDataMatrix")
    image = read_image(folder / "DataMatrixFullFOV.png")   # the image to clean
    empty = read_image(folder / "EmptyImage.png")          # same camera, nothing in view
    cleaned, mask = remove_sensor_dust(image, empty)
    write_image(folder / "DataMatrixFullFOV_dust_removed.png", cleaned)
    write_image(folder / "DustMask.png", mask)
