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
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from Oocyte8b12b import read_image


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


if __name__ == "__main__":
    compare_bit_depths()
