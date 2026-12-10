"""
Compares an 8-bit and a 12-bit image of the same oocyte. align_oocytes crops both images so the
oocyte sits at the same place in each, to compare them pixel by pixel.

Run it with the cculture conda env:
    python Oocyte8b12b.py
"""
from pathlib import Path

import cv2
import numpy as np


IMAGES_DIR = Path(r"C:\Users\rober\Downloads\CultureImgs\BitDepthTest")
IMAGE_8_BIT = IMAGES_DIR / "RAW" / "20261209_173432_271867.png"
IMAGE_12_BIT = IMAGES_DIR / "RAW" / "20261209_174109_870654.png"
OUTPUT_DIR = IMAGES_DIR / "Aligned"     # the cropped images are saved here
OVERLAY_DIR = IMAGES_DIR / "Alignment Overlay"  # and the before / after check overlays here


def read_image(path: Path) -> np.ndarray:
    """
    Reads an image at its own bit depth (uint8 or uint16), as one channel.
    A gray image saved as color (3 identical channels, e.g. Bgr8) gives its first channel, so values aren't changed.
    Works on paths with accents.
    """
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise IOError(f"Can't read {path}")
    return image[..., 0] if image.ndim == 3 else image

def write_image(path: Path, image: np.ndarray) -> None:
    """Saves an image (uint8 or uint16) as PNG. Works on paths with accents."""
    ok, data = cv2.imencode(path.suffix, image)
    if not ok:
        raise IOError(f"cv2.imencode failed for {path}")
    data.tofile(str(path))

def _normalized(image: np.ndarray) -> np.ndarray:
    """Float 0-1 version of the image, so an 8-bit and a 16-bit image can be compared."""
    image = image.astype(np.float64)
    low, high = np.percentile(image, (1, 99))
    return np.clip((image - low) / max(high - low, 1e-9), 0, 1)

def find_shift(image_a: np.ndarray, image_b: np.ndarray) -> tuple[int, int]:
    """
    Finds how far the content of image_b is shifted from image_a, in whole pixels:
    what is at (x, y) in image_a is at (x + dx, y + dy) in image_b. Uses phase correlation.
    """
    if image_a.shape[:2] != image_b.shape[:2]:
        raise ValueError(f"Images must be the same size: {image_a.shape[:2]} vs {image_b.shape[:2]}")
    a, b = _normalized(image_a), _normalized(image_b)
    window = cv2.createHanningWindow(a.shape[::-1], cv2.CV_64F)  # keeps the image borders out of the match
    (dx, dy), _ = cv2.phaseCorrelate(a, b, window)
    return int(round(dx)), int(round(dy))

def align_oocytes(image_a: np.ndarray | str | Path, image_b: np.ndarray | str | Path):
    """
    Crops two images of the same oocyte so it is in the same position in both.
    Images can be arrays or paths; they must be the same size. Only a translation is corrected
    (no rotation or zoom). The crop is in whole pixels, so the pixel values aren't changed.

    :return: (cropped_a, cropped_b, (dx, dy)): both crops have the same size, and (dx, dy) is how
             far the oocyte was shifted in image_b compared to image_a, in pixels.
    """
    if not isinstance(image_a, np.ndarray):
        image_a = read_image(Path(image_a))
    if not isinstance(image_b, np.ndarray):
        image_b = read_image(Path(image_b))

    dx, dy = find_shift(image_a, image_b)
    height, width = image_a.shape[:2]
    if abs(dx) >= width or abs(dy) >= height:
        raise ValueError(f"Shift ({dx}, {dy}) leaves no overlap between the images")

    # Part of image_a that is also in image_b, and the same part in image_b (moved by dx, dy)
    ax0, ax1 = max(0, -dx), width - max(0, dx)
    ay0, ay1 = max(0, -dy), height - max(0, dy)
    cropped_a = image_a[ay0:ay1, ax0:ax1]
    cropped_b = image_b[ay0 + dy:ay1 + dy, ax0 + dx:ax1 + dx]
    return cropped_a, cropped_b, (dx, dy)

def _match_score(image_a: np.ndarray, image_b: np.ndarray) -> float:
    """Correlation of the two images (1 = identical up to brightness and contrast)."""
    a, b = _normalized(image_a).ravel(), _normalized(image_b).ravel()
    return float(np.corrcoef(a, b)[0, 1])

def save_check_overlay(path: Path, image_a: np.ndarray, image_b: np.ndarray) -> None:
    """Saves image_a in magenta and image_b in green: where they line up the result is gray."""
    a = (_normalized(image_a) * 255).astype(np.uint8)
    b = (_normalized(image_b) * 255).astype(np.uint8)
    write_image(path, cv2.merge([a, b, a]))  # B, G, R


if __name__ == "__main__":
    image_8 = read_image(IMAGE_8_BIT)
    image_12 = read_image(IMAGE_12_BIT)
    cropped_8, cropped_12, (dx, dy) = align_oocytes(image_8, image_12)

    print(f"Oocyte shift in the 12-bit image vs the 8-bit one: dx = {dx} px, dy = {dy} px")
    print(f"Original size: {image_8.shape[1]}x{image_8.shape[0]}, cropped: {cropped_8.shape[1]}x{cropped_8.shape[0]}")
    print(f"Match before: {_match_score(image_8, image_12):.3f}, after: {_match_score(cropped_8, cropped_12):.3f}")

    OUTPUT_DIR.mkdir(exist_ok=True)
    write_image(OUTPUT_DIR / f"{IMAGE_8_BIT.stem}_8bit_aligned.png", cropped_8)
    write_image(OUTPUT_DIR / f"{IMAGE_12_BIT.stem}_12bit_aligned.png", cropped_12)
    OVERLAY_DIR.mkdir(exist_ok=True)
    save_check_overlay(OVERLAY_DIR / "overlay_before.png", image_8, image_12)
    save_check_overlay(OVERLAY_DIR / "overlay_after.png", cropped_8, cropped_12)
    print(f"Saved to {OUTPUT_DIR} and {OVERLAY_DIR}")
