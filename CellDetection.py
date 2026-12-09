"""
Finds the oocyte / embryo in ONE full-sensor frame, so the ROI can be set as soon as
the stage reaches a well (no need to visit all 12 wells first).

Same idea as the 12-well version in AURA_HW_CONTROLLER/Tests.py (see
cell_detection_context.md): look for the strongest cell-sized patch of contrast in
the parts of the image that can be trusted. The difference is the background:

  12-well version: background = median of all 12 wells (removes dirt + lighting)
  this version:    background = heavy median filter of the same image (removes lighting)
                   + a morphological closing first, which erases thin dark debris
                   (the dirt the 12-well median used to cancel)

Run it directly to test it on a folder of images:
    python CellDetection.py
"""
import re
from pathlib import Path

import cv2
import numpy as np


SCALE = 0.25                    # detection runs on a 1/4 size image (4512 -> 1128 px)
CELL_DIAMETER = 320             # approximate cell diameter in full-resolution pixels
DEBRIS_WIDTH = 11               # dark things thinner than this (px, at 1/4 scale) are erased
DARK_FRACTION = 0.25            # darker than this fraction of the bright level = well wall
CONTRAST_CAP_PERCENTILE = 99.0  # contrast above this percentile is capped
CONFIDENCE_THRESH = 3.0         # peak / median contrast below this = "no cell found"

TEST_FOLDER = Path(__file__).with_name("RAW initial z")
DISPLAY_SIZE = 775              # size of the cv2 window in test_detection


# Subtasks
def _fast_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """
    Gaussian blur with a large sigma, done on a shrunken copy (much faster, same result
    for blurs this wide).
    """
    factor = max(1, int(sigma / 8))
    if factor == 1:
        return cv2.GaussianBlur(image, (0, 0), sigma)
    small = cv2.resize(image, None, fx=1 / factor, fy=1 / factor, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / factor)
    return cv2.resize(small, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)

def _to_small_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(image, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA).astype(np.float32)

def _remove_thin_debris(small: np.ndarray) -> np.ndarray:
    """Closing = fills in dark features thinner than DEBRIS_WIDTH (fibres, specks)."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (DEBRIS_WIDTH, DEBRIS_WIDTH))
    return cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)

def _estimate_background(small: np.ndarray, radius: float) -> np.ndarray:
    """
    Lighting of this frame only: a median filter much wider than the cell, so the cell
    disappears and only the illumination gradient / well wall remain. Done on a 1/8 copy.
    """
    factor = 8
    tiny = cv2.resize(small, None, fx=1 / factor, fy=1 / factor, interpolation=cv2.INTER_AREA)
    k = int(6 * radius / factor) | 1
    tiny = cv2.medianBlur(np.clip(tiny, 0, 255).astype(np.uint8), k).astype(np.float32)
    return cv2.resize(tiny, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_LINEAR)


# Proper task
def detect_cell(image: np.ndarray, steps: dict = None):
    """
    Finds the cell in a single full-resolution frame (gray or BGR).

    Returns (box, center, confidence):
      box        = (x, y, w, h) in full-resolution pixels
      center     = (x, y) of the middle of the cell in full-resolution pixels
                   (center the 450x450 ROI here)
      confidence = contrast at the peak / median contrast; below CONFIDENCE_THRESH
                   means "no cell found"
    If steps is a dict, the intermediate images are stored in it (for debugging).
    """
    radius = CELL_DIAMETER * SCALE / 2
    keep = steps is not None

    # 1. Shrink: grayscale, 1/4 size (4512 -> 1128 px). Everything after runs on this.
    original = _to_small_gray(image)

    # 2. Erase thin debris: a closing fills in dark things thinner than DEBRIS_WIDTH
    #    (fibres, specks of dirt on the optics). The cell is much wider, so it stays.
    small = _remove_thin_debris(original)

    # 3. Background: a median filter much wider than the cell. The cell disappears and
    #    only the lighting is left (bright/dark gradient, the dark well wall).
    background = _estimate_background(small, radius)

    # 4. Flat-field: divide by the background so the lighting is even everywhere
    flat = small / (background + 1.0)
    if keep:
        steps.update(original=original, debris_removed=small.copy(),
                     background=background, flat_field=flat.copy())

    # 5. High-pass: subtract a very wide blur to remove what is left bigger than a cell
    flat -= _fast_blur(flat, 4 * radius)
    if keep:
        steps["high_pass"] = flat.copy()

    # 6. Contrast cap: clip at the 99th percentile, so a tiny but very bright object
    #    (bubble) can't beat a bigger, fainter cell. Past the cap only SIZE counts.
    cap = np.percentile(np.abs(flat), CONTRAST_CAP_PERCENTILE)
    flat = np.clip(flat, -cap, cap)
    if keep:
        steps["capped"] = flat.copy()

    # 7. Local contrast ("energy"): local standard deviation in a cell-sized window.
    #    High wherever there is structure: dark or bright, sharp or blurred.
    mean = cv2.GaussianBlur(flat, (0, 0), radius / 2)
    var = cv2.GaussianBlur(flat * flat, (0, 0), radius / 2) - mean * mean
    energy = np.sqrt(np.clip(var, 0, None))
    if keep:
        steps["energy"] = energy.copy()

    # 8. Mask: ignore the well wall (dark areas) plus a margin, and the image border
    lighting = _fast_blur(small, 2 * radius)
    dark = (lighting < DARK_FRACTION * np.percentile(lighting, 99)).astype(np.uint8)
    margin = int(2 * radius) | 1
    dark = cv2.dilate(dark, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin, margin)))
    border = int(radius)
    dark[:border, :] = dark[-border:, :] = dark[:, :border] = dark[:, -border:] = 1
    energy[dark > 0] = 0

    # 9. Peak: the strongest point left is the cell. Confidence = peak / median energy.
    peak_y, peak_x = np.unravel_index(np.argmax(energy), energy.shape)
    peak = energy[peak_y, peak_x]
    median = np.median(energy[energy > 0]) if np.any(energy > 0) else 1e-6
    confidence = float(peak / max(median, 1e-6))

    # 10. Box: the connected region around the peak with at least half the peak energy
    region = (energy >= 0.5 * peak).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(region)
    x, y, w, h, _ = stats[labels[peak_y, peak_x]]
    box = tuple(int(round(v / SCALE)) for v in (x, y, w, h))

    # 11. ROI center. The peak sits on the cell's brightest edge (relief contrast shades one
    #     side), not in its middle. So take the middle of the same region, but only the part
    #     within 1.5 cell radii of the peak, so a blob touching the cell can't drag it away.
    yy, xx = np.mgrid[:energy.shape[0], :energy.shape[1]]
    near = ((xx - peak_x) ** 2 + (yy - peak_y) ** 2) <= (1.5 * radius) ** 2
    _, near_labels = cv2.connectedComponents((region.astype(bool) & near).astype(np.uint8))
    near_region = near_labels == near_labels[peak_y, peak_x]
    ys, xs = np.nonzero(near_region)
    cx, cy = (xs.min() + xs.max() + 1) / 2, (ys.min() + ys.max() + 1) / 2
    center = (int(round(cx / SCALE)), int(round(cy / SCALE)))

    if keep:
        steps.update(mask=dark, energy_masked=energy, peak=(int(peak_x), int(peak_y)),
                     region=labels == labels[peak_y, peak_x], near_region=near_region,
                     small_box=(int(x), int(y), int(w), int(h)),
                     small_center=(float(cx), float(cy)), radius=radius)

    return box, center, confidence

def draw_detection(image: np.ndarray, box, center, confidence: float, label: str = "",
                   threshold: float = CONFIDENCE_THRESH, roi_size: int = 450, size: int = None) -> np.ndarray:
    """
    The frame with the detection drawn on it (BGR): green box = found, red = below threshold,
    blue square = the roi_size ROI. size = output width/height in px (None = full resolution).
    """
    found = confidence >= threshold
    color = (0, 255, 0) if found else (0, 0, 255)
    annotated = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    factor = 1.0
    if size is not None:
        factor = size / annotated.shape[1]
        annotated = cv2.resize(annotated, (size, int(round(annotated.shape[0] * factor))),
                               interpolation=cv2.INTER_AREA)
    else:
        annotated = annotated.copy()
    s = lambda v: int(round(v * factor))
    line = max(1, s(12))
    x, y, w, h = box
    cv2.rectangle(annotated, (s(x), s(y)), (s(x + w), s(y + h)), color, line)
    cx, cy = center
    r = roi_size // 2
    cv2.rectangle(annotated, (s(cx - r), s(cy - r)), (s(cx + r), s(cy + r)), (255, 0, 0), max(1, s(8)))
    cv2.putText(annotated, f"{label}  conf {confidence:.2f}{'' if found else '  NOT FOUND'}",
                (s(60), s(160)), cv2.FONT_HERSHEY_SIMPLEX, 5 * factor, color, line)
    return annotated

def test_detection(path: Path = TEST_FOLDER, save_dir: str = None):
    """
    Runs detect_cell on every image of the folder, ONE image at a time (no shared
    background), and shows each result. Any key = next image, Esc or q = quit.
    Green box = found, red = below the confidence threshold. Blue square = 450x450 ROI.
    If save_dir is given, the annotated images are saved there instead of shown.
    """
    from time import perf_counter

    def natural_key(p: Path):
        return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]

    paths = sorted([p for p in Path(path).iterdir()
                    if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")],
                   key=natural_key)
    if not paths:
        raise FileNotFoundError(f"No images found in {path}")
    if save_dir is not None:
        Path(save_dir).mkdir(parents=True, exist_ok=True)

    for p in paths:
        image = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        start = perf_counter()
        box, center, confidence = detect_cell(image)
        elapsed = (perf_counter() - start) * 1000
        found = confidence >= CONFIDENCE_THRESH
        print(f"{p.name}: box {box}, center {center}, confidence {confidence:.2f}, "
              f"{elapsed:.0f} ms{'' if found else '  -> NOT FOUND'}")

        if save_dir is not None:
            preview = draw_detection(image, box, center, confidence, p.stem, size=1500)
            cv2.imwrite(str(Path(save_dir) / f"{p.stem}_detection.jpg"), preview)
            continue
        cv2.imshow("Cell detection", draw_detection(image, box, center, confidence, p.stem, size=DISPLAY_SIZE))
        if cv2.waitKey(0) & 0xFF in (27, ord("q")):
            break
    cv2.destroyAllWindows()


# Visualization helpers (only used by detection_steps_grid)
def _to_view(image: np.ndarray, signed: bool = False) -> np.ndarray:
    """
    Stretches a float image to 0-255 for display. signed=True: 0 is mid gray, negative
    darker, positive brighter. Percentiles (not min/max) so one extreme pixel doesn't
    wash everything out.
    """
    if signed:
        limit = np.percentile(np.abs(image), 99.5) + 1e-9
        view = (np.clip(image / limit, -1, 1) + 1) * 127.5
    else:
        low, high = np.percentile(image, (0.5, 99.5))
        view = np.clip((image - low) / (high - low + 1e-9), 0, 1) * 255
    return cv2.cvtColor(view.astype(np.uint8), cv2.COLOR_GRAY2BGR)

def _heatmap(image: np.ndarray) -> np.ndarray:
    """Energy as a heat map: black = flat, yellow = lots of structure."""
    view = image / (image.max() + 1e-9) * 255
    return cv2.applyColorMap(view.astype(np.uint8), cv2.COLORMAP_INFERNO)

def _tint(view: np.ndarray, mask: np.ndarray, bgr: tuple) -> np.ndarray:
    """Paints mask pixels with a see-through color."""
    out = view.copy()
    out[mask] = (0.5 * out[mask] + 0.5 * np.array(bgr)).astype(np.uint8)
    return out

def _panel(image: np.ndarray, title: str, size: int) -> np.ndarray:
    """Square tile with its title on a black bar on top."""
    tile = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    bar = np.zeros((28, size, 3), np.uint8)
    cv2.putText(bar, title, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, tile])


def detection_steps_grid(image: np.ndarray, steps: dict, box, center, confidence: float,
                         label: str = "", threshold: float = CONFIDENCE_THRESH,
                         roi_size: int = 450, tile_size: int = 320) -> np.ndarray:
    """
    3 x 4 grid (BGR) with what every detection step did. steps = the dict detect_cell filled.

       1 Shrunk original      2 Thin debris erased    3 Background (lighting)   4 Flat-field
       5 High-pass            6 Contrast capped       7 Local contrast          8 Ignored areas
       9 Masked + peak       10 Region + box         11 ROI center (zoom)      12 Final ROI (zoom)
    """
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found = confidence >= threshold
    color = (0, 255, 0) if found else (0, 0, 255)

    original = _to_view(steps["original"])
    peak_x, peak_y = steps["peak"]
    radius = steps["radius"]

    # 2. Debris erased: what the closing removed is tinted red on the original
    erased = (steps["debris_removed"] - steps["original"]) > 8
    debris = _tint(_to_view(steps["debris_removed"]), erased, (0, 0, 255))

    # 8. Ignored areas tinted red
    ignored = _tint(original, steps["mask"] > 0, (0, 0, 200))

    # 9. Masked energy with the peak
    masked = _heatmap(steps["energy_masked"])
    cv2.drawMarker(masked, (peak_x, peak_y), (0, 255, 0), cv2.MARKER_CROSS, 40, 3)

    # 10. Region above half the peak (green) + its box
    region = _tint(original, steps["region"], (0, 180, 0))
    x, y, w, h = steps["small_box"]
    cv2.rectangle(region, (x, y), (x + w, y + h), color, 3)

    # 11. Part of the region near the peak (yellow), the 1.5-radius circle, peak and center
    centered = _tint(original, steps["near_region"], (0, 220, 220))
    cv2.circle(centered, (peak_x, peak_y), int(1.5 * radius), (255, 255, 0), 2)
    cv2.drawMarker(centered, (peak_x, peak_y), (0, 0, 255), cv2.MARKER_CROSS, 12, 1)
    scx, scy = (int(round(v)) for v in steps["small_center"])
    cv2.drawMarker(centered, (scx, scy), (255, 0, 0), cv2.MARKER_TILTED_CROSS, 12, 2)
    half = int(roi_size * SCALE / 2)
    cv2.rectangle(centered, (scx - half, scy - half), (scx + half, scy + half), (255, 0, 0), 2)
    # zoom in around the peak so the markers are visible
    crop = int(3 * radius)
    h_small, w_small = steps["original"].shape
    x0s = int(np.clip(peak_x - crop, 0, w_small - 2 * crop))
    y0s = int(np.clip(peak_y - crop, 0, h_small - 2 * crop))
    centered = centered[y0s:y0s + 2 * crop, x0s:x0s + 2 * crop]

    # 12. Zoom on the full-resolution image with the final ROI
    cx, cy = center
    view = 2 * roi_size
    x0 = int(np.clip(cx - view // 2, 0, image.shape[1] - view))
    y0 = int(np.clip(cy - view // 2, 0, image.shape[0] - view))
    zoom = cv2.cvtColor(image[y0:y0 + view, x0:x0 + view], cv2.COLOR_GRAY2BGR)
    r = roi_size // 2
    cv2.rectangle(zoom, (cx - r - x0, cy - r - y0), (cx + r - x0, cy + r - y0), (255, 0, 0), 4)

    panels = [
        _panel(original, f"1 {label} (1/4, gray)", tile_size),
        _panel(debris, "2 Thin debris erased (red)", tile_size),
        _panel(_to_view(steps["background"]), "3 Background (lighting)", tile_size),
        _panel(_to_view(steps["flat_field"]), "4 Flat-field (2 / 3)", tile_size),
        _panel(_to_view(steps["high_pass"], signed=True), "5 High-pass (gray = 0)", tile_size),
        _panel(_to_view(steps["capped"], signed=True), "6 Contrast capped", tile_size),
        _panel(_heatmap(steps["energy"]), "7 Local contrast (energy)", tile_size),
        _panel(ignored, "8 Ignored areas (red)", tile_size),
        _panel(masked, f"9 Masked + peak  conf {confidence:.1f}", tile_size),
        _panel(region, "10 Region >= half peak + box", tile_size),
        _panel(centered, "11 ROI center (+ peak, x mid)", tile_size),
        _panel(zoom, f"12 Final {roi_size}x{roi_size} ROI (zoom)", tile_size),
    ]
    return np.vstack([np.hstack(panels[i:i + 4]) for i in range(0, 12, 4)])


def show_detection_steps(path: Path = TEST_FOLDER, save_dir: str = None,
                         roi_size: int = 450, tile_size: int = 320):
    """
    Runs detect_cell on every image of the folder (one image at a time) and shows the
    detection_steps_grid of each. Any key = next image, Esc or q = quit.
    If save_dir is given, the grids are saved there as JPGs instead of shown.
    """
    def natural_key(p: Path):
        return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]

    paths = sorted([p for p in Path(path).iterdir()
                    if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")],
                   key=natural_key)
    if not paths:
        raise FileNotFoundError(f"No images found in {path}")
    if save_dir is not None:
        Path(save_dir).mkdir(parents=True, exist_ok=True)

    for p in paths:
        image = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        steps = {}
        box, center, confidence = detect_cell(image, steps)
        found = confidence >= CONFIDENCE_THRESH
        print(f"{p.name}: center {center}, confidence {confidence:.2f}{'' if found else '  -> NOT FOUND'}")
        grid = detection_steps_grid(image, steps, box, center, confidence, p.stem,
                                    roi_size=roi_size, tile_size=tile_size)

        if save_dir is not None:
            cv2.imwrite(str(Path(save_dir) / f"{p.stem}_steps.jpg"), grid)
            continue
        cv2.imshow("Cell detection steps", grid)
        if cv2.waitKey(0) & 0xFF in (27, ord("q")):
            break
    cv2.destroyAllWindows()


# Only runs when this file is executed directly. Comment out what you don't want.
if __name__ == "__main__":
    # test_detection()
    show_detection_steps()
