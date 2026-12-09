"""
Finds the best-focused image of each well's focus sweep.

Each Well_x folder holds one sweep: images named with a timestamp
(e.g. 20261105_155348_00241.png). Other images, such as focus_stack_comparison.png,
are ignored.

Every image gets two sharpness measures, computed on the whole image (they are ROIs):
  - Laplacian variance: how strong the edges and fine details are
  - Tenengrad: average strength of the gradients (Sobel)
Each one is normalized to 0-1 across the images of the same well, and the global score
is their weighted average. The image with the highest global score is the best focus.
Scores are only compared inside one well: each well is a different sample.

Then it picks NUMBER_OF_SLICES images to deliver per well: the first image, the last
image, the best focus, and the rest spaced evenly up and down from the best focus.
They are copied to Well_x/Deliverable Image/Slices. By default they are picked only from
the frames where the focus changes (Well_x/Moving Focus, see get_moving_focus_frames).
"""
from pathlib import Path
import math
import re
import shutil

import cv2
import numpy as np


ROOT_DIR = Path(r"C:\Users\rober\Downloads\Embryos")

# Only images whose name is a timestamp: date_time_frame, e.g. 20261105_155348_00241
TIMESTAMP_PATTERN = re.compile(r"^\d{8}_\d{6}_\d+$")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

# Weight of each measure in the global score (they should add up to 1)
WEIGHT_LAPLACIAN = 0.5
WEIGHT_TENENGRAD = 0.5

# Light blur before measuring, so camera noise isn't mistaken for sharp detail.
# Set to 0 to turn it off; must be odd otherwise.
BLUR_KERNEL = 3
DISPLAY_MAX_SIZE = 800          # the window is scaled up/down so the image's longest side is this

# Deliverable slices
NUMBER_OF_SLICES = 16
SLICES_DIR = Path("Deliverable Image") / "Slices"   # created inside each Well_x folder

# Moving focus frames (get_moving_focus_frames)
MOVING_FOCUS_DIR = Path("Moving Focus")             # created inside each Well_x folder
SLOPE_FRACTION = 0.30       # focus counts as "moving" while the slope is above this share of the steepest slope
                            # (0.10 keeps about +/- 2.8 sigma of a Gaussian bell; lower = keep more of the tails)


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if BLUR_KERNEL:
        image = cv2.GaussianBlur(image, (BLUR_KERNEL, BLUR_KERNEL), 0)
    return image.astype(np.float64)

def laplacian_variance(gray: np.ndarray) -> float:
    """Variance of the Laplacian: higher = sharper."""
    return float(cv2.Laplacian(gray, cv2.CV_64F, ksize=3).var())

def tenengrad(gray: np.ndarray) -> float:
    """Mean squared Sobel gradient magnitude: higher = sharper."""
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return float(np.mean(gx * gx + gy * gy))

def _normalize(values: np.ndarray) -> np.ndarray:
    """Scales values to 0-1 (min -> 0, max -> 1). All equal -> all 1."""
    low, high = values.min(), values.max()
    if high == low:
        return np.ones_like(values)
    return (values - low) / (high - low)

def timestamp_images(folder: Path) -> list[Path]:
    """The timestamp-named images in folder, in name (= time) order."""
    return sorted(
        p for p in folder.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS and TIMESTAMP_PATTERN.match(p.stem)
    )

def score_images(folder: Path) -> tuple[list[Path], np.ndarray, np.ndarray, np.ndarray] | None:
    """
    Scores every timestamp image in folder, in time order. Returns
    (paths, laplacian variances, tenengrads, global scores), or None if there are no images.
    """
    paths = timestamp_images(folder)
    if not paths:
        return None

    laplacians, tenengrads, valid_paths = [], [], []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            print(f"  Could not read {path.name}, skipping")
            continue
        gray = _to_gray(image)
        laplacians.append(laplacian_variance(gray))
        tenengrads.append(tenengrad(gray))
        valid_paths.append(path)

    if not valid_paths:
        return None

    laplacians = np.array(laplacians)
    tenengrads = np.array(tenengrads)
    scores = WEIGHT_LAPLACIAN * _normalize(laplacians) + WEIGHT_TENENGRAD * _normalize(tenengrads)
    return valid_paths, laplacians, tenengrads, scores

def find_best_focus(folder: Path) -> dict | None:
    """
    Scores every timestamp image in folder and returns the best one as a dict:
    path, timestamp, global score, laplacian, tenengrad, and the number of images.
    Returns None if the folder has no timestamp images.
    """
    scored = score_images(folder)
    if scored is None:
        return None
    valid_paths, laplacians, tenengrads, scores = scored

    best = int(np.argmax(scores))
    return {
        "path": valid_paths[best],
        "timestamp": valid_paths[best].stem,
        "score": float(scores[best]),
        "laplacian": float(laplacians[best]),
        "tenengrad": float(tenengrads[best]),
        "index": best,
        "count": len(valid_paths),
        "paths": valid_paths,
    }

def select_slices(count: int, best: int, amount: int = NUMBER_OF_SLICES) -> tuple[list[int], str]:
    """
    Picks `amount` image indices out of `count` (0 = first image, count - 1 = last):
    the first, the last, the best focus, and the rest spaced evenly up and down from
    the best focus. Returns (sorted indices, description of the spacing used).

    First it looks for one whole-number step that gives exactly `amount` images
    (best, best +/- step, best +/- 2*step, ... staying between the first and the last).
    If no step gives exactly that many, each side of the best focus gets a share of
    the remaining images proportional to its length, spaced evenly within that side.
    """
    last = count - 1
    if count <= amount:
        return list(range(count)), "all images (fewer than the slices asked for)"

    anchors = {0, best, last}
    extra = amount - len(anchors)
    below_span = best          # images 1 .. best - 1 are free below the best focus
    above_span = last - best   # images best + 1 .. last - 1 are free above it

    # 1. One whole-number step from the best focus, the same on both sides
    for step in range(max(below_span, above_span), 0, -1):
        below = [best - k * step for k in range(1, below_span) if best - k * step > 0]
        above = [best + k * step for k in range(1, above_span) if best + k * step < last]
        # Only accepted if no slice ends up crowded against the first or last image
        # (closer than half a step), e.g. images 1 and 2 both delivered
        gap_first = min(below) if below else step
        gap_last = last - max(above) if above else step
        if len(below) + len(above) == extra and min(gap_first, gap_last) >= step / 2:
            return sorted(anchors | set(below) | set(above)), f"every {step} images from the best focus"
        if len(below) + len(above) > extra:
            break   # steps only get smaller from here, so the count only grows

    # 2. No exact step: split the remaining images between both sides by length,
    #    then space them evenly inside each side
    below_free, above_free = max(below_span - 1, 0), max(above_span - 1, 0)
    n_below = round(extra * below_span / (below_span + above_span))
    n_below = min(max(n_below, extra - above_free), below_free)
    n_above = extra - n_below

    def evenly(start: int, end: int, n: int) -> list[int]:
        # n indices strictly between start and end, as evenly spaced as possible
        return [math.floor(start + (end - start) * k / (n + 1) + 0.5) for k in range(1, n + 1)]

    chosen = anchors | set(evenly(0, best, n_below)) | set(evenly(best, last, n_above))
    below_step = below_span / (n_below + 1) if n_below else 0
    above_step = above_span / (n_above + 1) if n_above else 0
    return sorted(chosen), f"about every {below_step:.1f} images below and {above_step:.1f} above the best focus"

def save_slices(well_dir: Path, paths: list[Path], indices: list[int]) -> Path:
    """Copies the chosen images to well_dir/Deliverable Image/Slices, replacing the ones there."""
    out_dir = well_dir / SLICES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove the images of an earlier run so only this run's slices are left
    for old in out_dir.iterdir():
        if old.is_file() and old.suffix.lower() in IMAGE_EXTENSIONS:
            old.unlink()
    for i in indices:
        shutil.copy2(paths[i], out_dir / paths[i].name)
    return out_dir

def fit_gaussian(x: np.ndarray, y: np.ndarray) -> dict | None:
    """
    Fits baseline + A * exp(-(x - mu)^2 / (2 sigma^2)) to the curve (Caruana's method:
    a parabola fitted to the log of the points in the top part of the peak).
    Returns mu, sigma, amplitude, baseline, R^2 and the fitted curve, or None if the
    curve has no peak shape (opens upwards or too few points).
    """
    baseline = float(y.min())
    height = y - baseline
    peak = height > 0.2 * height.max()          # only the upper part of the bell
    if peak.sum() < 3:
        return None
    c, b, a = np.polyfit(x[peak], np.log(height[peak]), 2)
    if c >= 0:
        return None                             # opens upwards: not a bell
    mu = -b / (2 * c)
    sigma = np.sqrt(-1 / (2 * c))
    amplitude = np.exp(a - b * b / (4 * c))
    fitted = baseline + amplitude * np.exp(-((x - mu) ** 2) / (2 * sigma ** 2))
    total = np.sum((y - y.mean()) ** 2)
    r2 = 1 - np.sum((y - fitted) ** 2) / total if total else 0.0
    return {"mu": mu, "sigma": sigma, "amplitude": amplitude, "baseline": baseline,
            "r2": r2, "curve": fitted}

def plot_focus_curves(root_dir: Path = ROOT_DIR, save_path: Path | None = None, show: bool = True) -> Path:
    """
    Standalone: scores every timestamp image of every Well_x folder in root_dir and plots
    the focus score along each sweep (one plot per well), to check it has a bell shape.

    Each plot shows the global score, the normalized Laplacian variance and Tenengrad,
    a fitted Gaussian (dashed, with its R^2: 1 = perfect bell) and the best focus.
    The figure is saved as focus_curves.png in root_dir (or save_path) and shown.
    Returns the path of the saved figure.
    """
    import matplotlib.pyplot as plt   # only needed here, so the rest works without it

    well_dirs = sorted(
        (d for d in root_dir.iterdir() if d.is_dir() and d.name.startswith("Well_")),
        key=_well_number,
    )
    curves = []
    for well_dir in well_dirs:
        scored = score_images(well_dir)
        if scored is None:
            print(f"{well_dir.name}: no timestamp images, not plotted")
            continue
        curves.append((well_dir.name, *scored))
    if not curves:
        raise FileNotFoundError(f"No Well_x folders with timestamp images in {root_dir}")

    columns = 3
    rows = math.ceil(len(curves) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(5 * columns, 3.6 * rows), squeeze=False)

    for ax, (name, paths, laplacians, tenengrads, scores) in zip(axes.flat, curves):
        x = np.arange(1, len(scores) + 1)       # image number in the sweep, 1 = first
        best = int(np.argmax(scores))

        ax.plot(x, _normalize(laplacians), color="tab:blue", lw=1, alpha=0.5, label="Laplacian var (norm.)")
        ax.plot(x, _normalize(tenengrads), color="tab:green", lw=1, alpha=0.5, label="Tenengrad (norm.)")
        ax.plot(x, scores, color="black", lw=2, marker="o", ms=3, label="Global score")

        fit = fit_gaussian(x.astype(float), scores)
        if fit is not None:
            ax.plot(x, fit["curve"], color="tab:red", ls="--", lw=1.5,
                    label=f"Gaussian fit (R² {fit['r2']:.2f})")
            fit_text = f"R² {fit['r2']:.2f}, σ {fit['sigma']:.1f} images"
        else:
            fit_text = "no bell shape"

        ax.axvline(best + 1, color="tab:orange", ls=":", lw=1.5, label=f"Best: image {best + 1}")
        ax.set_title(f"{name}: {fit_text}", fontsize=10)
        ax.set_xlabel("Image in sweep")
        ax.set_ylabel("Focus score (0-1)")
        ax.set_ylim(-0.05, 1.1)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper left")
        print(f"{name}: best image {best + 1} of {len(scores)} ({paths[best].stem}), {fit_text}")

    for ax in list(axes.flat)[len(curves):]:
        ax.set_visible(False)                   # hide the empty plots of the last row

    fig.suptitle(f"Focus score along each sweep ({root_dir.name})")
    fig.tight_layout()
    save_path = save_path or root_dir / "focus_curves.png"
    fig.savefig(save_path, dpi=120)
    print(f"Figure saved as {save_path}")
    if show:
        plt.show()
    plt.close(fig)
    return save_path

def _smooth(values: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing (edges padded with the edge value, so they don't sink)."""
    if sigma <= 0:
        return values.astype(float)
    radius = int(math.ceil(3 * sigma))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(values.astype(float), radius, mode="edge")
    return np.convolve(padded, kernel, mode="valid")

def find_moving_focus_range(scores: np.ndarray, slope_fraction: float = SLOPE_FRACTION) -> dict:
    """
    Finds where the focus starts going up and where it stops going down in a sweep.

    1. Smooths the curve (proportionally to the width of the bell) to remove noise.
    2. Takes its derivative (slope) and finds the steepest rise and the steepest fall.
    3. From each of those, walks outwards until the slope stays below slope_fraction of
       that steepest slope for several frames in a row: there the curve has gone flat.
       Needing several flat frames in a row avoids stopping at a small plateau in the bell.

    Returns start and end (indices, both kept), the peak, the smoothed curve, the slope
    and the smoothing used.
    """
    count = len(scores)
    if count < 5:
        return {"start": 0, "end": count - 1, "peak": int(np.argmax(scores)),
                "smoothed": scores.astype(float), "slope": np.zeros(count), "sigma": 0.0, "hold": 0, "fwhm": 0}

    # Width of the bell: full width at half maximum of a lightly smoothed curve
    light = _smooth(scores, 2)
    peak = int(np.argmax(light))
    half = light.min() + (light.max() - light.min()) / 2
    left, right = peak, peak
    while left > 0 and light[left - 1] >= half:
        left -= 1
    while right < count - 1 and light[right + 1] >= half:
        right += 1
    fwhm = right - left + 1

    # Smooth and differentiate, scaled to the bell: wide bells get more smoothing
    sigma = max(1.0, fwhm / 10)
    hold = max(3, int(round(fwhm / 8)))       # frames in a row that must be flat to stop
    smoothed = _smooth(scores, sigma)
    slope = np.gradient(smoothed)
    peak = int(np.argmax(smoothed))

    # Rising side: from the steepest rise, walk left until it's flat for `hold` frames
    start = 0
    if peak > 0:
        steepest = int(np.argmax(slope[:peak + 1]))
        threshold = slope_fraction * max(slope[steepest], 0)
        start = steepest
        while start > 0:
            before = slope[max(0, start - hold):start]
            if len(before) == hold and np.all(before < threshold):
                break
            start -= 1

    # Falling side: from the steepest fall, walk right until it's flat for `hold` frames
    end = count - 1
    if peak < count - 1:
        steepest = peak + int(np.argmin(slope[peak:]))
        threshold = slope_fraction * max(-slope[steepest], 0)
        end = steepest
        while end < count - 1:
            after = -slope[end + 1:end + 1 + hold]
            if len(after) == hold and np.all(after < threshold):
                break
            end += 1

    return {"start": start, "end": end, "peak": peak, "smoothed": smoothed, "fwhm": fwhm,
            "slope": slope, "sigma": sigma, "hold": hold}

def _save_moving_focus(well_dir: Path, paths: list[Path], laplacians: np.ndarray,
                       tenengrads: np.ndarray, scores: np.ndarray,
                       slope_fraction: float = SLOPE_FRACTION) -> dict:
    """Finds the moving focus frames of one well and copies them to Well_x/Moving Focus."""
    found = find_moving_focus_range(scores, slope_fraction)
    kept = paths[found["start"]:found["end"] + 1]

    # Copy the kept frames (replacing an earlier run's copies)
    out_dir = well_dir / MOVING_FOCUS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.iterdir():
        if old.is_file() and old.suffix.lower() in IMAGE_EXTENSIONS:
            old.unlink()
    for path in kept:
        shutil.copy2(path, out_dir / path.name)

    return {**found, "scores": scores, "paths": kept, "count": len(paths), "out_dir": out_dir}

def get_moving_focus_frames(root_dir: Path = ROOT_DIR, slope_fraction: float = SLOPE_FRACTION,
                            plot: bool = True, show: bool = True) -> dict[str, dict]:
    """
    Standalone: for every Well_x folder in root_dir, keeps only the frames where the focus
    is changing (from where the focus score starts going up to where it stops going down)
    and COPIES them to Well_x/Moving Focus. The original images are not touched.
    The flat, out-of-focus frames on both sides are left out.

    With plot=True it also saves moving_focus_frames.png in root_dir, showing each curve
    with the kept frames shaded, so the cut points can be checked.
    Returns, per well, the kept range and the paths of the kept images.
    """
    well_dirs = sorted(
        (d for d in root_dir.iterdir() if d.is_dir() and d.name.startswith("Well_")),
        key=_well_number,
    )
    results = {}
    for well_dir in well_dirs:
        scored = score_images(well_dir)
        if scored is None:
            print(f"{well_dir.name}: no timestamp images")
            continue
        result = _save_moving_focus(well_dir, *scored, slope_fraction)
        results[well_dir.name] = result
        start, end, paths = result["start"], result["end"], scored[0]
        print(f"{well_dir.name}: kept images {start + 1} to {end + 1} of {len(paths)} "
              f"({len(result['paths'])} frames, {paths[start].stem} to {paths[end].stem}), "
              f"peak at image {result['peak'] + 1}")
        print(f"  copied to {result['out_dir']}")

    if plot and results:
        import matplotlib.pyplot as plt   # only needed here

        fig, axes = plt.subplots(len(results), 1, figsize=(12, 3.2 * len(results)), squeeze=False)
        for ax, (name, r) in zip(axes[:, 0], results.items()):
            x = np.arange(1, r["count"] + 1)
            ax.axvspan(r["start"] + 1, r["end"] + 1, color="tab:green", alpha=0.15,
                       label=f"Kept: {r['start'] + 1}-{r['end'] + 1} ({len(r['paths'])} frames)")
            ax.plot(x, r["scores"], color="gray", lw=0.8, label="Focus score")
            ax.plot(x, r["smoothed"], color="black", lw=1.5, label="Smoothed")
            slope = r["slope"] / max(np.abs(r["slope"]).max(), 1e-12)
            ax.plot(x, slope, color="tab:purple", lw=1, alpha=0.6, label="Slope (scaled)")
            ax.axhline(0, color="gray", lw=0.5)
            ax.set_title(f"{name}: kept {len(r['paths'])} of {r['count']} frames", fontsize=10)
            ax.set_xlabel("Image in sweep")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7, loc="upper right")
        fig.suptitle(f"Moving focus frames ({root_dir.name}), slope fraction {slope_fraction}")
        fig.tight_layout()
        figure_path = root_dir / "moving_focus_frames.png"
        fig.savefig(figure_path, dpi=110)
        print(f"Figure saved as {figure_path}")
        if show:
            plt.show()
        plt.close(fig)

    return results

def _well_number(folder: Path) -> int:
    match = re.search(r"\d+", folder.name)
    return int(match.group()) if match else 0

def _show(title: str, path: Path) -> None:
    """Shows the image in its own window, scaled so it's comfortable to look at."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    scale = DISPLAY_MAX_SIZE / max(image.shape[:2])
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=interpolation)
    cv2.imshow(title, image)

def main(root_dir: Path = ROOT_DIR, use_moving_focus: bool = True) -> dict[str, dict]:
    """
    Finds the best focus of every Well_x folder in root_dir, picks the deliverable slices,
    prints them and shows the best images.

    With use_moving_focus=True (default) the best focus and the slices come only from the
    frames where the focus changes (Well_x/Moving Focus), so the first and last slices are
    where the focus starts going up and stops going down, not the flat out-of-focus ends.
    If a well has no Moving Focus folder yet, it is made first (see get_moving_focus_frames).
    With use_moving_focus=False every timestamp image of the well is used.
    """
    well_dirs = sorted(
        (d for d in root_dir.iterdir() if d.is_dir() and d.name.startswith("Well_")),
        key=_well_number,
    )
    if not well_dirs:
        print(f"No Well_x folders in {root_dir}")
        return {}

    results = {}
    for well_dir in well_dirs:
        source_dir = well_dir
        if use_moving_focus:
            source_dir = well_dir / MOVING_FOCUS_DIR
            if not source_dir.is_dir() or not timestamp_images(source_dir):
                scored = score_images(well_dir)
                if scored is None:
                    print(f"{well_dir.name}: no timestamp images")
                    continue
                print(f"{well_dir.name}: no Moving Focus folder yet, making it")
                _save_moving_focus(well_dir, *scored)

        best = find_best_focus(source_dir)
        if best is None:
            print(f"{well_dir.name}: no timestamp images")
            continue
        if use_moving_focus:
            print(f"{well_dir.name}: using the {best['count']} frames in {MOVING_FOCUS_DIR}")
        results[well_dir.name] = best
        print(f"  best focus {best['timestamp']} "
              f"(image {best['index'] + 1} of {best['count']}, score {best['score']:.3f}, "
              f"Laplacian var {best['laplacian']:.1f}, Tenengrad {best['tenengrad']:.1f})")

        # Pick the slices to deliver and copy them to Deliverable Image/Slices
        indices, spacing = select_slices(best["count"], best["index"])
        out_dir = save_slices(well_dir, best["paths"], indices)
        best["slices"] = [best["paths"][i] for i in indices]
        print(f"  {len(indices)} slices ({spacing}): images {[i + 1 for i in indices]}")
        print(f"  saved in {out_dir}")

    # Show each well's best image, one after another: press any key for the next one
    print("\nShowing the best image of each well. Press any key for the next one, Esc to stop.")
    for well_name, best in results.items():
        title = f"{well_name} - best focus {best['timestamp']}"
        _show(title, best["path"])
        key = cv2.waitKey(0)
        cv2.destroyWindow(title)
        if key == 27:  # Esc
            break
    cv2.destroyAllWindows()
    return results


if __name__ == "__main__":
    # main()
    # plot_focus_curves()     # uncomment to plot the focus score of every well
    get_moving_focus_frames()   # uncomment to copy only the frames where focus changes
