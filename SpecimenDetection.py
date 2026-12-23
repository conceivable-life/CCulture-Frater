"""
Finds the oocyte / embryo in ONE full-FOV frame (no other wells needed), so the ROI can be
set as soon as the stage reaches a well. Works on full-resolution frames (4512 x 4512,
binning 1) and on binned frames (1128 x 1128, binning 4), each with its own settings
(FULL_RES and BINNED below); detect_specimen picks the right one from the image width.

Two stages:

  1. Candidates (564 px image, fast): where is there a cell-sized patch with more edges
     inside it than in the ring around it? Edges are measured on a flat-fielded image
     (divided by its own lighting), capped so one very contrasted speck can't dominate, and
     patches whose edges all point the same way (scratches, the well wall, streaks) are
     penalised. The best few peaks are kept.

  2. Verification: around each candidate the image is unwrapped into polar coordinates
     (rows = angle, columns = distance from the candidate). A cell has a membrane / zona
     edge in EVERY direction, so for every angle we take the strongest radial edge in the
     cell-size range and score the candidate with the MEDIAN of those over all angles.
     Bubbles, specks and debris clusters are too small or only have edges in a few
     directions; scratches only in two. The median rewards a closed outline without needing
     it to be a perfect circle.
     The per-angle edge positions give the outline: a robust circle fit gives the center,
     and the outline points give the box.

This file is the method the routine uses. New methods are tried in SpecimenDetTestMethods.py and
moved here once they work better; the tools to test them on image folders (test_detection,
compare_resolutions, bin_dataset) are in Tests.py.

API (what Routine.py and CultureTest.py use):
  locate_specimen(frame, specimens=1) -> list of `specimens` Detections, best first: found or not,
                                      confidence, center / box in sensor pixels (and in the frame's
                                      pixels), and Detection.to_log()
  draw_detection(frame, ...)       -> the frame with the detection drawn (for the log)
  detection_steps_image(frame, ...)-> one image with what every stage did (for the log)
The method itself: detect_specimen(image, steps, specimens=1) -> list of (box, center, confidence) in
pixels of the image given; to_full_res converts a binned frame's result to sensor pixels.
"""
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


@dataclass(frozen=True)
class DetectionSettings:
    """
    Everything resolution-dependent. Distances are in pixels OF THE INPUT IMAGE these
    settings are for; scales are relative to that image.
    """
    name: str
    input_size: int                 # image width these settings are made for
    # Stage 1: candidates
    candidate_scale: float          # stage 1 image = input * this
    candidate_radii: tuple          # specimen radii tried
    candidate_blur: float           # pre-blur before the edge filter
    edge_cap_percentile: float      # edge strength above this percentile is capped
    n_candidates: int               # peaks of stage 1 passed on to stage 2
    # Stage 2: verification
    verify_scale: float             # stage 2 image = input * this
    min_radius: float               # outline searched between these distances from the
    max_radius: float               # candidate (cell + zona is ~210-380 full-res px across)
    n_angles: int                   # directions the outline is sampled in
    polar_blur: float               # smoothing of the unwrapped image before the edge search
    # Both
    lighting_sigma: float           # blur used as the lighting estimate
    dark_floor: float               # lighting never taken below this fraction of the bright level
    confidence_thresh: float        # outline contrast (noise units) below this = "no specimen"

    @property
    def binning(self) -> float:
        return SENSOR_SIZE / self.input_size


SENSOR_SIZE = 4512                  # px, full sensor width at binning 1

# Each was tuned on its own on the 18 frames of the AI dataset (compare_resolutions).
# Confidences are in noise units of each one's verification image, so the thresholds of
# the two are NOT comparable: each sits between that resolution's weakest real specimen
# and its strongest distractor.

# Full-resolution frames, 4512 x 4512 (binning 1). Verifies at 1/2 (2256 px) to use the
# extra detail; at 1/4 it would see exactly what the binned frame shows.
FULL_RES = DetectionSettings(
    name="full res 4512", input_size=4512,
    candidate_scale=0.125, candidate_radii=(88, 112, 140, 172, 208), candidate_blur=6.4,
    edge_cap_percentile=98.0, n_candidates=6,
    verify_scale=0.5, min_radius=80, max_radius=260, n_angles=72, polar_blur=4.0,
    lighting_sigma=100, dark_floor=0.15, confidence_thresh=2.1,
)

# Binned frames, 1128 x 1128 (binning 4). Verifies on the whole 1128 frame.
BINNED = DetectionSettings(
    name="binned 1128", input_size=1128,
    candidate_scale=0.5, candidate_radii=(22, 28, 35, 43, 52), candidate_blur=1.6,
    edge_cap_percentile=98.0, n_candidates=6,
    verify_scale=1.0, min_radius=20, max_radius=65, n_angles=72, polar_blur=1.0,
    lighting_sigma=25, dark_floor=0.15, confidence_thresh=7.0,
)

SETTINGS = (FULL_RES, BINNED)


# Subtasks
def settings_for(image: np.ndarray) -> DetectionSettings:
    """The settings made for the closest image width."""
    width = image.shape[1]
    best = min(SETTINGS, key=lambda s: abs(np.log(width / s.input_size)))
    if abs(width / best.input_size - 1) > 0.1:
        raise ValueError(f"No detection settings for {width}0 px wide images "
                         f"(have {[s.input_size for s in SETTINGS]})")
    return best

def to_full_res(box, center, settings: DetectionSettings):
    """Box and center of a binned frame -> sensor (binning 1) pixels."""
    b = settings.binning
    pix = lambda v: (v + 0.5) * b - 0.5           # center of a binned pi1xel in sensor pixels
    x, y, w, h = box
    return ((int(round(pix(x - 0.5) + 0.5)), int(round(pix(y - 0.5) + 0.5)),
             int(round(w * b)), int(round(h * b))),
            (int(round(pix(center[0]))), int(round(pix(center[1])))))

def _to_work(v, scale):
    """Input pixel coordinate -> coordinate in an image resized by scale (pixel centers line up)."""
    return (v + 0.5) * scale - 0.5

def _to_input(v, scale):
    return (v + 0.5) / scale - 0.5

def _flat_field(gray: np.ndarray, scale: float, cfg: DetectionSettings) -> np.ndarray:
    """Resizes and divides by the frame's own lighting, so the background is ~1 everywhere."""
    small = gray if scale == 1 else cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small = small.astype(np.float32)
    lighting = _smooth_lighting(small, cfg.lighting_sigma * scale)
    return small / np.maximum(lighting, cfg.dark_floor * np.percentile(lighting[::4, ::4], 99))

def _smooth_lighting(image: np.ndarray, sigma: float) -> np.ndarray:
    """
    Gaussian blur with a large sigma, done on a shrunken copy (much faster, same result for
    blurs this wide: the lighting has no fine detail).
    """
    factor = max(1, int(sigma / 6))
    if factor == 1:
        return cv2.GaussianBlur(image, (0, 0), sigma)
    tiny = cv2.resize(image, None, fx=1 / factor, fy=1 / factor, interpolation=cv2.INTER_AREA)
    tiny = cv2.GaussianBlur(tiny, (0, 0), sigma / factor)
    return cv2.resize(tiny, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)

def _disk(r: int) -> np.ndarray:
    k = np.zeros((2 * r + 1, 2 * r + 1), np.float32)
    cv2.circle(k, (r, r), r, 1, -1)
    return k / k.sum()

def _ring(r_in: int, r_out: int) -> np.ndarray:
    k = np.zeros((2 * r_out + 1, 2 * r_out + 1), np.float32)
    cv2.circle(k, (r_out, r_out), r_out, 1, -1)
    cv2.circle(k, (r_out, r_out), r_in, 0, -1)
    return k / k.sum()

def _noise_level(flat: np.ndarray) -> float:
    """
    Typical pixel-to-pixel difference of the background (median absolute difference).
    Saturated pixels (flat, no information) are left out so they don't make it ~0.
    """
    diff = np.abs(np.diff(flat, axis=1))
    valid = diff[diff > 1e-4]
    return float(np.median(valid)) if valid.size else 1e-3

def _find_candidates(flat: np.ndarray, cfg: DetectionSettings, steps: dict = None) -> list:
    """
    Stage 1. Score map = (edges inside a disk - edges in the ring around it) * isotropy,
    best over the candidate radii. Returns up to n_candidates (x, y, score) in input px.
    """
    s = cfg.candidate_scale
    blurred = cv2.GaussianBlur(flat, (0, 0), cfg.candidate_blur * s)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1)
    g = np.sqrt(gx * gx + gy * gy)

    # Cap: past this, only HOW MUCH of the area has edges counts, not how strong they are
    cap = np.percentile(g, cfg.edge_cap_percentile)
    k = np.minimum(1.0, cap / (g + 1e-9))
    gx, gy, g = gx * k, gy * k, g * k

    maps = []
    for radius in cfg.candidate_radii:
        r = max(2, int(round(radius * s)))
        inside = cv2.filter2D(g, -1, _disk(r), borderType=cv2.BORDER_REFLECT)
        around = cv2.filter2D(g, -1, _ring(int(1.4 * r), int(2.4 * r)), borderType=cv2.BORDER_REFLECT)
        # Structure tensor: coherence ~1 when all edges point one way (line), ~0 for a cell
        jxx = cv2.filter2D(gx * gx, -1, _disk(r), borderType=cv2.BORDER_REFLECT)
        jyy = cv2.filter2D(gy * gy, -1, _disk(r), borderType=cv2.BORDER_REFLECT)
        jxy = cv2.filter2D(gx * gy, -1, _disk(r), borderType=cv2.BORDER_REFLECT)
        coherence = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-9)
        maps.append((inside - around) * (1 - coherence))
    stack = np.stack(maps)
    score = stack.max(axis=0)
    best_radius = np.asarray(cfg.candidate_radii)[stack.argmax(axis=0)]

    candidates, work = [], score.copy()
    for _ in range(cfg.n_candidates):
        y, x = np.unravel_index(np.argmax(work), work.shape)
        if work[y, x] <= 0:
            break
        candidates.append((_to_input(x, s), _to_input(y, s), float(work[y, x])))
        cv2.circle(work, (int(x), int(y)), int(2 * best_radius[y, x] * s), -1e9, -1)

    if steps is not None:
        steps.update(candidate_edges=g, candidate_score=score, candidates=candidates)
    return candidates

def _polar_outline(padded: np.ndarray, pad: int, cx: float, cy: float, noise: float,
                   cfg: DetectionSettings):
    """
    Unwraps the verification image around (cx, cy) (input px) and finds, for every angle,
    the strongest radial edge between min_radius and max_radius.
    Returns (score, edge strength per angle in noise units, edge radius per angle in input px).
    """
    s = cfg.verify_scale
    r_max = int(np.ceil(1.1 * cfg.max_radius * s))
    center = (_to_work(cx, s) + pad, _to_work(cy, s) + pad)
    polar = cv2.warpPolar(padded, (r_max, cfg.n_angles), center, r_max,
                          cv2.WARP_POLAR_LINEAR + cv2.INTER_LINEAR)    # rows = angle, cols = radius
    polar = cv2.GaussianBlur(polar, (0, 0), cfg.polar_blur * s)
    radial_edge = np.abs(np.diff(polar, axis=1)) / noise
    lo, hi = int(cfg.min_radius * s), int(np.ceil(cfg.max_radius * s))
    band = radial_edge[:, lo:hi]
    strength = band.max(axis=1)
    radius = (band.argmax(axis=1) + lo + 0.5) / s
    return float(np.median(strength)), strength, radius

def _fit_outline(cx: float, cy: float, strength: np.ndarray, radius: np.ndarray,
                 cfg: DetectionSettings):
    """
    Outline points from the polar search -> robust circle fit (drops weak angles and points
    far from the fitted circle). Returns (center x, center y, radius, outline points (N, 2)).
    """
    angles = np.arange(len(radius)) * 2 * np.pi / len(radius)
    pts = np.column_stack([cx + radius * np.cos(angles), cy + radius * np.sin(angles)])
    keep = strength >= 0.5 * np.median(strength)
    min_points = max(8, len(radius) // 9)
    tolerance = 15.0 / cfg.binning                    # 15 sensor px
    fit = (cx, cy, float(np.median(radius)))
    for _ in range(3):
        if keep.sum() < min_points:
            break
        x, y = pts[keep, 0], pts[keep, 1]
        # algebraic circle fit: x^2 + y^2 + D x + E y + F = 0
        A = np.column_stack([x, y, np.ones_like(x)])
        D, E, F = np.linalg.lstsq(A, -(x * x + y * y), rcond=None)[0]
        fx, fy = -D / 2, -E / 2
        fr = np.sqrt(max(fx * fx + fy * fy - F, 1.0))
        fit = (float(fx), float(fy), float(fr))
        residual = np.abs(np.hypot(pts[:, 0] - fx, pts[:, 1] - fy) - fr)
        keep = keep & (residual < max(tolerance, 2.5 * np.median(residual[keep])))
    return fit[0], fit[1], fit[2], pts[keep] if keep.sum() >= min_points else pts


# Proper task
def detect_specimen(image: np.ndarray, steps: dict = None, settings: DetectionSettings = None,
                    specimens: int = 1) -> list:
    """
    Finds the oocyte(s) / embryo(s) in a single full-FOV frame (gray or BGR), 4512 or 1128 px wide.
    settings: None = FULL_RES or BINNED depending on the image width.
    specimens: how many to look for. The best `specimens` verified candidates are taken; a candidate
    centered within min_radius of one already taken is the same specimen, so it's skipped.

    Returns a list of `specimens` (box, center, confidence), best first:
      box        = (x, y, w, h) around the specimen's outline, in pixels of this image
      center     = (x, y) of the middle of the specimen, in pixels of this image
                   (center the ROI here; to_full_res converts a binned frame's result)
      confidence = median contrast of the outline over all directions, in noise units;
                   below settings.confidence_thresh means "no specimen found"
    If there are fewer candidates than specimens, the missing ones are (0, 0, 0, 0), frame center, 0.
    If steps is a dict, the intermediate results are stored in it (for debugging): "outline" and
    "circle" are the best one's, "specimens" has the box / center / confidence / circle / outline of each.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    cfg = settings or settings_for(gray)
    h_img, w_img = gray.shape

    # Stage 1: candidates
    candidates = _find_candidates(_flat_field(gray, cfg.candidate_scale, cfg), cfg, steps)

    # Stage 2: verify every candidate. The image is padded by repeating its edge, so a
    # specimen cut by the frame border doesn't get a fake edge there.
    flat = _flat_field(gray, cfg.verify_scale, cfg)
    noise = _noise_level(flat)
    pad = int(np.ceil(1.2 * cfg.max_radius * cfg.verify_scale))
    padded = cv2.copyMakeBorder(flat, pad, pad, pad, pad, cv2.BORDER_REPLICATE)

    results = []
    for cx, cy, _ in candidates:
        score, strength, radius = _polar_outline(padded, pad, cx, cy, noise, cfg)
        # Refine: re-centre on the fitted outline and measure again from there
        fx, fy, _, _ = _fit_outline(cx, cy, strength, radius, cfg)
        if np.hypot(fx - cx, fy - cy) < cfg.max_radius:
            score2, strength2, radius2 = _polar_outline(padded, pad, fx, fy, noise, cfg)
            if score2 >= score:
                cx, cy, score, strength, radius = fx, fy, score2, strength2, radius2
        results.append((score, cx, cy, strength, radius))

    results.sort(key=lambda r: r[0], reverse=True)

    # The best `specimens` results, skipping any centered on one already picked (same specimen)
    picked = []                         # indices into results
    for i, (_, cx, cy, _, _) in enumerate(results):
        if len(picked) == specimens:
            break
        if all(np.hypot(cx - results[j][1], cy - results[j][2]) >= cfg.min_radius for j in picked):
            picked.append(i)

    found = []
    for i in picked:
        score, cx, cy, strength, radius = results[i]
        fx, fy, fr, outline = _fit_outline(cx, cy, strength, radius, cfg)
        # Box: around the outline points (follows non-round shapes), clipped to the frame
        x0, y0 = np.clip(outline.min(axis=0), 0, [w_img, h_img])
        x1, y1 = np.clip(outline.max(axis=0), 0, [w_img, h_img])
        found.append({"box": (int(round(x0)), int(round(y0)), int(round(x1 - x0)), int(round(y1 - y0))),
                      "center": (int(round(np.clip(fx, 0, w_img - 1))), int(round(np.clip(fy, 0, h_img - 1)))),
                      "confidence": float(score), "circle": (fx, fy, fr), "outline": outline})
    # Fewer candidates than specimens: the missing ones are "not found"
    while len(found) < specimens:
        found.append({"box": (0, 0, 0, 0), "center": (w_img // 2, h_img // 2), "confidence": 0.0,
                      "circle": (w_img / 2, h_img / 2, 0.0), "outline": np.empty((0, 2))})

    if steps is not None:
        not_picked = [r[0] for i, r in enumerate(results) if i not in picked]
        steps.update(settings=cfg, verified=[(float(r[0]), float(r[1]), float(r[2])) for r in results],
                     picked=picked, specimens=found, outline=found[0]["outline"], circle=found[0]["circle"],
                     noise=noise, runner_up=float(not_picked[0]) if not_picked else 0.0)
    return [(f["box"], f["center"], f["confidence"]) for f in found]


# Display
def draw_detection(image: np.ndarray, box, center, confidence: float, label: str = "",
                   threshold: float = None, roi_size: tuple = (608, 600), size: int = None,
                   steps: dict = None) -> np.ndarray:
    """
    The frame with the detection drawn on it (BGR): green box = found, red = below threshold,
    blue rectangle = the ROI, yellow dots = outline (if steps given), gray circles = rejected
    candidates (if steps given). Works for full-res and binned frames: box / center in pixels
    of this image, roi_size = (width, height) in SENSOR pixels (the sweep ROI is always at binning 1).
    threshold None = the confidence threshold of the settings for this image width.
    size = output width in px (None = same as the image).
    """
    cfg = steps.get("settings") if steps else None
    cfg = cfg or settings_for(image)
    threshold = cfg.confidence_thresh if threshold is None else threshold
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
    u = 1 / cfg.binning                               # sensor px -> px of this image
    line = max(1, s(12 * u))

    if steps is not None:
        picked = steps.get("picked", [0])
        for i, (score, x, y) in enumerate(steps.get("verified", [])):
            if i in picked:             # the specimen(s) taken: drawn below, not as rejected
                continue
            cv2.circle(annotated, (s(x), s(y)), max(2, s(60 * u)), (160, 160, 160), max(1, s(6 * u)))
            cv2.putText(annotated, f"{score:.0f}", (s(x + 70 * u), s(y)), cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.3, 2.5 * u * factor), (160, 160, 160), max(1, s(6 * u)))
        # Outline of every specimen taken (several when looking for more than 1)
        outlines = [f["outline"] for f in steps["specimens"]] if "specimens" in steps else [steps.get("outline", [])]
        for outline in outlines:
            for x, y in outline:
                cv2.circle(annotated, (s(x), s(y)), max(1, s(10 * u)), (0, 255, 255), -1)

    x, y, w, h = box
    cv2.rectangle(annotated, (s(x), s(y)), (s(x + w), s(y + h)), color, line)
    cx, cy = center
    rw, rh = roi_size[0] * u / 2, roi_size[1] * u / 2
    cv2.rectangle(annotated, (s(cx - rw), s(cy - rh)), (s(cx + rw), s(cy + rh)), (255, 0, 0), max(1, s(8 * u)))
    cv2.putText(annotated, f"{label}  conf {confidence:.1f}{'' if found else '  NOT FOUND'}",
                (s(60 * u), s(160 * u)), cv2.FONT_HERSHEY_SIMPLEX, max(0.4, 4 * u * factor), color, line)
    return annotated


# =====================================================================================
# API: what the routine calls
# =====================================================================================

@dataclass
class Detection:
    """One detection. center / box in sensor (binning 1) pixels; *_in_frame in pixels of the frame given."""
    found: bool                 # confidence >= threshold
    confidence: float           # outline contrast in noise units (see detect_specimen)
    threshold: float
    center: tuple               # (x, y), sensor px: center the camera ROI here
    box: tuple                  # (x, y, w, h), sensor px
    center_in_frame: tuple
    box_in_frame: tuple
    radius: float               # radius of the fitted outline, sensor px
    runner_up: float            # confidence of the best rejected candidate
    candidates: int             # candidates from stage 1 that were verified
    settings: str               # FULL_RES or BINNED, picked from the frame width
    binning: float
    detect_ms: float            # time of the whole detection (all specimens of the frame)
    specimen: int = 1           # 1 = best of the frame, 2 = second best... (when looking for more than 1)

    @property
    def margin(self) -> float:
        """confidence / runner-up: how close the best distractor came (1 = a tie)."""
        return self.confidence / max(self.runner_up, 1e-6)

    def to_log(self) -> dict:
        """Everything as plain values, for summary.json / results.csv."""
        return {"specimen": self.specimen,
                "confidence": round(self.confidence, 3), "threshold": self.threshold, "passed": self.found,
                "center_px": list(self.center), "box_px": list(self.box), "radius_px": round(self.radius, 1),
                "runner_up": round(self.runner_up, 3), "margin": round(self.margin, 2),
                "candidates": self.candidates, "settings": self.settings, "binning": self.binning,
                "detect_ms": round(self.detect_ms, 1)}

def locate_specimen(frame: np.ndarray, steps: dict = None, threshold: float = None,
                    specimens: int = 1) -> list[Detection]:
    """
    Finds the specimen(s) in one full-FOV frame, full resolution (4512) or binned (1128), and gives
    the results in sensor pixels. threshold: None = the one of the settings for this frame's width.
    specimens: how many to look for (default 1). Returns a list of that many Detections, best first;
    each one has found = its own confidence >= threshold (see detect_specimen for how they're picked).
    steps: a dict to keep the intermediate results in (for detection_steps_image).
    """
    steps = {} if steps is None else steps
    t = perf_counter()
    results = detect_specimen(frame, steps, specimens=specimens)
    detect_ms = (perf_counter() - t) * 1000
    cfg = steps["settings"]
    threshold = cfg.confidence_thresh if threshold is None else threshold
    detections = []
    for number, ((box, center, confidence), picked) in enumerate(zip(results, steps["specimens"]), start=1):
        full_box, full_center = (box, center) if cfg.binning == 1 else to_full_res(box, center, cfg)
        detections.append(Detection(
            found=bool(confidence >= threshold), confidence=float(confidence), threshold=threshold,
            center=tuple(full_center), box=tuple(full_box), center_in_frame=tuple(center), box_in_frame=tuple(box),
            radius=float(picked["circle"][2]) * cfg.binning, runner_up=float(steps["runner_up"]),
            candidates=len(steps.get("verified", [])), settings=cfg.name, binning=cfg.binning,
            detect_ms=detect_ms, specimen=number))
    return detections


# =====================================================================================
# Log images
# =====================================================================================

def _to_view(image: np.ndarray) -> np.ndarray:
    """Any image -> 8-bit BGR, stretched between its 1st and 99th percentile."""
    image = image.astype(np.float32)
    lo, hi = np.percentile(image, (1, 99))
    view = np.clip((image - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(view, cv2.COLOR_GRAY2BGR)

def _heatmap(image: np.ndarray) -> np.ndarray:
    image = np.clip(image.astype(np.float32), 0, None)
    view = np.clip(image / max(float(np.percentile(image, 99.5)), 1e-9) * 255, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(view, cv2.COLORMAP_INFERNO)

def _panel(image: np.ndarray, title: str, size: int) -> np.ndarray:
    tile = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    bar = np.zeros((28, size, 3), np.uint8)
    cv2.putText(bar, title, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return np.vstack([bar, tile])

def detection_steps_image(frame: np.ndarray, steps: dict, detection: Detection, label: str = "",
                          roi_size: tuple = (608, 600), tile_size: int = 320) -> np.ndarray:
    """
    2 x 3 grid (BGR) of what each stage did, for the log. steps = the dict locate_specimen filled.
       1 Frame + stage 1 candidates (numbered by stage 1 score)
       2 Edges, capped (stage 1 input)
       3 Candidate score (disk edges - ring edges) x isotropy
       4 Verified candidates with their confidence (green = chosen)
       5 Polar unwrap of the chosen one: rows = angle, columns = distance; edge per angle in yellow
       6 Zoom: outline points, fitted circle, box and the camera ROI
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    cfg = steps["settings"]
    h_img, w_img = gray.shape
    k = tile_size / w_img                                  # frame px -> tile px
    u = 1 / cfg.binning                                    # sensor px -> frame px
    color = (0, 255, 0) if detection.found else (0, 0, 255)
    p = lambda x, y: (int(round(x * k)), int(round(y * k)))

    # 1. Frame + candidates
    view = cv2.resize(_to_view(gray), (tile_size, tile_size), interpolation=cv2.INTER_AREA)
    for i, (x, y, _) in enumerate(steps.get("candidates", []), start=1):
        cv2.circle(view, p(x, y), 10, (0, 200, 255), 1)
        cv2.putText(view, str(i), (p(x, y)[0] + 11, p(x, y)[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 255), 1)
    panels = [_panel(view, f"1 {label} candidates", tile_size)]

    # 2-3. Stage 1 maps (at candidate_scale)
    panels.append(_panel(_heatmap(steps["candidate_edges"]), "2 Edges (capped)", tile_size))
    score = _heatmap(steps["candidate_score"])
    ks = tile_size / score.shape[1]
    score = cv2.resize(score, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
    for x, y, _ in steps.get("candidates", []):
        sx, sy = _to_work(x, cfg.candidate_scale) * ks, _to_work(y, cfg.candidate_scale) * ks
        cv2.drawMarker(score, (int(round(sx)), int(round(sy))), (0, 255, 0), cv2.MARKER_CROSS, 12, 1)
    panels.append(_panel(score, "3 Candidate score", tile_size))

    # 4. Verified candidates
    view = cv2.resize(_to_view(gray), (tile_size, tile_size), interpolation=cv2.INTER_AREA)
    for i, (conf, x, y) in enumerate(steps.get("verified", [])):
        c = color if i in steps.get("picked", [0]) else (160, 160, 160)
        cv2.circle(view, p(x, y), max(4, int(cfg.max_radius * k)), c, 1)
        cv2.putText(view, f"{conf:.1f}", (p(x, y)[0] + 6, p(x, y)[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, c, 1)
    panels.append(_panel(view, f"4 Verified (threshold {detection.threshold})", tile_size))

    # 5. Polar unwrap around the chosen candidate (same unwrap as the verification)
    if steps.get("verified"):
        _, cx, cy = steps["verified"][0]
        s = cfg.verify_scale
        flat = _flat_field(gray, s, cfg)
        pad = int(np.ceil(1.2 * cfg.max_radius * s))
        padded = cv2.copyMakeBorder(flat, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        r_max = int(np.ceil(1.1 * cfg.max_radius * s))
        polar = cv2.warpPolar(padded, (r_max, cfg.n_angles), (_to_work(cx, s) + pad, _to_work(cy, s) + pad),
                              r_max, cv2.WARP_POLAR_LINEAR + cv2.INTER_LINEAR)
        _, _, radius = _polar_outline(padded, pad, cx, cy, steps["noise"], cfg)
        view = cv2.resize(_to_view(polar), (tile_size, tile_size), interpolation=cv2.INTER_NEAREST)
        kx, ky = tile_size / r_max, tile_size / cfg.n_angles
        for edge in (cfg.min_radius, cfg.max_radius):
            x = int(edge * s * kx)
            cv2.line(view, (x, 0), (x, tile_size), (255, 120, 0), 1)
        for row, r in enumerate(radius):
            cv2.circle(view, (int(r * s * kx), int((row + 0.5) * ky)), 2, (0, 255, 255), -1)
        panels.append(_panel(view, "5 Polar: angle x distance", tile_size))
    else:
        panels.append(_panel(np.zeros((tile_size, tile_size, 3), np.uint8), "5 No candidate", tile_size))

    # 6. Zoom on the result
    fx, fy, fr = steps["circle"]
    half = int(max(1.5 * cfg.max_radius, max(roi_size) * u))
    x0 = int(np.clip(fx - half, 0, max(w_img - 2 * half, 0)))
    y0 = int(np.clip(fy - half, 0, max(h_img - 2 * half, 0)))
    zoom = _to_view(gray)[y0:y0 + 2 * half, x0:x0 + 2 * half].copy()
    kz = tile_size / max(zoom.shape[1], 1)
    zoom = cv2.resize(zoom, (tile_size, tile_size), interpolation=cv2.INTER_LINEAR)
    q = lambda x, y: (int(round((x - x0) * kz)), int(round((y - y0) * kz)))
    for x, y in steps.get("outline", []):
        cv2.circle(zoom, q(x, y), 2, (0, 255, 255), -1)
    if fr > 0:
        cv2.circle(zoom, q(fx, fy), int(round(fr * kz)), (255, 255, 0), 1)
    bx, by, bw, bh = detection.box_in_frame
    cv2.rectangle(zoom, q(bx, by), q(bx + bw, by + bh), color, 2)
    cx, cy = detection.center_in_frame
    rw, rh = roi_size[0] * u / 2, roi_size[1] * u / 2
    cv2.rectangle(zoom, q(cx - rw, cy - rh), q(cx + rw, cy + rh), (255, 0, 0), 2)
    panels.append(_panel(zoom, f"6 Result conf {detection.confidence:.1f} margin {detection.margin:.1f}x", tile_size))

    return np.vstack([np.hstack(panels[0:3]), np.hstack(panels[3:6])])
