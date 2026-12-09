# Context: Detecting the oocyte in each well without template matching

## Background

- **System:** automated microscope imaging a **12-well dish** of bovine oocytes (embryos later). An XY stage moves between wells; a Z motor moves the focus.
- **Goal of the routine:** for every well, capture a z-stack (about 25 focal planes, 16 minimum) of the oocyte as fast as possible (target: 40 s to 2 min for the whole dish). The stack is captured as one continuous z sweep, with a thread grabbing frames from the camera during the motion.
- **Why detection is needed:** at full resolution the camera only reaches about 5 fps, too slow for a sweep. With a small ROI (region of interest) around the oocyte it reaches about 82.8 fps. So before each sweep, the routine takes one full-sensor frame, finds the oocyte, and sets the ROI around it.
- **Camera:** Allied Vision Alvium G5-2040 (Sony IMX541 sensor, monochrome, 4512 × 4512 px, 2.74 µm pixels), controlled through VmbPy.
- **Optics:** 10× relief-contrast (RC) objective, NA 0.3, with a 100 mm tube lens (effective magnification about 5.56× if the objective is designed for a 180 mm tube lens). The oocyte is about 155 µm across including the zona pellucida, so it takes up roughly **400–650 px** of the 4512 px frame.
- **Current method:** template matching (OpenCV `matchTemplate`, `TM_CCOEFF_NORMED`, on images downscaled to 0.25, against a folder of cropped oocyte templates). It finds the right cell **about 80% of the time**.
- **Constraint:** computer-vision-only methods first; a trained AI detector is a possible later step. **Hough circles are ruled out**, because some embryos are not circular.

## The test images

12 full-sensor images, one per well, all taken at the **same z position** (`Well_1_initz_12.62.png` … `Well_12_initz_12.62.png`, 4512 × 4512, saved as 3-channel 8-bit PNGs with identical channels). The images themselves are attached separately. What they show:

- **Focus varies:** since z is the same for every well but the oocyte's height in each well isn't, some oocytes are sharp and others are clearly out of focus (wells 6, 10, 11 and 12 are the blurriest).
- **Position varies:** the oocyte sits in a different place in every image, anywhere in the central part of the field.
- **Uneven illumination:** a strong brightness gradient, with a dark region in the lower-left of most frames (the well wall and vignetting).
- **Static dirt:** dust and debris on the optics appear at the **same position in every image**.
- **Distractors:** small bright bubbles (well 1), scratches and long linear marks (well 2), and other debris inside the well.
- **Shape:** the oocyte in well 9 is not round and has a second blob next to it.

## Why template matching struggles here

Template matching scores how similar a patch looks to a stored example. It breaks down when the cell looks different from the templates: out of focus, a different shape, a different brightness, or with the illumination gradient across it. Adding more templates helps but never covers every case, and each one adds processing time.

## The algorithm

The approach doesn't look for a particular shape. It looks for **the strongest cell-sized area of texture or contrast** in the parts of the image that can be trusted. An oocyte, whether sharp or blurred, round or not, is a large structured object, whereas the background is mostly flat once the dirt and illumination are removed.

It runs on a downscaled grayscale copy (scale 0.25, so 4512 → 1128 px). The expected cell radius at that scale is `radius = CELL_DIAMETER * SCALE / 2` = 40 px.

**0. Background (once per dish).** Take the **pixel-wise median of all 12 wells**. The oocyte is in a different place in every well, so it disappears from the median. What's left is what's identical in every frame: the dirt on the optics and the average illumination pattern.

**1. Flat-field correction.** Divide each image by that background: `flat = image / (background + 1)`. The static dirt and the vignetting cancel out, leaving what's unique to this well.

**2. High-pass filter.** Subtract a heavy blur (sigma = 4 × radius) to remove what changes from well to well but is larger than a cell: the edge of the well and the remaining brightness gradient.

**3. Contrast cap.** Clip the image to its 99th percentile of absolute value. Without this, a tiny but extremely bright object (a bubble) can outscore a larger but fainter cell. With the cap, only the *size* of a high-contrast area counts, not how extreme a few pixels are.

**4. Local contrast ("energy").** Compute the local standard deviation in a window about the size of the cell (Gaussian, sigma = radius / 2). This is high wherever there is structure, whether the cell looks dark or bright, sharp or blurred.

**5. Masking unreliable areas.** Set the energy to zero in:
- areas that are **dark in this frame** (the well wall): below 25% of the bright level, after a heavy blur;
- areas that are **dark in the background**: dividing by a near-black background in step 1 amplifies everything there into strong false contrast;
- a margin around both (dilation by 2 × radius) and a border of one radius around the image.

**6. Peak.** The location of the maximum of the masked energy map is the cell. A **confidence** score is the peak divided by the median energy of the valid area. Below 3.0 the result is treated as "no cell found."

**7. Bounding box.** Take the connected region around the peak where the energy is at least 50% of the peak, and use its bounding box, scaled back to full resolution. Because the box follows whatever shape is there, non-round cells get a matching box.

### Core code (from `Tests.py`)

```python
SCALE = 0.25                    # detection runs on a 1/4 size image (4512 -> 1128 px)
CELL_DIAMETER = 320             # approximate cell diameter in full-resolution pixels
DARK_FRACTION = 0.25            # darker than this fraction of the bright level = well wall
CONTRAST_CAP_PERCENTILE = 99.0  # contrast above this percentile is capped
CONFIDENCE_THRESH = 3.0         # peak / median contrast below this = "no cell found"

def _build_background(smalls):
    return np.median(np.stack(smalls), axis=0).astype(np.float32)

def _detect(small, background, radius):
    flat = small / (background + 1.0)                                   # 1. flat-field
    flat -= cv2.GaussianBlur(flat, (0, 0), 4 * radius)                  # 2. high-pass
    cap = np.percentile(np.abs(flat), CONTRAST_CAP_PERCENTILE)          # 3. contrast cap
    flat = np.clip(flat, -cap, cap)

    mean = cv2.GaussianBlur(flat, (0, 0), radius / 2)                   # 4. local std
    var = cv2.GaussianBlur(flat * flat, (0, 0), radius / 2) - mean * mean
    energy = np.sqrt(np.clip(var, 0, None))

    lighting = cv2.GaussianBlur(small, (0, 0), 2 * radius)              # 5. masking
    background_lighting = cv2.GaussianBlur(background, (0, 0), 2 * radius)
    dark = (lighting < DARK_FRACTION * np.percentile(lighting, 99)) | \
           (background_lighting < DARK_FRACTION * np.percentile(background_lighting, 99))
    dark = dark.astype(np.uint8)
    margin = int(2 * radius) | 1
    dark = cv2.dilate(dark, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin, margin)))
    border = int(radius)
    dark[:border, :] = dark[-border:, :] = dark[:, :border] = dark[:, -border:] = 1
    energy[dark > 0] = 0

    peak_y, peak_x = np.unravel_index(np.argmax(energy), energy.shape)  # 6. peak
    peak = energy[peak_y, peak_x]
    median = np.median(energy[energy > 0]) if np.any(energy > 0) else 1e-6
    confidence = float(peak / max(median, 1e-6))

    region = (energy >= 0.5 * peak).astype(np.uint8)                    # 7. box
    _, labels, stats, _ = cv2.connectedComponentsWithStats(region)
    x, y, w, h, _ = stats[labels[peak_y, peak_x]]
    box = tuple(int(round(v / SCALE)) for v in (x, y, w, h))
    return box, confidence, energy
```

## How it was developed

The first version had steps 1, 2, 4 and 6 only. It found the cell in **9 of 12** images:

- **Well 1:** picked a small, very bright bubble instead of the cell. Fixed by the **contrast cap** (step 3).
- **Wells 2 and 3:** picked the lower-left corner. That region is dark in most wells, so the background is nearly black there, and the division in step 1 blew up every small variation into strong contrast. Fixed by **masking areas that are dark in the background**, plus the image border (step 5).

## Results

After the fixes, the cell was found correctly in **12 of 12** images (checked visually on annotated copies). Boxes are in full-resolution pixels (x, y, width, height):

| Well | Box | Confidence |
|---|---|---|
| 1 | (2048, 2188, 484, 388) | 22.13 |
| 2 | (2316, 2408, 480, 368) | 13.36 |
| 3 | (2168, 1592, 392, 408) | 28.39 |
| 4 | (1968, 1804, 412, 392) | 16.56 |
| 5 | (2644, 1944, 448, 448) | 20.08 |
| 6 | (3032, 2644, 456, 412) | 9.20 |
| 7 | (1768, 1260, 476, 468) | 13.74 |
| 8 | (2672, 1632, 400, 404) | 19.15 |
| 9 | (2612, 1888, 452, 624) | 13.77 |
| 10 | (3164, 2324, 444, 412) | 13.77 |
| 11 | (2468, 1668, 460, 524) | 10.20 |
| 12 | (3268, 1780, 404, 444) | 10.71 |

The lowest confidence (9.20, well 6, one of the blurriest) is about 3× the threshold.

## Limitations and open points

- **Small test set:** 12 images from one dish at one z position. The confidence margin should be checked on more dishes and z positions before relying on it.
- **Needs all wells for the background:** the median background requires the frames of every well first. That fits a two-cycle routine (visit all wells to detect, then all wells to sweep). For a single-cycle routine, the background has to be built once (for example, from a previous run or an empty dish) and reused, which only works while the dirt on the optics doesn't change.
- **Box size:** the boxes come out at about 390–620 px, somewhat tighter than the 500–650 px ROI used for the sweeps, so they need padding before becoming an ROI. In well 9 the box also includes a neighboring blob.
- **One cell per well:** it returns only the strongest peak. Several cells in one well would need peak-finding with non-maximum suppression.
- **Tuning:** `CELL_DIAMETER` was estimated from these images (it sets the scale of every filter). Larger embryos at later stages may need a different value.
- **Speed:** it runs on a 1128 × 1128 image with a handful of Gaussian blurs, so it takes milliseconds to tens of milliseconds, comparable to or faster than template matching with several templates.

## Tools in the repo

- `Tests.py` → `detect_oocytes(path, save_dir=None)`: runs the detection on every image in a folder and shows each result in a cv2 window (green box = found, red = below the confidence threshold). With `save_dir`, it saves annotated JPGs instead.
- `Tests.py` → `show_detection_steps(path, save_dir=None)`: shows a 3 × 3 grid per image with the output of each step (original, background, flat-field, high-pass, contrast cap, local contrast, ignored areas, masked contrast with the peak, final result). Useful to see why a detection succeeded or failed.
