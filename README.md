# edgecorner

The Canny edge detector and the Harris corner detector, written from scratch in Python with NumPy. No OpenCV or SciPy in the algorithms: every step, from the 2D convolution up, is implemented and tested here.

## What it does

The code is split by job. Each step is a small function that can be used and tested on its own.

| File | Contents |
|---|---|
| [`edgecorner/filters.py`](edgecorner/filters.py) | Shared building blocks: `convolve2d`, `gaussian_kernel`, `gaussian_blur`, `sobel` |
| [`edgecorner/canny.py`](edgecorner/canny.py) | Canny: `angle_to_direction`, `non_max_suppression`, `hysteresis`, `canny` |
| [`edgecorner/harris.py`](edgecorner/harris.py) | Harris: `harris` |
| [`edgecorner/io.py`](edgecorner/io.py) | `load_grayscale` |

Both detectors import their blur and gradients from `filters.py`, so each building block is written and tested once.

**Canny edge detection:** `canny(image, size, sigma, low, high)` returns a True/False edge map.

| Step | Function | What it does |
|---|---|---|
| 1. Smooth | `gaussian_kernel`, `gaussian_blur` | Builds a `size × size` Gaussian kernel whose weights sum to 1, and blurs the image with it to remove noise |
| 2. Gradients | `sobel` | Sobel derivatives `gx` (right minus left) and `gy` (bottom minus top) |
| 3. Strength and direction | inside `canny` | Magnitude `√(gx² + gy²)` and angle `arctan2(gy, gx)` |
| 4. Thin the edges | `angle_to_direction`, `non_max_suppression` | Rounds each angle to 0°, 45°, 90° or 135° and keeps a pixel only if it is at least as strong as both neighbours along that direction, so edges become 1 pixel wide |
| 5. Double threshold and hysteresis | `hysteresis` | Pixels ≥ `high` are strong edges. Pixels between `low` and `high` are kept only if a chain of 8-connected kept pixels links them to a strong one (a flood fill from the strong pixels) |

**Harris corner detection:** `harris(image, size, sigma, k)` returns the corner response R for every pixel.

1. Sobel gradients `gx`, `gy`, and their products `gx²`, `gy²`, `gx·gy`
2. A Gaussian-weighted sum of each product over a window around every pixel, which gives the 2×2 matrix M = [Σgx² Σgx·gy; Σgx·gy Σgy²] at each pixel
3. R = det(M) − k · trace(M)². R > 0 is a corner (the image changes in every direction), R < 0 an edge (it changes in one direction only), R ≈ 0 a flat area.

**Shared building block:** `convolve2d(image, kernel)` slides a square, odd-sized kernel over the image with zero padding, so the output has the same size as the input. Blur, Sobel and the Harris window sum all use it.

**Loading images:** `load_grayscale(path)` in [`edgecorner/io.py`](edgecorner/io.py) reads any image file with Pillow and returns a grayscale `float` array of shape `(height, width)`.

## Demo

[`examples/demo.ipynb`](examples/demo.ipynb) runs both detectors on a photo (my own, `examples/photo.jpeg`), shows every step and compares the results with OpenCV. All figures below are made by that notebook.

**Canny, step by step**

![Canny steps](examples/figures/canny_steps.png)

**Harris corners** (R > 0.1 · max R)

![Harris corners](examples/figures/harris_corners.png)

### Compared with OpenCV

Same photo and the same settings in both: a 5 × 5 Gaussian blur with σ = 2, thresholds 20 and 60 for Canny, and a 5 × 5 window with k = 0.05 for Harris.

**Canny:** 53,862 edge pixels (mine) vs 53,821 (`cv2.Canny`). 99.3% of the edge pixels in each map are within 1 pixel of an edge pixel in the other.

![Canny compared with OpenCV](examples/figures/canny_vs_opencv.png)

The differences are mostly 1-pixel shifts. OpenCV rounds the blurred image to whole numbers (`uint8`) while mine keeps floats, so when two neighbouring pixels are almost equally strong, non-max suppression can keep a different one. At the image border, mine zero-pads and skips the outermost pixel, while OpenCV mirrors the image.

**Harris:** the strongest corner is at (938, 1149) in mine and (939, 1149) in `cv2.cornerHarris`. 99.9% of my corner pixels are within 2 pixels of OpenCV's.

![Harris compared with OpenCV](examples/figures/harris_vs_opencv.png)

OpenCV marks more pixels around each corner (7,297 vs 3,849) because it sums over a box window, where all 25 pixels count equally, while mine uses a Gaussian window, where the centre counts most. The corners are in the same places; mine are just tighter.

## Setup

Requires Python 3.12 or newer. I used a conda environment:

```bash
git clone https://github.com/Rza-O/edgecorner.git
cd edgecorner

conda create -n edgecorner python=3.12
conda activate edgecorner
pip install numpy pillow pytest ruff matplotlib jupyter opencv-python
```

`numpy` and `pillow` are the only packages the detectors need (they are listed in `pyproject.toml`). `pytest` and `ruff` are for testing and linting, `matplotlib` and `jupyter` for the demo, and `opencv-python` only for the comparison in the demo.

To run the demo, open `examples/demo.ipynb` from the `examples/` folder and choose *Restart and Run All*. It takes about 30 seconds and rewrites the figures in `examples/figures/`.

## Usage

Save this as a script in the repository root (or run it in a Python session started there), so that `edgecorner` can be imported:

```python
import matplotlib.pyplot as plt

from edgecorner.canny import canny
from edgecorner.filters import gaussian_blur
from edgecorner.harris import harris
from edgecorner.io import load_grayscale

img = load_grayscale("photo.jpg")

# Edges: 5×5 blur with sigma 2, then thresholds 20 and 60
edges = canny(img, 5, 2, 20, 60)

# Corners: blur first, then a 5×5 Gaussian window with sigma 1 and k = 0.05
R = harris(gaussian_blur(img, 5, 2), 5, 1, 0.05)
corners = R > 0.1 * R.max()  # keep the strongest responses

plt.subplot(1, 2, 1)
plt.imshow(edges, cmap="gray")
plt.title("Canny edges")

plt.subplot(1, 2, 2)
rows, cols = corners.nonzero()
plt.imshow(img, cmap="gray")
plt.scatter(cols, rows, s=4, c="red")
plt.title("Harris corners")
plt.show()
```

On a 960 × 1280 photo, `canny` takes about 4 seconds and `harris` about 8 seconds (see "Design choices and limitations").

## Tests

```bash
pytest
```

Each test uses a small input whose answer I worked out by hand first, so a test checks the algorithm, not just that the code runs:

| Test | What it checks |
|---|---|
| `test_convolve_2d_plus_kernel` | A plus-shaped kernel on a 4 × 4 image, including the zero-padded corner pixel |
| `test_gaussian_kernel_shape_sum_and_centre` | The kernel is `size × size`, sums to 1, and is largest in the centre |
| `test_sobel_on_hand_checked_patch` | `gx` and `gy` on a 3 × 3 patch with a horizontal edge (`gx = 0`, `gy = 320`) |
| `test_non_max_suppression_keeps_only_the_peak` | Only the strongest pixel across an edge survives |
| `test_hysteresis_on_hand_checked_row` | A weak pixel connected to a strong one is kept, also through a chain; a weak pixel with no strong pixel in its chain is dropped |
| `test_canny_finds_a_vertical_edge` | A black/white image gives an edge on the boundary and nothing in the flat areas |
| `test_harris_corner_edge_and_flat` | On a white square: R > 0 at a corner, R < 0 on a side, R = 0 in the middle |
| `test_load_grayscale_returns_float_array` | A saved image comes back as a float array with the right shape and values |

## Code style

The code follows PEP 8, checked with [ruff](https://docs.astral.sh/ruff/):

```bash
ruff check .
ruff format --check .
```

Functions are kept small, with one job each, and have docstrings that explain the non-obvious parts (for example why negative angles are folded in `angle_to_direction`).

## Design choices and limitations

- **Plain loops, written for clarity.** `convolve2d`, `non_max_suppression` and `hysteresis` use explicit Python loops so that every step can be read and checked against a hand calculation. That is why a large photo takes seconds instead of milliseconds. A vectorised NumPy version would be much faster.
- **Zero padding.** `convolve2d` treats everything outside the image as black. Near the border this creates gradients that aren't in the photo, so Harris can report a false corner at the image's own corners. Ignoring a thin border strip of R, or padding by repeating the edge pixels, avoids this.
- **The border is skipped in non-max suppression.** The outermost row and column are never marked as edges, so that every pixel that is checked has neighbours on all sides.
- **Correlation, not flipped convolution.** `convolve2d` does not flip the kernel. That makes no difference for the symmetric Gaussian kernel. For Sobel it only sets the sign convention, which the docstring states (`gx` = right minus left).
- **Four directions in non-max suppression.** Gradient angles are rounded to the nearest of 0°, 45°, 90° and 135°, as in the original Canny method, instead of interpolating between neighbours.

## Project layout

```text
edgecorner/
  filters.py      convolution, Gaussian blur, Sobel (shared by both detectors)
  canny.py        non-max suppression, hysteresis, canny
  harris.py       harris
  io.py           load_grayscale
examples/
  demo.ipynb      runs both detectors, compares with OpenCV, saves the figures
  photo.jpeg      the demo photo
  figures/        the figures shown in this README
tests/
  test_filters.py
  test_canny.py
  test_harris.py
  test_io.py
pyproject.toml
```
