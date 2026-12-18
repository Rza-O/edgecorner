import numpy as np


def convolve2d(image, kernel):
    """Slide a square, odd-sized kernel over a 2D image and return a same-size result.

    The image is zero-padded by k // 2 on every side, so border pixels get a value too.
    The kernel is not flipped, so for an asymmetric kernel this is cross-correlation.
    """
    k = kernel.shape[0]
    pad = k // 2
    padded = np.pad(image, pad)
    output = np.zeros(image.shape)

    for r in range(image.shape[0]):
        for c in range(image.shape[1]):
            patch = padded[r : r + k, c : c + k]
            output[r, c] = np.sum(patch * kernel)
    return output


def gaussian_kernel(size, sigma):
    """Return a size × size Gaussian blur kernel whose weights add up to 1.

    size should be odd so the kernel has a centre; a bigger sigma gives a wider bell
    and a stronger blur.
    """
    x = np.arange(size) - size // 2
    g = np.exp(-(x**2) / (2 * sigma**2))
    g = g / g.sum()
    kernel = np.outer(g, g)
    return kernel


def gaussian_blur(image, size, sigma):
    kernel = gaussian_kernel(size, sigma)
    return convolve2d(image, kernel)


def sobel(image):
    """Return the Sobel derivatives (gx, gy) of a 2D image, each the same size as the image.

    gx is right minus left, so it is large on vertical edges; gy is bottom minus top,
    so it is large on horizontal edges. Rows grow downwards, so a positive gy means
    the image gets brighter going down.
    """
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])

    gx = convolve2d(image, sobel_x)
    gy = convolve2d(image, sobel_y)

    return gx, gy


def angle_to_direction(angle):
    """Round a gradient angle in degrees (−180 to 180) to one of 4 directions: 0, 45, 90, 135.

    Opposite arrows compare the same neighbour pair, so negative angles are folded
    onto 0–180 first. Angles near 180 wrap to 0, the same left–right line.
    """
    if angle < 0:  # fold: upper half onto lower half
        angle = angle + 180

    if angle < 22.5:  # 0 – 22.5
        return 0
    elif angle < 67.5:  # 22.5 – 67.5
        return 45
    elif angle < 112.5:  # 67.5 – 112.5
        return 90
    elif angle < 157.5:  # 112.5 – 157.5
        return 135
    else:  # 157.5 – 180 wraps around
        return 0


NMS_OFFSETS = {0: (0, 1), 45: (1, 1), 90: (1, 0), 135: (1, -1)}
NEIGHBOURS = [
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
]


def non_max_suppression(magnitude, angles):
    """Thin edges to 1 pixel: keep a pixel only if it is >= both neighbours along its gradient.

    angles are in degrees, as from np.degrees(np.arctan2(gy, gx)). The 1-pixel border
    is skipped and stays 0, so every visited pixel has neighbours on all sides.
    """
    output = np.zeros(magnitude.shape)
    rows, cols = magnitude.shape

    for r in range(1, rows - 1):
        for c in range(1, cols - 1):
            direction = angle_to_direction(angles[r, c])
            dr, dc = NMS_OFFSETS[direction]

            neighbour_1 = magnitude[r + dr, c + dc]
            neighbour_2 = magnitude[r - dr, c - dc]

            if magnitude[r, c] >= neighbour_1 and magnitude[r, c] >= neighbour_2:
                output[r, c] = magnitude[r, c]
    return output


def hysteresis(magnitude, low, high):
    """Return a True/False edge map: strong pixels plus the weak pixels connected to them.

    Pixels >= high are strong and always kept; pixels in [low, high) are weak and kept
    only if a chain of 8-connected kept pixels links them to a strong pixel. Kept
    pixels spread outwards from the strong ones through a to-do list (a flood fill).
    magnitude is normally the output of non_max_suppression.
    """
    rows, cols = magnitude.shape
    strong_edges = magnitude >= high
    weak_edges = (magnitude >= low) & (magnitude < high)

    kept = strong_edges.copy()
    todo = list(np.argwhere(kept))

    while todo:
        r, c = todo.pop()
        for dr, dc in NEIGHBOURS:
            nr = r + dr
            nc = c + dc

            if not (0 <= nr < rows and 0 <= nc < cols):
                continue

            if weak_edges[nr, nc] and not kept[nr, nc]:
                kept[nr, nc] = True
                todo.append((nr, nc))

    return kept


def canny(image, size, sigma, low, high):
    """Run the full Canny edge detector and return a True/False edge map.

    Steps: Gaussian blur (size, sigma) → Sobel gx, gy → gradient magnitude and angle
    → non-max suppression → double threshold (low, high) and hysteresis.
    """
    blurred = gaussian_blur(image, size, sigma)
    gx, gy = sobel(blurred)
    magnitude = np.sqrt(gx**2 + gy**2)
    angles = np.degrees(np.arctan2(gy, gx))
    thin = non_max_suppression(magnitude, angles)

    return hysteresis(thin, low, high)


def harris(image, size, sigma, k):
    """Return the Harris corner response R for every pixel, the same size as the image.

    Steps: Sobel gx, gy → products gx², gy², gx·gy → Gaussian window sum (size, sigma)
    → per-pixel M = [sx2 sxy; sxy sy2] → R = det(M) − k · trace(M)².
    R > 0 means corner, R < 0 edge, R near 0 flat. k is usually 0.04–0.06.
    """
    gx, gy = sobel(image)
    gx2 = gx * gx
    gy2 = gy * gy
    gxy = gx * gy
    sx2 = gaussian_blur(gx2, size, sigma)
    sy2 = gaussian_blur(gy2, size, sigma)
    sxy = gaussian_blur(gxy, size, sigma)
    det = (sx2 * sy2) - (sxy * sxy)
    trace = sx2 + sy2
    R = det - k * trace**2
    return R
