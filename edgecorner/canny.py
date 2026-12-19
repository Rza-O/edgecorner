import numpy as np

from edgecorner.filters import gaussian_blur, sobel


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
