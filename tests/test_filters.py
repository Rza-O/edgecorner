import numpy as np

from edgecorner.filters import (
    canny,
    convolve2d,
    gaussian_kernel,
    harris,
    hysteresis,
    non_max_suppression,
    sobel,
)


def test_convolve_2d_plus_kernel():
    image = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 1, 2, 3], [4, 5, 6, 7]])
    kernel = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])

    result = convolve2d(image, kernel)

    assert result.shape == (4, 4)
    assert result[0, 0] == 8.0
    assert result[0, 1] == 12.0
    assert result[1, 1] == 21.0
    assert result[1, 2] == 26.0


def test_gaussian_kernel_shape_sum_and_centre():
    kernel = gaussian_kernel(5, 2)

    assert kernel.shape == (5, 5)
    assert np.isclose(kernel.sum(), 1)
    assert kernel[2, 2] == kernel.max()


def test_sobel_on_hand_checked_patch():
    image = np.array([[10, 20, 10], [50, 50, 50], [100, 90, 100]])
    gx, gy = sobel(image)

    assert gx[1, 1] == 0
    assert gy[1, 1] == 320


def test_non_max_suppression_keeps_only_the_peak():
    magnitude = np.array(
        [[10, 10, 10], [60, 70, 60], [150, 160, 150], [80, 90, 80], [20, 20, 20]]
    )
    angles = np.full((5, 3), 90)

    result = non_max_suppression(magnitude, angles)

    assert result[1, 1] == 0
    assert result[2, 1] == 160
    assert result[3, 1] == 0


def test_hysteresis_on_hand_checked_row():
    row = np.array([[0, 85, 40, 20, 0, 0, 30, 0]])
    result = hysteresis(row, 20, 60)

    assert result[0, 1]  # 85: strong
    assert result[0, 2]  # 40: weak, touches 85
    assert result[0, 3]  # 20: weak, touches 40 (the chain)
    assert not result[0, 6]  # 30: weak, but no strong pixel in its chain


def test_canny_finds_a_vertical_edge():
    image = np.zeros((20, 20))
    image[:, 10:] = 200  # left half black, right half white: one edge between 9 and 10

    edges = canny(image, 5, 1, 20, 60)

    assert edges[:, 9:11].any()  # the edge is found on the line
    assert not edges[:, :8].any()  # nothing in the flat black area
    assert not edges[:, 12:].any()  # nothing in the flat white area


def test_harris_corner_edge_and_flat():
    image = np.zeros((20, 20))
    image[5:15, 5:15] = 200  # white square in the middle: corners at (5, 5) etc.

    R = harris(image, 5, 1, 0.05)

    assert R[5, 5] > 0  # corner: changes in two directions
    assert R[10, 5] < 0  # edge: halfway down the left side, one direction
    assert R[10, 10] == 0  # flat: centre of the square, no change in reach
