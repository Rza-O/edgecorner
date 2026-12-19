import numpy as np

from edgecorner.harris import harris


def test_harris_corner_edge_and_flat():
    image = np.zeros((20, 20))
    image[5:15, 5:15] = 200  # white square in the middle: corners at (5, 5) etc.

    R = harris(image, 5, 1, 0.05)

    assert R[5, 5] > 0  # corner: changes in two directions
    assert R[10, 5] < 0  # edge: halfway down the left side, one direction
    assert R[10, 10] == 0  # flat: centre of the square, no change in reach
