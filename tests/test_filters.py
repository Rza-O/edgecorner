import numpy as np
from edgecorner.filters import convolve2d


def test_convolve_2d_plus_kernel():
    image = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 1, 2, 3], [4, 5, 6, 7]])
    kernel = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])

    result = convolve2d(image, kernel)

    assert result.shape == (4, 4)
    assert result[0, 0] == 8.0
    assert result[0, 1] == 12.0
    assert result[1, 1] == 21.0
    assert result[1, 2] == 26.0
