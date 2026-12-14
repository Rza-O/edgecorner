import numpy as np

from edgecorner.filters import convolve2d, gaussian_kernel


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
