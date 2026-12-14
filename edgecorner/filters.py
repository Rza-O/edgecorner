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
