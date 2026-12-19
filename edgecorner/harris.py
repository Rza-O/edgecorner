from edgecorner.filters import gaussian_blur, sobel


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
