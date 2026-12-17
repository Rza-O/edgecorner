import numpy as np
from PIL import Image

from edgecorner.io import load_grayscale


def test_load_grayscale_returns_float_array(tmp_path):
    pixels = np.array([[0, 100, 200, 255]] * 3, dtype=np.uint8)
    path = tmp_path / "tiny.png"
    Image.fromarray(pixels).save(path)
    result = load_grayscale(path)

    assert result.shape == (3, 4)
    assert result.dtype == "float"
    assert np.array_equal(result, pixels)
