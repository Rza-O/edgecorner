import numpy as np
from PIL import Image


def load_grayscale(path):
    """Load an image file as a grayscale float array of shape (height, width)."""
    photo = Image.open(path)
    gray = photo.convert("L")
    img = np.asarray(gray).astype(float)

    return img

