"""Loading and saving images (works with non-English Windows paths)."""

import os

import cv2
import numpy as np


def load_image(path):
    """The image as a BGR array, exactly as stored (EXIF rotation ignored)."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"could not read {path} as an image")
    return image


def decode_image(data: bytes):
    """A BGR array from the bytes of an image file (e.g. an upload); ValueError if it isn't one."""
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION) \
        if data else None
    if image is None:
        raise ValueError("the file is not an image OpenCV can read (use PNG, JPEG, WebP, BMP or TIFF)")
    return image


def save_image(path, image):
    """Save a BGR array; the file extension decides the format (.jpg if none)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    cv2.imencode(os.path.splitext(path)[1] or ".jpg", image)[1].tofile(path)