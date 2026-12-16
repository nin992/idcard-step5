"""Reading images from files and from uploaded bytes."""
import cv2
import numpy as np
import pytest

from id_pipeline import decode_image, load_image, save_image


def test_bytes_and_files_give_the_same_bgr_array(tmp_path):
    card = np.zeros((20, 30, 3), np.uint8)
    card[:, :, 2] = 200                                          # red, stored as BGR
    data = cv2.imencode(".png", card)[1].tobytes()
    assert np.array_equal(decode_image(data), card)
    path = str(tmp_path / "kärtti.png")                          # non-English file name
    save_image(path, card)
    assert np.array_equal(load_image(path), card)


def test_not_an_image():
    for data in (b"", b"%PDF-1.7 not a picture"):
        with pytest.raises(ValueError):
            decode_image(data)
