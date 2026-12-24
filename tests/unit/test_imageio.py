import numpy as np
import pytest
from PIL import Image

from plastisight.imageio import load_rgb, to_rgb_array


def test_load_rgb_applies_exif_rotation(tmp_path):
    p = tmp_path / "rot.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # "rotate 90° clockwise to display"
    Image.new("RGB", (80, 40), (10, 20, 30)).save(p, exif=exif)
    img = load_rgb(p)
    assert img.shape == (80, 40, 3) and img.dtype == np.uint8


@pytest.mark.parametrize("mode", ["L", "RGBA", "P"])
def test_load_rgb_converts_modes(tmp_path, mode):
    p = tmp_path / "x.png"
    Image.new(mode, (10, 6)).save(p)
    assert load_rgb(p).shape == (6, 10, 3)


def test_to_rgb_array():
    gray = np.zeros((4, 5), np.uint8)
    rgba = np.zeros((4, 5, 4), np.uint8)
    assert to_rgb_array(gray).shape == (4, 5, 3)
    assert to_rgb_array(rgba).shape == (4, 5, 3)
    assert to_rgb_array(Image.new("L", (5, 4))).shape == (4, 5, 3)
    with pytest.raises(ValueError):
        to_rgb_array(np.zeros((4, 5, 3), np.float32))
    with pytest.raises(ValueError):
        to_rgb_array(np.zeros((4, 5, 2), np.uint8))
