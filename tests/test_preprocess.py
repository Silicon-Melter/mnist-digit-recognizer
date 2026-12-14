import numpy as np
import pytest
from scipy import ndimage

from mnist_digit.preprocess import BOX, SIDE, center_digit, preprocess_canvas

MEAN, STD = 0.1310, 0.3085


def stroke_canvas(top, left, h, w, size=420):
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[top : top + h, left : left + w, :3] = 255
    rgba[..., 3] = 255
    return rgba


def test_empty_canvas_is_rejected():
    assert preprocess_canvas(np.zeros((420, 420, 4), np.uint8), MEAN, STD) == (None, None)


def test_a_few_stray_pixels_are_rejected():
    rgba = np.zeros((420, 420, 4), np.uint8)
    rgba[10:13, 10:13, :3] = 255  # 9 pixels < MIN_INK_PIXELS
    assert preprocess_canvas(rgba, MEAN, STD) == (None, None)


def test_output_shape_dtype_and_normalisation():
    x, preview = preprocess_canvas(stroke_canvas(50, 200, 300, 30), MEAN, STD)
    assert x.shape == (1, SIDE, SIDE, 1) and x.dtype == np.float32
    assert preview.shape == (SIDE, SIDE) and preview.dtype == np.uint8
    np.testing.assert_allclose(x[0, ..., 0], (preview / 255.0 - MEAN) / (STD + 1e-7), rtol=1e-5)
    assert x.min() == pytest.approx(-MEAN / STD, rel=1e-4)  # background maps to the MNIST background


@pytest.mark.parametrize("top,left", [(0, 0), (300, 10), (20, 350), (150, 150)])
def test_digit_is_centred_by_mass_wherever_it_was_drawn(top, left):
    out = center_digit(stroke_canvas(top, left, 60, 40)[..., 0])
    cy, cx = ndimage.center_of_mass(out)
    assert abs(cy - SIDE / 2) <= 1 and abs(cx - SIDE / 2) <= 1


@pytest.mark.parametrize("h,w", [(300, 30), (40, 300), (120, 120), (25, 25)])
def test_longest_side_fits_the_20px_box(h, w):
    out = center_digit(stroke_canvas(10, 10, h, w)[..., 0])
    rows, cols = np.where(out > 50)
    extent = max(np.ptp(rows), np.ptp(cols)) + 1
    assert BOX - 2 <= extent <= BOX + 1


def test_position_invariance():
    a = center_digit(stroke_canvas(10, 10, 200, 60)[..., 0])
    b = center_digit(stroke_canvas(200, 300, 200, 60)[..., 0])
    np.testing.assert_allclose(a, b, atol=1e-3)
