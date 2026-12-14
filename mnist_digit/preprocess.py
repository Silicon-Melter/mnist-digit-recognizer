"""Turn a free-hand drawing into an MNIST-style 28x28 input.

MNIST digits were size-normalised to fit a 20x20 box (aspect ratio kept) and then
placed in a 28x28 frame so that their centre of mass sits at the centre. A drawing
fed straight to the network without the same treatment is out of distribution, so
the app repeats that recipe here. Pure NumPy/SciPy/Pillow: no TensorFlow needed.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage

SIDE = 28  # frame size
BOX = 20  # longest side of the digit after rescaling
INK_THRESHOLD = 50  # 0-255 grey level counted as ink
MIN_INK_PIXELS = 20  # fewer ink pixels than this = empty canvas


def center_digit(gray: np.ndarray) -> np.ndarray | None:
    """Crop, rescale to a 20 px box and centre by mass in 28x28.

    ``gray`` is an HxW array, white ink on black, values 0-255. Returns a 28x28
    float32 array in 0-255, or None when there is no digit.
    """
    gray = np.asarray(gray, dtype=np.float32)
    if gray.max() < 10 or int((gray > INK_THRESHOLD).sum()) < MIN_INK_PIXELS:
        return None

    rows, cols = np.where(gray > INK_THRESHOLD)
    crop = gray[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]
    h, w = crop.shape
    scale = BOX / max(h, w)
    new_h, new_w = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    small = Image.fromarray(np.clip(crop, 0, 255).astype(np.uint8)).resize(
        (new_w, new_h), Image.LANCZOS
    )

    canvas = np.zeros((SIDE, SIDE), dtype=np.float32)
    top, left = (SIDE - new_h) // 2, (SIDE - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = np.asarray(small, dtype=np.float32)

    cy, cx = ndimage.center_of_mass(canvas)
    shift = (int(round(SIDE / 2 - cy)), int(round(SIDE / 2 - cx)))
    return ndimage.shift(canvas, shift, order=1, cval=0)


def normalize(img_0_255: np.ndarray, mean: float, std: float) -> np.ndarray:
    """Scale to [0, 1] then standardise with the training-set statistics."""
    return (np.asarray(img_0_255, dtype=np.float32) / 255.0 - mean) / (std + 1e-7)


def preprocess_canvas(rgba, mean: float, std: float):
    """Turn a drawn canvas (HxWx4 uint8, white on black) into model input.

    Returns (model_input of shape (1, 28, 28, 1) float32, preview 28x28 uint8),
    or (None, None) when the canvas is effectively empty.
    """
    rgba = np.asarray(rgba)
    gray = rgba[..., :3].max(axis=-1)
    canvas = center_digit(gray)
    if canvas is None:
        return None, None
    preview = np.clip(canvas, 0, 255).astype(np.uint8)
    x = normalize(preview, mean, std)
    return x.reshape(1, SIDE, SIDE, 1).astype(np.float32), preview
