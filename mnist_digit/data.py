"""Data: the pooled 70k MNIST split, normalisation and augmentation.

Split (fixed, seed 42), identical to the original experiments:
    1. pool the 60k train and 10k test images (70,000) in their Keras order;
    2. shuffle the indices with ``RandomState(42)``; the last 10% (7,000) are the test set;
    3. ``train_test_split(test_size=6300, random_state=42)`` on the remaining 63,000
       gives 56,700 train / 6,300 validation.

Normalisation uses the mean/std over all 70,000 pixels (saved as preprocess.json).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from . import NUM_CLASSES, SEED

N_TEST = 7_000
N_VAL = 6_300


@dataclass(frozen=True)
class Split:
    """Index arrays into the pooled 70k images."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def load_pooled():
    """The 70,000 MNIST images as float32 in [0, 1], shape (70000, 28, 28, 1), and labels."""
    from tensorflow.keras.datasets import mnist

    (x_tr, y_tr), (x_te, y_te) = mnist.load_data()
    x = np.concatenate([x_tr, x_te]).astype(np.float32)[..., None] / 255.0
    y = np.concatenate([y_tr, y_te]).astype(np.int64)
    return x, y


def make_split(n: int = 70_000, seed: int = SEED) -> Split:
    """Deterministic train/val/test index split (see module docstring)."""
    from sklearn.model_selection import train_test_split

    indices = np.arange(n)
    np.random.RandomState(seed).shuffle(indices)
    n_test = int(n * 0.10)
    pool, test = indices[: n - n_test], indices[n - n_test :]
    train, val = train_test_split(pool, test_size=N_VAL, random_state=seed)
    return Split(train=np.asarray(train), val=np.asarray(val), test=np.asarray(test))


def stats(x: np.ndarray) -> tuple[float, float]:
    return float(np.mean(x)), float(np.std(x))


def standardize(x: np.ndarray, mean: float, std: float) -> np.ndarray:
    return ((x - mean) / (std + 1e-7)).astype(np.float32)


def load_splits(seed: int = SEED):
    """Standardised arrays for each split plus the (mean, std) used.

    Returns dict with keys train/val/test -> (x, y), and "stats" -> (mean, std).
    """
    x, y = load_pooled()
    mean, std = stats(x)
    x = standardize(x, mean, std)
    split = make_split(len(x), seed)
    out = {name: (x[idx], y[idx]) for name, idx in vars(split).items()}
    out["stats"] = (mean, std)
    return out


# --------------------------------------------------------------------------- augmentation


def elastic_distort(
    images: np.ndarray,
    alpha: float = 34.0,
    sigma: float = 4.0,
    rng: np.random.Generator | None = None,
    cval: float = 0.0,
) -> np.ndarray:
    """Elastic distortion (Simard, Steinkraus & Platt, 2003), vectorised over a batch.

    A random displacement field, uniform in [-1, 1], is smoothed with a Gaussian of
    width ``sigma`` and scaled by ``alpha``; each pixel is resampled from its displaced
    position with bilinear interpolation. ``images`` has shape (N, H, W) or (N, H, W, 1).
    """
    rng = rng or np.random.default_rng()
    squeeze = images.ndim == 4
    imgs = images[..., 0] if squeeze else images
    n, h, w = imgs.shape
    if n == 0 or alpha == 0:
        return images.copy()

    smooth = (0, sigma, sigma)  # never blur across the batch axis
    dy = ndimage.gaussian_filter(rng.uniform(-1, 1, (n, h, w)), smooth, mode="constant") * alpha
    dx = ndimage.gaussian_filter(rng.uniform(-1, 1, (n, h, w)), smooth, mode="constant") * alpha

    b, yy, xx = np.meshgrid(np.arange(n), np.arange(h), np.arange(w), indexing="ij")
    coords = np.stack([b, yy + dy, xx + dx])
    out = ndimage.map_coordinates(imgs, coords, order=1, mode="constant", cval=cval)
    out = out.astype(images.dtype)
    return out[..., None] if squeeze else out


def augmenter(fill_value: float, rotation_deg: float = 10.0, zoom: float = 0.10, shift: float = 0.10, seed=None):
    """Affine augmentation: rotation +/-deg, zoom +/-zoom, shift +/-shift (fraction of side)."""
    import tensorflow as tf

    kw = dict(fill_mode="constant", fill_value=fill_value)
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomRotation(rotation_deg / 360.0, seed=seed, **kw),
            tf.keras.layers.RandomZoom(zoom, zoom, seed=seed, **kw),
            tf.keras.layers.RandomTranslation(shift, shift, seed=seed, **kw),
        ],
        name="augment",
    )


def make_dataset(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int = 128,
    training: bool = False,
    elastic_fraction: float = 0.0,
    seed: int = SEED,
):
    """tf.data pipeline yielding (images, one-hot labels).

    With ``training`` the data is shuffled each epoch and augmented: elastic distortion
    on a random ``elastic_fraction`` of each batch (on CPU, via NumPy), then the affine
    augmentation on every image.
    """
    import tensorflow as tf

    fill = float(x.min())
    ds = tf.data.Dataset.from_tensor_slices((x, y.astype(np.int32)))
    if training:
        ds = ds.shuffle(len(x), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size, drop_remainder=training)

    if training and elastic_fraction > 0:
        rng = np.random.default_rng(seed)

        def _elastic(batch):
            mask = rng.random(len(batch)) < elastic_fraction
            batch = batch.copy()
            batch[mask] = elastic_distort(batch[mask], rng=rng, cval=fill)
            return batch

        def _apply(xb, yb):
            xb2 = tf.numpy_function(_elastic, [xb], tf.float32)
            xb2.set_shape(xb.shape)
            return xb2, yb

        ds = ds.map(_apply, num_parallel_calls=1)  # one RNG stream -> reproducible

    if training:
        aug = augmenter(fill, seed=seed)
        ds = ds.map(lambda xb, yb: (aug(xb, training=True), yb), num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.map(lambda xb, yb: (xb, tf.one_hot(yb, NUM_CLASSES)))
    return ds.prefetch(tf.data.AUTOTUNE)
