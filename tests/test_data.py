import numpy as np
import pytest

from mnist_digit.data import N_TEST, N_VAL, elastic_distort, make_split


def test_split_sizes_and_disjointness():
    s = make_split(70_000)
    assert (len(s.train), len(s.val), len(s.test)) == (56_700, N_VAL, N_TEST)
    all_idx = np.concatenate([s.train, s.val, s.test])
    assert len(np.unique(all_idx)) == 70_000  # disjoint and covering


def test_split_is_deterministic_and_seed_dependent():
    a, b, c = make_split(70_000, 42), make_split(70_000, 42), make_split(70_000, 7)
    for name in ("train", "val", "test"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert not np.array_equal(a.test, c.test)


def test_split_does_not_touch_global_numpy_rng():
    np.random.seed(0)
    expected = np.random.rand()
    np.random.seed(0)
    make_split(70_000)
    assert np.random.rand() == expected


def test_test_set_is_drawn_from_both_original_files():
    # The pooled split mixes the original 60k/10k; a sorted slice would not.
    test = make_split(70_000).test
    assert 0.1 < (test >= 60_000).mean() < 0.2


def _digit():
    img = np.zeros((28, 28), np.float32)
    img[6:22, 12:16] = 1.0
    return img


def test_elastic_zero_alpha_is_identity():
    x = _digit()[None]
    np.testing.assert_array_equal(elastic_distort(x, alpha=0), x)


def test_elastic_keeps_shape_range_and_mostly_ink():
    rng = np.random.default_rng(0)
    x = np.stack([_digit()] * 8)[..., None]
    y = elastic_distort(x, rng=rng)
    assert y.shape == x.shape and y.dtype == x.dtype
    assert y.min() >= 0 and y.max() <= 1  # bilinear interpolation cannot overshoot
    assert not np.allclose(x, y)
    assert y.sum() == pytest.approx(x.sum(), rel=0.25)  # deformed, not destroyed


def test_elastic_is_reproducible_and_per_image():
    x = np.stack([_digit()] * 4)
    a = elastic_distort(x, rng=np.random.default_rng(1))
    b = elastic_distort(x, rng=np.random.default_rng(1))
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a[0], a[1])  # each image gets its own field


def test_elastic_respects_background_value():
    bg = -0.4242
    x = np.full((2, 28, 28), bg, np.float32)
    np.testing.assert_allclose(elastic_distort(x, alpha=60, cval=bg), bg, atol=1e-6)
