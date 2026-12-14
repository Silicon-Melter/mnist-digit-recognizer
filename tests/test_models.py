from pathlib import Path

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from mnist_digit import models  # noqa: E402
from mnist_digit.train import WarmupCosine  # noqa: E402

SHIPPED = Path(__file__).resolve().parents[1] / "mnist_ensemble.keras"
EXPECTED_PARAMS = {"branch": 2_571_754, "resnet": 679_882, "vgg": 346_442}


@pytest.mark.parametrize("arch", sorted(EXPECTED_PARAMS))
def test_architecture_shape_and_param_count(arch):
    m = models.build(arch)
    assert m.count_params() == EXPECTED_PARAMS[arch]
    p = m(np.zeros((3, 28, 28, 1), np.float32), training=False).numpy()
    assert p.shape == (3, 10)
    np.testing.assert_allclose(p.sum(1), 1, rtol=1e-5)


def test_unknown_arch():
    with pytest.raises(ValueError):
        models.build("lenet")


def test_ensemble_is_the_mean_of_members():
    a, b = models.build("vgg", "vgg_a"), models.build("vgg", "vgg_b")
    ens = models.build_ensemble([a, b])
    x = np.random.default_rng(0).normal(size=(4, 28, 28, 1)).astype(np.float32)
    expected = (a(x, training=False) + b(x, training=False)) / 2
    np.testing.assert_allclose(ens(x, training=False), expected, atol=1e-6)


@pytest.mark.skipif(not SHIPPED.exists(), reason="shipped model not present")
def test_rebuilt_architectures_reproduce_the_shipped_members():
    """Code and model file agree: shipped weights drop into freshly built graphs."""
    shipped = tf.keras.models.load_model(SHIPPED, compile=False)
    x = np.random.default_rng(0).normal(size=(8, 28, 28, 1)).astype(np.float32)
    seen = set()
    for member in shipped.layers:
        if not isinstance(member, tf.keras.Model) or models.arch_of(member.name) in seen:
            continue
        arch = models.arch_of(member.name)
        seen.add(arch)
        fresh = models.build(arch)
        fresh.set_weights(member.get_weights())
        np.testing.assert_allclose(fresh(x, training=False), member(x, training=False), atol=1e-6)
    assert seen == set(EXPECTED_PARAMS)


def test_warmup_cosine_schedule():
    s = WarmupCosine(1e-3, total_steps=1000, warmup_steps=100)
    assert float(s(0)) == 0
    assert float(s(50)) == pytest.approx(5e-4)
    assert float(s(100)) == pytest.approx(1e-3)
    assert float(s(550)) == pytest.approx(5e-4, rel=1e-3)  # half-way down the cosine
    assert float(s(1000)) == pytest.approx(0, abs=1e-9)
    lrs = [float(s(t)) for t in range(100, 1001, 50)]
    assert all(a >= b for a, b in zip(lrs, lrs[1:]))  # monotone decay after warm-up
    assert WarmupCosine.from_config(s.get_config()).get_config() == s.get_config()
