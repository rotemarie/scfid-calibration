"""Tests for the graded-corruption generator panel and the bias spread."""

import numpy as np
import pytest

from scfid.metric import scfid
from scfid.panel import bias_spread, corrupt, generator_panel


def test_collapse_reduces_total_variance():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1000, 6))
    out = corrupt(x, "collapse", severity=0.5, rng=rng)
    assert np.trace(np.cov(out, rowvar=False)) < np.trace(np.cov(x, rowvar=False))


def test_noise_increases_total_variance():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(1000, 6))
    out = corrupt(x, "noise", severity=0.5, rng=rng)
    assert np.trace(np.cov(out, rowvar=False)) > np.trace(np.cov(x, rowvar=False))


def test_scfid_increases_monotonically_with_severity():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(3000, 6))
    vals = [
        scfid(x[:1500], corrupt(x[1500:], "noise", s, rng))
        for s in (0.0, 0.25, 0.5, 1.0)
    ]
    assert vals == sorted(vals)


def test_bias_spread_is_positive_across_differing_generators():
    rng = np.random.default_rng(3)
    ref = rng.normal(size=(2000, 6))
    gens = {
        "a": rng.normal(size=(2000, 6)),
        "b": rng.normal(size=(2000, 6)) * 0.4,
    }
    assert bias_spread(ref, gens, n=200, n_reps=10, rng=rng)["spread"] > 0


def test_generator_panel_contains_an_uncorrupted_member():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(1000, 5))
    panel = generator_panel(x, severities=[0.25, 1.0], rng=rng)
    assert "real" in panel
    assert panel["real"].shape == x.shape


def test_corrupt_rejects_unknown_kind():
    rng = np.random.default_rng(5)
    with pytest.raises(ValueError, match="unknown"):
        corrupt(np.zeros((10, 3)), "banana", 0.5, rng)
