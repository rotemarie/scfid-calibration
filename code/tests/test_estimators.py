"""Tests for the debiasing estimators."""

import numpy as np
import pytest

from scfid.estimators import (
    InsufficientSamples,
    exact_unbiased_frechet,
    extrapolated_frechet,
    shrinkage_stats,
)
from scfid.metric import scfid


def test_exact_unbiased_raises_below_two_d_plus_one():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(40, 20))  # need 2*20 + 1 = 41
    b = rng.normal(size=(40, 20))
    with pytest.raises(InsufficientSamples, match="2d"):
        exact_unbiased_frechet(a, b)


def test_exact_unbiased_is_near_zero_in_expectation_on_null():
    # True distance is 0; mean over repeats must be far closer to 0 than plug-in
    rng = np.random.default_rng(1)
    d, n = 5, 200
    plug, exact = [], []
    for _ in range(100):
        a = rng.normal(size=(n, d))
        b = rng.normal(size=(n, d))
        plug.append(scfid(a, b))
        exact.append(exact_unbiased_frechet(a, b))
    assert abs(np.mean(exact)) < 0.1 * abs(np.mean(plug))


def test_extrapolation_reduces_null_bias_versus_plug_in():
    rng = np.random.default_rng(2)
    d, n = 10, 400
    plug, extr = [], []
    for _ in range(30):
        a = rng.normal(size=(n, d))
        b = rng.normal(size=(n, d))
        plug.append(scfid(a, b))
        extr.append(extrapolated_frechet(a, b, order=1, rng=rng))
    assert abs(np.mean(extr)) < abs(np.mean(plug))


def test_shrinkage_returns_full_rank_covariance_when_dim_exceeds_samples():
    rng = np.random.default_rng(3)
    _, sigma = shrinkage_stats(rng.normal(size=(50, 200)))
    assert np.linalg.matrix_rank(sigma) == 200
