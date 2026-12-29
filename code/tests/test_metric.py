"""Tests for the scFID metric core."""

import numpy as np
import pytest

from scfid.metric import frechet_gaussian, scfid, scfid_detailed


def test_identical_inputs_give_zero():
    x = np.random.default_rng(0).normal(size=(500, 10))
    assert scfid(x, x) == pytest.approx(0.0, abs=1e-8)


def test_matches_closed_form_for_diagonal_gaussians():
    # W2^2 between N(mu1, diag(v1)) and N(mu2, diag(v2)) is
    # ||mu1-mu2||^2 + sum((sqrt(v1)-sqrt(v2))**2)
    s1 = np.diag([4.0, 9.0])
    s2 = np.diag([1.0, 16.0])
    mu1 = np.array([0.0, 0.0])
    mu2 = np.array([3.0, 0.0])
    expected = 9.0 + (2 - 1) ** 2 + (3 - 4) ** 2
    assert frechet_gaussian(mu1, s1, mu2, s2) == pytest.approx(expected)


def test_symmetric_in_its_arguments():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(300, 8))
    b = rng.normal(loc=0.5, size=(300, 8))
    assert scfid(a, b) == pytest.approx(scfid(b, a), rel=1e-9)


def test_flags_rank_deficiency_when_dim_exceeds_samples():
    rng = np.random.default_rng(2)
    a = rng.normal(size=(50, 200))
    b = rng.normal(size=(50, 200))
    r = scfid_detailed(a, b)
    assert r.rank_deficient is True
    assert r.effective_rank <= 49
    assert np.isfinite(r.value)


def test_records_unequal_sample_sizes():
    rng = np.random.default_rng(3)
    r = scfid_detailed(rng.normal(size=(100, 5)), rng.normal(size=(250, 5)))
    assert (r.n_real, r.n_generated) == (100, 250)


def test_rejects_dimension_mismatch():
    with pytest.raises(ValueError, match="dimension"):
        scfid(np.zeros((10, 4)), np.zeros((10, 5)))


def test_rejects_too_few_cells_for_covariance():
    with pytest.raises(ValueError, match="at least 2"):
        scfid(np.zeros((1, 4)), np.zeros((10, 4)))
