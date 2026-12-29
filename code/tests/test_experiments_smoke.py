"""Tests for the analysis functions the experiment drivers call."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from experiments.p0_condition_counts import audit


def test_audit_reports_fraction_below_each_threshold():
    obs = pd.DataFrame({"ct": ["a"] * 10 + ["b"] * 1000})
    adata = ad.AnnData(np.zeros((1010, 2), dtype=np.float32), obs=obs)
    out = audit(adata, {"ct": ["ct"]}, thresholds=[100, 1025])
    assert out["ct"]["n_groups"] == 2
    assert out["ct"]["frac_below"]["100"] == pytest.approx(0.5)
    assert out["ct"]["frac_below"]["1025"] == pytest.approx(1.0)


from experiments.p1_floor_vs_n import effective_dimension, floor_curve


def test_floor_curve_decreases_with_sample_size():
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(4000, 10))
    rows = floor_curve(emb, [50, 400], n_reps=10, rng=rng)
    assert rows[0]["mean"] > rows[1]["mean"]


def test_effective_dimension_is_dim_for_isotropic_data():
    rng = np.random.default_rng(1)
    assert effective_dimension(rng.normal(size=(20000, 8))) == pytest.approx(8, rel=0.1)


def test_effective_dimension_is_small_for_one_dominant_component():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(20000, 8)) * np.array([100.0] + [0.01] * 7)
    assert effective_dimension(x) < 1.5


from experiments.p3_normalised_floor import normalised_floor


def test_normalised_floor_is_small_when_groups_are_well_separated():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(1000, 5))
    b = rng.normal(size=(1000, 5)) + 20.0
    emb = np.vstack([a, b])
    labels = np.array(["a"] * 1000 + ["b"] * 1000)
    assert normalised_floor(emb, labels, n=200, n_reps=10, rng=rng) < 0.05


def test_normalised_floor_approaches_one_when_groups_are_identical():
    rng = np.random.default_rng(1)
    emb = rng.normal(size=(2000, 5))
    labels = np.array(["a"] * 1000 + ["b"] * 1000)
    assert normalised_floor(emb, labels, n=200, n_reps=10, rng=rng) > 0.5


def test_between_scale_uses_same_n_for_every_group():
    from experiments.p3_normalised_floor import between_scale

    rng = np.random.default_rng(4)
    emb = rng.normal(size=(900, 4))
    labels = np.array(["a"] * 400 + ["b"] * 300 + ["c"] * 200)
    out = between_scale(emb, labels, n=150, rng=rng)
    # 3 groups all qualify at n=150 -> 3 pairwise comparisons
    assert out["n_groups"] == 3
    assert out["n_comparisons"] == 3
    assert out["n"] == 150
