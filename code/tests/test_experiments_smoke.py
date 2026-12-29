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
