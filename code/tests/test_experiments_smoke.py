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
