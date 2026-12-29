"""Tests for data access, null sampling and embedding hygiene."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from scfid.data import (
    DataUnavailable,
    check_embedding,
    condition_counts,
    load_h5ad,
    matched_subsample,
    paired_null_samples,
)


def test_load_raises_rather_than_falling_back(tmp_path):
    with pytest.raises(DataUnavailable):
        load_h5ad(tmp_path / "nope.h5ad")


def test_paired_null_samples_are_disjoint():
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(1000, 5))
    a, b = paired_null_samples(emb, 300, rng)
    assert a.shape == b.shape == (300, 5)
    rows = {tuple(r) for r in a} & {tuple(r) for r in b}
    assert rows == set()


def test_paired_null_samples_raises_when_group_too_small():
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError, match="disjoint"):
        paired_null_samples(rng.normal(size=(100, 5)), 60, rng)


def test_matched_subsample_returns_equal_counts_per_label():
    rng = np.random.default_rng(2)
    emb = rng.normal(size=(600, 4))
    labels = np.array(["a"] * 400 + ["b"] * 150 + ["c"] * 50)
    out = matched_subsample(emb, labels, 50, rng)
    assert {k: v.shape[0] for k, v in out.items()} == {"a": 50, "b": 50, "c": 50}


def test_matched_subsample_drops_labels_below_n():
    rng = np.random.default_rng(3)
    emb = rng.normal(size=(120, 4))
    labels = np.array(["a"] * 100 + ["b"] * 20)
    assert set(matched_subsample(emb, labels, 50, rng)) == {"a"}


def test_check_embedding_rejects_nan_inf_and_zero_variance():
    for bad in (
        np.array([[1.0, np.nan]] * 10),
        np.array([[1.0, np.inf]] * 10),
        np.ones((10, 2)),
    ):
        with pytest.raises(ValueError):
            check_embedding(bad)


def test_condition_counts_groups_by_multiple_keys():
    obs = pd.DataFrame({"ct": ["a", "a", "b"], "tis": ["x", "y", "x"]})
    adata = ad.AnnData(np.zeros((3, 2), dtype=np.float32), obs=obs)
    assert condition_counts(adata, ["ct", "tis"]).to_dict() == {
        ("a", "x"): 1,
        ("a", "y"): 1,
        ("b", "x"): 1,
    }
