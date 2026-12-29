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


def test_embed_pca_handles_raw_count_matrices():
    """Raw counts must be normalised before HVG selection.

    scanpy's seurat flavour assumes log-scale input and calls expm1
    internally; on raw counts that overflows to infinity. The Conde atlas
    ships log-normalised so this never surfaced, but SciPlex3 ships counts.
    Silently feeding counts through would produce either a crash or, worse,
    a meaningless embedding that still yields scFID numbers.
    """
    import anndata as ad

    from scfid.data import embed_pca

    rng = np.random.default_rng(0)
    counts = rng.poisson(5.0, size=(200, 300)).astype(np.int64)
    counts[:, 0] = rng.integers(500, 4000, size=200)  # a gene big enough to overflow
    adata = ad.AnnData(X=counts.astype(np.float32))

    embedding = embed_pca(adata, n_dims=10, n_top_genes=100, seed=0)

    assert embedding.shape == (200, 10)
    assert np.isfinite(embedding).all()


def test_looks_like_raw_counts_distinguishes_the_two_cases():
    from scfid.data import looks_like_raw_counts

    import anndata as ad

    rng = np.random.default_rng(1)
    counts = rng.poisson(8.0, size=(50, 20)).astype(np.float32)
    counts[:, 0] = 900.0
    assert looks_like_raw_counts(ad.AnnData(X=counts)) is True

    lognorm = rng.uniform(0.0, 8.0, size=(50, 20)).astype(np.float32)
    assert looks_like_raw_counts(ad.AnnData(X=lognorm)) is False
