"""Dataset loading, embedding and the null construction.

There is deliberately **no synthetic generator in this module**.  An earlier
round of this project reported synthetic numbers as results because a
loader silently fell back to a generator when the data hosts were
unreachable.  Here, a loader that cannot reach real data raises
`DataUnavailable` and stops the run.  Synthetic data belongs in tests, by
explicit construction, and nowhere else.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

__all__ = [
    "DataUnavailable",
    "check_embedding",
    "condition_counts",
    "embed_pca",
    "load_h5ad",
    "matched_subsample",
    "paired_null_samples",
    "provenance_string",
]


class DataUnavailable(Exception):
    """Raised when real data cannot be loaded. Never substituted for."""


def load_h5ad(path: str | os.PathLike, backed: bool = True):
    """Load an .h5ad file, or raise.

    `backed=True` keeps the matrix on disk, which matters for the 3 GB
    atlases this study uses.
    """
    import anndata as ad

    path = Path(path)
    if not path.exists():
        raise DataUnavailable(f"no such dataset: {path}")
    try:
        return ad.read_h5ad(path, backed="r" if backed else None)
    except Exception as exc:  # corrupt file, bad permissions, truncated download
        raise DataUnavailable(f"could not read {path}: {exc!r}") from exc


def provenance_string(path: str | os.PathLike, n_obs: int, embedder: str, dim: int) -> str:
    """The string that goes into every results file and every figure."""
    return f"{Path(path).name} ({n_obs:,} cells), {embedder}-{dim}"


def condition_counts(adata, keys: list[str]) -> pd.Series:
    """Cells per group, grouped by one or more obs columns."""
    missing = [k for k in keys if k not in adata.obs.columns]
    if missing:
        raise KeyError(f"obs columns not found: {missing}")
    if len(keys) == 1:
        return adata.obs[keys[0]].value_counts()
    return adata.obs.groupby(keys, observed=True).size()


def check_embedding(x: np.ndarray) -> None:
    """Reject embeddings that would silently produce nonsense downstream.

    Non-finite values propagate into the covariance and out through the
    matrix square root as NaN; a zero-variance column makes the fitted
    Gaussian degenerate in a way unrelated to the sample size effect this
    study is about.  Both are caught here rather than discovered in a plot.
    """
    x = np.asarray(x)
    if x.ndim != 2:
        raise ValueError(f"expected a 2-D embedding, got shape {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("embedding contains NaN or inf")
    variances = x.var(axis=0)
    dead = int((variances <= 0).sum())
    if dead:
        raise ValueError(f"embedding has {dead} zero-variance column(s)")


def looks_like_raw_counts(adata, n_cells: int = 1000) -> bool:
    """Whether the matrix holds raw counts rather than log-normalised values.

    Counts are non-negative integers and run into the thousands; log1p of a
    normalised count rarely exceeds about 10.  Both conditions must hold, so
    a small all-integer log-scale matrix is not mistaken for counts.

    This matters because scanpy's `seurat` HVG flavour assumes log-scale
    input and applies expm1 internally: on raw counts that overflows to
    infinity.  Guessing wrong in the other direction would log-transform
    twice and quietly flatten the data, so the test is deliberately strict.
    """
    from scipy.sparse import issparse

    x = adata.X[: min(n_cells, adata.shape[0])]
    values = x.data if issparse(x) else np.asarray(x).ravel()
    values = values[np.isfinite(values)]
    if values.size == 0:
        return False
    return bool(
        np.all(values >= 0)
        and np.allclose(values, np.round(values))
        and values.max() > 50
    )


def embed_pca(
    adata,
    n_dims: int = 50,
    n_top_genes: int | None = 2000,
    seed: int = 0,
) -> np.ndarray:
    """Highly-variable-gene selection then PCA: the conventional pipeline.

    Cheap, deterministic, and enough to characterise the estimator.  Raw
    count matrices are normalised and log-transformed first; matrices that
    already carry log-normalised values are left alone.  The returned array
    is validated before it is handed back.
    """
    import scanpy as sc

    a = adata.to_memory() if adata.isbacked else adata.copy()
    if looks_like_raw_counts(a):
        sc.pp.normalize_total(a, target_sum=1e4)
        sc.pp.log1p(a)
    if n_top_genes is not None and n_top_genes < a.n_vars:
        sc.pp.highly_variable_genes(a, n_top_genes=n_top_genes)
        a = a[:, a.var.highly_variable].copy()

    sc.pp.scale(a, max_value=10)
    sc.tl.pca(a, n_comps=n_dims, svd_solver="arpack", random_state=seed)
    embedding = np.asarray(a.obsm["X_pca"][:, :n_dims], dtype=np.float64)
    check_embedding(embedding)
    return embedding


def paired_null_samples(
    embedding: np.ndarray, n: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Two disjoint samples of n cells from one population.

    This is the null construction at the heart of the study.  Both halves
    are real cells from one distribution, so the true Frechet distance
    between them is exactly zero and anything the estimator reports is
    error.  Sampling with replacement would break that guarantee, so a
    population too small for two disjoint halves raises instead.
    """
    embedding = np.asarray(embedding)
    total = embedding.shape[0]
    if 2 * n > total:
        raise ValueError(
            f"need {2 * n} cells for two disjoint samples of {n}, have {total}"
        )
    idx = rng.choice(total, size=2 * n, replace=False)
    return embedding[idx[:n]], embedding[idx[n:]]


def matched_subsample(
    embedding: np.ndarray,
    labels: np.ndarray,
    n: int,
    rng: np.random.Generator,
) -> dict:
    """Exactly n cells from every label that has at least n.

    scFID depends on sample size, so any comparison across groups that does
    not hold n fixed confounds the quantity of interest with the estimator's
    bias.  Labels with fewer than n cells are dropped rather than
    upsampled; the caller sees which survived.
    """
    embedding = np.asarray(embedding)
    labels = np.asarray(labels)
    if embedding.shape[0] != labels.shape[0]:
        raise ValueError(
            f"embedding has {embedding.shape[0]} rows but {labels.shape[0]} labels"
        )
    out = {}
    for label in pd.unique(labels):
        idx = np.flatnonzero(labels == label)
        if idx.size < n:
            continue
        out[label] = embedding[rng.choice(idx, size=n, replace=False)]
    return out
