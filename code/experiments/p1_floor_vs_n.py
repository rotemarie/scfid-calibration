"""P1: how large is scFID when the true answer is known to be zero?

Construction
------------
Take one real population.  Draw two disjoint samples of n cells each.  Both
are real cells from the same distribution, so the true Frechet distance
between them is exactly zero.  Any value the estimator returns is error.

Sweep n.  Theory for the plug-in Frechet estimator gives a bias of
Theta(d^2 / n), tightly (arXiv:2610.07114), so on log-log axes the null
curve should have slope about -1.  Recovering that slope on real embeddings
is evidence that what we see is the known estimator bias and not a bug.

Run:  python code/experiments/p1_floor_vs_n.py <path.h5ad>
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scfid.data import (  # noqa: E402
    check_embedding,
    embed_pca,
    load_h5ad,
    paired_null_samples,
    provenance_string,
)
from scfid.metric import scfid_detailed  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"

N_DIMS = 50
N_REPS = 30
SAMPLE_SIZES = [25, 50, 100, 200, 400, 800, 1600, 3200]
SEED = 0


def effective_dimension(embedding: np.ndarray) -> float:
    """Participation ratio of the covariance spectrum.

    (sum lambda)^2 / sum(lambda^2).  For an isotropic spectrum this is d;
    for a spectrum dominated by one component it approaches 1.  Single-cell
    embeddings sit near the second case, which is why their bias grows far
    more slowly in d than isotropic theory predicts -- the nominal dimension
    is the wrong quantity to report.
    """
    x = np.asarray(embedding, dtype=np.float64)
    evals = np.clip(np.linalg.eigvalsh(np.cov(x, rowvar=False)), 0.0, None)
    total = evals.sum()
    if total <= 0:
        raise ValueError("embedding has no variance")
    return float(total**2 / np.square(evals).sum())


def floor_curve(
    embedding: np.ndarray,
    sample_sizes: list[int],
    n_reps: int,
    rng: np.random.Generator,
) -> list[dict]:
    """Null scFID at each sample size, with the mean/covariance split."""
    rows = []
    for n in sample_sizes:
        if 2 * n > embedding.shape[0]:
            continue
        values, means, covs, deficient = [], [], [], 0
        for _ in range(n_reps):
            a, b = paired_null_samples(embedding, n, rng)
            r = scfid_detailed(a, b)
            values.append(r.value)
            means.append(r.mean_term)
            covs.append(r.cov_term)
            deficient += int(r.rank_deficient)
        rows.append(
            {
                "n": int(n),
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)),
                "mean_term": float(np.mean(means)),
                "cov_term": float(np.mean(covs)),
                "frac_rank_deficient": deficient / n_reps,
                "values": [float(v) for v in values],
            }
        )
    return rows


def main(path: str) -> dict:
    print(f"loading {path} ...", flush=True)
    adata = load_h5ad(path)

    # Use the largest single cell type: a null needs one population, not a
    # mixture, or the "two samples from one distribution" claim is about a
    # mixture whose component proportions themselves fluctuate.
    group_key = "cell_type" if "cell_type" in adata.obs.columns else adata.obs.columns[0]
    biggest = adata.obs[group_key].value_counts().idxmax()
    subset = adata[adata.obs[group_key] == biggest]
    print(f"  population: {group_key}={biggest!r}, {subset.n_obs:,} cells", flush=True)

    embedding = embed_pca(subset, n_dims=N_DIMS, seed=SEED)
    check_embedding(embedding)
    provenance = provenance_string(path, embedding.shape[0], "PCA", N_DIMS)
    print(f"  {provenance}", flush=True)

    rng = np.random.default_rng(SEED)
    rows = floor_curve(embedding, SAMPLE_SIZES, N_REPS, rng)
    for row in rows:
        print(
            f"  n={row['n']:5d}  scFID = {row['mean']:8.4f} +/- {row['std']:6.4f}"
            f"   (mean {row['mean_term']:7.4f}, cov {row['cov_term']:7.4f})",
            flush=True,
        )

    ns = np.array([r["n"] for r in rows], dtype=float)
    ys = np.array([r["mean"] for r in rows], dtype=float)
    slope, intercept = np.polyfit(np.log(ns), np.log(ys), 1)
    print(f"\nlog-log slope = {slope:.3f}  (theory: -1)", flush=True)

    out = {
        "provenance": provenance,
        "dataset": Path(path).name,
        "population": f"{group_key}={biggest}",
        "embedder": "PCA",
        "embedding_dim": N_DIMS,
        "n_reps": N_REPS,
        "true_value": 0.0,
        "loglog_slope": float(slope),
        "loglog_intercept": float(intercept),
        "effective_dimension": effective_dimension(embedding),
        "rows": rows,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "p1_floor_vs_n.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {RESULTS / 'p1_floor_vs_n.json'}", flush=True)
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: p1_floor_vs_n.py <path.h5ad>")
    main(sys.argv[1])
