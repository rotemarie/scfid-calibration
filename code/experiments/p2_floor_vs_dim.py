"""P2: how does the null scFID grow with embedding dimension?

Same null construction as P1 -- two disjoint samples of real cells, true
distance zero -- but n is held fixed and the embedding dimension d is swept.

This matters because C2S-Scale computes scFID in scGPT's 512-dimensional
space while the number of cells per condition is often in the hundreds.
Once d exceeds n the sample covariance is rank-deficient and the Gaussian
the metric assumes is not identifiable from the sample at all.  The metric
still returns a number.  The sweep below deliberately crosses that line.

For an isotropic covariance the plug-in bias grows as Theta(d^2 / n).
Single-cell embeddings are nowhere near isotropic, so the growth measured
here should be much slower; the quantity worth reporting is the measured
exponent together with the effective dimension, not agreement with the
isotropic rate.

Run:  python code/experiments/p2_floor_vs_dim.py <path.h5ad>
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.p1_floor_vs_n import effective_dimension  # noqa: E402
from scfid.data import (  # noqa: E402
    check_embedding,
    embed_pca,
    load_h5ad,
    paired_null_samples,
    provenance_string,
)
from scfid.metric import scfid_detailed  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"

N_FIXED = 200  # a realistic per-condition cell count
N_REPS = 30
DIMS = [10, 20, 40, 80, 160, 320, 512]
MAX_DIM = max(DIMS)
SEED = 1


def dimension_curve(
    full: np.ndarray,
    dims: list[int],
    n: int,
    n_reps: int,
    rng: np.random.Generator,
) -> list[dict]:
    """Null scFID at each embedding dimension, truncating one embedding."""
    rows = []
    for d in dims:
        embedding = full[:, :d]
        values, deficient = [], 0
        for _ in range(n_reps):
            a, b = paired_null_samples(embedding, n, rng)
            r = scfid_detailed(a, b)
            values.append(r.value)
            deficient += int(r.rank_deficient)
        rows.append(
            {
                "d": int(d),
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)),
                "rank_deficient": bool(d >= n),
                "frac_rank_deficient": deficient / n_reps,
                "effective_dimension": effective_dimension(embedding),
                "values": [float(v) for v in values],
            }
        )
    return rows


def main(path: str) -> dict:
    print(f"loading {path} ...", flush=True)
    adata = load_h5ad(path)
    group_key = "cell_type" if "cell_type" in adata.obs.columns else adata.obs.columns[0]
    biggest = adata.obs[group_key].value_counts().idxmax()
    subset = adata[adata.obs[group_key] == biggest]
    print(f"  population: {group_key}={biggest!r}, {subset.n_obs:,} cells", flush=True)

    full = embed_pca(subset, n_dims=MAX_DIM, seed=SEED)
    check_embedding(full)
    provenance = provenance_string(path, full.shape[0], "PCA", MAX_DIM)
    print(f"  {provenance}", flush=True)

    rng = np.random.default_rng(SEED)
    rows = dimension_curve(full, DIMS, N_FIXED, N_REPS, rng)
    for row in rows:
        flag = "  <-- rank-deficient" if row["rank_deficient"] else ""
        print(
            f"  d={row['d']:4d}  scFID = {row['mean']:9.4f} +/- "
            f"{row['std']:7.4f}{flag}",
            flush=True,
        )

    full_rank = [r for r in rows if not r["rank_deficient"]]
    ds = np.array([r["d"] for r in full_rank], dtype=float)
    ys = np.array([r["mean"] for r in full_rank], dtype=float)
    slope, _ = np.polyfit(np.log(ds), np.log(ys), 1)
    eff = effective_dimension(full)
    print(
        f"\nlog-log slope over the full-rank region = {slope:.3f}"
        f"  (isotropic theory would give 2)"
        f"\neffective dimension of the d={MAX_DIM} embedding = {eff:.1f}",
        flush=True,
    )

    out = {
        "provenance": provenance,
        "dataset": Path(path).name,
        "population": f"{group_key}={biggest}",
        "embedder": "PCA",
        "n_cells_per_sample": N_FIXED,
        "n_reps": N_REPS,
        "true_value": 0.0,
        "loglog_slope_fullrank": float(slope),
        "effective_dimension": eff,
        "rows": rows,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "p2_floor_vs_dim.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {RESULTS / 'p2_floor_vs_dim.json'}", flush=True)
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: p2_floor_vs_dim.py <path.h5ad>")
    main(sys.argv[1])
