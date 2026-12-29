"""P3: the floor-normalised ratio, and C2S-Scale's own validation redone
with sample size held fixed.

C2S-Scale's Supplementary Figure 19 compares scFID within cell types
against scFID between cell types and reports that within is significantly
lower (P = 2.23e-4).  That comparison does not control cell count, and
scFID depends strongly on cell count, so the two sides of the comparison
differ in more than biology.

Here the same comparison is run with every group subsampled to a common n,
and the result is reported as the ratio

    normalised floor = median(within-group scFID) / median(between-group scFID)

which is the normalisation HistoFID (arXiv:2607.20584) recommends.  The
ratio is dimensionless, so unlike a raw scFID value it is comparable across
embedders -- which is what lets a floor measured in PCA space be set
beside a published number measured in scGPT space.

A ratio near 0 means the metric separates biology far above its own noise.
A ratio near 1 means what it reports is mostly noise.

Run:  python code/experiments/p3_normalised_floor.py <path.h5ad>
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
    matched_subsample,
    paired_null_samples,
    provenance_string,
)
from scfid.metric import scfid  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"

N_DIMS = 50
N_REPS = 20
SAMPLE_SIZES = [50, 100, 200, 400, 1025]
MAX_CELLS = 60000  # keep the PCA tractable; sampled without regard to label
SEED = 2


def within_floor(
    embedding: np.ndarray,
    labels: np.ndarray,
    n: int,
    n_reps: int,
    rng: np.random.Generator,
) -> dict:
    """scFID between two disjoint halves of the SAME group: true value zero."""
    values = []
    for label in np.unique(labels):
        idx = np.flatnonzero(labels == label)
        if idx.size < 2 * n:
            continue
        group = embedding[idx]
        for _ in range(n_reps):
            a, b = paired_null_samples(group, n, rng)
            values.append(scfid(a, b))
    if not values:
        raise ValueError(f"no group has {2 * n} cells for a within comparison")
    return {
        "n": int(n),
        "median": float(np.median(values)),
        "mean": float(np.mean(values)),
        "n_comparisons": len(values),
    }


def between_scale(
    embedding: np.ndarray,
    labels: np.ndarray,
    n: int,
    rng: np.random.Generator,
) -> dict:
    """scFID between DIFFERENT groups, every group subsampled to the same n."""
    groups = matched_subsample(embedding, labels, n, rng)
    names = sorted(groups)
    values = []
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            values.append(scfid(groups[first], groups[second]))
    if not values:
        raise ValueError(f"fewer than two groups have {n} cells")
    return {
        "n": int(n),
        "median": float(np.median(values)),
        "mean": float(np.mean(values)),
        "n_groups": len(names),
        "n_comparisons": len(values),
    }


def normalised_floor(
    embedding: np.ndarray,
    labels: np.ndarray,
    n: int,
    n_reps: int,
    rng: np.random.Generator,
) -> float:
    """Median within-group floor divided by median between-group distance."""
    within = within_floor(embedding, labels, n, n_reps, rng)
    between = between_scale(embedding, labels, n, rng)
    return within["median"] / between["median"]


def main(path: str) -> dict:
    print(f"loading {path} ...", flush=True)
    adata = load_h5ad(path)
    group_key = "cell_type" if "cell_type" in adata.obs.columns else adata.obs.columns[0]

    rng = np.random.default_rng(SEED)
    if adata.n_obs > MAX_CELLS:
        keep = np.sort(rng.choice(adata.n_obs, MAX_CELLS, replace=False))
        adata = adata[keep]
        print(f"  subsampled to {MAX_CELLS:,} cells for tractable PCA", flush=True)

    embedding = embed_pca(adata, n_dims=N_DIMS, seed=SEED)
    check_embedding(embedding)
    labels = np.asarray(adata.obs[group_key].astype(str))
    provenance = provenance_string(path, embedding.shape[0], "PCA", N_DIMS)
    print(f"  {provenance}, grouping by {group_key}", flush=True)

    # Hold the group set fixed across every n.  If groups are allowed to drop
    # out as n rises, the ratio's trend mixes the estimator's sample-size bias
    # with a changing set of cell types, and the curve means nothing.
    largest_n = max(SAMPLE_SIZES)
    counts = {lab: int((labels == lab).sum()) for lab in np.unique(labels)}
    eligible = sorted(lab for lab, c in counts.items() if c >= 2 * largest_n)
    if len(eligible) < 2:
        raise ValueError(
            f"fewer than two groups have {2 * largest_n} cells; "
            f"lower max(SAMPLE_SIZES) or raise MAX_CELLS"
        )
    keep_rows = np.isin(labels, eligible)
    embedding = embedding[keep_rows]
    labels = labels[keep_rows]
    print(
        f"  {len(eligible)} groups held fixed across all n "
        f"(each has >= {2 * largest_n} cells)",
        flush=True,
    )

    rows = []
    for n in SAMPLE_SIZES:
        try:
            within = within_floor(embedding, labels, n, N_REPS, rng)
            between = between_scale(embedding, labels, n, rng)
        except ValueError as exc:
            print(f"  n={n:5d}  skipped: {exc}", flush=True)
            continue
        ratio = within["median"] / between["median"]
        rows.append(
            {
                "n": int(n),
                "within_median": within["median"],
                "between_median": between["median"],
                "normalised_floor": float(ratio),
                "n_within_comparisons": within["n_comparisons"],
                "n_between_comparisons": between["n_comparisons"],
                "n_groups": between["n_groups"],
            }
        )
        print(
            f"  n={n:5d}  within={within['median']:9.4f}  "
            f"between={between['median']:9.4f}  ratio={ratio:.4f}  "
            f"({between['n_groups']} groups)",
            flush=True,
        )

    out = {
        "provenance": provenance,
        "dataset": Path(path).name,
        "embedder": "PCA",
        "embedding_dim": N_DIMS,
        "grouping": group_key,
        "n_reps": N_REPS,
        "rows": rows,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "p3_normalised_floor.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {RESULTS / 'p3_normalised_floor.json'}", flush=True)
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: p3_normalised_floor.py <path.h5ad>")
    main(sys.argv[1])
