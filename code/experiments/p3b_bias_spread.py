"""P3b (RQ1b): does the floor cancel when two generators are compared?

The objection this answers: the floor is a systematic error, so if model A
and model B are scored against the same reference at the same n, it should
inflate both equally and vanish from their difference.

It does not, because the plug-in bias depends on the covariance of the
distribution being scored, and that differs between generators by
construction.  So the quantity that decides whether a published gap is
interpretable is the *spread* of the floor across plausible generators at
fixed n, not the floor's height.

Two things are measured here:

1. **Spread.** Score a panel of graded-quality generators against one real
   reference at several n.  Report how far the scores move for reasons that
   are not quality -- read off the null members, whose true distance to the
   reference is zero.

2. **Rank inversion.** Check whether a collapsed (under-dispersed)
   generator ever scores better than a less-corrupted one.  If it does, the
   metric rewards mode collapse, which is the most damaging thing that can
   be shown about it.

Run:  python code/experiments/p3b_bias_spread.py <path.h5ad>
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
from scfid.panel import bias_spread, corrupt  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"

N_DIMS = 50
N_REPS = 30
SAMPLE_SIZES = [50, 100, 200, 400, 800]
SEVERITIES = [0.1, 0.25, 0.5, 1.0]
SEED = 3


def null_panel(pool: np.ndarray, rng: np.random.Generator, n_nulls: int = 4) -> dict:
    """Generators whose true distance to the reference is exactly zero.

    Each is an independent draw from the pool, which must be disjoint from
    the reference -- see `build_panel`, which enforces that.
    """
    return {
        f"null_{k}": pool[rng.permutation(pool.shape[0])] for k in range(n_nulls)
    }


def build_panel(
    reference: np.ndarray,
    pool: np.ndarray,
    severities: list[float],
    rng: np.random.Generator,
    kinds: tuple[str, ...] = ("noise", "collapse"),
) -> dict:
    """Null and corrupted generators, guaranteed disjoint from the reference.

    The guard matters: if a null generator shares cells with the reference,
    its scFID is pulled toward zero for a reason that is not the estimator,
    and the spread across the nulls -- which we report as the minimum
    resolvable difference -- is understated.
    """
    reference = np.asarray(reference, dtype=np.float64)
    pool = np.asarray(pool, dtype=np.float64)
    shared = {tuple(r) for r in reference} & {tuple(r) for r in pool}
    if shared:
        raise ValueError(
            f"reference and pool must be disjoint; they share {len(shared)} cells"
        )

    panel = null_panel(pool, rng)
    for kind in kinds:
        for severity in severities:
            panel[f"{kind}_{severity:g}"] = corrupt(pool, kind, severity, rng)
    return panel


def main(path: str) -> dict:
    print(f"loading {path} ...", flush=True)
    adata = load_h5ad(path)
    group_key = "cell_type" if "cell_type" in adata.obs.columns else adata.obs.columns[0]
    biggest = adata.obs[group_key].value_counts().idxmax()
    subset = adata[adata.obs[group_key] == biggest]
    print(f"  population: {group_key}={biggest!r}, {subset.n_obs:,} cells", flush=True)

    embedding = embed_pca(subset, n_dims=N_DIMS, seed=SEED)
    check_embedding(embedding)
    provenance = provenance_string(path, embedding.shape[0], "PCA", N_DIMS)
    print(f"  {provenance}\n", flush=True)

    rng = np.random.default_rng(SEED)
    reference, pool = paired_null_samples(embedding, embedding.shape[0] // 2, rng)

    # The panel: true-null generators plus graded corruptions, all drawn from
    # the half of the data the reference does not use.
    generators = build_panel(reference, pool, SEVERITIES, rng)

    rows = []
    for n in SAMPLE_SIZES:
        result = bias_spread(reference, generators, n=n, n_reps=N_REPS, rng=rng)
        per = result["per_generator"]

        nulls = {k: v["mean"] for k, v in per.items() if k.startswith("null_")}
        null_spread = max(nulls.values()) - min(nulls.values())
        null_mean = float(np.mean(list(nulls.values())))

        # Does any collapsed generator score better (lower) than the mildest
        # noise corruption?  If so the metric prefers mode collapse.
        mildest_noise = per.get(f"noise_{SEVERITIES[0]:g}", {}).get("mean")
        inversions = [
            name
            for name, row in per.items()
            if name.startswith("collapse_")
            and mildest_noise is not None
            and row["mean"] < mildest_noise
        ]

        # The sharper claim: does a corrupted generator beat a PERFECT one?
        # The null generators are independent draws from the reference
        # population, so their true distance is exactly zero.  Any corrupted
        # generator scoring below the best of them is being rewarded for
        # being worse.
        best_null = min(nulls.values())
        beats_perfect = sorted(
            name
            for name, row in per.items()
            if not name.startswith("null_") and row["mean"] < best_null
        )

        rows.append(
            {
                "n": int(n),
                "null_mean": null_mean,
                "null_spread": float(null_spread),
                "full_spread": result["spread"],
                "mildest_noise": mildest_noise,
                "collapse_inversions": inversions,
                "beats_perfect_generator": beats_perfect,
                "best_null": float(best_null),
                "per_generator": per,
            }
        )
        print(
            f"  n={n:4d}  null floor={null_mean:8.4f}  "
            f"spread across true-nulls={null_spread:7.4f}  "
            f"corrupted beats perfect: {beats_perfect if beats_perfect else 'none'}",
            flush=True,
        )

    out = {
        "provenance": provenance,
        "dataset": Path(path).name,
        "embedder": "PCA",
        "embedding_dim": N_DIMS,
        "n_reps": N_REPS,
        "severities": SEVERITIES,
        "published_gaps": {
            "grpo_interferon_fig6d": 0.0046,
            "c2s_410m_vs_1b_sciplex_fig6e": 0.011,
        },
        "rows": rows,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "p3b_bias_spread.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {RESULTS / 'p3b_bias_spread.json'}", flush=True)
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: p3b_bias_spread.py <path.h5ad>")
    main(sys.argv[1])
