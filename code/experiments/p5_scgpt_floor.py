"""P5: the floor measured in C2S-Scale's own embedding space.

Everything up to here is measured in PCA units.  scFID is scale-dependent
on the embedding, so a PCA floor cannot be compared numerically against a
number published in scGPT space -- only the dimensionless ratio can.  This
script closes that gap by running the same null construction on scGPT
embeddings, which is what C2S-Scale actually uses.

It takes a pre-computed embedding (a .npy plus its provenance sidecar,
staged back from the cluster by cluster/run_scgpt.sbatch) rather than
running the model itself, so the analysis stays reproducible on a laptop.

What it reports against:

* GRPO on interferon genes, Fig. 6D:          0.0288 -> 0.0242, gap 0.0046
* C2S-Scale 410M vs 1B on SciPlex3, Fig. 6E:  0.043 vs 0.032, gap 0.011

Run:  python code/experiments/p5_scgpt_floor.py <embedding.npy> <labels.npy>
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.p1_floor_vs_n import effective_dimension, floor_curve  # noqa: E402
from experiments.p3_normalised_floor import between_scale, within_floor  # noqa: E402
from scfid.embedders import load_embedding  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"

N_REPS = 20
SAMPLE_SIZES = [25, 50, 100, 200, 400, 800, 1025]
SEED = 5

PUBLISHED_GAPS = {
    "grpo_interferon_fig6d": {
        "sft": 0.0288,
        "grpo": 0.0242,
        "gap": 0.0046,
        "note": "GRPO vs SFT, interferon response, Fig. 6D",
    },
    "c2s_410m_vs_1b_sciplex_fig6e": {
        "a": 0.043,
        "b": 0.032,
        "gap": 0.011,
        "note": "C2S-Scale 410M vs 1B, SciPlex3, Fig. 6E",
    },
}


def main(embedding_path: str, labels_path: str) -> dict:
    embedding, provenance = load_embedding(embedding_path)
    labels = np.load(labels_path, allow_pickle=True).astype(str)
    if labels.shape[0] != embedding.shape[0]:
        raise ValueError(
            f"{labels.shape[0]} labels for {embedding.shape[0]} cells"
        )
    print(f"  {provenance}, shape {embedding.shape}", flush=True)

    rng = np.random.default_rng(SEED)

    biggest = max(np.unique(labels), key=lambda lab: int((labels == lab).sum()))
    population = embedding[labels == biggest]
    print(f"  null population: {biggest!r}, {population.shape[0]:,} cells", flush=True)

    rows = floor_curve(population, SAMPLE_SIZES, N_REPS, rng)
    for row in rows:
        print(
            f"  n={row['n']:5d}  scFID = {row['mean']:9.5f} +/- {row['std']:8.5f}",
            flush=True,
        )

    # The dimensionless ratio, so this is comparable with the PCA results.
    ratios = []
    for n in SAMPLE_SIZES:
        try:
            within = within_floor(embedding, labels, n, N_REPS, rng)
            between = between_scale(embedding, labels, n, rng)
        except ValueError:
            continue
        ratios.append(
            {
                "n": int(n),
                "within_median": within["median"],
                "between_median": between["median"],
                "normalised_floor": within["median"] / between["median"],
            }
        )

    # The comparison the whole proposal turns on.
    verdict = {}
    for key, published in PUBLISHED_GAPS.items():
        verdict[key] = {
            **published,
            "floor_exceeds_gap_at_n": {
                str(row["n"]): bool(row["mean"] > published["gap"]) for row in rows
            },
        }

    out = {
        "provenance": provenance,
        "embedder": "scGPT",
        "embedding_dim": int(embedding.shape[1]),
        "effective_dimension": effective_dimension(population),
        "n_reps": N_REPS,
        "true_value": 0.0,
        "floor_rows": rows,
        "normalised_floor_rows": ratios,
        "published_gaps": verdict,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "p5_scgpt_floor.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {RESULTS / 'p5_scgpt_floor.json'}", flush=True)
    return out


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit("usage: p5_scgpt_floor.py <embedding.npy> <labels.npy>")
    main(sys.argv[1], sys.argv[2])
