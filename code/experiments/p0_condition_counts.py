"""P0/P4b: how many cells does a condition actually have?

scFID's bias is governed by the number of cells per group.  C2S-Scale
validated the metric on whole cell types and applies it per condition --
each unique combination of cell type, perturbation and exposure -- so the
sample sizes that govern the reported numbers are the per-condition ones,
not the per-cell-type ones.

This script measures that gap.  It needs no embedder and no model: it is
arithmetic on the obs table, and it is the proposal's opening figure.

The 1025 threshold is 2d+1 at scGPT's d=512 -- the minimum sample size at
which the exactly unbiased estimator of arXiv:2612.19971 can be applied at
all.  Groups below it cannot be corrected by that method, only approximated.

Run:  python code/experiments/p0_condition_counts.py <path.h5ad>
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scfid.data import condition_counts, load_h5ad  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"

DEFAULT_THRESHOLDS = [100, 200, 400, 1025]

CONDE_GROUPINGS = {
    "cell_type": ["cell_type"],
    "manually_curated_celltype": ["Manually_curated_celltype"],
    "cell_type_x_tissue": ["cell_type", "tissue"],
    "cell_type_x_tissue_x_donor": ["cell_type", "tissue", "donor_id"],
}


def audit(adata, groupings: dict, thresholds: list[int] | None = None) -> dict:
    """Cells-per-group statistics for each grouping, with threshold fractions."""
    thresholds = DEFAULT_THRESHOLDS if thresholds is None else thresholds
    out = {}
    for name, keys in groupings.items():
        counts = condition_counts(adata, keys).sort_values(ascending=False)
        values = counts.to_numpy()
        out[name] = {
            "keys": keys,
            "n_groups": int(values.size),
            "total_cells": int(values.sum()),
            "median": float(np.median(values)),
            "mean": float(values.mean()),
            "min": int(values.min()),
            "max": int(values.max()),
            "frac_below": {
                str(t): float((values < t).mean()) for t in thresholds
            },
            "n_below": {str(t): int((values < t).sum()) for t in thresholds},
        }
    return out


def main(path: str, groupings: dict | None = None, tag: str = "p0") -> dict:
    adata = load_h5ad(path)
    groupings = CONDE_GROUPINGS if groupings is None else groupings
    available = {
        name: keys
        for name, keys in groupings.items()
        if all(k in adata.obs.columns for k in keys)
    }
    skipped = sorted(set(groupings) - set(available))
    if skipped:
        print(f"  skipping groupings with missing columns: {skipped}", flush=True)

    result = {
        "provenance": f"{Path(path).name} ({adata.n_obs:,} cells)",
        "dataset": Path(path).name,
        "n_obs": int(adata.n_obs),
        "n_vars": int(adata.n_vars),
        "thresholds": DEFAULT_THRESHOLDS,
        "groupings": audit(adata, available),
    }

    for name, row in result["groupings"].items():
        print(
            f"  {name:32s} groups={row['n_groups']:5d} "
            f"median={row['median']:9.1f} "
            f"<1025={row['frac_below']['1025']:.0%}",
            flush=True,
        )

    RESULTS.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS / f"{tag}_condition_counts.json"
    with open(out_path, "w") as fh:
        json.dump(result, fh, indent=2)
    print(f"wrote {out_path}", flush=True)
    return result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: p0_condition_counts.py <path.h5ad> [tag]")
    main(sys.argv[1], tag=sys.argv[2] if len(sys.argv) > 2 else "p0")
