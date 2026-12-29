"""P4: does scFID track known biological severity?

SciPlex3 applies each compound at a dose series.  Dose gives a ground-truth
monotone severity axis for free: a higher dose of the same compound on the
same cell line is a larger perturbation.  A metric that measures biological
fidelity must be monotone in it.

The control that makes this test worth anything is sample size.  Cell
counts differ by dose -- cytotoxic compounds kill cells, so the highest
dose often has the fewest -- and scFID depends strongly on n.  An unmatched
dose-response curve therefore confounds biological severity with the
estimator's bias and would show a "dose response" even if the compound did
nothing.  Every dose here is subsampled to a common n, and the whole curve
is repeated at several n to show the conclusion is not an artefact of the
choice.

Run:  python code/experiments/p4_dose_response.py <path.h5ad>
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.p0_condition_counts import audit  # noqa: E402
from scfid.data import (  # noqa: E402
    check_embedding,
    embed_pca,
    load_h5ad,
    provenance_string,
)
from scfid.metric import scfid  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"

N_DIMS = 50
N_REPS = 10
SAMPLE_SIZES = [50, 100, 200]
MAX_CELLS = 60000
SEED = 4


def spearman_monotonicity(curve: list[dict]) -> float:
    """Spearman correlation between dose order and scFID."""
    from scipy.stats import spearmanr

    values = [row["scfid"] for row in curve]
    if len(values) < 2:
        return float("nan")
    return float(spearmanr(np.arange(len(values)), values).statistic)


def dose_curve(
    embedding: np.ndarray,
    dose_labels: np.ndarray,
    control_mask: np.ndarray,
    n: int,
    n_reps: int,
    rng: np.random.Generator,
) -> list[dict]:
    """scFID from each dose to vehicle control, every group at the same n."""
    embedding = np.asarray(embedding, dtype=np.float64)
    dose_labels = np.asarray(dose_labels)
    control_mask = np.asarray(control_mask, dtype=bool)

    control_idx = np.flatnonzero(control_mask)
    if control_idx.size < n:
        return []

    rows = []
    for dose in [d for d in _ordered_doses(dose_labels) if not _is_control(d)]:
        idx = np.flatnonzero((dose_labels == dose) & ~control_mask)
        if idx.size < n:
            continue
        values = []
        for _ in range(n_reps):
            treated = embedding[rng.choice(idx, size=n, replace=False)]
            control = embedding[rng.choice(control_idx, size=n, replace=False)]
            values.append(scfid(control, treated))
        rows.append(
            {
                "dose": str(dose),
                "n": int(n),
                "scfid": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)),
                "n_available": int(idx.size),
            }
        )
    return rows


def _is_control(dose) -> bool:
    """Whether this dose label marks a vehicle control.

    A missing label is NOT a control.  SciPlex3 carries 36,522 cells with no
    perturbation, dose or cell line recorded; treating those as vehicle would
    contaminate the reference that every dose is measured against, and the
    contamination would be invisible in the output.  Unlabelled cells are
    dropped by `drop_unlabelled` instead.
    """
    if dose is None:
        return False
    if isinstance(dose, float) and np.isnan(dose):
        return False
    return str(dose).strip().lower() in {"0", "0.0", "control", "vehicle", "dmso"}


def drop_unlabelled(adata, cols: list):
    """Keep only cells with a value in every one of `cols`."""
    obs = adata.obs
    keep = np.ones(adata.n_obs, dtype=bool)
    for col in cols:
        if col is not None and col in obs.columns:
            keep &= ~obs[col].isna().to_numpy()
    # A view, not a copy: in backed mode copying needs a filename, and the
    # caller materialises once when it subsamples.
    return adata[keep] if keep.sum() < adata.n_obs else adata


def _ordered_doses(dose_labels: np.ndarray) -> list:
    """Unique doses in increasing numeric order where possible."""
    uniques = [u for u in np.unique(dose_labels)]
    try:
        return sorted(uniques, key=lambda v: float(v))
    except (TypeError, ValueError):
        return sorted(uniques, key=str)


def main(path: str) -> dict:
    print(f"loading {path} ...", flush=True)
    adata = load_h5ad(path)
    print(f"  {adata.n_obs:,} cells x {adata.n_vars:,} genes", flush=True)

    cols = list(adata.obs.columns)
    dose_col = _pick(cols, ["dose", "dose_value", "dose_unit", "concentration"])
    drug_col = _pick(cols, ["perturbation", "product_name", "treatment", "drug"])
    line_col = _pick(cols, ["cell_line", "cell_type", "celltype"])
    print(f"  columns -> dose={dose_col!r} drug={drug_col!r} line={line_col!r}", flush=True)
    if dose_col is None or drug_col is None:
        raise ValueError(f"could not find dose/drug columns among {cols}")

    groupings = {"drug_x_dose": [drug_col, dose_col]}
    if line_col:
        groupings["drug_x_dose_x_line"] = [drug_col, dose_col, line_col]
    counts = audit(adata, groupings)
    for name, row in counts.items():
        print(
            f"  {name:24s} groups={row['n_groups']:5d} median={row['median']:8.1f} "
            f"<1025={row['frac_below']['1025']:.0%}",
            flush=True,
        )

    # Drop cells with any label missing BEFORE subsampling, so the cell
    # budget is spent on usable cells and no unlabelled cell can be read as
    # a vehicle control.
    before = adata.n_obs
    adata = drop_unlabelled(adata, [drug_col, dose_col, line_col])
    if adata.n_obs < before:
        print(
            f"  dropped {before - adata.n_obs:,} cells with a missing label "
            f"({adata.n_obs:,} remain)",
            flush=True,
        )

    rng = np.random.default_rng(SEED)
    if adata.n_obs > MAX_CELLS:
        keep = np.sort(rng.choice(adata.n_obs, MAX_CELLS, replace=False))
        adata = adata[keep].to_memory() if adata.isbacked else adata[keep]
        print(f"  subsampled to {MAX_CELLS:,} cells for tractable PCA", flush=True)

    embedding = embed_pca(adata, n_dims=N_DIMS, seed=SEED)
    check_embedding(embedding)
    provenance = provenance_string(path, embedding.shape[0], "PCA", N_DIMS)
    print(f"  {provenance}\n", flush=True)

    obs = adata.obs
    doses = np.asarray(obs[dose_col].astype(str))
    drugs = np.asarray(obs[drug_col].astype(str))
    control_mask = np.array([_is_control(d) for d in doses])
    print(f"  control cells: {int(control_mask.sum()):,}", flush=True)

    # The compounds with the most cells give the best-powered curves.
    treated_drugs = [d for d in np.unique(drugs) if not _is_control(d)]
    by_size = sorted(
        treated_drugs, key=lambda d: int((drugs == d).sum()), reverse=True
    )[:5]

    curves = []
    for drug in by_size:
        drug_mask = (drugs == drug) | control_mask
        for n in SAMPLE_SIZES:
            curve = dose_curve(
                embedding[drug_mask],
                doses[drug_mask],
                control_mask[drug_mask],
                n=n,
                n_reps=N_REPS,
                rng=rng,
            )
            if len(curve) < 3:
                continue
            rho = spearman_monotonicity(curve)
            curves.append(
                {"drug": str(drug), "n": int(n), "spearman": rho, "curve": curve}
            )
            print(
                f"  {drug[:28]:28s} n={n:4d}  rho={rho:+.3f}  "
                f"({len(curve)} doses: "
                + ", ".join(f"{r['scfid']:.2f}" for r in curve)
                + ")",
                flush=True,
            )

    rhos = [c["spearman"] for c in curves if np.isfinite(c["spearman"])]
    out = {
        "provenance": provenance,
        "dataset": Path(path).name,
        "embedder": "PCA",
        "embedding_dim": N_DIMS,
        "dose_column": dose_col,
        "drug_column": drug_col,
        "n_reps": N_REPS,
        "condition_counts": counts,
        "median_spearman": float(np.median(rhos)) if rhos else float("nan"),
        "frac_monotone": float(np.mean([r > 0.9 for r in rhos])) if rhos else float("nan"),
        "curves": curves,
    }
    if rhos:
        print(
            f"\nmedian Spearman = {out['median_spearman']:+.3f}, "
            f"{out['frac_monotone']:.0%} of curves are monotone (rho > 0.9)",
            flush=True,
        )

    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "p4_dose_response.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {RESULTS / 'p4_dose_response.json'}", flush=True)
    return out


def _pick(columns: list[str], candidates: list[str]) -> str | None:
    lowered = {c.lower(): c for c in columns}
    for candidate in candidates:
        if candidate in lowered:
            return lowered[candidate]
    for candidate in candidates:
        for low, original in lowered.items():
            if candidate in low:
                return original
    return None


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: p4_dose_response.py <path.h5ad>")
    main(sys.argv[1])
