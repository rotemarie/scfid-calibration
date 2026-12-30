# scfid-calibration

Measuring the resolution limit of **scFID**, the Fréchet-distance metric that
[C2S-Scale](https://www.biorxiv.org/content/10.1101/2025.04.14.648850v4) uses to
score generated single cells.

**📄 [Research proposal (PDF)](proposal/proposal.pdf)** — Rotem Arie, Itay Meerzon,
Ron Ben Israel. Computational Oncology, Team 3, 2026/27.

## The question

scFID is a Fréchet Inception Distance with scGPT in place of Inception. The
Fréchet estimator is biased upward at a rate of Θ(d²/n), and the one exact
correction needs n ≥ 2d+1 = 1025 cells per condition. C2S-Scale validated scFID
on groups of thousands of cells and reports it on groups with a median of 43.

So: at the sample sizes where the metric is actually used, what is the smallest
difference between two models that it can resolve?

## What we found

All results come from real data (the Domínguez Conde immune atlas and SciPlex3),
never simulated.

| | Result |
|---|---|
| Null floor, scGPT space | 0.0120 at n=50, 0.0071 at n=100 — larger than the 0.0046 and 0.011 gaps the paper draws conclusions from |
| Does the error cancel? | No. Four *identical* generators score across a range of 2.32 at n=50 |
| Mode collapse | At n=50 a generator with 10% of its variance removed outscores all four perfect ones |
| Dose response | On SciPlex3, 82% of the reported value at n=50 is estimator error; no dose curve is monotone |
| Effective dimension | 189 in PCA space, 9.3 in scGPT space — far below the nominal 512 |

## Layout

```
code/scfid/          metric, estimators, embedders, data loading
code/experiments/    p0–p5, one per result; each writes JSON to code/results/
code/figures/        figures built by code/make_figures.py
code/cluster/        SLURM jobs for scGPT embedding extraction on GPU
code/tests/          pytest suite (41 tests)
proposal/            the proposal, LaTeX source and PDF
```

In `code/cluster/`, `run_scgpt_bgu.sbatch` is the job that actually produced
the embeddings: it remaps the atlas's ENSEMBL IDs to gene symbols, without
which nothing matches scGPT's vocabulary. `run_scgpt.sbatch` is the generic
template it was derived from.

## Reproducing

```bash
python -m venv .venv && .venv/bin/pip install -r code/requirements.txt
.venv/bin/python code/experiments/p1_floor_vs_n.py
.venv/bin/python code/make_figures.py
.venv/bin/python -m pytest
```

The raw `.h5ad` datasets and the generated scGPT embeddings are not in the repo
(size). Both are regenerable: the atlas and SciPlex3 are public downloads,
`code/make_subset.py` cuts the 60,000-cell subset (seed 0, matching the job),
and `code/cluster/run_scgpt_bgu.sbatch` produces the embeddings from the
official whole-human scGPT checkpoint.

Two guards are deliberate: `code/make_figures.py` refuses to build from any
result whose provenance says `synthetic`, and the scGPT job aborts if fewer
than 1000 genes match the model vocabulary.
