# Design — scFID calibration proposal

Date: 2026-12-29
Course: Computational Oncology 2026–27, Team 3
Deliverable: 4–7 page research proposal + 6-minute flash talk. Preliminary
results earn bonus credit.

---

## 1. Intent and why

### The one-sentence thesis

**scFID was validated at one resolution and is deployed at another, and the
published corrections for its bias do not reach the resolution where it is
deployed.**

### Why this, and why it is not the thesis we started with

The handoff document framed this as "scFID has never been validated." That is
false and would be caught: C2S-Scale's Supplementary Figure 19 *is* a
validation. It shows scFID is significantly lower within cell types than
between them (t-test, P = 2.23e-4 for cell types, P = 2.60e-9 for Leiden
clusters) on the Domínguez Conde cross-tissue immune atlas.

What that validation establishes is that scFID has **discriminative power
between obviously different cell populations**. What it does not establish is
that scFID differences **between models** are interpretable. Those are
different claims, and the paper's conclusions rest on the second one.

The gap between them is measurable, and we measured it before writing these
aims (see §7, Preliminary finding 0). On the very dataset the authors used for
their validation:

| Grouping | Groups | Median cells/group | < 1025 cells |
|---|---|---|---|
| Cell type (their validation granularity) | 35 | 5,631 | 20% |
| **Cell type × tissue (deployment granularity)** | 483 | **43** | **87%** |
| Cell type × tissue × donor | 2,349 | 15 | 97% |

Their validation ran on groups of roughly 2,800 cells. Their application —
scFID computed per unique combination of condition labels, then averaged —
runs at a median of 43. That is a ~65× gap in sample size between the regime
where the metric was shown to work and the regime where it is used.

Why 1025 is the threshold in that table: Odunlami (arXiv:2612.19971, Dec 2026)
constructs an *exactly unbiased* estimator of the squared Wasserstein-2
distance between Gaussians, but it requires n, m >= 2d+1. At scGPT's d = 512
that is 1025 cells per group. **The exact correction is inapplicable to 87% of
realistic conditions.** This is the sharpest single fact in the proposal.

### Why it matters beyond one paper

scFID is load-bearing in C2S-Scale in two ways:

1. It scores the generative and perturbation results (Fig. 6C, 6D, 6E), and
   Figure 1A reports perturbation performance as exp(-scFID) in the headline
   model comparison.
2. It is the metric by which the GRPO reinforcement-learning stage is declared
   an improvement (Fig. 6D: scFID 0.0288 -> 0.0242).

The published gaps that carry conclusions are small. The GRPO improvement is a
gap of **0.0046**. The SciPlex3 gap between the 410M and 1B models is 0.043 vs
0.032, a gap of **0.011**. If the null floor at realistic per-condition cell
counts exceeds those gaps, the conclusions are not supported by the instrument
used to measure them.

Note the expected answer is **graded, not binary**. The large gaps are
probably safe: C2S-Scale 0.054 vs scGen 0.959 is roughly 20× any plausible
floor. The fine-grained comparisons are the ones at risk. A proposal that
predicts "the metric is broken" is less credible, and less useful, than one
that predicts "the metric has a resolution limit and here is where it falls."

A systematic error might be expected to cancel when two models are compared
against the same reference. It does not, because the bias depends on the
covariance of the distribution being evaluated and therefore differs between
models. That objection is the proposal's main vulnerability, it is answerable,
and answering it is RQ1b (§5, Aim 1). It must be raised and met inside the
document rather than left to a reviewer.

### Correction required to the existing draft

`proposal.tex` claims scFID forms part of the GRPO reward signal. **It does
not.** Section 4.7.9 of the paper: the Dong et al. reward is negative mean
squared error between generated and real cells in scGPT embedding space;
L1000 uses Kendall's tau; the QA task uses BioBERTScore. scFID is the
*evaluation* of the GRPO result, not the reward.

The real and defensible observation is narrower: the reward and the evaluation
metric are computed **in the same scGPT embedding space**, so the training
objective and its yardstick share an inductive bias. That is worth one neutral
sentence, not an accusation.

A second neutral observation: the "Dong et al." benchmark is CINEMA-OT (Dong,
…, van Dijk, *Nature Methods* 2023) — the same senior author as C2S-Scale.
State it once, without insinuation.

---

## 2. Goals, non-goals, anti-goals

### Goals

- Establish scFID's null floor on **real** single-cell embeddings as a
  function of sample size, embedding dimension, embedder, and dataset.
- Convert that floor into a **minimum resolvable difference (MRD)**: the
  smallest scFID gap that is interpretable at a given per-condition cell
  count, and compare it against published gaps.
- Determine whether model **rankings** are stable across embedders, and
  whether HistoFID-style floor normalisation stabilises them.
- Test whether scFID is **monotone in known biological severity**.
- Deliver a **reporting protocol** and working software others can apply.

### Non-goals

- No new laboratory experiments, no patient data collection. (Course rule.)
- Not retraining or reproducing C2S-Scale. We evaluate the metric, not the
  model.
- Not inventing a new metric from scratch. We calibrate an existing one and
  apply existing corrections.
- Not a general critique of foundation models. The scope is one metric.

### Anti-goals (what would make this a failure even if it ran)

- **Demonstrating only that "the plug-in FID estimator is biased at small n."**
  This is textbook, proven in the image domain, and provable on synthetic data
  without touching single-cell data at all. If that is the headline, the work
  is a correctness check wearing the costume of a result.
- **A floor measured in units that cannot be compared to anything published.**
  scFID values are scale-dependent on the embedding. A floor in PCA units next
  to a published gap in scGPT units is not a comparison. Mitigation in §5.
- **A result that changes nobody's practice.** If we cannot end with "report
  X alongside your scFID," the study was descriptive.

---

## 3. Constraints

### Hard

- **Compute: a cluster is available** (confirmed by Rotem, 2026-12-29). This
  changes the risk calculus materially: scGPT embedding moves from a
  timeboxed stretch (P5) to the **primary route**, which lets the floor be
  measured in C2S-Scale's own embedding space and compared directly against
  their published gaps. The dimensionless ratio (P3) remains worth computing
  on its own merits — it is HistoFID's contribution and makes results portable
  across embedders — but it is no longer load-bearing as a fallback.
- The local machine (Apple M1, 8 cores, 16 GB RAM, **15 GB free disk, 97%
  full**) remains the place where analysis and figures are built. Keep bulk
  data and embedding jobs on the cluster; the local disk cannot hold torch
  plus checkpoints plus SciPlex3.
- One year of hypothetical computational work; the proposal is written as such.
- Document 4–7 pages, talk 6 minutes (~7 slides).

### Data (verified 2026-12-29, not assumed)

| Dataset | Role | Status |
|---|---|---|
| Domínguez Conde 2022 immune atlas | Their own validation dataset; our null-floor substrate | **Downloaded.** 329,762 × 35,469, 35 cell types, 17 tissues, 12 donors, 3.04 GB |
| SciPlex3 (Srivatsan 2020) | Fig. 6E benchmark; dose-response severity axis | Available, scPerturb-harmonised, Zenodo rec. 10044268 v1.4, 2.46 GB. v1.4 specifically corrected errors in this file — use v1.4 |
| CINEMA-OT / "Dong et al." | Fig. 6C/6D benchmark | On Dryad (doi:10.5061/dryad.4xgxd25g1), `Integrated_.h5ad`, 1.54 GB. **Dryad 403s scripted downloads — needs a manual browser fetch** |
| PBMC 3k | Smoke test only | Available (falexwolf.de reachable) |

### Environment

- The machine had **no Python packages at all**. Python 3.15 is too new —
  h5py has no cp315 wheels and tries to compile against HDF5.
- Working environment is `.venv` on **Python 3.12.7**, with
  numpy/scipy/matplotlib/scanpy/anndata/h5py installed. Use `.venv/bin/python`.

### Literature constraints (all six arXiv IDs verified real via the arXiv API)

- **Chen & Li, arXiv:2610.07114** — tight Θ(d²/n) bias and Θ(d/n + d²/n²)
  variance for the plug-in estimator; RTD debiasing with provably optimal
  O(d/ε²) sample complexity. This is the theory our E1 slope confirms, and a
  correction we can apply.
- **Odunlami, arXiv:2612.19971** — exactly unbiased estimator, requires
  n, m >= 2d+1.
- **HistoFID, arXiv:2607.20584** (NeurIPS 2026) — the template. Across nine
  pathology encoders the within-cohort floor differs 15–31×; normalising each
  encoder's FD by its own floor cuts pooled across-encoder CV from 0.88 to
  0.40, beating per-dimension standardisation, trace normalisation and KID.
- **Bińkowski et al.** — no unbiased estimator of FID exists *in general*.
  Odunlami's result is for the Gaussian case specifically. Do not overstate.
- **Towards Principled Evaluation of Single-Cell Perturbation Prediction
  Models** (bioRxiv 2026.07.23.740433) — already warns that the empirical
  Fréchet estimator converges slowly in high dimensions with upward bias
  driven by cells per population. **Cite it; do not claim novelty it owns.**
  Our novelty is quantifying the floor, locating the resolution limit against
  published gaps, and testing the corrections — not noticing the problem.
- **Mejia et al., arXiv:2506.22641** (ICML 2025) — badly-calibrated
  perturbation metrics reward mode collapse. Supports the "metrics matter"
  framing.

---

## 4. Approaches considered

### A — Broad calibration survey

Map the bias surface over (n, d, embedder) across several datasets.

*Trades off:* safe and clearly executable, but it is measurement without a
decision. It produces a lookup table nobody consults. The Principled
Evaluation preprint already flags Fréchet bias in single-cell, so the
headline is not fully ours.

### B — Resolution limit (**chosen**)

One question: what is the smallest scFID difference interpretable at realistic
per-condition cell counts, and do the published gaps clear it? Establish the
floor, derive the MRD, compare against the actual reported gaps, then apply
the corrections and ask whether rankings survive.

*Trades off:* narrower, and it stakes a falsifiable claim that could come back
"the floor is small and everything is fine." That outcome is still publishable
(it is the independent validation C2S-Scale currently lacks) but it is a
weaker paper. Accepted, because the expected graded answer is informative
either way and because it gives the flash talk a single sentence.

### C — Metric bake-off

scFID vs MMD vs sliced Wasserstein vs energy distance on a graded panel.

*Trades off:* good science, but it is a different paper from the one we
presented, and it drifts from the assignment's "extend method X on question Y
with data Z." Rejected as a spine; **retained as Aim 3**, where it serves as a
control rather than the subject.

### Decision

**B as the spine, A folded in as Aim 2's embedder sweep, C retained as Aim 3.**
Chosen by Rotem (keep four aims). The four aims below are B's question
decomposed, not four separate studies.

---

## 5. The four aims

### Aim 1 — The null floor and the resolution limit (months 1–3)

Null construction: draw two disjoint samples of n cells from one real
population. Both are real, so the true Fréchet distance is **exactly zero**.
Anything reported is error.

Sweep n, embedding dimension d, embedder, and dataset. Report the floor, and
derive the **minimum resolvable difference**: the smallest gap between two
scFID values that exceeds the floor's sampling variability at a stated
confidence level.

Deliverables:
- Floor surface over (n, d_eff, embedder, dataset).
- An MRD table: for a given per-condition cell count, the smallest
  interpretable scFID difference.
- Direct comparison of the MRD against C2S-Scale's published gaps (0.0046 for
  GRPO, 0.011 for 410M vs 1B).

#### The cancellation objection — and why it becomes RQ1b rather than a weakness

*This is the strongest objection to the whole proposal and it must be met
head-on in the document, not left for a reviewer to raise.*

A sceptic says: the floor is a **systematic** error. If model A and model B
are both evaluated against the same real reference, at the same cell counts,
on the same conditions, then the floor inflates both scFID values by roughly
the same amount and **cancels in the difference**. A gap of 0.0046 sitting on
top of a floor of 0.5 could still be perfectly meaningful.

Two further points sharpen the objection. C2S-Scale **averages scFID across
conditions** (133 for Dong, ~108 for SciPlex3). Averaging shrinks the
*variance* of the floor by roughly sqrt(n_conditions) — about 11× for Dong —
while leaving the *bias* untouched. So a naive comparison of a
single-condition floor against an averaged published gap **overstates the
problem by an order of magnitude**, and would be caught.

The answer, and the reason this strengthens the proposal:

**The bias is not a constant. It depends on the covariance of the distribution
being evaluated**, i.e. on the generated distribution Σ_g, which differs by
construction between models. This is precisely HistoFID's empirical finding —
bias magnitude is model-dependent, which is why rankings invert. A term that
depends on what you are measuring does not cancel when you subtract.

So the quantity that matters is not the raw null floor but the **spread of the
floor across plausible generator covariances at fixed n**. That is what MRD
must be defined from.

**RQ1b (added): does the bias cancel in model-vs-model differences?** Hold n
and the reference fixed; vary the generator's covariance structure across a
realistic range (including the mode-collapsed case, where Σ_g is
systematically *under*-dispersed — the failure mode Mejia et al. show these
metrics reward); measure how much the floor moves. The MRD is the width of
that spread, not the height of the floor.

This also predicts a specific, checkable failure: a mode-collapsed generator
produces an under-dispersed Σ_g, which *reduces* the covariance term and can
make a worse model score *better*. If that reproduces, it is the single most
damaging finding available here, and it connects directly to Aim 3.

Consequence for the write-up: **do not** state "the floor exceeds the
published gap, therefore the result is unsupported." State "the floor's
model-dependent variation is X, the published gap is 0.0046, and here is
whether X exceeds it." The first is overreach; the second is the finding.

**Unit-matching requirement.** The comparison in the third bullet is only
valid in scGPT's embedding space. Two mitigations, in order:
1. *Primary (guaranteed):* report the floor as a **dimensionless ratio** —
   floor divided by the median between-cell-type scFID in the same embedding.
   This is HistoFID's normalisation and it is embedder-portable. The
   between-cell-type scale can be read off the paper's own Supp. Fig. 19D/19G
   confusion matrices for a scGPT-space anchor.
2. *Secondary (stretch):* compute the floor directly in scGPT space. See §6.

### Aim 2 — Embedder dependence, rank stability, and biological monotonicity (months 4–6)

Build a panel of generators of **graded, known quality**: real held-out data,
mildly corrupted, strongly corrupted, and cells from a released C2S-Scale
checkpoint if compute allows. Rank the panel under scFID using scGPT,
Geneformer, scVI and PCA in turn.

If rank order is not preserved across embedders, scFID reports the embedder's
inductive bias rather than biological fidelity. Then test whether HistoFID's
floor normalisation restores rank stability, as it did across nine pathology
encoders.

**Biological monotonicity via dose-response.** SciPlex3 contains a dose series
(10 nM, 100 nM, 1 µM, 10 µM) per compound. Dose gives a **ground-truth
monotone severity axis for free, with no corruption model needed**. A metric
that tracks biological severity must be monotone in dose. This is a cheap,
sharp validity test on data we already have, and it is the aim's strongest
component.

*Design call (mine, not optional):* cell counts differ by dose, and the floor
is a function of n, so an unmatched dose-response curve **confounds biological
severity with sample size** and is worthless. Subsample every dose to a common
n before computing scFID, and report that n. Run the same curve at two or
three values of n to show the conclusion is not an artefact of the choice.
Measure scFID from each dose to the vehicle control, all at matched n.

Note once, neutrally: scGPT is simultaneously the feature extractor for scFID
and a competing baseline in the original paper's comparisons.

### Aim 3 — The cost of the Gaussian assumption (months 7–8)

Quantify how far real cell embeddings are from Gaussian (multimodality,
dip test, cluster count), then compare scFID against distances that make no
parametric assumption — kernel MMD, sliced Wasserstein, energy distance — on
Aim 2's panel.

The paper reports MMD and Wasserstein **alongside** scFID in Figs. 6C and 6E.
Where the three agree, scFID's assumption is harmless. Where they disagree,
the disagreement localises the assumption's cost on real benchmark data. This
is a control we get from the paper's own reporting.

Deliverable: a statement of when the Gaussian shortcut is and is not safe.

### Aim 4 — Corrections and a reporting protocol (months 9–12)

Evaluate the available corrections on the panel:

- **RTD** (Chen & Li) — optimal O(d/ε²) sample complexity.
- **Order-k extrapolation / FID_∞** (Chong & Forsyth, generalised by Chen & Li).
- **Exact unbiased estimator** (Odunlami) — only where n >= 2d+1 permits.
- **Shrinkage covariance** (Ledoit–Wolf) for the d > n regime.
- **Dimension reduction guided by effective dimension.** This is our own
  methodological contribution. If the participation ratio of a 512-dimensional
  embedding is ~10, projecting to d' ≈ 32 makes n >= 2d'+1 = 65 satisfiable at
  realistic cell counts — bringing the *exact* correction into range for
  conditions where it was previously inapplicable. Test whether the projection
  preserves the biological signal it is meant to measure.

Deliverable: a concrete reporting protocol (report n per condition, effective
dimension, the floor, and the floor-normalised ratio) plus released software.

---

## 6. What we will actually run

Four aims are the hypothetical year. These are the preliminary results we
attempt now. Ordered by certainty.

| # | Experiment | Certainty | Note |
|---|---|---|---|
| P0 | Cells-per-condition audit of Conde 2022 | **Done** | §1 table. Already a result |
| P1 | Null floor vs n, real PCA embeddings, Conde atlas | High | Replaces the synthetic E1 |
| P2 | Null floor vs d, and effective dimension on real data | High | Replaces the synthetic E2 |
| P3 | Floor-normalised ratio (HistoFID-style) | High | Makes P1/P2 comparable across embedders |
| **P3b** | **Bias spread across generator covariances (RQ1b)** | **High** | **Cheap — no new data. Answers the cancellation objection. Do not skip** |
| P4 | Dose-response monotonicity, SciPlex3, PCA space, n-matched | Medium | Needs the 2.46 GB download + disk |
| P4b | Per-condition cell counts in SciPlex3 and CINEMA-OT | Medium | The audit of §1 repeated on the actual benchmarks. CINEMA-OT needs the manual download |
| P5 | Null floor in scGPT space; direct comparison to published gaps | **Primary (cluster)** | Promoted from stretch now that a cluster is available |

P3b is the highest value-per-minute item after P1, because it converts the
proposal's main vulnerability into a result. It needs no new data: take real
embeddings, construct generator covariances spanning over- and
under-dispersion, and measure how far the floor moves at fixed n.

P4b matters because §1's audit is on the *validation* dataset. The published
gaps we want to compare against come from SciPlex3 and CINEMA-OT, so the
per-condition counts that govern their floors are the ones in those files.
The SciPlex3 arithmetic from the paper (22,777 test cells over 9 drugs × 3
cell lines × 4 doses ≈ 211 cells per condition) is an estimate to be
**verified against the file**, not quoted as fact.

**The existing synthetic results must not be reported as findings.** The
committed numbers (3.095 at n=25, slope −0.998, effective dimension 10.6) come
from `data.py`'s synthetic fallback, which fired because the sandbox blocked
the scverse hosts. The slope agreement proves the *implementation* is correct —
keep it as a validation of the code — but the synthetic covariance was
constructed to have the structure the conclusion is about, so it cannot
evidence a claim about real embeddings. P1/P2 replace them.

### scGPT risk (P5)

Embedding 329k cells through scGPT on an M1 CPU is not feasible; subsampling
to ~20–50k is. The `scgpt` package has awkward pinned dependencies and
assumes CUDA/flash-attn in places. Budget **one timeboxed attempt**. If it
stalls, P3's dimensionless ratio carries the comparison and the proposal is
unharmed — this is exactly why P3 is designed as the primary route rather
than the fallback.

---

## 7. Preliminary finding 0 (already established)

The cells-per-condition audit in §1 is itself a result and is the proposal's
opening figure. It requires no modelling, no embedder, and no further compute,
and it establishes the gap between validation and deployment resolution on the
authors' own validation dataset.

For the flash talk this is the whole argument in one slide: *here is the
sample size at which the metric was shown to work, and here is the sample size
at which it is used.*

---

## 8. What is left to the builder

- Exact corruption model for Aim 2's graded panel (Gaussian noise in
  expression space, gene dropout, cell-type mixing). Pick one, justify it,
  keep it monotone.
- Confidence-level convention for the MRD (suggest 95% over repetitions).
- Number of repetitions per setting (30 was used; raise if variance demands).
- Whether to use `cell_type` (35) or `Manually_curated_celltype` (45) as the
  grouping for the Conde analyses. Report both if cheap.
- Figure restyling is free, but keep `figsize=(6.3, …)` so LaTeX embeds 1:1.

### Technical notes carried forward from the existing code (do not regress)

- `scfid.py` computes `Tr((S1 S2)^(1/2))` via eigenvalues of
  `S1^(1/2) S2 S1^(1/2)`, not `scipy.linalg.sqrtm` on the product. The
  symmetric route avoids spurious imaginary components. **Do not "simplify".**
- Negative eigenvalues are clipped to zero. For rank-deficient covariances
  this is doing real work — it is why the metric returns a number at all when
  d > n instead of failing loudly. **That silence is part of the finding** and
  should be stated explicitly in the write-up.
- `scfid_decomposed()` splits mean and covariance terms; the covariance term
  dominated the bias at every synthetic sample size. Re-check on real data.
- y = 0 cannot be drawn on a log axis. The "true value is zero" fact is an
  annotation, not an `axhline(0)`, which renders nothing silently.

---

## 9. Open question for Rotem

Not blocking the write-up, but it bounds how much of §6 we execute: **what is
the deadline for the document and the talk?** P1–P3 are a short session.
P4 adds a 2.46 GB download. P5 is the one that could consume a day and fail.
