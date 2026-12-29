# scFID Calibration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a tested library and experiment suite that measures scFID's null floor on real single-cell data, determines its resolution limit against C2S-Scale's published gaps, and produces the figures and text for a 4–7 page research proposal.

**Architecture:** A small package `scfid/` holding the metric, debiasing estimators, embedders, data access, and the corruption panel — each a focused module with its own tests. Experiment scripts in `experiments/` are thin drivers that import the package, write JSON to `results/`, and never contain analysis logic. Figures are built from saved JSON so they can be restyled without re-running anything.

**Tech Stack:** Python 3.12 (`.venv`), numpy, scipy, scanpy, anndata, h5py, matplotlib, pytest. scGPT + torch on the cluster only.

**Spec:** `docs/design/2026-12-29-scfid-proposal-design.md`

## Global Constraints

- **Python 3.12 via `.venv/bin/python`.** Python 3.15 has no h5py wheels and will try to compile against HDF5. Never invoke bare `python3`.
- **No silent synthetic data, ever.** The previously committed results were synthetic because a fallback fired unnoticed. Any function that cannot load the real dataset raises; it does not substitute. Synthetic generators live only in tests and in explicitly-named calls.
- **Every results JSON carries a `provenance` string** naming dataset, embedder, and embedding dimension, and every figure renders it.
- `trace_sqrt_product` uses eigenvalues of `S1^(1/2) S2 S1^(1/2)`, never `scipy.linalg.sqrtm` on the non-symmetric product.
- Negative eigenvalues are clipped to zero, **and rank deficiency is recorded and returned**, never silently swallowed.
- Figures use `figsize=(6.3, h)` so LaTeX embeds them 1:1.
- Exact unbiased estimator applies only where `n, m >= 2*d + 1`.
- Bulk data under `data/raw/`, which is git-ignored. Local disk has ~15 GB free; keep embedding jobs on the cluster.

## Review Focus

1. **Silent synthetic fallback** — a loader that cannot reach real data must raise, not generate. This already corrupted one round of results. Pinned in Task 3.
2. **Rank-deficient covariance** (`d >= n`) — scFID returns a finite number with no warning when the fitted Gaussian is unidentifiable. Must be flagged in the return value. Pinned in Task 1.
3. **Unequal sample sizes** between the two inputs — the floor depends on both `n` and `m`, so comparing scFID across conditions with different counts is invalid. Must be recorded. Pinned in Task 1.
4. **Degenerate features** — zero-variance columns, NaN or inf after subsetting or re-logging already-logged counts, produce silent garbage. Pinned in Task 3.
5. **Groups too small to split** — a condition with fewer than `2*n` cells cannot yield two disjoint null samples; must raise rather than sample with replacement. Pinned in Task 3.

---

### Task 1: Metric core

**Files:**
- Create: `code/scfid/__init__.py`, `code/scfid/metric.py`
- Test: `code/tests/test_metric.py`
- Reference (port from, then delete): `scfid-proposal/code/scfid.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `scfid(real: np.ndarray, generated: np.ndarray) -> float`; `scfid_detailed(real, generated) -> ScfidResult`; `trace_sqrt_product(sigma1, sigma2) -> float`; `gaussian_stats(x) -> tuple[np.ndarray, np.ndarray]`; dataclass `ScfidResult` with fields `value: float`, `mean_term: float`, `cov_term: float`, `n_real: int`, `n_generated: int`, `dim: int`, `rank_deficient: bool`, `effective_rank: int`.

- [ ] **Step 1: Write the failing tests**

```python
def test_identical_inputs_give_zero():
    x = np.random.default_rng(0).normal(size=(500, 10))
    assert scfid(x, x) == pytest.approx(0.0, abs=1e-8)

def test_matches_closed_form_for_diagonal_gaussians():
    # W2^2 between N(mu1, diag(v1)) and N(mu2, diag(v2)) is
    # ||mu1-mu2||^2 + sum((sqrt(v1)-sqrt(v2))**2)
    s1 = np.diag([4.0, 9.0]); s2 = np.diag([1.0, 16.0])
    mu1 = np.array([0.0, 0.0]); mu2 = np.array([3.0, 0.0])
    expected = 9.0 + (2 - 1) ** 2 + (3 - 4) ** 2
    assert frechet_gaussian(mu1, s1, mu2, s2) == pytest.approx(expected)

def test_symmetric_in_its_arguments():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(300, 8)); b = rng.normal(loc=0.5, size=(300, 8))
    assert scfid(a, b) == pytest.approx(scfid(b, a), rel=1e-9)

def test_flags_rank_deficiency_when_dim_exceeds_samples():
    rng = np.random.default_rng(2)
    a = rng.normal(size=(50, 200)); b = rng.normal(size=(50, 200))
    r = scfid_detailed(a, b)
    assert r.rank_deficient is True
    assert r.effective_rank <= 49
    assert np.isfinite(r.value)

def test_records_unequal_sample_sizes():
    rng = np.random.default_rng(3)
    r = scfid_detailed(rng.normal(size=(100, 5)), rng.normal(size=(250, 5)))
    assert (r.n_real, r.n_generated) == (100, 250)

def test_rejects_dimension_mismatch():
    with pytest.raises(ValueError, match="dimension"):
        scfid(np.zeros((10, 4)), np.zeros((10, 5)))

def test_rejects_too_few_cells_for_covariance():
    with pytest.raises(ValueError, match="at least 2"):
        scfid(np.zeros((1, 4)), np.zeros((10, 4)))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest code/tests/test_metric.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'scfid'`

- [ ] **Step 3: Implement the module**

Implement in `code/scfid/metric.py`: `gaussian_stats`, `trace_sqrt_product`, `frechet_gaussian(mu1, sigma1, mu2, sigma2) -> float`, `scfid`, `scfid_detailed`, and the `ScfidResult` dataclass. Port the symmetric-eigendecomposition approach from `scfid-proposal/code/scfid.py` unchanged. `effective_rank` is the count of eigenvalues of the pooled sample covariance above `max(eigenvalue) * d * finfo.eps`; `rank_deficient` is `effective_rank < dim`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest code/tests/test_metric.py -v`
Expected: PASS, 7 tests

- [ ] **Step 5: Commit**

```bash
git add code/scfid/ code/tests/test_metric.py
git commit -m "feat: scFID metric core with rank-deficiency reporting"
```

---

### Task 2: Debiasing estimators

**Files:**
- Create: `code/scfid/estimators.py`
- Test: `code/tests/test_estimators.py`

**Interfaces:**
- Consumes: `frechet_gaussian`, `gaussian_stats` from `scfid.metric`.
- Produces: `exact_unbiased_frechet(real, generated) -> float` (raises `InsufficientSamples` when `min(n, m) < 2*d + 1`); `extrapolated_frechet(real, generated, order: int = 1, n_points: int = 5, rng=None) -> float`; `shrinkage_stats(x, method: str = "ledoit_wolf") -> tuple[np.ndarray, np.ndarray]`; exception `InsufficientSamples`.

- [ ] **Step 1: Write the failing tests**

```python
def test_exact_unbiased_raises_below_two_d_plus_one():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(40, 20)); b = rng.normal(size=(40, 20))  # need 41
    with pytest.raises(InsufficientSamples, match="2d"):
        exact_unbiased_frechet(a, b)

def test_exact_unbiased_is_near_zero_in_expectation_on_null():
    # True distance is 0; mean over repeats must be far closer to 0 than plug-in
    rng = np.random.default_rng(1)
    d, n = 5, 200
    plug, exact = [], []
    for _ in range(100):
        a = rng.normal(size=(n, d)); b = rng.normal(size=(n, d))
        plug.append(scfid(a, b)); exact.append(exact_unbiased_frechet(a, b))
    assert abs(np.mean(exact)) < 0.1 * abs(np.mean(plug))

def test_extrapolation_reduces_null_bias_versus_plug_in():
    rng = np.random.default_rng(2)
    d, n = 10, 400
    plug, extr = [], []
    for _ in range(30):
        a = rng.normal(size=(n, d)); b = rng.normal(size=(n, d))
        plug.append(scfid(a, b))
        extr.append(extrapolated_frechet(a, b, order=1, rng=rng))
    assert abs(np.mean(extr)) < abs(np.mean(plug))

def test_shrinkage_returns_full_rank_covariance_when_dim_exceeds_samples():
    rng = np.random.default_rng(3)
    _, sigma = shrinkage_stats(rng.normal(size=(50, 200)))
    assert np.linalg.matrix_rank(sigma) == 200
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest code/tests/test_estimators.py -v`
Expected: FAIL, `ImportError`

- [ ] **Step 3: Implement the module**

`exact_unbiased_frechet` follows arXiv:2612.19971 for the squared W2 between Gaussians from finite samples of sizes `n, m >= 2d+1`. `extrapolated_frechet` implements the FID_inf / order-k extrapolation of Chong & Forsyth as generalised by arXiv:2610.07114: compute the plug-in estimate on several random subsample sizes, regress on `1/n`, and take the intercept. `shrinkage_stats` uses `sklearn.covariance.LedoitWolf`; add scikit-learn to requirements.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest code/tests/test_estimators.py -v`
Expected: PASS, 4 tests

- [ ] **Step 5: Commit**

```bash
git add code/scfid/estimators.py code/tests/test_estimators.py code/requirements.txt
git commit -m "feat: unbiased, extrapolated and shrinkage Frechet estimators"
```

---

### Task 3: Data access and null sampling

**Files:**
- Create: `code/scfid/data.py`
- Test: `code/tests/test_data.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `load_h5ad(path, backed=True) -> AnnData`; `condition_counts(adata, keys: list[str]) -> pd.Series`; `embed_pca(adata, n_dims=50, n_top_genes=2000, seed=0) -> np.ndarray`; `paired_null_samples(embedding, n, rng) -> tuple[np.ndarray, np.ndarray]`; `matched_subsample(embedding, labels, n, rng) -> dict[str, np.ndarray]`; `check_embedding(x) -> None`; exception `DataUnavailable`.

- [ ] **Step 1: Write the failing tests**

```python
def test_load_raises_rather_than_falling_back(tmp_path):
    with pytest.raises(DataUnavailable):
        load_h5ad(tmp_path / "nope.h5ad")

def test_paired_null_samples_are_disjoint():
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(1000, 5))
    a, b = paired_null_samples(emb, 300, rng)
    assert a.shape == b.shape == (300, 5)
    rows = {tuple(r) for r in a} & {tuple(r) for r in b}
    assert rows == set()

def test_paired_null_samples_raises_when_group_too_small():
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError, match="disjoint"):
        paired_null_samples(rng.normal(size=(100, 5)), 60, rng)

def test_matched_subsample_returns_equal_counts_per_label():
    rng = np.random.default_rng(2)
    emb = rng.normal(size=(600, 4))
    labels = np.array(["a"] * 400 + ["b"] * 150 + ["c"] * 50)
    out = matched_subsample(emb, labels, 50, rng)
    assert {k: v.shape[0] for k, v in out.items()} == {"a": 50, "b": 50, "c": 50}

def test_matched_subsample_drops_labels_below_n():
    rng = np.random.default_rng(3)
    emb = rng.normal(size=(120, 4))
    labels = np.array(["a"] * 100 + ["b"] * 20)
    assert set(matched_subsample(emb, labels, 50, rng)) == {"a"}

def test_check_embedding_rejects_nan_inf_and_zero_variance():
    for bad in (np.array([[1.0, np.nan]] * 10), np.array([[1.0, np.inf]] * 10),
                np.ones((10, 2))):
        with pytest.raises(ValueError):
            check_embedding(bad)

def test_condition_counts_groups_by_multiple_keys():
    obs = pd.DataFrame({"ct": ["a", "a", "b"], "tis": ["x", "y", "x"]})
    adata = ad.AnnData(np.zeros((3, 2)), obs=obs)
    assert condition_counts(adata, ["ct", "tis"]).to_dict() == {
        ("a", "x"): 1, ("a", "y"): 1, ("b", "x"): 1}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest code/tests/test_data.py -v`
Expected: FAIL, `ImportError`

- [ ] **Step 3: Implement the module**

`load_h5ad` raises `DataUnavailable` when the path is missing or unreadable — **there is no synthetic branch in this module at all**. `embed_pca` calls `check_embedding` on its output before returning. `matched_subsample` draws without replacement and silently drops labels with fewer than `n` cells, returning only those that qualify. `check_embedding` rejects non-finite values and any zero-variance column.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest code/tests/test_data.py -v`
Expected: PASS, 7 tests

- [ ] **Step 5: Commit**

```bash
git add code/scfid/data.py code/tests/test_data.py
git commit -m "feat: data access, null sampling, matched subsampling"
```

---

### Task 4: P0/P4b — condition-count audit

**Files:**
- Create: `code/experiments/p0_condition_counts.py`
- Test: `code/tests/test_experiments_smoke.py`
- Output: `code/results/p0_condition_counts.json`

**Interfaces:**
- Consumes: `load_h5ad`, `condition_counts` from `scfid.data`.
- Produces: `audit(adata, groupings: dict[str, list[str]], thresholds: list[int]) -> dict` — per grouping, `n_groups`, `median`, `mean`, `min`, `max`, and `frac_below` for each threshold.

- [ ] **Step 1: Write the failing test**

```python
def test_audit_reports_fraction_below_each_threshold():
    obs = pd.DataFrame({"ct": ["a"] * 10 + ["b"] * 1000})
    adata = ad.AnnData(np.zeros((1010, 2)), obs=obs)
    out = audit(adata, {"ct": ["ct"]}, thresholds=[100, 1025])
    assert out["ct"]["n_groups"] == 2
    assert out["ct"]["frac_below"]["100"] == pytest.approx(0.5)
    assert out["ct"]["frac_below"]["1025"] == pytest.approx(1.0)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest code/tests/test_experiments_smoke.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `audit` and the driver**

Thresholds default to `[100, 200, 400, 1025]`; 1025 is `2*512 + 1`, the scGPT-dimension bound from arXiv:2612.19971. The driver runs the Conde atlas with groupings `cell_type`, `Manually_curated_celltype`, `cell_type × tissue`, `cell_type × tissue × donor_id`, and writes JSON with provenance.

- [ ] **Step 4: Run the test, then the driver on real data**

Run: `.venv/bin/python -m pytest code/tests/test_experiments_smoke.py -v` → PASS
Run: `.venv/bin/python code/experiments/p0_condition_counts.py data/raw/conde2022_global.h5ad`
Expected: median 43 for `cell_type × tissue`, matching the spec's §1 table. **A mismatch means the grouping is wrong — stop and reconcile before continuing.**

- [ ] **Step 5: Commit**

```bash
git add code/experiments/p0_condition_counts.py code/tests/test_experiments_smoke.py code/results/p0_condition_counts.json
git commit -m "feat: condition-count audit reproducing the validation/deployment gap"
```

---

### Task 5: P1/P2 — null floor against sample size and dimension

**Files:**
- Create: `code/experiments/p1_floor_vs_n.py`, `code/experiments/p2_floor_vs_dim.py`
- Modify: `code/tests/test_experiments_smoke.py`
- Output: `code/results/p1_floor_vs_n.json`, `code/results/p2_floor_vs_dim.json`

**Interfaces:**
- Consumes: `scfid_detailed` (Task 1), `paired_null_samples`, `embed_pca`, `load_h5ad` (Task 3).
- Produces: `floor_curve(embedding, sample_sizes, n_reps, rng) -> list[dict]` with per-`n` `mean`, `std`, `mean_term`, `cov_term`, `frac_rank_deficient`; `effective_dimension(embedding) -> float` (participation ratio).

- [ ] **Step 1: Write the failing tests**

```python
def test_floor_curve_decreases_with_sample_size():
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(4000, 10))
    rows = floor_curve(emb, [50, 400], n_reps=10, rng=rng)
    assert rows[0]["mean"] > rows[1]["mean"]

def test_effective_dimension_is_dim_for_isotropic_data():
    rng = np.random.default_rng(1)
    assert effective_dimension(rng.normal(size=(20000, 8))) == pytest.approx(8, rel=0.1)

def test_effective_dimension_is_small_for_one_dominant_component():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(20000, 8)) * np.array([100.0] + [0.01] * 7)
    assert effective_dimension(x) < 1.5
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest code/tests/test_experiments_smoke.py -v`
Expected: FAIL

- [ ] **Step 3: Implement both drivers**

`p1` sweeps `n` at fixed `d=50` on the largest Conde cell type; `p2` sweeps `d` at fixed `n=200` and additionally reports `effective_dimension` and the fraction of repetitions flagged rank-deficient. Both fit a log-log slope and record it. Both write provenance naming the real dataset.

- [ ] **Step 4: Run tests, then both drivers**

Run: `.venv/bin/python -m pytest code/tests/test_experiments_smoke.py -v` → PASS
Run both drivers. Expected: a slope near `-1` in `p1`, confirming the Θ(d²/n) rate of arXiv:2610.07114 on real embeddings. **The reported `provenance` must name the Conde file, not "synthetic".**

- [ ] **Step 5: Commit**

```bash
git add code/experiments/p1_floor_vs_n.py code/experiments/p2_floor_vs_dim.py code/results/p1_floor_vs_n.json code/results/p2_floor_vs_dim.json code/tests/test_experiments_smoke.py
git commit -m "feat: null floor against sample size and dimension on real embeddings"
```

---

### Task 6: P3 — floor-normalised ratio

**Files:**
- Create: `code/experiments/p3_normalised_floor.py`
- Modify: `code/tests/test_experiments_smoke.py`
- Output: `code/results/p3_normalised_floor.json`

**Interfaces:**
- Consumes: `scfid` (Task 1), `matched_subsample`, `paired_null_samples` (Task 3).
- Produces: `within_floor(embedding, labels, n, n_reps, rng) -> dict` and `between_scale(embedding, labels, n, rng) -> dict`; `normalised_floor(embedding, labels, n, n_reps, rng) -> float`, the ratio of median within-group floor to median between-group scFID.

- [ ] **Step 1: Write the failing test**

```python
def test_normalised_floor_is_small_when_groups_are_well_separated():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(1000, 5))
    b = rng.normal(size=(1000, 5)) + 20.0
    emb = np.vstack([a, b])
    labels = np.array(["a"] * 1000 + ["b"] * 1000)
    assert normalised_floor(emb, labels, n=200, n_reps=10, rng=rng) < 0.05

def test_normalised_floor_approaches_one_when_groups_are_identical():
    rng = np.random.default_rng(1)
    emb = rng.normal(size=(2000, 5))
    labels = np.array(["a"] * 1000 + ["b"] * 1000)
    assert normalised_floor(emb, labels, n=200, n_reps=10, rng=rng) > 0.5
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest code/tests/test_experiments_smoke.py -v`
Expected: FAIL

- [ ] **Step 3: Implement the driver**

This reproduces C2S-Scale's Supp. Fig. 19 within/between comparison **with sample size held fixed by `matched_subsample`**, which their analysis did not control, and reports the ratio HistoFID recommends. Sweep `n` over `[50, 100, 200, 400, 1025]` to show how the within/between separation degrades as `n` falls.

- [ ] **Step 4: Run tests, then the driver**

Run: `.venv/bin/python -m pytest code/tests/test_experiments_smoke.py -v` → PASS
Run: `.venv/bin/python code/experiments/p3_normalised_floor.py data/raw/conde2022_global.h5ad`

- [ ] **Step 5: Commit**

```bash
git add code/experiments/p3_normalised_floor.py code/results/p3_normalised_floor.json code/tests/test_experiments_smoke.py
git commit -m "feat: floor-normalised ratio with sample size controlled"
```

---

### Task 7: Generator panel and P3b — bias spread

**Files:**
- Create: `code/scfid/panel.py`, `code/experiments/p3b_bias_spread.py`
- Test: `code/tests/test_panel.py`
- Output: `code/results/p3b_bias_spread.json`

**Interfaces:**
- Consumes: `scfid_detailed` (Task 1), `check_embedding` (Task 3).
- Produces: `corrupt(embedding, kind: str, severity: float, rng) -> np.ndarray` for `kind` in `{"noise", "dropout", "mix", "collapse"}`; `generator_panel(embedding, severities, rng) -> dict[str, np.ndarray]`; `bias_spread(reference, generators, n, n_reps, rng) -> dict` returning per-generator floor and the spread (max − min) across generators at fixed `n`.

- [ ] **Step 1: Write the failing tests**

```python
def test_collapse_reduces_total_variance():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1000, 6))
    out = corrupt(x, "collapse", severity=0.5, rng=rng)
    assert np.trace(np.cov(out, rowvar=False)) < np.trace(np.cov(x, rowvar=False))

def test_noise_increases_total_variance():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(1000, 6))
    out = corrupt(x, "noise", severity=0.5, rng=rng)
    assert np.trace(np.cov(out, rowvar=False)) > np.trace(np.cov(x, rowvar=False))

def test_scfid_increases_monotonically_with_severity():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(3000, 6))
    vals = [scfid(x[:1500], corrupt(x[1500:], "noise", s, rng))
            for s in (0.0, 0.25, 0.5, 1.0)]
    assert vals == sorted(vals)

def test_bias_spread_is_positive_across_differing_generators():
    rng = np.random.default_rng(3)
    ref = rng.normal(size=(2000, 6))
    gens = {"a": rng.normal(size=(2000, 6)),
            "b": rng.normal(size=(2000, 6)) * 0.4}
    assert bias_spread(ref, gens, n=200, n_reps=10, rng=rng)["spread"] > 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest code/tests/test_panel.py -v`
Expected: FAIL

- [ ] **Step 3: Implement the panel and driver**

`"collapse"` shrinks each cell toward the group mean by `severity` — the mode-collapse failure mode Mejia et al. (arXiv:2506.22641) show these metrics reward. The driver answers RQ1b: hold `n` and the reference fixed, vary the generator covariance across the panel, and report how far the floor moves. **Also report whether `"collapse"` ever scores *better* than a less-corrupted generator** — the spec names this as the most damaging available finding.

- [ ] **Step 4: Run tests, then the driver**

Run: `.venv/bin/python -m pytest code/tests/test_panel.py -v` → PASS
Run: `.venv/bin/python code/experiments/p3b_bias_spread.py data/raw/conde2022_global.h5ad`

- [ ] **Step 5: Commit**

```bash
git add code/scfid/panel.py code/experiments/p3b_bias_spread.py code/tests/test_panel.py code/results/p3b_bias_spread.json
git commit -m "feat: generator panel and model-dependent bias spread (RQ1b)"
```

---

### Task 8: P4 — dose-response monotonicity on SciPlex3

**Files:**
- Create: `code/experiments/p4_dose_response.py`
- Modify: `code/tests/test_experiments_smoke.py`
- Output: `code/results/p4_dose_response.json`

**Interfaces:**
- Consumes: `load_h5ad`, `embed_pca`, `matched_subsample` (Task 3), `scfid` (Task 1).
- Produces: `dose_curve(embedding, dose_labels, control_mask, n, n_reps, rng) -> list[dict]` — per dose, scFID to vehicle control at matched `n`; `spearman_monotonicity(curve) -> float`.

- [ ] **Step 1: Write the failing tests**

```python
def test_dose_curve_uses_equal_n_at_every_dose():
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(2000, 5))
    doses = np.array(["ctrl"] * 800 + ["d1"] * 700 + ["d2"] * 500)
    curve = dose_curve(emb, doses, doses == "ctrl", n=200, n_reps=5, rng=rng)
    assert {row["n"] for row in curve} == {200}

def test_monotonicity_is_one_for_increasing_separation():
    curve = [{"dose": "d1", "scfid": 0.1}, {"dose": "d2", "scfid": 0.5},
             {"dose": "d3", "scfid": 0.9}]
    assert spearman_monotonicity(curve) == pytest.approx(1.0)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest code/tests/test_experiments_smoke.py -v`
Expected: FAIL

- [ ] **Step 3: Download SciPlex3, then implement the driver**

Fetch `SrivatsanTrapnell2020_sciplex3.h5ad` (2.46 GB) from Zenodo record 10044268, **version 1.4 specifically** — v1.4 corrected errors in this file. Place under `data/raw/`. The driver computes scFID from each dose to vehicle control, per compound and cell line, at `n` fixed by `matched_subsample`, repeating at `n` in `[50, 100, 200]` to show the conclusion is not an artefact of the choice. It also runs the Task 4 `audit` on SciPlex3's condition structure (P4b), verifying the ~211 cells-per-condition estimate against the file rather than quoting it.

- [ ] **Step 4: Run tests, then the driver**

Run: `.venv/bin/python -m pytest code/tests/test_experiments_smoke.py -v` → PASS
Run: `.venv/bin/python code/experiments/p4_dose_response.py data/raw/SrivatsanTrapnell2020_sciplex3.h5ad`

- [ ] **Step 5: Commit**

```bash
git add code/experiments/p4_dose_response.py code/results/p4_dose_response.json code/tests/test_experiments_smoke.py
git commit -m "feat: n-matched dose-response monotonicity test on SciPlex3"
```

---

### Task 9: P5 — scGPT embeddings on the cluster

**Files:**
- Create: `code/scfid/embedders.py`, `code/experiments/p5_scgpt_floor.py`, `code/cluster/run_scgpt.sbatch`
- Modify: `code/tests/test_experiments_smoke.py`
- Output: `code/results/p5_scgpt_floor.json`

**Interfaces:**
- Consumes: `load_h5ad` (Task 3), `floor_curve` (Task 5), `normalised_floor` (Task 6).
- Produces: `embed_scgpt(adata, checkpoint: str, batch_size: int = 64, device: str = "cuda") -> np.ndarray` returning `(n_cells, 512)`; `embed_scvi(adata, n_latent: int = 30, seed: int = 0) -> np.ndarray`; `load_embedding(path) -> np.ndarray`.

- [ ] **Step 1: Write the failing test**

```python
def test_embedders_reject_wrong_output_shape(monkeypatch):
    # The contract downstream code relies on: (n_cells, 512) float, finite.
    monkeypatch.setattr("scfid.embedders._forward", lambda *a, **k: np.zeros((5, 7)))
    with pytest.raises(ValueError, match="512"):
        embed_scgpt(_tiny_adata(10), checkpoint="dummy", device="cpu")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest code/tests/test_experiments_smoke.py -v`
Expected: FAIL

- [ ] **Step 3: Implement the embedders and the cluster job**

`embed_scgpt` loads the whole-human checkpoint, runs cells in batches, validates the output is `(n, 512)` and finite via `check_embedding`, and writes a `.npy` plus a provenance sidecar. The sbatch script requests one GPU, embeds a subsample of the Conde atlas, and stages the `.npy` back. `embed_scvi` uses `scvi-tools`. The driver re-runs `floor_curve` and `normalised_floor` on the scGPT embedding, then **compares the resulting floor and bias spread directly against C2S-Scale's published gaps: 0.0046 (GRPO, Fig. 6D) and 0.011 (410M vs 1B on SciPlex3, Fig. 6E).**

- [ ] **Step 4: Run the test locally, then the job on the cluster**

Run: `.venv/bin/python -m pytest code/tests/test_experiments_smoke.py -v` → PASS
Submit the sbatch job; on return, run the driver against the staged `.npy`.

- [ ] **Step 5: Commit**

```bash
git add code/scfid/embedders.py code/experiments/p5_scgpt_floor.py code/cluster/run_scgpt.sbatch code/results/p5_scgpt_floor.json code/tests/test_experiments_smoke.py
git commit -m "feat: scGPT embeddings and floor measured in C2S-Scale's own space"
```

---

### Task 10: Figures and the proposal document

**Files:**
- Create: `code/make_figures.py`
- Rewrite: `scfid-proposal/proposal/proposal.tex` → `proposal/proposal.tex`
- Delete: `scfid-proposal/code/` (superseded), `scfid-proposal/code/results/*.json` (synthetic)
- Output: `code/figures/fig1_resolution_gap.pdf`, `fig2_floor.pdf`, `fig3_bias_spread.pdf`, `fig4_dose.pdf`

**Interfaces:**
- Consumes: every `code/results/*.json`.
- Produces: figure PDFs at `figsize=(6.3, h)`.

- [ ] **Step 1: Build the figures from saved JSON**

Figure 1 is the §1 resolution-gap table as a plot — validation granularity against deployment granularity — and is the flash talk's single slide. Figures 2–4 cover the floor curves, the RQ1b bias spread, and the dose-response. Every figure renders its provenance string. No `axhline(0)` on a log axis; "true value is zero" is an annotation.

- [ ] **Step 2: Verify no figure reports synthetic provenance**

Run: `.venv/bin/python -c "import json,glob; [print(f, json.load(open(f)).get('provenance')) for f in glob.glob('code/results/*.json')]"`
Expected: every line names a real dataset file. **Any line reading "synthetic" blocks the write-up.**

- [ ] **Step 3: Rewrite the proposal**

Carry over the structure of the existing `proposal.tex` and replace the content per the spec: the corrected framing (validated at one resolution, deployed at another), the four aims with RQ1b inside Aim 1, the preliminary results from `results/`. **Delete the claim that scFID feeds the GRPO reward** and the claim that scFID was never validated. Keep the inline `thebibliography`; add Chen & Li, Odunlami, Mejia et al., and the Principled Evaluation preprint.

- [ ] **Step 4: Build the document**

Run: `cd proposal && pdflatex proposal.tex && pdflatex proposal.tex`
Expected: clean build, 4–7 pages.

- [ ] **Step 5: Commit**

```bash
git add code/make_figures.py code/figures/ proposal/
git rm -r --cached scfid-proposal/code
git commit -m "feat: figures and rewritten proposal on real-data results"
```

---

## Self-Review Notes

- **Spec coverage:** Aim 1 → Tasks 4, 5, 6, 9. RQ1b → Task 7. Aim 2 embedder sweep → Task 9 (`embed_scgpt`, `embed_scvi`); Geneformer is left to the full study, as the spec scopes it to the hypothetical year. Aim 2 monotonicity → Task 8. Aim 3 (MMD, sliced Wasserstein comparison) is **not** implemented here — it belongs to the proposed year, not the preliminary results, and the spec lists no P-task for it. Aim 4 corrections → Task 2, applied in Task 9.
- **Review Focus coverage:** silent fallback → Task 3 Step 1; rank deficiency → Task 1 Step 1; unequal sample sizes → Task 1 Step 1; degenerate features → Task 3 Step 1; groups too small to split → Task 3 Step 1.
- **Naming consistency:** `scfid_detailed` (not `scfid_decomposed`, the old name) is used in Tasks 1, 5, 7. `check_embedding` is defined in Task 3 and consumed in Tasks 7 and 9. `audit` is defined in Task 4 and reused in Task 8.
- **Repo is not currently under git.** Task 1's commit assumes `git init` has run; do that first, with `data/raw/` and `.venv/` in `.gitignore`.
