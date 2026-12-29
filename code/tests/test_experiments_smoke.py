"""Tests for the analysis functions the experiment drivers call."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from experiments.p0_condition_counts import audit


def test_audit_reports_fraction_below_each_threshold():
    obs = pd.DataFrame({"ct": ["a"] * 10 + ["b"] * 1000})
    adata = ad.AnnData(np.zeros((1010, 2), dtype=np.float32), obs=obs)
    out = audit(adata, {"ct": ["ct"]}, thresholds=[100, 1025])
    assert out["ct"]["n_groups"] == 2
    assert out["ct"]["frac_below"]["100"] == pytest.approx(0.5)
    assert out["ct"]["frac_below"]["1025"] == pytest.approx(1.0)


from experiments.p1_floor_vs_n import effective_dimension, floor_curve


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


from experiments.p3_normalised_floor import normalised_floor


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


def test_between_scale_uses_same_n_for_every_group():
    from experiments.p3_normalised_floor import between_scale

    rng = np.random.default_rng(4)
    emb = rng.normal(size=(900, 4))
    labels = np.array(["a"] * 400 + ["b"] * 300 + ["c"] * 200)
    out = between_scale(emb, labels, n=150, rng=rng)
    # 3 groups all qualify at n=150 -> 3 pairwise comparisons
    assert out["n_groups"] == 3
    assert out["n_comparisons"] == 3
    assert out["n"] == 150


from experiments.p4_dose_response import dose_curve, spearman_monotonicity


def test_dose_curve_uses_equal_n_at_every_dose():
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(2000, 5))
    doses = np.array(["ctrl"] * 800 + ["d1"] * 700 + ["d2"] * 500)
    curve = dose_curve(emb, doses, doses == "ctrl", n=200, n_reps=5, rng=rng)
    assert {row["n"] for row in curve} == {200}


def test_monotonicity_is_one_for_increasing_separation():
    curve = [
        {"dose": "d1", "scfid": 0.1},
        {"dose": "d2", "scfid": 0.5},
        {"dose": "d3", "scfid": 0.9},
    ]
    assert spearman_monotonicity(curve) == pytest.approx(1.0)


def test_embed_scgpt_rejects_wrong_output_shape(monkeypatch):
    # The contract downstream code relies on: (n_cells, 512), finite.
    import scfid.embedders as emb

    monkeypatch.setattr(emb, "_forward", lambda *a, **k: np.zeros((5, 7)))
    with pytest.raises(ValueError, match="512"):
        emb.embed_scgpt(_tiny_adata(5), checkpoint="dummy", device="cpu")


def _tiny_adata(n):
    import anndata as ad

    rng = np.random.default_rng(0)
    return ad.AnnData(
        rng.random((n, 20), dtype=np.float32),
        var=pd.DataFrame(index=[f"G{i}" for i in range(20)]),
    )


def test_null_panel_draws_only_from_the_pool_it_is_given():
    """Null generators must not share cells with the reference.

    If they do, their scFID is biased toward zero for a reason that has
    nothing to do with the estimator, and the spread across them -- which
    the proposal reports as the minimum resolvable difference -- is wrong.
    """
    from experiments.p3b_bias_spread import null_panel

    rng = np.random.default_rng(0)
    pool = rng.normal(size=(400, 4))
    panel = null_panel(pool, rng)
    pool_rows = {tuple(r) for r in pool}
    for name, generated in panel.items():
        assert {tuple(r) for r in generated} <= pool_rows, f"{name} escaped the pool"


def test_build_panel_rejects_a_pool_overlapping_the_reference():
    """The guard that makes the overlap mistake impossible to make."""
    from experiments.p3b_bias_spread import build_panel

    rng = np.random.default_rng(1)
    everything = rng.normal(size=(400, 4))
    reference = everything[:200]
    overlapping_pool = everything[100:300]  # shares 100 cells with reference
    with pytest.raises(ValueError, match="disjoint"):
        build_panel(reference, overlapping_pool, severities=[0.5], rng=rng)


def test_build_panel_accepts_disjoint_halves_and_includes_nulls():
    from experiments.p3b_bias_spread import build_panel

    rng = np.random.default_rng(2)
    everything = rng.normal(size=(400, 4))
    panel = build_panel(
        everything[:200], everything[200:], severities=[0.5], rng=rng
    )
    assert any(name.startswith("null_") for name in panel)
    assert any(name.startswith("collapse_") for name in panel)


def test_is_control_never_treats_a_missing_label_as_control():
    """A cell with no dose recorded is not a vehicle control.

    SciPlex3 has 36,522 cells (4.6%) with no perturbation, dose or cell
    line. Coercing those to the string "nan" and matching it as a control
    silently contaminates the reference population that every dose is
    compared against.
    """
    from experiments.p4_dose_response import _is_control

    assert _is_control(0.0) is True
    assert _is_control("vehicle") is True
    assert _is_control(float("nan")) is False
    assert _is_control("nan") is False
    assert _is_control(None) is False


def test_drop_unlabelled_removes_rows_with_any_missing_label():
    import anndata as ad
    import pandas as pd

    from experiments.p4_dose_response import drop_unlabelled

    obs = pd.DataFrame(
        {
            "perturbation": ["A", "B", None, "D"],
            "dose_value": [1.0, 2.0, 3.0, None],
            "cell_line": ["X", "Y", "Z", "W"],
        }
    )
    adata = ad.AnnData(X=np.zeros((4, 3), dtype=np.float32), obs=obs)
    kept = drop_unlabelled(adata, ["perturbation", "dose_value", "cell_line"])
    assert kept.n_obs == 2
    assert list(kept.obs["perturbation"]) == ["A", "B"]
