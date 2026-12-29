"""A panel of generators with graded, known quality.

Evaluating a metric needs things to evaluate whose relative quality is
known in advance.  Running a generative model gives you outputs of unknown
quality, which is the thing under test; corrupting real data gives you
outputs whose quality is known by construction.

Four corruptions, each monotone in `severity`:

* `noise`     -- additive isotropic noise. Over-disperses.
* `dropout`   -- zeroes a fraction of entries, as technical dropout does.
* `mix`       -- replaces a fraction of cells with a shuffled copy, which
                 destroys the dependence between dimensions while leaving
                 each marginal intact.
* `collapse`  -- shrinks every cell toward the sample mean. **Under**-disperses.

`collapse` is the important one.  Mode collapse is the failure these
metrics are known to reward (Mejia et al., arXiv:2506.22641), and it moves
the covariance term in the opposite direction from every other corruption.
A metric whose bias depends on the generator's covariance can therefore
score a collapsed generator *better* than a mildly noisy one, even though
the collapsed generator is worse.
"""

from __future__ import annotations

import numpy as np

from scfid.data import check_embedding
from scfid.metric import scfid_detailed

__all__ = ["bias_spread", "corrupt", "generator_panel"]

KINDS = ("noise", "dropout", "mix", "collapse")


def corrupt(
    embedding: np.ndarray,
    kind: str,
    severity: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Degrade an embedding in a named way, monotonically in `severity`."""
    if kind not in KINDS:
        raise ValueError(f"unknown corruption kind: {kind!r}; expected one of {KINDS}")
    if severity < 0:
        raise ValueError("severity must be non-negative")

    x = np.array(embedding, dtype=np.float64, copy=True)
    if severity == 0:
        return x

    scale = x.std(axis=0, keepdims=True)

    if kind == "noise":
        return x + severity * scale * rng.normal(size=x.shape)

    if kind == "dropout":
        mask = rng.random(x.shape) < min(severity, 1.0)
        x[mask] = 0.0
        return x

    if kind == "mix":
        n = x.shape[0]
        count = int(round(min(severity, 1.0) * n))
        if count == 0:
            return x
        idx = rng.choice(n, size=count, replace=False)
        shuffled = x[idx].copy()
        # Shuffle each column independently: marginals survive, joint structure
        # does not.
        for j in range(shuffled.shape[1]):
            rng.shuffle(shuffled[:, j])
        x[idx] = shuffled
        return x

    # collapse: shrink toward the mean, reducing total variance
    centre = x.mean(axis=0, keepdims=True)
    factor = max(0.0, 1.0 - min(severity, 1.0))
    return centre + factor * (x - centre)


def generator_panel(
    embedding: np.ndarray,
    severities: list[float],
    rng: np.random.Generator,
    kinds: tuple[str, ...] = KINDS,
) -> dict:
    """Named generators of graded quality, including an uncorrupted member."""
    panel = {"real": np.array(embedding, dtype=np.float64, copy=True)}
    for kind in kinds:
        for severity in severities:
            panel[f"{kind}_{severity:g}"] = corrupt(embedding, kind, severity, rng)
    return panel


def bias_spread(
    reference: np.ndarray,
    generators: dict,
    n: int,
    n_reps: int,
    rng: np.random.Generator,
) -> dict:
    """How far does the estimator's floor move across generators at fixed n?

    This answers the objection that the floor, being systematic, cancels
    when two models are compared against the same reference.  It does not
    cancel, because the bias depends on the covariance of the thing being
    evaluated.  What matters for deciding whether a published gap is
    interpretable is therefore not the height of the floor but the *spread*
    of the floor across plausible generators -- which is what this returns.

    Each generator is scored against a disjoint half of the reference, so
    no cell appears on both sides and the comparison is like-for-like.
    """
    reference = np.asarray(reference, dtype=np.float64)
    if 2 * n > reference.shape[0]:
        raise ValueError(
            f"need {2 * n} reference cells for disjoint halves, "
            f"have {reference.shape[0]}"
        )

    per_generator = {}
    for name, generated in generators.items():
        generated = np.asarray(generated, dtype=np.float64)
        if generated.shape[0] < n:
            continue
        values, deficient = [], 0
        for _ in range(n_reps):
            ref_idx = rng.choice(reference.shape[0], size=n, replace=False)
            gen_idx = rng.choice(generated.shape[0], size=n, replace=False)
            result = scfid_detailed(reference[ref_idx], generated[gen_idx])
            values.append(result.value)
            deficient += int(result.rank_deficient)
        per_generator[name] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)),
            "frac_rank_deficient": deficient / n_reps,
        }

    means = np.array([row["mean"] for row in per_generator.values()])
    return {
        "n": int(n),
        "per_generator": per_generator,
        "spread": float(means.max() - means.min()),
        "min": float(means.min()),
        "max": float(means.max()),
    }
