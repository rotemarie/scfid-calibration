"""scFID: single-cell Frechet Inception Distance.

Reimplementation of the metric introduced in C2S-Scale (Rizvi et al.,
bioRxiv 2025.04.14.648850), section 4.8.

Given embeddings of two sets of cells, the metric fits a multivariate
Gaussian to each and returns the squared Frechet (Wasserstein-2) distance
between those two Gaussians:

    d^2 = ||mu_r - mu_g||^2 + Tr(Sigma_r + Sigma_g - 2 (Sigma_r Sigma_g)^(1/2))

This is the Frechet Inception Distance of Heusel et al. (2017) with a
single-cell embedding model substituted for Inception-v3.  C2S-Scale uses
scGPT as the embedder; this module is agnostic to where the embeddings
come from.

The estimator below is the standard "plug-in" estimator: sample mean and
sample covariance substituted for the true parameters.  That estimator is
biased for finite samples -- Theta(d^2 / n), tightly (arXiv:2610.07114) --
which is the subject of the study this code supports.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "ScfidResult",
    "frechet_gaussian",
    "gaussian_stats",
    "numerical_rank",
    "scfid",
    "scfid_detailed",
    "trace_sqrt_product",
]


@dataclass(frozen=True)
class ScfidResult:
    """A scFID value together with the diagnostics needed to interpret it.

    `rank_deficient` and `effective_rank` exist because the plug-in
    estimator returns a finite number even when the fitted Gaussian is not
    identifiable from the sample.  That silence is a property of the metric
    worth reporting, not hiding.
    """

    value: float
    mean_term: float
    cov_term: float
    n_real: int
    n_generated: int
    dim: int
    rank_deficient: bool
    effective_rank: int


def gaussian_stats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sample mean and sample covariance of an (n_cells, n_dims) matrix.

    Uses the unbiased (n-1) covariance normalisation, matching numpy's
    default.  Note that an unbiased covariance estimate does NOT give an
    unbiased Frechet distance estimate -- the nonlinearity of the matrix
    square root is what introduces the bias we are measuring.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"expected a 2-D array, got shape {x.shape}")
    if x.shape[0] < 2:
        raise ValueError("need at least 2 cells to estimate a covariance")
    return x.mean(axis=0), np.cov(x, rowvar=False)


def numerical_rank(sigma: np.ndarray) -> int:
    """Number of eigenvalues of a symmetric matrix above the usual tolerance."""
    sigma = np.asarray(sigma, dtype=np.float64)
    sigma = np.atleast_2d(sigma)
    evals = np.linalg.eigvalsh(0.5 * (sigma + sigma.T))
    if evals.size == 0:
        return 0
    tol = max(abs(float(evals.max())), 0.0) * sigma.shape[0] * np.finfo(np.float64).eps
    return int((evals > tol).sum())


def trace_sqrt_product(sigma1: np.ndarray, sigma2: np.ndarray) -> float:
    """Tr((sigma1 @ sigma2)^(1/2)) for symmetric positive semi-definite inputs.

    Computed via the eigenvalues of sigma1^(1/2) sigma2 sigma1^(1/2), which is
    symmetric PSD and therefore has real non-negative eigenvalues.  This is
    both faster and more numerically stable than calling scipy.linalg.sqrtm
    on the (non-symmetric) product sigma1 @ sigma2, which can return small
    imaginary components that then have to be discarded by hand.

    Do not "simplify" this back to sqrtm.
    """
    sigma1 = np.atleast_2d(np.asarray(sigma1, dtype=np.float64))
    sigma2 = np.atleast_2d(np.asarray(sigma2, dtype=np.float64))

    # Symmetrise to kill any asymmetry from floating-point accumulation.
    sigma1 = 0.5 * (sigma1 + sigma1.T)
    sigma2 = 0.5 * (sigma2 + sigma2.T)

    evals, evecs = np.linalg.eigh(sigma1)
    evals = np.clip(evals, 0.0, None)  # drop tiny negative eigenvalues
    sigma1_half = (evecs * np.sqrt(evals)) @ evecs.T

    middle = sigma1_half @ sigma2 @ sigma1_half
    middle = 0.5 * (middle + middle.T)

    middle_evals = np.linalg.eigvalsh(middle)
    middle_evals = np.clip(middle_evals, 0.0, None)
    return float(np.sqrt(middle_evals).sum())


def frechet_gaussian(
    mu1: np.ndarray,
    sigma1: np.ndarray,
    mu2: np.ndarray,
    sigma2: np.ndarray,
) -> float:
    """Squared Frechet (Wasserstein-2) distance between two Gaussians."""
    mu1 = np.asarray(mu1, dtype=np.float64).ravel()
    mu2 = np.asarray(mu2, dtype=np.float64).ravel()
    if mu1.shape != mu2.shape:
        raise ValueError(
            f"embedding dimension mismatch: {mu1.shape[0]} vs {mu2.shape[0]}"
        )
    diff = mu1 - mu2
    mean_term = float(diff @ diff)
    sigma1 = np.atleast_2d(np.asarray(sigma1, dtype=np.float64))
    sigma2 = np.atleast_2d(np.asarray(sigma2, dtype=np.float64))
    cov_term = float(
        np.trace(sigma1)
        + np.trace(sigma2)
        - 2.0 * trace_sqrt_product(sigma1, sigma2)
    )
    return mean_term + cov_term


def scfid_detailed(real: np.ndarray, generated: np.ndarray) -> ScfidResult:
    """scFID with the diagnostics needed to decide whether to trust it.

    `effective_rank` is the smaller of the two samples' covariance ranks:
    the Frechet distance depends on both covariances, so identifiability is
    governed by the worse of the two.
    """
    mu_r, sigma_r = gaussian_stats(real)
    mu_g, sigma_g = gaussian_stats(generated)

    if mu_r.shape != mu_g.shape:
        raise ValueError(
            f"embedding dimension mismatch: {mu_r.shape[0]} vs {mu_g.shape[0]}"
        )

    diff = mu_r - mu_g
    mean_term = float(diff @ diff)
    sigma_r2 = np.atleast_2d(sigma_r)
    sigma_g2 = np.atleast_2d(sigma_g)
    cov_term = float(
        np.trace(sigma_r2)
        + np.trace(sigma_g2)
        - 2.0 * trace_sqrt_product(sigma_r2, sigma_g2)
    )

    dim = int(mu_r.shape[0])
    effective_rank = min(numerical_rank(sigma_r2), numerical_rank(sigma_g2))

    return ScfidResult(
        value=mean_term + cov_term,
        mean_term=mean_term,
        cov_term=cov_term,
        n_real=int(np.asarray(real).shape[0]),
        n_generated=int(np.asarray(generated).shape[0]),
        dim=dim,
        rank_deficient=effective_rank < dim,
        effective_rank=effective_rank,
    )


def scfid(real: np.ndarray, generated: np.ndarray) -> float:
    """Squared Frechet distance between Gaussians fitted to two cell sets.

    Zero iff the two fitted Gaussians coincide.  Note the value is NOT zero
    for two finite samples drawn from the same distribution -- that gap is
    the estimator's bias, and measuring it is the point of this project.
    """
    return scfid_detailed(real, generated).value
