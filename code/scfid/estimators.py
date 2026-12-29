"""Debiased estimators of the Gaussian squared Wasserstein-2 distance.

Three corrections, in increasing order of strength and of what they demand
from the sample:

* `shrinkage_stats` -- Ledoit-Wolf covariance, which makes the plug-in
  estimator computable (not unbiased) when d > n and the sample covariance
  is singular.
* `extrapolated_frechet` -- the FID_inf idea of Chong & Forsyth,
  generalised to arbitrary order by arXiv:2610.07114: evaluate the plug-in
  estimator at several subsample sizes and extrapolate to 1/n -> 0.
* `exact_unbiased_frechet` -- the exactly unbiased estimator of
  arXiv:2612.19971 (Odunlami), Algorithm 1.  Requires n, m >= 2d+1, which
  is precisely the constraint that makes it inapplicable to most
  single-cell conditions.  That is the finding, not an inconvenience.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cholesky, qr
from scipy.special import gammaln

from scfid.metric import gaussian_stats, scfid

__all__ = [
    "InsufficientSamples",
    "exact_unbiased_frechet",
    "extrapolated_frechet",
    "shrinkage_stats",
]


class InsufficientSamples(Exception):
    """Raised when a sample is too small for the estimator requested."""


def _helmert_contrasts(x: np.ndarray) -> np.ndarray:
    """Helmert contrasts of an (n, d) sample: (n-1, d), i.i.d. N(0, Sigma).

    xi_k = (X_1 + ... + X_k - k X_{k+1}) / sqrt(k (k+1)), k = 1..n-1.

    These remove the unknown mean while leaving the covariance untouched,
    which is what lets the estimator below be exactly unbiased.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    cumulative = np.cumsum(x[:-1], axis=0)  # (n-1, d); row k-1 is X_1+...+X_k
    k = np.arange(1, n, dtype=np.float64)[:, None]
    return (cumulative - k * x[1:]) / np.sqrt(k * (k + 1.0))


def _complex_sample_covariance(contrasts: np.ndarray, r: int) -> np.ndarray:
    """S = (1/r) sum_k z_k z_k^*, with z_k = (xi_{2k-1} + i xi_{2k}) / sqrt(2)."""
    pairs = contrasts[: 2 * r].reshape(r, 2, -1)
    z = (pairs[:, 0, :] + 1j * pairs[:, 1, :]) / np.sqrt(2.0)
    return (z.conj().T @ z) / r


def _haar_unitary(d: int, rng: np.random.Generator) -> np.ndarray:
    """A Haar-distributed element of U(d)."""
    z = (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) / np.sqrt(2.0)
    q, r = qr(z)
    phases = np.diagonal(r).copy()
    phases /= np.abs(phases)
    return q * phases  # scales columns, preserving Haar measure


def _coefficients(d: int, p: int, q: int) -> tuple[np.ndarray, np.ndarray]:
    """c_j and a_j of Definition 4.5, computed through log-gamma.

    Direct Gamma evaluation overflows well before the sample sizes we care
    about; the ratios are finite throughout.
    """
    j = np.arange(1, d + 1, dtype=np.float64)
    log_c = (
        gammaln(j - 0.5)
        + gammaln(d - j + 1.5)
        - gammaln(0.5)
        - gammaln(j)
        - gammaln(1.5)
        - gammaln(d - j + 1.0)
    )
    c = np.exp(log_c)

    def gamma_r(r: int) -> np.ndarray:
        return np.exp(gammaln(r - j + 1.5) - gammaln(r - j + 1.0)) / np.sqrt(r)

    a = 1.0 / (gamma_r(p) * gamma_r(q))
    return c, a


def _unbiased_trace_sqrt(
    s1: np.ndarray,
    s2: np.ndarray,
    p: int,
    q: int,
    rng: np.random.Generator,
    n_rotations: int,
) -> float:
    """Unbiased estimator of T = tr(sqrt(Sigma1 Sigma2)), Definition 4.7."""
    d = s1.shape[0]
    lower = cholesky(s2, lower=True)
    h = lower.conj().T @ s1 @ lower
    h = 0.5 * (h + h.conj().T)
    eigenvalues = np.clip(np.linalg.eigvalsh(h), 0.0, None)
    trace_h_sqrt = float(np.sqrt(eigenvalues).sum())

    c, a = _coefficients(d, p, q)
    root = np.sqrt(eigenvalues)

    # Averaging over independent rotations preserves unbiasedness and cuts
    # the variance the rotation itself contributes (Remark 4.8).
    corrections = []
    for _ in range(n_rotations):
        unitary = _haar_unitary(d, rng)
        _, r_factor = qr(root[:, None] * unitary)
        ell = np.abs(np.diagonal(r_factor))
        corrections.append(float((c * (a - 1.0) * ell).sum()))

    return trace_h_sqrt + float(np.mean(corrections))


def exact_unbiased_frechet(
    real: np.ndarray,
    generated: np.ndarray,
    *,
    rng: np.random.Generator | None = None,
    n_rotations: int = 1,
) -> float:
    """Exactly unbiased estimator of the squared W2 between two Gaussians.

    Implements Algorithm 1 of arXiv:2612.19971.  Requires both samples to
    hold at least 2d+1 points; raises `InsufficientSamples` otherwise.
    """
    real = np.asarray(real, dtype=np.float64)
    generated = np.asarray(generated, dtype=np.float64)
    n, d = real.shape
    m, d2 = generated.shape
    if d != d2:
        raise ValueError(f"embedding dimension mismatch: {d} vs {d2}")

    needed = 2 * d + 1
    if n < needed or m < needed:
        raise InsufficientSamples(
            f"exact unbiased estimation needs n, m >= 2d+1 = {needed} "
            f"at d={d}; got n={n}, m={m}"
        )

    rng = np.random.default_rng() if rng is None else rng
    p = (n - 1) // 2
    q = (m - 1) // 2

    s1 = _complex_sample_covariance(_helmert_contrasts(real), p)
    s2 = _complex_sample_covariance(_helmert_contrasts(generated), q)
    trace_term = _unbiased_trace_sqrt(s1, s2, p, q, rng, n_rotations)

    mu_r, sigma_r = gaussian_stats(real)
    mu_g, sigma_g = gaussian_stats(generated)
    diff = mu_r - mu_g

    return float(
        diff @ diff
        + (1.0 - 1.0 / n) * np.trace(sigma_r)
        + (1.0 - 1.0 / m) * np.trace(sigma_g)
        - 2.0 * trace_term
    )


def extrapolated_frechet(
    real: np.ndarray,
    generated: np.ndarray,
    order: int = 1,
    n_points: int = 5,
    n_draws: int = 3,
    rng: np.random.Generator | None = None,
) -> float:
    """Plug-in estimates at several subsample sizes, extrapolated to 1/n -> 0.

    Order 1 is the FID_inf of Chong & Forsyth; higher orders are the
    extrapolation family of arXiv:2610.07114, whose order-k residual bias
    is Theta(d^(k+2) / n^(k+1)).
    """
    real = np.asarray(real, dtype=np.float64)
    generated = np.asarray(generated, dtype=np.float64)
    rng = np.random.default_rng() if rng is None else rng
    d = real.shape[1]

    largest = min(real.shape[0], generated.shape[0])
    smallest = max(d + 2, largest // 4)
    if smallest >= largest:
        raise InsufficientSamples(
            f"need a usable range of subsample sizes at d={d}; "
            f"got {smallest}..{largest}"
        )

    sizes = np.unique(
        np.linspace(smallest, largest, n_points, dtype=int)
    ).astype(float)
    values = []
    for size in sizes:
        draws = []
        for _ in range(n_draws):
            a = real[rng.choice(real.shape[0], int(size), replace=False)]
            b = generated[rng.choice(generated.shape[0], int(size), replace=False)]
            draws.append(scfid(a, b))
        values.append(float(np.mean(draws)))

    coefficients = np.polyfit(1.0 / sizes, values, order)
    return float(coefficients[-1])  # the intercept: the 1/n -> 0 limit


def shrinkage_stats(
    x: np.ndarray, method: str = "ledoit_wolf"
) -> tuple[np.ndarray, np.ndarray]:
    """Sample mean and a well-conditioned covariance estimate.

    Unlike the plain sample covariance, this is full rank when d > n, so the
    fitted Gaussian is at least non-degenerate.  It is not unbiased for the
    Frechet distance; it only removes the singularity.
    """
    from sklearn.covariance import LedoitWolf, OAS

    x = np.asarray(x, dtype=np.float64)
    if method == "ledoit_wolf":
        estimator = LedoitWolf(assume_centered=False)
    elif method == "oas":
        estimator = OAS(assume_centered=False)
    else:
        raise ValueError(f"unknown shrinkage method: {method!r}")
    estimator.fit(x)
    return x.mean(axis=0), np.asarray(estimator.covariance_, dtype=np.float64)
