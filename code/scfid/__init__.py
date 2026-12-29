"""scFID calibration: measuring whether a Frechet-distance metric for
single-cell generative models reports the right answer when the right
answer is known.
"""

from scfid.metric import (
    ScfidResult,
    frechet_gaussian,
    gaussian_stats,
    numerical_rank,
    scfid,
    scfid_detailed,
    trace_sqrt_product,
)

__all__ = [
    "ScfidResult",
    "frechet_gaussian",
    "gaussian_stats",
    "numerical_rank",
    "scfid",
    "scfid_detailed",
    "trace_sqrt_product",
]
