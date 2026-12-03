"""Split-conformal prediction intervals.

Separate from the script that uses it so the guarantee can be tested directly:
an off-by-one in the quantile rank still produces plausible-looking coverage.
"""
from __future__ import annotations

import numpy as np


def conformal_quantile(residuals, alpha: float) -> float:
    """Half-width of a split-conformal interval at level ``1 - alpha``.

    The rank is ``ceil((n + 1) * (1 - alpha))`` over the calibration residuals.
    When that rank exceeds ``n`` the coverage guarantee is not attainable with so
    few calibration points, and ``inf`` is returned rather than the maximum
    residual -- an unbounded interval is the honest answer there.
    """
    r = np.asarray(residuals, dtype=float)
    if r.ndim != 1 or r.size == 0:
        raise ValueError("residuals must be a non-empty 1-D array")
    if not np.isfinite(r).all():
        raise ValueError("residuals contain non-finite values")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    n = r.size
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float("inf")
    return float(np.sort(r)[k - 1])


def one_per_group(groups, seed: int) -> np.ndarray:
    """Boolean mask keeping exactly one row per group, chosen at random but fixed.

    Coverage over all rows counts a near-duplicate cluster once per member; this
    gives the same statistic one vote per distinct skeleton.
    """
    g = np.asarray(groups)
    rng = np.random.default_rng(seed)
    keep = np.zeros(g.size, bool)
    seen: set = set()
    for i in rng.permutation(g.size):
        if g[i] not in seen:
            seen.add(g[i])
            keep[i] = True
    return keep
