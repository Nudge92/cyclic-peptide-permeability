"""Scoring and group bootstrap. Nothing here fits a model.

Two decisions worth stating, both from earlier projects where getting them wrong
produced a confident wrong answer:

* **Resample groups, not rows.** The cohort holds 2.5 stereoisomers per
  connectivity skeleton, so a row bootstrap treats near-copies as independent
  evidence and returns an interval that is too narrow.
* **Seed spread is not a confidence interval.** Three model seeds on a *fixed*
  split tell you how stable the fit is, not how the score would move on other
  molecules. Both are reported, separately, and they answer different questions.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy import stats


def mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(y - p)))


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - p) ** 2)))


def r2(y: np.ndarray, p: np.ndarray) -> float:
    """1 - SS_res/SS_tot against the *test* mean.

    On a publication holdout this can be very negative, and that is informative,
    not a bug: it means the model does worse than knowing the held-out paper's own
    mean, which a structural model has no way to know.
    """
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot == 0.0:
        return float("nan")
    return float(1.0 - np.sum((y - p) ** 2) / ss_tot)


def spearman(y: np.ndarray, p: np.ndarray) -> float:
    if len(np.unique(p)) < 2 or len(np.unique(y)) < 2:
        return float("nan")  # a constant prediction has no rank information
    return float(stats.spearmanr(y, p).statistic)


METRICS = {"mae": mae, "rmse": rmse, "r2": r2, "spearman": spearman}


def score(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if y.shape != p.shape:
        raise ValueError(f"shape mismatch: y {y.shape} vs p {p.shape}")
    if not np.isfinite(p).all():
        raise ValueError("non-finite predictions")
    out = {name: fn(y, p) for name, fn in METRICS.items()}
    out["n"] = int(len(y))
    return out


# --------------------------------------------------------------------------- #
# group bootstrap


def _group_index(groups: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(uniq))]
    return uniq, members


@dataclass
class Interval:
    point: float
    lo: float
    hi: float
    n_groups: int
    n_resamples: int

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def excludes_zero(self) -> bool:
        return (self.lo > 0) or (self.hi < 0)


def group_bootstrap(
    y: np.ndarray,
    p: np.ndarray,
    groups: np.ndarray,
    *,
    metric: str = "mae",
    n_resamples: int = 2000,
    seed: int = 20261129,
    alpha: float = 0.05,
) -> Interval:
    """Percentile CI for one metric, resampling whole groups with replacement."""
    fn = METRICS[metric]
    y, p = np.asarray(y, float), np.asarray(p, float)
    _, members = _group_index(groups)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_resamples)
    for b in range(n_resamples):
        pick = rng.integers(0, len(members), size=len(members))
        idx = np.concatenate([members[i] for i in pick])
        vals[b] = fn(y[idx], p[idx])
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return Interval(fn(y, p), float(lo), float(hi), len(members), n_resamples)


def paired_group_bootstrap(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    groups: np.ndarray,
    *,
    metric: str = "mae",
    n_resamples: int = 2000,
    seed: int = 20261129,
    alpha: float = 0.05,
) -> Interval:
    """CI for metric(a) - metric(b) on the *same* resampled groups.

    Negative means a is better when the metric is an error. The pairing matters:
    two separate CIs can overlap while the paired difference is clearly non-zero.
    """
    fn = METRICS[metric]
    y = np.asarray(y, float)
    p_a, p_b = np.asarray(p_a, float), np.asarray(p_b, float)
    _, members = _group_index(groups)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_resamples)
    for b in range(n_resamples):
        pick = rng.integers(0, len(members), size=len(members))
        idx = np.concatenate([members[i] for i in pick])
        vals[b] = fn(y[idx], p_a[idx]) - fn(y[idx], p_b[idx])
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return Interval(
        fn(y, p_a) - fn(y, p_b), float(lo), float(hi), len(members), n_resamples
    )
