"""Conformal interval tests.

An off-by-one in the quantile rank still gives coverage that looks about right, so
the rank is pinned on hand-computable cases and the guarantee itself is checked by
simulation -- a positive control: exchangeable data must be covered at least at the
nominal rate on average.
"""
from __future__ import annotations

import numpy as np
import pytest

from cycpep.intervals import conformal_quantile, one_per_group


def test_rank_is_the_conformal_rank_not_the_plain_quantile():
    r = np.arange(1.0, 10.0)                 # n = 9
    # ceil((9+1) * 0.9) = 9  -> the 9th smallest
    assert conformal_quantile(r, 0.1) == 9.0
    # ceil((9+1) * 0.8) = 8  -> the 8th smallest
    assert conformal_quantile(r, 0.2) == 8.0
    # a plain numpy quantile would give something else entirely
    assert np.quantile(r, 0.9) != conformal_quantile(r, 0.1)


def test_too_few_calibration_points_gives_an_unbounded_interval():
    r = np.arange(1.0, 9.0)                  # n = 8, ceil(9 * 0.9) = 9 > 8
    assert conformal_quantile(r, 0.1) == float("inf")
    assert np.isfinite(conformal_quantile(r, 0.2))


def test_half_width_grows_as_alpha_shrinks():
    rng = np.random.default_rng(0)
    r = np.abs(rng.normal(size=500))
    widths = [conformal_quantile(r, a) for a in (0.4, 0.2, 0.1, 0.05)]
    assert widths == sorted(widths), "a smaller alpha must not give a shorter interval"


def test_empirical_coverage_meets_the_guarantee_on_exchangeable_data():
    """Positive control. If this fails the implementation is wrong, not the data."""
    rng = np.random.default_rng(20261130)
    alpha, trials, covered = 0.1, 400, 0
    for _ in range(trials):
        draws = rng.normal(0, 1, 201)        # 200 calibration + 1 test, exchangeable
        q = conformal_quantile(np.abs(draws[:200]), alpha)
        covered += abs(draws[200]) <= q
    rate = covered / trials
    # the guarantee is >= 1 - alpha in expectation; allow Monte-Carlo slack
    assert rate >= 1 - alpha - 3 * np.sqrt(alpha * (1 - alpha) / trials), rate


def test_bad_input_is_refused_rather_than_guessed():
    with pytest.raises(ValueError):
        conformal_quantile([], 0.1)
    with pytest.raises(ValueError):
        conformal_quantile([1.0, np.nan], 0.1)
    with pytest.raises(ValueError):
        conformal_quantile([1.0, 2.0], 0.0)
    with pytest.raises(ValueError):
        conformal_quantile([1.0, 2.0], 1.0)


def test_one_per_group_keeps_exactly_one_of_each():
    groups = np.array(list("aaabbcdddd"))
    keep = one_per_group(groups, seed=0)
    assert keep.sum() == len(set(groups))
    assert sorted(groups[keep]) == sorted(set(groups))


def test_group_pick_is_reproducible_but_not_always_the_first_member():
    groups = np.array(["g0"] * 20 + ["g1"] * 20)
    a = one_per_group(groups, seed=20261130)
    b = one_per_group(groups, seed=20261130)
    assert np.array_equal(a, b), "same seed must pick the same rows"
    picks = {tuple(np.flatnonzero(one_per_group(groups, seed=s))) for s in range(20)}
    assert len(picks) > 1, "the pick must actually be random across seeds"
