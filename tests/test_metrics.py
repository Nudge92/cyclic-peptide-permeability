"""Check the scorer before trusting any score it produces.

Each test here is a thing that, if broken, would make a result look better than it
is: a metric computed on the wrong axis, a bootstrap that resamples rows instead
of groups, or a paired test that calls noise a win.
"""
from __future__ import annotations

import numpy as np
import pytest

from cycpep import metrics


@pytest.fixture
def toy():
    """400 rows in 100 groups of 4, shaped like the real cohort.

    Members of a group are near-copies: their targets sit close together *and* the
    model errs on them in the same direction. That shared error is the whole
    reason a row bootstrap understates uncertainty, so the fixture has to have it
    -- an earlier version of this fixture gave each copy independent noise, and
    then the group and row bootstraps agreed, which made the test below pass for
    the wrong reason (it did not, in fact, pass; it caught the fixture).
    """
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(100), 4)
    group_level = rng.normal(-6.0, 1.0, 100)
    y = group_level[groups] + rng.normal(0.0, 0.10, 400)
    shared_error = rng.normal(0.0, 0.30, 100)
    p = y + shared_error[groups] + rng.normal(0.0, 0.05, 400)
    return y, p, groups


def test_known_values_by_hand():
    y = np.array([-6.0, -5.0, -4.0])
    p = np.array([-6.5, -5.0, -3.0])
    assert metrics.mae(y, p) == pytest.approx((0.5 + 0.0 + 1.0) / 3)
    assert metrics.rmse(y, p) == pytest.approx(np.sqrt((0.25 + 0 + 1.0) / 3))


def test_perfect_and_constant_predictions():
    y = np.array([-7.0, -6.0, -5.5, -5.0])
    assert metrics.score(y, y.copy())["mae"] == 0.0
    assert metrics.score(y, y.copy())["r2"] == pytest.approx(1.0)
    # a constant prediction at the mean: R2 is exactly 0 and rank info is absent
    const = np.full_like(y, y.mean())
    s = metrics.score(y, const)
    assert s["r2"] == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(s["spearman"]), "a constant prediction must not get a correlation"


def test_r2_can_go_negative_and_that_is_reported_not_clipped():
    y = np.array([-7.0, -6.0, -5.0])
    p = np.array([-5.0, -5.0, -5.0])          # worse than the test mean
    assert metrics.r2(y, p) < 0


def test_score_refuses_non_finite_predictions():
    y = np.array([-6.0, -5.0])
    with pytest.raises(ValueError):
        metrics.score(y, np.array([np.nan, -5.0]))
    with pytest.raises(ValueError):
        metrics.score(y, np.array([-6.0]))


def test_bootstrap_interval_brackets_the_point_estimate(toy):
    y, p, g = toy
    ci = metrics.group_bootstrap(y, p, g, n_resamples=400)
    assert ci.lo < ci.point < ci.hi
    assert ci.n_groups == 100


def test_bootstrap_is_deterministic_given_a_seed(toy):
    y, p, g = toy
    a = metrics.group_bootstrap(y, p, g, n_resamples=200, seed=7)
    b = metrics.group_bootstrap(y, p, g, n_resamples=200, seed=7)
    assert (a.lo, a.hi) == (b.lo, b.hi)


def test_group_resampling_is_wider_than_row_resampling(toy):
    """The reason this module exists.

    With 4 near-copies per group, resampling rows pretends to have 4x the
    independent evidence. If this ever stops holding, the bootstrap has silently
    become a row bootstrap and every CI in the repository is too narrow.
    """
    y, p, g = toy
    grouped = metrics.group_bootstrap(y, p, g, n_resamples=600, seed=1)
    rows = metrics.group_bootstrap(y, p, np.arange(len(y)), n_resamples=600, seed=1)
    assert (grouped.hi - grouped.lo) > 1.5 * (rows.hi - rows.lo)


def test_paired_test_on_identical_predictions_finds_no_difference(toy):
    y, p, g = toy
    ci = metrics.paired_group_bootstrap(y, p, p.copy(), g, n_resamples=300)
    assert ci.point == 0.0
    assert ci.lo == 0.0 and ci.hi == 0.0
    assert not ci.excludes_zero


def test_paired_test_on_noise_difference_does_not_declare_a_winner(toy):
    """Two models that differ only by a coin flip must come out unseparated."""
    y, p, g = toy
    rng = np.random.default_rng(3)
    jitter = rng.normal(0.0, 1e-6, len(y))
    ci = metrics.paired_group_bootstrap(y, p + jitter, p - jitter, g, n_resamples=300)
    assert not ci.excludes_zero


def test_paired_test_does_detect_a_real_difference(toy):
    """Positive control: a genuinely better model must be separated."""
    y, p, g = toy
    worse = np.full_like(y, float(np.median(y)))
    ci = metrics.paired_group_bootstrap(y, p, worse, g, n_resamples=300)
    assert ci.point < 0 and ci.hi < 0 and ci.excludes_zero


def test_paired_sign_convention_is_a_minus_b(toy):
    y, p, g = toy
    worse = p + 1.0
    ci = metrics.paired_group_bootstrap(y, worse, p, g, n_resamples=200)
    assert ci.point > 0, "positive must mean the first argument is worse"
