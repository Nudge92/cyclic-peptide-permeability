"""Tests on the fitting code itself, including two leakage controls.

These fit real models, so they are slower than the rest of the suite; they are the
only place in the repository that proves training cannot see test information.
"""
from __future__ import annotations

import numpy as np
import pytest

from cycpep import dataset, metrics, models
from cycpep.paths import CONFIGS, load_config

pytestmark = pytest.mark.skipif(
    not (CONFIGS / "model.yaml").exists(), reason="configs/model.yaml missing"
)

SPLIT = "neardup_component_seed0"


@pytest.fixture(scope="module")
def ds():
    try:
        return dataset.build(SPLIT, "M0")
    except Exception as exc:                      # pragma: no cover
        pytest.skip(f"features not built: {exc}")


@pytest.fixture(scope="module")
def fitted(ds):
    return models.fit_xgb(ds, seed=0)


def test_median_baseline_is_the_train_median_not_the_test_median(ds):
    mb = models.MedianBaseline().fit(ds.y[ds.train])
    assert mb.value_ == pytest.approx(float(np.median(ds.y[ds.train])))
    assert mb.value_ != pytest.approx(float(np.median(ds.y[ds.test])))
    p = mb.predict(len(ds.test))
    assert p.shape == (len(ds.test),) and len(np.unique(p)) == 1


def test_fit_uses_early_stopping_and_stays_under_the_cap(fitted):
    cfg = load_config("model.yaml")
    assert fitted.extra["early_stopping"] is True
    assert fitted.best_iteration is not None
    assert fitted.best_iteration < cfg["xgboost"]["n_estimators"], (
        "early stopping never triggered -- the cap, not the data, chose the size"
    )


def test_preprocessing_is_fitted_on_train_rows_only(ds):
    """The imputer's statistics must not move when test features change."""
    a = models.fit_xgb(ds, seed=0)
    med_before = a.pipeline.named_steps["impute"].statistics_.copy()

    poisoned = dataset.Dataset(
        X=ds.X.copy(), y=ds.y.copy(), columns=ds.columns, split=ds.split.copy(),
        cohort=ds.cohort, blocks=ds.blocks, split_name=ds.split_name,
    )
    poisoned.X[poisoned.test] = 1e6
    b = models.fit_xgb(poisoned, seed=0)
    assert np.allclose(med_before, b.pipeline.named_steps["impute"].statistics_)


def test_training_never_sees_test_labels(ds, fitted):
    """Destroy the test targets; the fitted model must be bit-identical."""
    poisoned = dataset.Dataset(
        X=ds.X, y=ds.y.copy(), columns=ds.columns, split=ds.split.copy(),
        cohort=ds.cohort, blocks=ds.blocks, split_name=ds.split_name,
    )
    poisoned.y[poisoned.test] = 999.0
    other = models.fit_xgb(poisoned, seed=0)
    p1 = models.predict(fitted, ds.X[ds.test])
    p2 = models.predict(other, ds.X[ds.test])
    assert np.array_equal(p1, p2), "test labels changed the model: leakage"


def test_a_model_trained_on_shuffled_labels_learns_nothing(ds):
    """Negative control. If this ever beats the baseline, something leaks."""
    rng = np.random.default_rng(0)
    shuffled = dataset.Dataset(
        X=ds.X, y=ds.y.copy(), columns=ds.columns, split=ds.split.copy(),
        cohort=ds.cohort, blocks=ds.blocks, split_name=ds.split_name,
    )
    tr = shuffled.train
    shuffled.y[tr] = rng.permutation(shuffled.y[tr])
    fit = models.fit_xgb(shuffled, seed=0)
    p = models.predict(fit, ds.X[ds.test])
    y = ds.y[ds.test]
    baseline = models.MedianBaseline().fit(ds.y[tr]).predict(len(ds.test))
    assert metrics.mae(y, p) > 0.9 * metrics.mae(y, baseline)
    assert abs(metrics.spearman(y, p)) < 0.2


def test_a_real_fit_beats_the_baseline_by_more_than_noise(ds, fitted):
    """Positive control: the harness can detect a win when there is one."""
    y = ds.y[ds.test]
    p = models.predict(fitted, ds.X[ds.test])
    base = models.MedianBaseline().fit(ds.y[ds.train]).predict(len(ds.test))
    g = ds.cohort["inchikey_skeleton"].to_numpy()[ds.test]
    ci = metrics.paired_group_bootstrap(y, p, base, g, n_resamples=300)
    assert ci.point < 0 and ci.excludes_zero


def test_seeds_change_the_fit_but_not_wildly(ds):
    y = ds.y[ds.test]
    p0 = models.predict(models.fit_xgb(ds, seed=0), ds.X[ds.test])
    p1 = models.predict(models.fit_xgb(ds, seed=1), ds.X[ds.test])
    assert not np.array_equal(p0, p1), "the seed is not reaching the model"
    assert abs(metrics.mae(y, p0) - metrics.mae(y, p1)) < 0.05


def test_same_seed_reproduces_the_same_predictions(ds):
    p_a = models.predict(models.fit_xgb(ds, seed=0), ds.X[ds.test])
    p_b = models.predict(models.fit_xgb(ds, seed=0), ds.X[ds.test])
    assert np.array_equal(p_a, p_b)


def test_saved_model_reloads_and_predicts_identically(ds, fitted, tmp_path):
    import joblib

    path = models.save(fitted, tmp_path / "m0.joblib")
    blob = joblib.load(path)
    p = np.asarray(blob["model"].predict(blob["pipeline"].transform(ds.X[ds.test])))
    assert np.array_equal(p, models.predict(fitted, ds.X[ds.test]))
    assert path.with_suffix(".json").exists()


def test_m1_sees_more_features_than_m0_on_the_same_rows():
    m0 = dataset.build(SPLIT, "M0")
    m1 = dataset.build(SPLIT, "M1")
    assert m1.X.shape[1] > m0.X.shape[1]
    assert np.array_equal(m0.test, m1.test), "arms must be scored on identical rows"
    assert np.array_equal(m0.train, m1.train)
