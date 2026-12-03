"""The train-time assembly contract. Still no training."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.impute import SimpleImputer

from cycpep import dataset


def test_available_splits_is_not_empty():
    assert len(dataset.available_splits()) >= 10


@pytest.mark.parametrize("model", ["M0", "M1", "M4"])
def test_models_build(model):
    ds = dataset.build("random_group_skeleton_seed0", model)
    assert ds.X.shape[0] == len(ds.cohort)
    assert ds.X.shape[1] == len(ds.columns)
    assert len(ds.train) > 0 and len(ds.val) > 0 and len(ds.test) > 0
    assert set(np.unique(ds.split)).issubset({-1, 0, 1, 2})


def test_m4_excludes_rows_without_3d_instead_of_imputing():
    ds0 = dataset.build("random_group_skeleton_seed0", "M1")
    ds4 = dataset.build("random_group_skeleton_seed0", "M4")
    n_excluded = int((ds4.split == dataset.EXCLUDED).sum())
    assert n_excluded == int((~ds0.cohort["has_3d_psa"]).sum())
    assert np.isfinite(ds4.X[ds4.split != dataset.EXCLUDED]).all()


def test_paired_cohort_is_identical_across_models():
    """M1 and M4 must be comparable on exactly the same rows."""
    ds1 = dataset.build("random_group_skeleton_seed0", "M1")
    ds4 = dataset.build("random_group_skeleton_seed0", "M4")
    paired = ds4.split != dataset.EXCLUDED
    # restricting M1 to the paired rows must not move any row to another part
    assert (ds1.split[paired] == ds4.split[paired]).all()


def test_unknown_names_are_refused():
    with pytest.raises(KeyError):
        dataset.build("random_group_skeleton_seed0", "M9")
    with pytest.raises(KeyError):
        dataset.build("no_such_split", "M0")


def test_solvent_subsets_select_single_columns():
    ds = dataset.build("random_group_skeleton_seed0", "M1+delta")
    assert "delta_3dpsa_h2o_minus_chcl3" in ds.columns
    assert "h2o_3dpsa" not in ds.columns


def test_target_is_not_in_the_feature_matrix():
    ds = dataset.build("random_group_skeleton_seed0", "M4")
    banned = ("pampa", "permeability", "caco", "mdck", "rrck", "t_pampa",
              "r_pamap", "target")
    for col in ds.columns:
        low = col.lower()
        assert not any(b in low for b in banned), col


def test_feature_matrix_carries_no_target_signal_by_construction():
    """A column equal to the target would show up as |r| = 1."""
    ds = dataset.build("random_group_skeleton_seed0", "M1")
    tr = ds.train
    X, y = ds.X[tr], ds.y[tr]
    sd = X.std(axis=0)
    live = np.where(sd > 0)[0]
    r = np.array([np.corrcoef(X[:, j], y)[0, 1] for j in live])
    assert np.nanmax(np.abs(r)) < 0.99, (
        f"a feature is near-perfectly correlated with the target: "
        f"{ds.columns[live[int(np.nanargmax(np.abs(r)))]]}"
    )


def test_preprocessing_is_unfitted():
    pipe = dataset.preprocessing("tree")
    with pytest.raises(Exception):
        pipe.transform(np.zeros((2, 3)))


def test_preprocessing_fitted_on_train_only_does_not_see_test():
    ds = dataset.build("random_group_skeleton_seed0", "M4")
    tr, te = ds.train, ds.test
    imp = SimpleImputer(strategy="median").fit(ds.X[tr])
    stats_train_only = imp.statistics_.copy()
    imp_all = SimpleImputer(strategy="median").fit(ds.X)
    assert not np.allclose(stats_train_only, imp_all.statistics_), (
        "train-only and all-rows preprocessing are indistinguishable here, so this "
        "test cannot detect leakage -- choose a different column set"
    )


def test_no_skill_baseline_is_constant():
    ds = dataset.build("random_group_skeleton_seed0", "M0")
    pred = dataset.no_skill_prediction(ds.y[ds.train], len(ds.test))
    assert len(pred) == len(ds.test)
    assert len(set(pred.tolist())) == 1


def test_groups_are_available_for_bootstrap():
    ds = dataset.build("random_group_skeleton_seed0", "M0")
    for level in ("skeleton", "structure", "source"):
        g = ds.groups(level)
        assert len(g) == len(ds.cohort)
    assert len(set(ds.groups("source"))) > 5
