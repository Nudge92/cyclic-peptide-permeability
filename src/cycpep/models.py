"""Tabular models: the no-skill baseline and the XGBoost arms (M0, M1, M4, ablations).

Every fit here takes train rows and val rows and never sees test rows. The caller
passes test features only to ``predict``. Preprocessing is fitted inside ``fit``
on train rows alone, so a fitted model is self-contained and deployable.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import dataset
from .paths import load_config


@dataclass
class FitResult:
    model: object
    pipeline: object
    best_iteration: int | None
    n_features: int
    train_rows: int
    val_rows: int
    config_name: str
    seed: int
    extra: dict = field(default_factory=dict)


class MedianBaseline:
    """Constant train-median. The reference every model must beat first."""

    def __init__(self, how: str = "median"):
        self.how = how
        self.value_: float | None = None

    def fit(self, y_train: np.ndarray) -> "MedianBaseline":
        y_train = np.asarray(y_train, float)
        self.value_ = float(
            np.median(y_train) if self.how == "median" else np.mean(y_train)
        )
        return self

    def predict(self, n: int) -> np.ndarray:
        if self.value_ is None:
            raise RuntimeError("not fitted")
        return np.full(int(n), self.value_, dtype=float)


def xgb_params(cfg: dict | None = None, *, seed: int = 0) -> dict:
    cfg = cfg or load_config("model.yaml")
    p = dict(cfg["xgboost"])
    p.pop("early_stopping_rounds", None)
    p["random_state"] = int(seed)
    return p


def fit_xgb(
    ds: dataset.Dataset,
    *,
    seed: int = 0,
    cfg: dict | None = None,
    preprocessing: str = "tree",
) -> FitResult:
    """Fit one XGBoost arm. Early stopping on the validation fold only."""
    import xgboost as xgb

    cfg = cfg or load_config("model.yaml")
    tr, va = ds.train, ds.val
    if len(tr) == 0:
        raise RuntimeError(f"split {ds.split_name!r} has no train rows")

    pipe = dataset.preprocessing(preprocessing)
    Xtr = pipe.fit_transform(ds.X[tr])          # fitted on train rows only
    ytr = ds.y[tr]

    params = xgb_params(cfg, seed=seed)
    esr = cfg["xgboost"].get("early_stopping_rounds")
    eval_set, use_es = None, False
    if len(va) >= 20 and esr:
        eval_set = [(pipe.transform(ds.X[va]), ds.y[va])]
        use_es = True

    model = xgb.XGBRegressor(
        **params, early_stopping_rounds=int(esr) if use_es else None
    )
    model.fit(Xtr, ytr, eval_set=eval_set, verbose=False)

    best = getattr(model, "best_iteration", None)
    return FitResult(
        model=model,
        pipeline=pipe,
        best_iteration=int(best) if best is not None else None,
        n_features=int(Xtr.shape[1]),
        train_rows=int(len(tr)),
        val_rows=int(len(va)),
        config_name="model.yaml",
        seed=int(seed),
        extra={"early_stopping": use_es, "n_estimators_cap": params["n_estimators"]},
    )


def predict(fit: FitResult, X: np.ndarray) -> np.ndarray:
    return np.asarray(fit.model.predict(fit.pipeline.transform(X)), dtype=float)


def save(fit: FitResult, path: Path) -> Path:
    """Persist model + fitted preprocessing + what it expects as input."""
    import joblib

    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": fit.model, "pipeline": fit.pipeline}, path)
    meta = {
        "best_iteration": fit.best_iteration,
        "n_features": fit.n_features,
        "train_rows": fit.train_rows,
        "val_rows": fit.val_rows,
        "seed": fit.seed,
        "config": fit.config_name,
        **fit.extra,
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    return path
