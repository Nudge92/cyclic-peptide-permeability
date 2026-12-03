"""Assemble (X, y, split) for a model. The last step before training.

This module is deliberately the only place that knows how a model's feature set
maps onto stored blocks, and the only place that hands out split indices. Two
consequences:

* a model cannot accidentally train on a block it did not declare;
* a model cannot invent its own split, so the 3D-paired comparisons really are on
  the identical subset with identical assignments, as EXPERIMENTS.md requires.

Nothing here fits anything. ``preprocessing()`` returns an *unfitted* pipeline; the
caller fits it on train rows only.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import env, features
from .paths import COHORT_CSV, FEATURE_DIR, SPLIT_MANIFEST, DATA_PROCESSED

TRAIN, VAL, TEST, EXCLUDED = 0, 1, 2, -1

#: feature sets per ARCHITECTURE.md. M2 and M3 consume structures, not blocks.
MODEL_FEATURE_SETS: dict[str, list[str]] = {
    "median": [],
    "M0": ["rdkit2d", "morgan_chiral"],
    "M1": ["rdkit2d", "morgan_chiral", "peptide", "monomer_counts"],
    "M4": ["rdkit2d", "morgan_chiral", "peptide", "monomer_counts", "solvent3d"],
    # ablation arms for M1 -> M4 (ARCHITECTURE.md / EXPERIMENTS.md)
    "M1+water": ["rdkit2d", "morgan_chiral", "peptide", "monomer_counts", "solvent3d:h2o"],
    "M1+nonpolar": ["rdkit2d", "morgan_chiral", "peptide", "monomer_counts", "solvent3d:chcl3"],
    "M1+delta": ["rdkit2d", "morgan_chiral", "peptide", "monomer_counts", "solvent3d:delta"],
    # "+both" in EXPERIMENTS.md: the two per-solvent PSAs without their difference,
    # which separates "two solvents help" from "the water-minus-chloroform
    # difference helps" -- the difference is a deterministic function of the pair,
    # so only this contrast can tell them apart.
    "M1+both": ["rdkit2d", "morgan_chiral", "peptide", "monomer_counts", "solvent3d:both"],
    # Arms built on the downloaded per-solvent conformers (scripts/14, 15).
    # M4geom is M4 plus real conformer geometry; M1+geom isolates the geometry from
    # the two PSA columns the CSV already had, so the two sources of 3D information
    # can be told apart.
    "M1+geom": ["rdkit2d", "morgan_chiral", "peptide", "monomer_counts",
                "solvent3d_geom"],
    "M4geom": ["rdkit2d", "morgan_chiral", "peptide", "monomer_counts",
               "solvent3d", "solvent3d_geom"],

    # ---- CycPeptMPDB-4D arms (100 MD frames per peptide per solvent) --------
    # The brief's ladder. M4-static is the old M4 kept under its own name so the
    # single-conformer result stays available for comparison instead of being
    # overwritten by the ensemble one.
    "M4-static": ["rdkit2d", "morgan_chiral", "peptide", "monomer_counts",
                  "solvent3d"],
    "M4-water": ["rdkit2d", "morgan_chiral", "peptide", "monomer_counts",
                 "cycpep4d_traj:water"],
    "M4-hexane": ["rdkit2d", "morgan_chiral", "peptide", "monomer_counts",
                  "cycpep4d_traj:hexane"],
    "M4-delta": ["rdkit2d", "morgan_chiral", "peptide", "monomer_counts",
                 "cycpep4d_traj:delta"],
    "M4-ensemble": ["rdkit2d", "morgan_chiral", "peptide", "monomer_counts",
                    "cycpep4d_traj"],
    # the dataset's own published per-solvent means, no trajectories needed
    "M4-summary": ["rdkit2d", "morgan_chiral", "peptide", "monomer_counts",
                   "cycpep4d_summary"],
    # everything 3D we have, to see whether the sources are complementary
    "M4-all3d": ["rdkit2d", "morgan_chiral", "peptide", "monomer_counts",
                 "solvent3d", "solvent3d_geom", "cycpep4d_summary",
                 "cycpep4d_traj"],
}

#: blocks whose columns are 3D-derived -- a row missing them cannot enter these models
THREE_D_BLOCKS = {"solvent3d", "solvent3d_geom", "cycpep4d_summary", "cycpep4d_traj"}

#: re-exported for callers that already import dataset; defined in features
SMILES_ONLY_BLOCKS = features.SMILES_ONLY_BLOCKS

#: column-prefix slices of the 4D trajectory block, so an arm can take only the
#: water ensemble, only hexane, or only the solvent response
_PREFIX_SUBSETS = {
    "cycpep4d_traj:water": ("w4d::", "m4d::"),
    "cycpep4d_traj:hexane": ("h4d::", "m4d::"),
    "cycpep4d_traj:delta": ("d4d::", "m4d::"),
}

_SOLVENT_SUBSETS = {
    "solvent3d:h2o": ["h2o_3dpsa"],
    "solvent3d:chcl3": ["chcl3_3dpsa"],
    "solvent3d:delta": ["delta_3dpsa_h2o_minus_chcl3"],
    "solvent3d:both": ["chcl3_3dpsa", "h2o_3dpsa"],
}


@dataclass
class Dataset:
    X: np.ndarray
    y: np.ndarray
    columns: list[str]
    split: np.ndarray
    cohort: pd.DataFrame
    blocks: list[str]
    split_name: str

    def idx(self, part: int) -> np.ndarray:
        return np.where(self.split == part)[0]

    @property
    def train(self) -> np.ndarray:
        return self.idx(TRAIN)

    @property
    def val(self) -> np.ndarray:
        return self.idx(VAL)

    @property
    def test(self) -> np.ndarray:
        return self.idx(TEST)

    def groups(self, level: str = "skeleton") -> np.ndarray:
        col = {"skeleton": "inchikey_skeleton", "structure": "structure_key",
               "source": "primary_source"}[level]
        return self.cohort[col].to_numpy()

    def summary(self) -> dict:
        return {
            "split": self.split_name,
            "blocks": self.blocks,
            "n_features": int(self.X.shape[1]),
            "n_train": int(len(self.train)),
            "n_val": int(len(self.val)),
            "n_test": int(len(self.test)),
            "n_excluded": int((self.split == EXCLUDED).sum()),
            "y_train_mean": float(self.y[self.train].mean()) if len(self.train) else None,
            "y_test_mean": float(self.y[self.test].mean()) if len(self.test) else None,
        }


def load_block(name: str) -> tuple[np.ndarray, list[str]]:
    with np.load(FEATURE_DIR / f"{name}.npz", allow_pickle=True) as z:
        return z["X"], [str(c) for c in z["columns"]]


def feature_manifest() -> dict:
    return json.loads((FEATURE_DIR / "features_manifest.json").read_text())


def split_manifest() -> dict:
    return json.loads(SPLIT_MANIFEST.read_text())


def available_splits() -> list[str]:
    return sorted(split_manifest()["splits"])


def load_cohort() -> pd.DataFrame:
    return pd.read_csv(COHORT_CSV)


def build(
    split_name: str,
    blocks: list[str] | str,
    *,
    require_complete: bool = True,
    check_env: bool = True,
) -> Dataset:
    """Build a dataset for one split and one feature set.

    ``blocks`` may be a model name from ``MODEL_FEATURE_SETS`` or a list of block
    names (``"solvent3d:delta"`` selects single columns).

    ``require_complete`` moves rows with a missing feature to EXCLUDED rather than
    imputing them. For the 3D blocks that is the honest default: the missingness is
    by publication, not at random, so an imputed value would be a guess shaped by
    which paper a peptide came from.
    """
    fm = feature_manifest()
    if check_env:
        env.assert_compatible(fm["environment"])

    if isinstance(blocks, str):
        if blocks not in MODEL_FEATURE_SETS:
            raise KeyError(f"unknown model {blocks!r}; known: {sorted(MODEL_FEATURE_SETS)}")
        block_list = MODEL_FEATURE_SETS[blocks]
    else:
        block_list = list(blocks)

    cohort = load_cohort()
    y = cohort["target"].to_numpy(dtype=float)

    assignments = pd.read_csv(DATA_PROCESSED / "split_assignments.csv")
    if split_name not in assignments.columns:
        raise KeyError(f"unknown split {split_name!r}; see available_splits()")
    if not (assignments["structure_key"].to_numpy() == cohort["structure_key"].to_numpy()).all():
        raise RuntimeError("split assignments are not aligned with the cohort")
    split = assignments[split_name].to_numpy().copy()

    mats, names = [], []
    for spec in block_list:
        if spec in _SOLVENT_SUBSETS:
            X, cols = load_block("solvent3d")
            want = _SOLVENT_SUBSETS[spec]
            keep = [cols.index(c) for c in want]
            mats.append(X[:, keep])
            names.extend([f"{c}" for c in want])
        elif spec in _PREFIX_SUBSETS:
            base = spec.split(":")[0]
            X, cols = load_block(base)
            prefixes = _PREFIX_SUBSETS[spec]
            keep = [i for i, c in enumerate(cols) if c.startswith(prefixes)]
            if not keep:
                raise RuntimeError(
                    f"{spec}: no column of {base} starts with {prefixes}; the "
                    f"block's naming changed and this arm would train on nothing")
            mats.append(X[:, keep].astype(np.float64))
            names.extend([f"{base}::{cols[i]}" for i in keep])
        else:
            X, cols = load_block(spec)
            mats.append(X.astype(np.float64))
            names.extend([f"{spec}::{c}" for c in cols])

    if mats:
        Xall = np.hstack(mats)
    else:
        Xall = np.zeros((len(cohort), 0))

    if require_complete and Xall.shape[1]:
        incomplete = ~np.isfinite(Xall).all(axis=1)
        split[incomplete] = EXCLUDED
    if Xall.shape[0] != len(cohort):
        raise RuntimeError("feature rows and cohort rows disagree")

    return Dataset(Xall, y, names, split, cohort, block_list, split_name)


def preprocessing(kind: str = "tree"):
    """Unfitted preprocessing. Fit on train rows only.

    ``tree``   median imputation only; trees do not need scaling.
    ``linear`` median imputation + standardisation.
    """
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    if kind == "tree":
        return Pipeline([("impute", SimpleImputer(strategy="median"))])
    if kind == "linear":
        return Pipeline(
            [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
        )
    raise KeyError(kind)


def no_skill_prediction(y_train: np.ndarray, n_test: int, how: str = "median") -> np.ndarray:
    """The baseline every model must beat before anything else is discussed.

    Constant train-median (or mean) prediction. On a publication holdout this is a
    strong baseline, because each paper sits at its own level and a structural model
    has no way to know that level.
    """
    v = float(np.median(y_train)) if how == "median" else float(np.mean(y_train))
    return np.full(n_test, v, dtype=float)
