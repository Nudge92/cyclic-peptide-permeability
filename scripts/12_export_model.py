#!/usr/bin/env python
"""Stage 6 -- export a deployable model with its card, AD reference and schema.

    python scripts/12_export_model.py                     # M1 on the headline split
    python scripts/12_export_model.py --arm M0 --split neardup_component_seed0

Writes artifacts/<arm>_<split>/:
    model.joblib        XGBoost + the preprocessing fitted with it
    model.json          best_iteration, row counts, seed, config name
    model_card.json     what it predicts, on what data, measured scores, limits
    ad_reference.npz    training-set fingerprints + element set, for the AD check
    schema.json         input contract and output units

Training protocol: the arm is first fitted on train with early stopping on val to
find the tree count, then **refitted on train+val with that count fixed**, so the
exported model uses every row it is allowed to see while the reported test score
for this split remains a valid estimate of it. The test fold is never touched.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cycpep import dataset, env, features, metrics, models, similarity  # noqa: E402
from cycpep.paths import (  # noqa: E402
    COHORT_CSV, CONFIGS, RESULTS, ROOT, load_config, sha256, write_json)

ARTIFACTS = ROOT / "artifacts"


def main() -> int:
    ap = argparse.ArgumentParser()
    # M0 by default, and that is a measured decision rather than a preference:
    # M1's monomer-count block cannot be computed from a SMILES at inference time,
    # and M1 was not separable from M0 on any split once seeds were tested
    # individually. Exporting M1 would mean serving a model 386 features short of
    # the one that was trained.
    ap.add_argument("--arm", default="M0", choices=["M0", "M1"])
    ap.add_argument("--split", default="neardup_component_seed0")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config("model.yaml")
    ds = dataset.build(args.split, args.arm)
    tr, va, te = ds.train, ds.val, ds.test

    # 1. find the tree count honestly, on train with val early stopping
    probe = models.fit_xgb(ds, seed=args.seed, cfg=cfg)
    n_trees = (probe.best_iteration or cfg["xgboost"]["n_estimators"]) + 1
    test_pred = models.predict(probe, ds.X[te])
    measured = metrics.score(ds.y[te], test_pred)
    g = ds.cohort["inchikey_skeleton"].to_numpy()[te]
    ci = metrics.group_bootstrap(ds.y[te], test_pred, g,
                                 n_resamples=cfg["evaluation"]["bootstrap"]["n_resamples"],
                                 seed=cfg["evaluation"]["bootstrap"]["seed"])
    baseline = models.MedianBaseline().fit(ds.y[tr]).predict(len(te))
    base_mae = metrics.mae(ds.y[te], baseline)

    # 2. refit on train+val with the tree count fixed
    fit_rows = np.concatenate([tr, va])
    deploy_ds = dataset.Dataset(X=ds.X, y=ds.y, columns=ds.columns,
                                split=ds.split.copy(), cohort=ds.cohort,
                                blocks=ds.blocks, split_name=ds.split_name)
    deploy_ds.split[va] = dataset.TRAIN          # val joins train
    deploy_cfg = dict(cfg)
    deploy_cfg["xgboost"] = dict(cfg["xgboost"])
    deploy_cfg["xgboost"]["n_estimators"] = int(n_trees)
    deploy_cfg["xgboost"].pop("early_stopping_rounds", None)
    final = models.fit_xgb(deploy_ds, seed=args.seed, cfg=deploy_cfg)

    out = ARTIFACTS / f"{args.arm}_{args.split}"
    out.mkdir(parents=True, exist_ok=True)
    models.save(final, out / "model.joblib")

    # 3. applicability-domain reference: fingerprints AND the element set
    #    (a fingerprint alone cannot see an element it has no bit for, which has
    #    produced false confidence in earlier projects)
    from rdkit import Chem

    smis = ds.cohort["canonical_smiles"].to_numpy()[fit_rows]
    fps = similarity.fingerprint_matrix(smis)
    elements = sorted({a.GetSymbol() for s in smis
                       for a in Chem.MolFromSmiles(s).GetAtoms()})
    heavy = np.array([Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in smis])
    np.savez_compressed(out / "ad_reference.npz", fingerprints=fps,
                        elements=np.array(elements),
                        heavy_atoms_min=heavy.min(), heavy_atoms_max=heavy.max(),
                        y_min=ds.y[fit_rows].min(), y_max=ds.y[fit_rows].max())

    # A measured statement about intervals, if the coverage analysis has been run.
    # Never a typed number: it is read from the stored summary or left out.
    unc_path = RESULTS / "17_uncertainty" / "summary.json"
    interval_limit = []
    if unc_path.exists():
        u = json.loads(unc_path.read_text())
        if {"transfer_coverage_min", "transfer_worst_split"} <= set(u):
            interval_limit = [
                "No prediction interval is shipped with this model. Split-conformal "
                "intervals were calibrated and measured "
                f"(scripts/17_uncertainty.py, declared {u['declared']}): they cover "
                "at their nominal rate on every split that has a validation fold, "
                f"and as little as {u['transfer_coverage_min']:.1%} on "
                f"{u['transfer_worst_split']}, which has none. An interval that "
                "cannot be calibrated for the molecule in front of you is not a "
                "number this artifact will invent."
            ]

    # Which blocks a bare SMILES can rebuild. "peptide" cannot: it carries eight
    # seq_* columns from the source's monomer sequence (see features.py).
    not_recomputable = [b for b in ds.blocks
                        if b not in features.SMILES_ONLY_BLOCKS]

    write_json(out / "schema.json", {
        "input": {"smiles": "one molecule, isomeric SMILES; stereochemistry is "
                            "used by the model and must be correct"},
        "output": {"name": "PAMPA permeability",
                   "units": "log10(Papp / cm s^-1)",
                   "transform": "none -- the training target is already a log10"},
        "feature_blocks": ds.blocks,
        "n_features": int(ds.X.shape[1]),
        "requires": {"rdkit": env.fingerprint()["rdkit_version"],
                     "descriptor_list_sha256":
                         env.fingerprint()["desc_list_sha256"],
                     "n_descriptors": env.fingerprint()["n_desc_list"]},
        "recompute_from_smiles": not not_recomputable,
        "blocks_not_recomputable_from_smiles": not_recomputable,
    })

    write_json(out / "model_card.json", {
        "arm": args.arm,
        "what_it_predicts": "PAMPA apparent permeability of a cyclic peptide, as "
                            "log10(Papp / cm s^-1)",
        "trained_on": {
            "source": "CycPeptMPDB v1.2, PAMPA rows only",
            "split": args.split,
            "n_fit_rows": int(len(fit_rows)),
            "n_trees": int(n_trees),
            "target_range": [float(ds.y[fit_rows].min()), float(ds.y[fit_rows].max())],
        },
        "measured_on_held_out_test": {
            "n": measured["n"], "mae": measured["mae"],
            "mae_ci95": [ci.lo, ci.hi], "rmse": measured["rmse"],
            "r2": measured["r2"], "spearman": measured["spearman"],
            "median_baseline_mae": base_mae,
        },
        "limits": [
            "A replicate noise floor of 0.44 log was measured on this data; "
            "differences smaller than that are not chemically meaningful.",
            "Generalisation to an unseen publication is NOT demonstrated: on a "
            "publication holdout this model family averages worse than a constant "
            "baseline, driven by one series (2013_CHUGAI, MAE 1.96 vs 0.97).",
            "PAMPA only. The same data shows PAMPA and Caco-2 disagreeing by up "
            "to 4.8 log, so this does not transfer to cell assays.",
            "Censored measurements (373 rows at a detection limit) were dropped, "
            "so the low-permeability tail is under-represented.",
            "D/L configuration is unstated in the source for at least one residue "
            "in 48 % of the cohort.",
            "Not for clinical or regulatory use. A portfolio research model.",
        ] + interval_limit + ([
            "This artifact is NOT servable from a SMILES string: the blocks "
            + ", ".join(not_recomputable)
            + " are built from the source's monomer sequence, which a SMILES does "
              "not carry. cycpep.predict refuses it rather than zero-filling. It "
              "is exported for reproducibility and comparison only."
        ] if not_recomputable else []),
        "inputs_sha256": {"cohort.csv": sha256(COHORT_CSV),
                          "configs/model.yaml": sha256(CONFIGS / "model.yaml")},
        "environment": env.fingerprint(),
    })

    # 4. deployment parity: recompute the columns that ARE pure functions of the
    # SMILES and compare them with the stored row. This cannot cover a block listed
    # in blocks_not_recomputable_from_smiles -- for those arms it is a partial
    # check by construction, which is the reason they are not served.
    rng = np.random.default_rng(args.seed)
    worst = 0.0
    for probe_i in rng.choice(te, size=min(10, len(te)), replace=False):
        probe_i = int(probe_i)
        mol = Chem.MolFromSmiles(ds.cohort["canonical_smiles"].iloc[probe_i])
        for prefix, fn in (("rdkit2d::", features.rdkit_descriptors),
                           ("peptide::", features.peptide_descriptors)):
            cols = [i for i, c in enumerate(ds.columns) if c.startswith(prefix)]
            if not cols:
                continue
            names = [ds.columns[i].split("::", 1)[1] for i in cols]
            if prefix == "peptide::":
                names = [n for n in names if n.startswith("pep_")]
                cols = cols[: len(names)]
            live = fn(mol, names)
            worst = max(worst, float(np.nanmax(np.abs(live - ds.X[probe_i, cols]))))
        bits = [i for i, c in enumerate(ds.columns) if c.startswith("morgan_chiral::")]
        if bits:
            assert (features.morgan_bits(mol) == ds.X[probe_i, bits]).all(), \
                "fingerprint recomputation differs from the stored row"
    scope = "SMILES-recomputable columns only" if not_recomputable else "every column"
    print(f"deployment parity on 10 test rows ({scope}): "
          f"max |live - stored| = {worst:.3e}")
    if worst > 1e-9:
        raise RuntimeError("recomputed features do not match the stored ones; "
                           "this model cannot be served")

    print(f"\nexported -> {out}")
    print(f"  arm {args.arm}, {len(fit_rows)} fit rows, {n_trees} trees")
    print(f"  test MAE {measured['mae']:.4f}  CI [{ci.lo:.4f}, {ci.hi:.4f}]  "
          f"vs baseline {base_mae:.4f}")
    print(f"  AD reference: {fps.shape[0]} fingerprints, elements {elements}")
    if not_recomputable:
        print(f"  WARNING: blocks {not_recomputable} cannot be computed from a "
              "SMILES alone -- this artifact is not servable by cycpep.predict")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
