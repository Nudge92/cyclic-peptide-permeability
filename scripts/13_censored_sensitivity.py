#!/usr/bin/env python
"""What does dropping the 373 censored rows cost? The declared sensitivity analysis.

    python scripts/13_censored_sensitivity.py                  # headline splits
    python scripts/13_censored_sensitivity.py --splits <...>

DATA_SPEC.md forbids turning a detection limit into an exact value "without a
declared sensitivity analysis". The analysis is declared in
`configs/data.yaml:censoring.sensitivity_analysis` and this script is it.

Design, and the reason for it: censored structures are added to the **train fold
only**, at their stored limit value. The test fold is untouched, so the MAE stays
directly comparable with the main results and the only thing being measured is
whether the discarded low-permeability tail would have helped the model. Putting
censored values in a test fold would instead measure the model against numbers
that are not measurements, which is the thing the policy exists to avoid.

Writes results/13_censored/{metrics,comparisons}.csv and summary.json.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cycpep import dataset, env, features, metrics, models  # noqa: E402
from cycpep.paths import (  # noqa: E402
    CONFIGS,
    PEPTIDE_CSV,
    RESULTS,
    load_config,
    sha256,
    verify_raw,
    write_json,
)

OUT = RESULTS / "13_censored"
HEADLINE = ["neardup_component_seed0", "neardup_component_seed1",
            "neardup_component_seed2", "butina_cluster_seed0",
            "random_group_structure_seed0",
            "publication_holdout_2016_Furukawa",
            "publication_holdout_2020_Townsend",
            "publication_holdout_2021_Kelly"]


def censored_rows(cfg) -> pd.DataFrame:
    """The rows the cohort dropped, rebuilt from the raw file."""
    cen = cfg["censoring"]
    target_col = cfg["target"]["column"]
    use = [target_col, "SMILES", "Source", "ID"] + cen["flag_columns"]
    raw = pd.read_csv(PEPTIDE_CSV, usecols=lambda c: c in use)
    has_t = raw[target_col].notna()
    flag = raw[cen["flag_columns"]].notna().any(axis=1)
    sentinel = raw[target_col] == cen["sentinel_value"]
    sub = raw[has_t & (flag | sentinel)].copy()
    sub["target"] = sub[target_col].astype(float)
    return sub.reset_index(drop=True)


def eligible_for_train(smiles, sources, ds, held_out_source: str | None,
                       neardup_threshold: float = 0.9):
    """Which censored rows may join this split's train fold without breaking it.

    This is the correction to an earlier version of this script, which added every
    censored row to train regardless of split. 220 of the 373 censored rows come
    from 2020_Townsend, so on the Townsend holdout that injected the held-out
    series into training with sentinel labels and produced a +3.35 log "effect"
    that was an artefact of the design. Three filters now apply:

      * not from the held-out publication (publication holdout splits);
      * connectivity skeleton absent from the test fold;
      * nearest-neighbour Tanimoto to the test fold below the split's own
        near-duplicate threshold.
    """
    from rdkit import Chem
    from rdkit.Chem import inchi

    from cycpep import similarity as sim

    keep = np.ones(len(smiles), bool)
    reasons = {"held_out_source": 0, "skeleton_in_test": 0, "near_test": 0}

    if held_out_source:
        from_held = np.array([s == held_out_source for s in sources])
        reasons["held_out_source"] = int((keep & from_held).sum())
        keep &= ~from_held

    test_skeletons = set(ds.cohort["inchikey_skeleton"].to_numpy()[ds.test])
    skel = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        try:
            skel.append(inchi.MolToInchiKey(mol)[:14] if mol else "")
        except Exception:
            skel.append("")
    in_test = np.array([k in test_skeletons for k in skel])
    reasons["skeleton_in_test"] = int((keep & in_test).sum())
    keep &= ~in_test

    test_smis = ds.cohort["canonical_smiles"].to_numpy()[ds.test]
    fps_c = sim.fingerprint_matrix(list(smiles))
    fps_t = sim.fingerprint_matrix(list(test_smis))
    nn = sim.tanimoto_cross(fps_c, fps_t).max(axis=1)
    too_close = nn >= neardup_threshold
    reasons["near_test"] = int((keep & too_close).sum())
    keep &= ~too_close
    return keep, reasons, nn


def build_features(smiles: list[str], columns: list[str]):
    """rdkit2d + morgan_chiral for molecules outside the feature store."""
    from rdkit import Chem

    names2d = [c.split("::", 1)[1] for c in columns if c.startswith("rdkit2d::")]
    rows, ok = [], []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            ok.append(False)
            continue
        vec = np.hstack([features.rdkit_descriptors(mol, names2d),
                         features.morgan_bits(mol).astype(float)])
        rows.append(vec)
        ok.append(True)
    X = np.vstack(rows) if rows else np.zeros((0, len(columns)))
    return X, np.array(ok)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    args = ap.parse_args()

    verify_raw()
    data_cfg = load_config("data.yaml")
    sens = data_cfg["censoring"]["sensitivity_analysis"]
    if not isinstance(sens, dict) or "declared" not in sens:
        raise RuntimeError(
            "configs/data.yaml does not declare this sensitivity analysis; "
            "declare it before running it (DATA_SPEC.md)")

    model_cfg = load_config("model.yaml")
    boot = model_cfg["evaluation"]["bootstrap"]
    seeds = args.seeds if args.seeds is not None else list(model_cfg["seeds"])
    splits = args.splits or HEADLINE

    cen = censored_rows(data_cfg)
    ds0 = dataset.build(splits[0], "M0")
    Xc_all, ok = build_features(cen["SMILES"].tolist(), ds0.columns)
    cen = cen[ok].reset_index(drop=True)
    yc_all = cen["target"].to_numpy(float)
    smis_all = cen["SMILES"].to_numpy()
    src_all = cen["Source"].astype(str).to_numpy()
    # a censored structure already in the cohort would double-count
    in_cohort = np.isin(smis_all, ds0.cohort["canonical_smiles"].to_numpy())
    Xc_all, yc_all = Xc_all[~in_cohort], yc_all[~in_cohort]
    smis_all, src_all = smis_all[~in_cohort], src_all[~in_cohort]
    print(f"censored rows rebuilt: {len(ok)} raw, {int(ok.sum())} parsed, "
          f"{int(in_cohort.sum())} already in the cohort -> {len(yc_all)} candidates")
    print(f"their target values: min {yc_all.min():.2f} max {yc_all.max():.2f} "
          f"median {np.median(yc_all):.2f}  "
          f"({int((yc_all == data_cfg['censoring']['sentinel_value']).sum())} at the "
          f"sentinel)  cohort train median {np.median(ds0.y[ds0.train]):.2f}")
    print("by source: " + ", ".join(
        f"{s}={c}" for s, c in pd.Series(src_all).value_counts().head(5).items()))

    rows, comps, eligibility = [], [], []
    for split in splits:
        ds = dataset.build(split, "M0")
        tr, te = ds.train, ds.test
        if len(te) == 0:
            continue
        g = ds.cohort["inchikey_skeleton"].to_numpy()[te]

        held_out = split.replace("publication_holdout_", "") \
            if split.startswith("publication_holdout_") else None
        keep, reasons, _ = eligible_for_train(smis_all, src_all, ds, held_out)
        Xc, yc = Xc_all[keep], yc_all[keep]
        eligibility.append({"split": split, "n_eligible": int(keep.sum()),
                            "n_candidates": int(len(keep)), **reasons})
        print(f"  {split:44s} eligible censored rows {int(keep.sum())}/{len(keep)} "
              f"(excluded: {reasons})")
        if keep.sum() == 0:
            continue
        base_preds, aug_preds = [], []
        for seed in seeds:
            f_base = models.fit_xgb(ds, seed=seed)
            p_base = models.predict(f_base, ds.X[te])

            # same split, same config, train fold extended with censored rows
            aug = dataset.Dataset(
                X=np.vstack([ds.X, Xc]),
                y=np.concatenate([ds.y, yc]),
                columns=ds.columns,
                split=np.concatenate([ds.split,
                                      np.full(len(yc), dataset.TRAIN)]),
                cohort=ds.cohort, blocks=ds.blocks, split_name=ds.split_name)
            f_aug = models.fit_xgb(aug, seed=seed)
            p_aug = models.predict(f_aug, ds.X[te])

            base_preds.append(p_base)
            aug_preds.append(p_aug)
            for arm, p in (("drop_censored", p_base), ("train_with_censored", p_aug)):
                rows.append({"split": split, "arm": arm, "seed": seed,
                             **metrics.score(ds.y[te], p),
                             "n_train": int((aug.split == dataset.TRAIN).sum())
                             if arm == "train_with_censored" else len(tr)})
            print(f"  {split:44s} seed{seed} drop {metrics.mae(ds.y[te], p_base):.4f} "
                  f"-> with censored {metrics.mae(ds.y[te], p_aug):.4f}")

        ci = metrics.paired_group_bootstrap(
            ds.y[te], np.mean(aug_preds, axis=0), np.mean(base_preds, axis=0), g,
            n_resamples=boot["n_resamples"], seed=boot["seed"])
        comps.append({"split": split, "model": "train_with_censored",
                      "vs": "drop_censored", "d_mae": ci.point,
                      "d_mae_lo": ci.lo, "d_mae_hi": ci.hi,
                      "n_groups": ci.n_groups,
                      "separated_seed_averaged": bool(ci.excludes_zero)})

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "metrics.csv", index=False)
    cdf = pd.DataFrame(comps)
    cdf.to_csv(OUT / "comparisons.csv", index=False)
    pd.DataFrame(eligibility).to_csv(OUT / "eligibility.csv", index=False)
    write_json(OUT / "summary.json", {
        "declaration": {k: str(v) for k, v in sens.items()},
        "eligibility_filters": "censored rows join train only if they are not from "
                               "the held-out publication, their skeleton is absent "
                               "from test, and their nearest test neighbour is "
                               "below 0.9 Tanimoto",
        "n_censored_raw": int(len(ok)),
        "n_censored_candidates": int(len(yc_all)),
        "n_at_sentinel": int((yc_all == data_cfg["censoring"]["sentinel_value"]).sum()),
        "censored_target_median": float(np.median(yc_all)),
        "cohort_train_target_median": float(np.median(ds0.y[ds0.train])),
        "splits": splits, "seeds": seeds,
        "n_splits_where_adding_censored_helped_and_separated":
            int(((cdf.d_mae < 0) & cdf.separated_seed_averaged).sum()) if len(cdf) else 0,
        "n_splits_where_it_hurt_and_separated":
            int(((cdf.d_mae > 0) & cdf.separated_seed_averaged).sum()) if len(cdf) else 0,
        "inputs_sha256": {"configs/data.yaml": sha256(CONFIGS / "data.yaml"),
                          "configs/model.yaml": sha256(CONFIGS / "model.yaml")},
        "environment": env.fingerprint(),
    })
    print(f"\n-> {OUT}")
    if len(cdf):
        print(cdf[["split", "d_mae", "d_mae_lo", "d_mae_hi",
                   "separated_seed_averaged"]].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
