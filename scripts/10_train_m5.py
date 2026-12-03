#!/usr/bin/env python
"""Stage 5 -- M5 late fusion, and the simple stacking comparator.

    python scripts/10_train_m5.py --splits neardup_component_seed0 --seeds 0
    python scripts/10_train_m5.py --headline          # the splits the report leads with

Every branch (M1 tabular, M2 monomer, M3 graph) is fitted on the train rows. The
fusion head is then fitted on the **validation** rows, because that is where the
branches' outputs are out-of-sample.

Why not inner k-fold out-of-fold embeddings, which ARCHITECTURE.md's "simple
stacking using out-of-fold predictions" implies? Cost: it multiplies the branch
fits by the number of inner folds (~7 min per split-seed for M2+M3 alone, times
11 splits times 3 seeds). The validation fold gives genuinely out-of-sample branch
outputs at 1x cost; the price is a smaller fitting set (~1,000 rows) for the head,
and a head that never sees the larger train set. That trade is stated here and in
the report rather than buried.

Missing-modality policy (required by ARCHITECTURE.md): the 3D block is absent for
rows whose source version never carried it, and that absence is by publication,
not at random. Those rows are kept, the three 3D columns are set to zero, and a
``missing_3d`` indicator is appended so the head can learn to disregard them.
Nothing is imputed from other molecules.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cycpep import dataset, dmpnn, env, metrics, models, monomer_lm  # noqa: E402
from cycpep.paths import (  # noqa: E402
    COHORT_CSV,
    CONFIGS,
    DATA_PROCESSED,
    RESULTS,
    load_config,
    sha256,
    write_json,
)

OUT = RESULTS / "10_m5"
PRED = OUT / "predictions"
HEADLINE = [
    "neardup_component_seed0", "neardup_component_seed1", "neardup_component_seed2",
    "publication_holdout_2013_CHUGAI", "publication_holdout_2016_Furukawa",
    "publication_holdout_2018_Naylor", "publication_holdout_2020_Townsend",
    "publication_holdout_2021_Kelly", "publication_holdout_2022_Bhardwaj",
    "publication_holdout_2022_Taechalertpaisarn", "publication_holdout_2024_Faris",
]


def fusion_features(m1_pred, m2_emb, m3_emb, solvent, missing) -> np.ndarray:
    return np.hstack([
        np.asarray(m1_pred, float).reshape(-1, 1),
        np.asarray(m2_emb, float),
        np.asarray(m3_emb, float),
        np.asarray(solvent, float),
        np.asarray(missing, float).reshape(-1, 1),
    ])


def fit_fusion_mlp(Xf, y, cfg, seed: int):
    """Small regularised MLP. Early stopping on a held-out slice of the fit set."""
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("mlp", MLPRegressor(
            hidden_layer_sizes=tuple(cfg["hidden_layers"]),
            alpha=cfg["alpha"], learning_rate_init=cfg["lr"],
            max_iter=cfg["max_iter"], early_stopping=True,
            validation_fraction=cfg["validation_fraction"],
            n_iter_no_change=cfg["n_iter_no_change"], random_state=seed)),
    ])
    pipe.fit(Xf, y)
    return pipe


def fit_stack(preds: np.ndarray, y, seed: int):
    """The comparator: ridge on the branch predictions alone."""
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    pipe = Pipeline([("scale", StandardScaler()),
                     ("ridge", RidgeCV(alphas=np.logspace(-3, 3, 13)))])
    pipe.fit(preds, y)
    return pipe


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=None)
    ap.add_argument("--headline", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    cfg = load_config("model.yaml")
    m5cfg = cfg["m5"]
    boot = cfg["evaluation"]["bootstrap"]
    seeds = args.seeds if args.seeds is not None else list(cfg["seeds"])
    splits = args.splits or (HEADLINE if args.headline else dataset.available_splits())
    tag = f"_{args.tag}" if args.tag else ""
    OUT.mkdir(parents=True, exist_ok=True)
    PRED.mkdir(parents=True, exist_ok=True)

    seq = monomer_lm.load_sequences()
    smiles = pd.read_csv(COHORT_CSV, usecols=["canonical_smiles"]).canonical_smiles
    graphs = [dmpnn.featurise(s, True) for s in smiles]
    solvent, _ = dataset.load_block("solvent3d")
    missing_3d = ~np.isfinite(solvent).all(axis=1)
    solvent_filled = np.where(np.isfinite(solvent), solvent, 0.0)
    print(f"{len(graphs)} graphs; 3D missing for {int(missing_3d.sum())} rows "
          f"({missing_3d.mean():.1%}) -- kept, zeroed, flagged")

    rows, stored, truth = [], {}, {}
    for split in splits:
        ds1 = dataset.build(split, "M1")
        keys = ds1.cohort["structure_key"].to_numpy()
        tr, va, te = ds1.train, ds1.val, ds1.test
        if len(te) == 0 or len(va) < 50:
            print(f"  {split:44s} SKIP (needs a validation fold of >= 50 rows)")
            continue
        truth[split] = {"y": ds1.y[te],
                        "groups": ds1.cohort["inchikey_skeleton"].to_numpy()[te]}

        for seed in seeds:
            done = [PRED / f"{split}__{a}__seed{seed}{tag}.npz"
                    for a in ("M5", "stack", "branch_mean")]
            if all(d.exists() for d in done):
                for a, d in zip(("M5", "stack", "branch_mean"), done):
                    with np.load(d) as z:
                        stored.setdefault((split, a), []).append(z["p_test"])
                print(f"  {split:40s} seed{seed} (cached)")
                continue
            t0 = time.time()
            # ---- branches, fitted on train rows only ----
            f1 = models.fit_xgb(ds1, seed=seed)
            p1 = {part: models.predict(f1, ds1.X[idx])
                  for part, idx in (("val", va), ("test", te))}

            f2 = monomer_lm.fit_m2(keys[tr], ds1.y[tr], keys[va], ds1.y[va], seq,
                                   cfg["m2"], seed=seed, device=args.device)
            p2 = {part: monomer_lm.predict_m2(f2, keys[idx], seq)[0]
                  for part, idx in (("val", va), ("test", te))}
            e2 = {part: monomer_lm.embed_m2(f2, keys[idx], seq)
                  for part, idx in (("val", va), ("test", te))}

            f3 = dmpnn.fit_m3([graphs[i] for i in tr], ds1.y[tr],
                              [graphs[i] for i in va], ds1.y[va], cfg["m3"],
                              seed=seed, device=args.device)
            p3 = {part: dmpnn.predict_m3(f3, [graphs[i] for i in idx])
                  for part, idx in (("val", va), ("test", te))}
            e3 = {part: dmpnn.embed_m3(f3, [graphs[i] for i in idx])
                  for part, idx in (("val", va), ("test", te))}

            # ---- heads, fitted on the validation fold ----
            Xf = {part: fusion_features(p1[part], e2[part], e3[part],
                                        solvent_filled[idx], missing_3d[idx])
                  for part, idx in (("val", va), ("test", te))}
            head = fit_fusion_mlp(Xf["val"], ds1.y[va], m5cfg, seed)
            p_m5 = np.asarray(head.predict(Xf["test"]), float)

            Pv = np.column_stack([p1["val"], p2["val"], p3["val"]])
            Pt = np.column_stack([p1["test"], p2["test"], p3["test"]])
            stack = fit_stack(Pv, ds1.y[va], seed)
            p_stack = np.asarray(stack.predict(Pt), float)
            p_mean = Pt.mean(axis=1)          # the cheapest fusion there is

            secs = round(time.time() - t0, 1)
            for arm, p in (("M5", p_m5), ("stack", p_stack), ("branch_mean", p_mean)):
                np.savez_compressed(
                    PRED / f"{split}__{arm}__seed{seed}{tag}.npz",
                    test_index=te, p_test=p, val_index=va, p_val=np.zeros(0),
                    y_test=ds1.y[te])
                rows.append({
                    "cohort": "full", "split": split, "model": arm, "seed": seed,
                    "part": "test", **metrics.score(ds1.y[te], p),
                    "n_fusion_features": Xf["val"].shape[1],
                    "n_fusion_fit_rows": len(va),
                    "fit_seconds": secs, "n_train": len(tr), "n_val": len(va),
                })
            print(f"  {split:40s} seed{seed} "
                  f"M1 {metrics.mae(ds1.y[te], p1['test']):.4f} "
                  f"M2 {metrics.mae(ds1.y[te], p2['test']):.4f} "
                  f"M3 {metrics.mae(ds1.y[te], p3['test']):.4f} | "
                  f"M5 {metrics.mae(ds1.y[te], p_m5):.4f} "
                  f"stack {metrics.mae(ds1.y[te], p_stack):.4f} "
                  f"mean {metrics.mae(ds1.y[te], p_mean):.4f}  ({secs}s)")

            for arm, p in (("M1", p1["test"]), ("M2", p2["test"]), ("M3", p3["test"]),
                           ("M5", p_m5), ("stack", p_stack), ("branch_mean", p_mean)):
                stored.setdefault((split, arm), []).append(p)

    pd.DataFrame(rows).to_csv(OUT / f"metrics{tag}.csv", index=False)

    pooled, comps = [], []
    for (split, arm), ps in sorted(stored.items()):
        y, g = truth[split]["y"], truth[split]["groups"]
        mean_p = np.mean(ps, axis=0)
        rec = {"cohort": "full", "split": split, "model": arm, "n_seeds": len(ps),
               **metrics.score(y, mean_p), "n_groups": len(np.unique(g))}
        if rec["n_groups"] >= boot["min_groups"]:
            ci = metrics.group_bootstrap(y, mean_p, g,
                                         n_resamples=boot["n_resamples"],
                                         seed=boot["seed"])
            rec |= {"mae_lo": ci.lo, "mae_hi": ci.hi}
        per_seed = [metrics.mae(y, p) for p in ps]
        rec |= {"mae_seed_min": float(np.min(per_seed)),
                "mae_seed_max": float(np.max(per_seed))}
        pooled.append(rec)

        if arm in ("M5", "stack", "branch_mean"):
            for other in ("M1", "M2", "M3", "stack"):
                if other == arm or (split, other) not in stored:
                    continue
                if rec["n_groups"] < boot["min_groups"]:
                    continue
                ci = metrics.paired_group_bootstrap(
                    y, mean_p, np.mean(stored[(split, other)], axis=0), g,
                    n_resamples=boot["n_resamples"], seed=boot["seed"])
                comps.append({"cohort": "full", "split": split, "model": arm,
                              "vs": other, "d_mae": ci.point, "d_mae_lo": ci.lo,
                              "d_mae_hi": ci.hi, "n_groups": ci.n_groups,
                              "separated_seed_averaged": bool(ci.excludes_zero)})

    pd.DataFrame(pooled).to_csv(OUT / f"pooled{tag}.csv", index=False)
    pd.DataFrame(comps).to_csv(OUT / f"comparisons{tag}.csv", index=False)
    write_json(OUT / f"manifest{tag}.json", {
        "splits": splits, "seeds": seeds, "m5_config": m5cfg,
        "fusion_fitted_on": "validation fold (branch outputs are out-of-sample "
                            "there); NOT inner k-fold out-of-fold",
        "missing_modality_policy": "3D columns zeroed with a missing_3d indicator; "
                                   "no cross-molecule imputation",
        "inputs_sha256": {
            "configs/model.yaml": sha256(CONFIGS / "model.yaml"),
            "cohort.csv": sha256(COHORT_CSV),
            "sequences.csv": sha256(DATA_PROCESSED / "sequences.csv"),
            "split_assignments.csv": sha256(DATA_PROCESSED / "split_assignments.csv"),
        },
        "environment": env.fingerprint(),
    })
    print(f"\n{len(rows)} metric rows -> {OUT}")
    if pooled:
        print(pd.DataFrame(pooled)[["split", "model", "mae", "mae_lo", "mae_hi",
                                    "spearman"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
