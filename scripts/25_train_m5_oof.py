#!/usr/bin/env python
"""M5 v2 -- four-branch multi-modal fusion on OUT-OF-FOLD branch predictions.

    python scripts/25_train_m5_oof.py --folds 5

What changed from scripts/10_train_m5.py, and why:

1. **Out-of-fold, not the validation fold.** The old head was fitted on the
   validation rows because that was the cheap way to get out-of-sample branch
   outputs. The brief now requires out-of-fold predictions explicitly, so the
   branches are refitted K times over the training rows and each row gets a
   prediction from a model that never saw it. Cost is K x the branch fits:
   measured 80 s for one full set of four branches (M1 4.8 s, M4 2.4 s,
   M2 47.3 s, M3 25.9 s), so K=5 is ~6.7 min per split-seed.

2. **The inner folds are grouped by skeleton.** A plain KFold would put
   stereoisomers of one skeleton on both sides of an inner split -- this cohort
   averages 2.5 structures per skeleton -- and the OOF predictions would come
   back optimistic. GroupKFold on ``inchikey_skeleton`` closes that.

3. **M4 is a branch.** The brief: "do not sign off a model that has dropped
   M4's 3D information as the final M5." The old M5 had three branches and folded the three
   single-conformer PSA columns in as raw features; here M4-ensemble (the
   100-frame MD block) is a branch in its own right.

4. **Publication holdouts become usable.** The old design needed a validation
   fold, which those splits do not have, so M5 simply skipped them. OOF is built
   from training rows, so the hardest splits are now in scope -- for the four
   publications that have 4D data at all.

Four fusion heads are compared on identical rows: branch_mean (no parameters),
ridge stack (on predictions only), feature fusion (predictions + embeddings +
the 4D block), and the MLP head.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from cycpep import dataset, dmpnn, metrics, models, monomer_lm  # noqa: E402
from cycpep.paths import COHORT_CSV, RESULTS, load_config, sha256, write_json  # noqa: E402

OUT = RESULTS / "25_m5_oof"
PRED = OUT / "predictions"

#: neardup splits plus every publication holdout that actually has 4D data
SPLITS = [
    "neardup_component_seed0", "neardup_component_seed1", "neardup_component_seed2",
    "publication_holdout_2016_Furukawa", "publication_holdout_2018_Naylor",
    "publication_holdout_2020_Townsend", "publication_holdout_2021_Kelly",
]
ARMS = ["branch_mean", "stack", "feat_fusion", "mlp_fusion",
        "feat_fusion_oofembed_CONTROL", "mlp_fusion_oofembed_CONTROL",
        "M1", "M2", "M3", "M4"]


def machine_label() -> str:
    """A short, stable name for the machine these numbers were measured on.

    Written into every metrics row. The project's own measurements show that the
    same seed on the same machine can move M3's MAE by 0.22, so rows from two
    machines must never be averaged together by accident. A column is the only
    thing that makes that mistake visible.
    """
    import platform
    import torch
    gpu = "nogpu"
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0).replace("NVIDIA ", "").replace(" ", "")
    return f"{platform.node()}_{gpu}"


def flush_rows(out_csv: Path, new_rows: list[dict]) -> None:
    """Append finished metric rows to disk now, not at the end of the run.

    The first version of this script held every row in a list and wrote once,
    after all splits. A 3.5 h run stopped partway therefore produced no metrics
    file at all. On rented hardware that is paid-for work thrown away, so each
    split-seed now lands on disk as soon as it is scored.
    """
    if not new_rows:
        return
    df = pd.DataFrame(new_rows)
    header = not out_csv.exists()
    df.to_csv(out_csv, mode="a", header=header, index=False)


def _m3_builder():
    spec = importlib.util.spec_from_file_location("m3s", ROOT / "scripts" / "09_train_m3.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_graphs


def fit_branches(ds1, ds4, tr_idx, pred_idx, graphs, seq, keys, cfg, seed, device):
    """Fit all four branches on tr_idx; return predictions+embeddings on pred_idx."""
    out = {}
    f1 = models.fit_xgb_on(ds1, tr_idx, seed=seed) if hasattr(models, "fit_xgb_on") \
        else _fit_xgb_rows(ds1, tr_idx, seed, cfg)
    out["M1"] = models.predict(f1, ds1.X[pred_idx])

    f4 = _fit_xgb_rows(ds4, tr_idx, seed, cfg)
    out["M4"] = models.predict(f4, ds4.X[pred_idx])

    # the neural branches need an inner validation slice for early stopping;
    # take it from the fitting rows, never from the rows being predicted
    rng = np.random.default_rng(seed)
    perm = rng.permutation(tr_idx)
    cut = max(50, int(0.15 * len(perm)))
    inner_va, inner_tr = perm[:cut], perm[cut:]

    f2 = monomer_lm.fit_m2(keys[inner_tr], ds1.y[inner_tr], keys[inner_va],
                           ds1.y[inner_va], seq, cfg["m2"], seed=seed, device=device)
    out["M2"] = monomer_lm.predict_m2(f2, keys[pred_idx], seq)[0]
    out["E2"] = monomer_lm.embed_m2(f2, keys[pred_idx], seq)

    f3 = dmpnn.fit_m3([graphs[i] for i in inner_tr], ds1.y[inner_tr],
                      [graphs[i] for i in inner_va], ds1.y[inner_va],
                      cfg["m3"], seed=seed, device=device)
    out["M3"] = dmpnn.predict_m3(f3, [graphs[i] for i in pred_idx])
    out["E3"] = dmpnn.embed_m3(f3, [graphs[i] for i in pred_idx])
    return out


def _fit_xgb_rows(ds, rows, seed, cfg):
    """fit_xgb on an arbitrary row subset, with its own early-stopping slice."""
    import copy
    sub = copy.copy(ds)
    split = np.full(len(ds.y), dataset.EXCLUDED)
    rng = np.random.default_rng(seed + 991)
    perm = rng.permutation(rows)
    cut = max(50, int(0.15 * len(perm)))
    split[perm[cut:]] = dataset.TRAIN
    split[perm[:cut]] = dataset.VAL
    sub.split = split
    return models.fit_xgb(sub, seed=seed)


def heads(train_P, train_E2, train_E3, train_X4, y_tr,
          test_P, test_E2, test_E3, test_X4, m5cfg, seed):
    """Four fusion heads, all fitted on the same out-of-fold matrix."""
    from sklearn.linear_model import RidgeCV
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    res = {}
    res["branch_mean"] = test_P.mean(axis=1)

    ridge = Pipeline([("s", StandardScaler()),
                      ("r", RidgeCV(alphas=np.logspace(-3, 3, 13)))])
    ridge.fit(train_P, y_tr)
    res["stack"] = np.asarray(ridge.predict(test_P), float)

    # Two feature-fusion variants on purpose, as a controlled test of whether
    # branch EMBEDDINGS can be used out-of-fold at all. Predictions can: every
    # fold's model estimates the same y, so the columns mean the same thing.
    # Embeddings cannot: dimension 5 of fold 1's encoder and dimension 5 of
    # fold 2's encoder are unrelated coordinates, and the test-time embedding
    # comes from a third model again. Stacking them produces an incoherent
    # design matrix. The "noemb" variant is the control.
    # MEASURED, not assumed: including out-of-fold embeddings gives MAE 110.5
    # (ridge) and 2469.9 (MLP) where excluding them gives 0.268 and 0.318 on the
    # same rows, and the broken variant swings between 2.5 and 110 across reruns
    # -- the signature of a degenerate design matrix. So "feature fusion" here
    # means branch predictions plus the raw 4D block. The embedding variant is
    # kept as a labelled negative control, not as a candidate model.
    variants = {
        "feat_fusion": (np.hstack([train_P, train_X4]),
                        np.hstack([test_P, test_X4])),
        "feat_fusion_oofembed_CONTROL": (
            np.hstack([train_P, train_E2, train_E3, train_X4]),
            np.hstack([test_P, test_E2, test_E3, test_X4])),
    }
    for name, (Ztr_, Zte_) in variants.items():
        ff = Pipeline([("s", StandardScaler()),
                       ("r", RidgeCV(alphas=np.logspace(-3, 3, 13)))])
        ff.fit(Ztr_, y_tr)
        res[name] = np.asarray(ff.predict(Zte_), float)
    Ztr, Zte = variants["feat_fusion"]          # the MLP head uses the sound one

    mlp = Pipeline([("s", StandardScaler()),
                    ("m", MLPRegressor(hidden_layer_sizes=tuple(m5cfg["hidden_layers"]),
                                       alpha=m5cfg["alpha"],
                                       learning_rate_init=m5cfg["lr"],
                                       max_iter=m5cfg["max_iter"], early_stopping=True,
                                       validation_fraction=m5cfg["validation_fraction"],
                                       n_iter_no_change=m5cfg["n_iter_no_change"],
                                       random_state=seed))])
    mlp.fit(Ztr, y_tr)
    res["mlp_fusion"] = np.asarray(mlp.predict(Zte), float)

    Ztr2, Zte2 = variants["feat_fusion_oofembed_CONTROL"]
    mlp2 = Pipeline([("s", StandardScaler()),
                     ("m", MLPRegressor(hidden_layer_sizes=tuple(m5cfg["hidden_layers"]),
                                        alpha=m5cfg["alpha"],
                                        learning_rate_init=m5cfg["lr"],
                                        max_iter=m5cfg["max_iter"], early_stopping=True,
                                        validation_fraction=m5cfg["validation_fraction"],
                                        n_iter_no_change=m5cfg["n_iter_no_change"],
                                        random_state=seed))])
    mlp2.fit(Ztr2, y_tr)
    res["mlp_fusion_oofembed_CONTROL"] = np.asarray(mlp2.predict(Zte2), float)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--splits", nargs="+", default=SPLITS)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--machine", default="",
                    help="label for the machine; blank = derive from hostname+GPU")
    ap.add_argument("--no-m4", action="store_true",
                    help="ablation: build the fusion WITHOUT any of M4's 3D information\n"
                         "         -- neither its branch prediction nor the raw 4D block.\n"
                         "         The brief forbids shipping this as the final M5; it exists\n"
                         "         only to measure what M4's 3D information contributes.")
    ap.add_argument("--tag", default="",
                    help="suffix for every output file, e.g. --tag pod. Keeps a run on\n                         rented hardware from overwriting the locally measured results,\n                         which the brief requires be preserved.")
    args = ap.parse_args()

    from sklearn.model_selection import GroupKFold
    OUT.mkdir(parents=True, exist_ok=True)
    PRED.mkdir(parents=True, exist_ok=True)
    cfg = load_config("model.yaml")
    m5cfg = cfg["m5"]
    boot = cfg["evaluation"]["bootstrap"]

    seq = monomer_lm.load_sequences()
    smiles = pd.read_csv(COHORT_CSV, usecols=["canonical_smiles"]).canonical_smiles.tolist()
    graphs, failed = _m3_builder()(smiles, True)
    assert not failed, f"{len(failed)} molecules failed graph featurisation"

    rows = []
    MACHINE = args.machine or machine_label()
    BRANCHES = ("M1", "M2", "M3") if args.no_m4 else ("M1", "M2", "M3", "M4")
    if args.no_m4:
        print("ablation: every piece of M4 3D information is removed (branch "
              "prediction and raw 4D block). This result is NOT the final M5.")
    SUF = f"_{args.tag}" if args.tag else ""
    print(f"machine label: {MACHINE}" + (f" | output suffix {SUF}" if SUF else ""))
    for split in args.splits:
        ds1 = dataset.build(split, "M1")
        ds4 = dataset.build(split, "M4-ensemble")
        keys = ds1.cohort["structure_key"].to_numpy()
        groups_all = ds1.groups("skeleton")

        # M4 defines the usable rows: a row without 4D cannot enter a model that
        # has a 4D branch, and every arm must be scored on identical rows.
        ok = np.isfinite(ds4.X).all(axis=1)
        tr = np.array([i for i in ds1.train if ok[i]])
        te = np.array([i for i in ds1.test if ok[i]])
        if len(te) < 30 or len(tr) < 200:
            print(f"  {split:44s} SKIP (rows with 4D: train {len(tr)} / test {len(te)})")
            continue
        print(f"\n{split}  train {len(tr)} test {len(te)} "
              f"(rows without 4D dropped: train -{len(ds1.train)-len(tr)}, test -{len(ds1.test)-len(te)})")

        for seed in args.seeds:
            tag = PRED / f"{split}__mlp_fusion__seed{seed}{SUF}.npz"
            if tag.exists():
                print(f"  seed{seed} (cached)"); continue
            t0 = time.time()
            n_splits = min(args.folds, len(np.unique(groups_all[tr])))
            gkf = GroupKFold(n_splits=n_splits)
            oof = {k: np.full(len(tr), np.nan) for k in ("M1", "M2", "M3", "M4")}
            oofE2 = oofE3 = None
            for fold, (a, b) in enumerate(gkf.split(tr, groups=groups_all[tr]), 1):
                p = fit_branches(ds1, ds4, tr[a], tr[b], graphs, seq, keys,
                                 cfg, seed, args.device)
                for k in ("M1", "M2", "M3", "M4"):
                    oof[k][b] = p[k]
                if oofE2 is None:
                    oofE2 = np.zeros((len(tr), p["E2"].shape[1]))
                    oofE3 = np.zeros((len(tr), p["E3"].shape[1]))
                oofE2[b], oofE3[b] = p["E2"], p["E3"]
                print(f"    fold {fold}/{n_splits}  {time.time()-t0:.0f}s", flush=True)
            assert not any(np.isnan(v).any() for v in oof.values()), "a cell in the OOF matrix is empty"

            full = fit_branches(ds1, ds4, tr, te, graphs, seq, keys, cfg, seed, args.device)
            Ptr = np.column_stack([oof[k] for k in BRANCHES])
            Pte = np.column_stack([full[k] for k in BRANCHES])
            # dropping the branch but keeping the raw 4D columns would leave the
            # 3D information in through the back door, so both go.
            X4tr = np.zeros((len(tr), 0)) if args.no_m4 else ds4.X[tr][:, -64:]
            X4te = np.zeros((len(te), 0)) if args.no_m4 else ds4.X[te][:, -64:]
            fused = heads(Ptr, oofE2, oofE3, X4tr, ds1.y[tr],
                          Pte, full["E2"], full["E3"], X4te,
                          m5cfg, seed)
            for k in ("M1", "M2", "M3", "M4"):   # baselines, recorded either way
                fused[k] = full[k]

            secs = round(time.time() - t0, 1)
            for arm, p in fused.items():
                np.savez_compressed(PRED / f"{split}__{arm}__seed{seed}{SUF}.npz",
                                    test_index=te, p_test=p, y_test=ds1.y[te])
                m = metrics.score(ds1.y[te], p)
                rows.append({"split": split, "model": arm, "seed": seed, "part": "test",
                             "machine": MACHINE, "fusion_branches": "+".join(BRANCHES),
                             "n": len(te), "n_train": len(tr), "folds": n_splits,
                             "fit_seconds": secs, **m})
                print(f"    {arm:12s} MAE {m['mae']:.4f}")
            flush_rows(OUT / f"metrics{SUF}.csv", rows[-len(fused):])
    if rows:
        # every row was already appended by flush_rows as its split-seed
        # finished; writing them again here would duplicate the table.
        f = OUT / f"metrics{SUF}.csv"
        n_disk = len(pd.read_csv(f)) if f.exists() else 0
        print(f"\n{len(rows)} metric rows this run / {n_disk} on disk -> {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
