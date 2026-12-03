#!/usr/bin/env python
"""Stage 3 -- M3, the D-MPNN, plus its stereo ablation.

    python scripts/09_train_m3.py --splits neardup_component_seed0 --seeds 0 --epochs 3
    python scripts/09_train_m3.py --arms M3 M3-nostereo --splits <...>

``M3-nostereo`` rebuilds the graphs without chirality or E/Z and is the control
for the claim that stereochemistry matters here: the cohort's 6,861 structures
collapse to 3,214 connectivity skeletons, so if the two arms score the same, the
graph model is not using the stereo information it was given.

Outputs mirror results/05_tabular/ and results/07_m2/.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cycpep import dataset, dmpnn, env, metrics  # noqa: E402
from cycpep.paths import (  # noqa: E402
    COHORT_CSV,
    CONFIGS,
    DATA_PROCESSED,
    RESULTS,
    load_config,
    sha256,
    write_json,
)

OUT = RESULTS / "09_m3"
PRED = OUT / "predictions"
STAGE_PRED = [RESULTS / "05_tabular" / "predictions", RESULTS / "07_m2" / "predictions"]


def build_graphs(smiles: list[str], include_stereo: bool):
    graphs, failed = [], []
    for i, s in enumerate(smiles):
        try:
            graphs.append(dmpnn.featurise(s, include_stereo))
        except ValueError as exc:
            graphs.append(None)
            failed.append({"row": i, "error": str(exc)})
    return graphs, failed


def load_other(split: str, model: str, seeds):
    preds, index = [], None
    for d in STAGE_PRED:
        for s in seeds:
            p = d / f"{split}__{model}__seed{s}.npz"
            if not p.exists():
                continue
            with np.load(p) as z:
                if index is None:
                    index = z["test_index"]
                preds.append(z["p_test"])
    if not preds:
        return None, None
    return np.mean(preds, axis=0), index


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["M3"],
                    choices=["M3", "M3-nostereo"])
    ap.add_argument("--splits", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--deterministic", action="store_true",
                    help="turn off nondeterministic CUDA kernels. A same-seed "
                         "refit then becomes bit-identical, but slower. Default "
                         "off reproduces the results from before 2026-12-01.")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    cfg = load_config("model.yaml")
    m3cfg = dict(cfg["m3"])
    if args.epochs:
        m3cfg["epochs"] = args.epochs
    boot = cfg["evaluation"]["bootstrap"]
    seeds = args.seeds if args.seeds is not None else list(cfg["seeds"])
    splits = args.splits or dataset.available_splits()
    tag = f"_{args.tag}" if args.tag else ""
    OUT.mkdir(parents=True, exist_ok=True)
    PRED.mkdir(parents=True, exist_ok=True)

    # Stop before training if this interpreter cannot extend what is already
    # here.  On 2026-12-01 a queue ran under the miniforge base python instead
    # of .venv (different rdkit and numpy) and 170 files had to be thrown away;
    # the descriptor-list hash the dataset loader checks was identical in both,
    # so nothing caught it.  This check looks at the versions themselves.
    env.assert_can_append(OUT / f"manifest{tag}.json", label=f"tag={tag or 'none'}")

    cohort = pd.read_csv(COHORT_CSV, usecols=["canonical_smiles"])
    smiles = cohort.canonical_smiles.tolist()
    cache, failures = {}, {}
    for arm in args.arms:
        stereo = arm == "M3"
        t0 = time.time()
        cache[arm], failures[arm] = build_graphs(smiles, stereo)
        print(f"featurised {len(smiles)} molecules for {arm} "
              f"(stereo={stereo}) in {time.time() - t0:.1f}s, "
              f"{len(failures[arm])} failures")

    rows, stored, truth = [], {}, {}
    for split in splits:
        ds = dataset.build(split, "M0")
        tr, va, te = ds.train, ds.val, ds.test
        if len(te) == 0 or len(tr) == 0:
            print(f"  {split:44s} SKIP (empty fold)")
            continue
        truth[split] = {"y": ds.y[te],
                        "groups": ds.cohort["inchikey_skeleton"].to_numpy()[te]}
        for arm in args.arms:
            graphs = cache[arm]
            if any(graphs[i] is None for i in np.concatenate([tr, va, te])):
                print(f"  {split:44s} {arm} SKIP (unfeaturisable molecule in fold)")
                continue
            preds = []
            for seed in seeds:
                cached = PRED / f"{split}__{arm}__seed{seed}{tag}.npz"
                if cached.exists():
                    with np.load(cached) as z:
                        if not np.array_equal(z["test_index"], te):
                            raise RuntimeError(
                                f"{cached.name} was written for different test "
                                "rows; delete it and rerun")
                        preds.append(z["p_test"])
                    rows.append({
                        "cohort": "full", "split": split, "model": arm,
                        "seed": seed, "part": "test",
                        **metrics.score(ds.y[te], preds[-1]), "resumed": True,
                    })
                    print(f"  {split:44s} {arm:12s} seed{seed} MAE "
                          f"{metrics.mae(ds.y[te], preds[-1]):.4f} (cached)")
                    continue
                t0 = time.time()
                fit = dmpnn.fit_m3(
                    [graphs[i] for i in tr], ds.y[tr],
                    [graphs[i] for i in va], ds.y[va], m3cfg,
                    seed=seed, device=args.device,
                    include_stereo=(arm == "M3"), verbose=args.verbose,
                    deterministic=args.deterministic)
                p_test = dmpnn.predict_m3(fit, [graphs[i] for i in te])
                p_val = dmpnn.predict_m3(fit, [graphs[i] for i in va]) if len(va) \
                    else np.zeros(0)
                secs = round(time.time() - t0, 1)
                preds.append(p_test)
                np.savez_compressed(
                    PRED / f"{split}__{arm}__seed{seed}{tag}.npz",
                    test_index=te, p_test=p_test, val_index=va, p_val=p_val,
                    y_test=ds.y[te])
                rows.append({
                    "cohort": "full",
                    "split": split, "model": arm, "seed": seed, "part": "test",
                    **metrics.score(ds.y[te], p_test),
                    "best_epoch": fit.best_epoch, "epochs_run": fit.epochs_run,
                    "best_val_mae": fit.best_val_mae,
                    "model_selection": fit.model_selection, "n_params": fit.n_params,
                    "device": fit.device, "fit_seconds": secs,
                    "n_train": len(tr), "n_val": len(va),
                })
                print(f"  {split:44s} {arm:12s} seed{seed} MAE "
                      f"{metrics.mae(ds.y[te], p_test):.4f} "
                      f"(epoch {fit.best_epoch}/{fit.epochs_run}, {secs}s)")
            stored[(split, arm)] = {"mean": np.mean(preds, axis=0),
                                    "per_seed": preds, "test_index": te}

    pd.DataFrame(rows).to_csv(OUT / f"metrics{tag}.csv", index=False)

    pooled, comps = [], []
    for (split, arm), s in sorted(stored.items()):
        y, g = truth[split]["y"], truth[split]["groups"]
        rec = {"cohort": "full", "split": split, "model": arm, "n_seeds": len(s["per_seed"]),
               **metrics.score(y, s["mean"]), "n_groups": len(np.unique(g))}
        if rec["n_groups"] >= boot["min_groups"]:
            ci = metrics.group_bootstrap(y, s["mean"], g,
                                         n_resamples=boot["n_resamples"],
                                         seed=boot["seed"])
            rec |= {"mae_lo": ci.lo, "mae_hi": ci.hi}
        per_seed = [metrics.mae(y, p) for p in s["per_seed"]]
        rec |= {"mae_seed_min": float(np.min(per_seed)),
                "mae_seed_max": float(np.max(per_seed))}
        pooled.append(rec)

        others = ["median", "M0", "M1", "M2"]
        if arm == "M3":
            others.append("M3-nostereo")
        for other in others:
            if other == "M3-nostereo" and (split, other) in stored:
                p_other = stored[(split, other)]["mean"]
            else:
                p_other, idx = load_other(split, other, list(cfg["seeds"]))
                if p_other is None:
                    continue
                if not np.array_equal(idx, s["test_index"]):
                    raise RuntimeError(f"{split}: {other} test rows differ from {arm}")
            if rec["n_groups"] < boot["min_groups"]:
                continue
            ci = metrics.paired_group_bootstrap(
                y, s["mean"], p_other, g, n_resamples=boot["n_resamples"],
                seed=boot["seed"])
            comps.append({"cohort": "full", "split": split, "model": arm,
                          "vs": other,
                          "d_mae": ci.point, "d_mae_lo": ci.lo, "d_mae_hi": ci.hi,
                          "n_groups": ci.n_groups,
                          "separated_seed_averaged": bool(ci.excludes_zero)})

    pd.DataFrame(pooled).to_csv(OUT / f"pooled{tag}.csv", index=False)
    pd.DataFrame(comps).to_csv(OUT / f"comparisons{tag}.csv", index=False)
    write_json(OUT / f"manifest{tag}.json", {
        "arms": args.arms, "splits": splits, "seeds": seeds, "m3_config": m3cfg,
        "implementation": "own PyTorch D-MPNN (src/cycpep/dmpnn.py); "
                          "NOT the chemprop package",
        "featurisation_failures": {k: v[:10] for k, v in failures.items()},
        "inputs_sha256": {
            "configs/model.yaml": sha256(CONFIGS / "model.yaml"),
            "cohort.csv": sha256(COHORT_CSV),
            "split_assignments.csv": sha256(DATA_PROCESSED / "split_assignments.csv"),
        },
        "environment": env.fingerprint(),
    })
    print(f"\n{len(rows)} metric rows -> {OUT}")
    if pooled:
        print(pd.DataFrame(pooled)[["split", "model", "mae", "mae_lo", "mae_hi",
                                    "spearman", "n"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
