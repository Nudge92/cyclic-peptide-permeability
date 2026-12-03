#!/usr/bin/env python
"""Stage 2-3 -- train and score the tabular arms on every split.

    python scripts/05_train_tabular.py                     # median, M0, M1, all splits
    python scripts/05_train_tabular.py --models M0 --splits neardup_component_seed0
    python scripts/05_train_tabular.py --models M1 M1+water M1+delta M4 --paired-only

Writes, under results/05_tabular/:
    metrics.csv       one row per (split, model, seed, part)
    pooled.csv        seed-averaged test metrics with group-bootstrap CIs
    comparisons.csv   paired dMAE vs the median baseline and vs the reference arm
    predictions/      per-run test and val predictions, for later stacking/plots
    manifest.json     environment + sha256 of every input that shaped these numbers

Nothing here reads a test row before the configuration is loaded from
configs/model.yaml, and no metric below was tuned on test.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cycpep import dataset, env, metrics, models  # noqa: E402
from cycpep.paths import (  # noqa: E402
    COHORT_CSV,
    CONFIGS,
    DATA_PROCESSED,
    FEATURE_DIR,
    RESULTS,
    load_config,
    sha256,
    write_json,
)

OUT = RESULTS / "05_tabular"
PRED = OUT / "predictions"

#: the arm each model is compared against, beyond the median baseline
REFERENCE_ARM = {
    "M0": "median",
    "M1": "M0",
    "M4": "M1",
    "M1+water": "M1",
    "M1+nonpolar": "M1",
    "M1+delta": "M1",
    "M1+both": "M1",
    "M1+geom": "M1",
    # two references on purpose: against M4 it isolates what real geometry adds to
    # the two PSA columns, against M1 it answers the project's actual question
    "M4geom": ("M4", "M1"),

    # ---- CycPeptMPDB-4D arms -------------------------------------------------
    # Every 4D arm is referenced against M1 (does 3D help at all?) AND against
    # M4-static (does a 100-frame ensemble beat one minimum-energy conformer?).
    # Both references are needed: the first answers the project's question, the
    # second answers the brief's. Leaving either out is how the M3 stereo
    # ablation ended up unjudgeable -- its comparison was simply never generated.
    "M4-static": "M1",
    "M4-summary": ("M1", "M4-static"),
    "M4-water": ("M1", "M4-static"),
    "M4-hexane": ("M1", "M4-static"),
    "M4-delta": ("M1", "M4-static"),
    "M4-ensemble": ("M1", "M4-static"),
    "M4-all3d": ("M1", "M4-ensemble"),
}


def split_families(names: list[str]) -> dict[str, list[str]]:
    fams: dict[str, list[str]] = {}
    for n in names:
        if n.startswith("publication_holdout_"):
            fams.setdefault("publication_holdout", []).append(n)
        else:
            fams.setdefault(n.rsplit("_seed", 1)[0], []).append(n)
    return fams


def run_one(ds: dataset.Dataset, model: str, seed: int, cfg: dict) -> dict:
    """Fit one arm on one split with one seed; return predictions and timings."""
    t0 = time.time()
    if model == "median":
        mb = models.MedianBaseline(cfg["baseline"]["how"]).fit(ds.y[ds.train])
        p_test = mb.predict(len(ds.test))
        p_val = mb.predict(len(ds.val))
        best, nfeat = None, 0
    else:
        fit = models.fit_xgb(ds, seed=seed, cfg=cfg)
        p_test = models.predict(fit, ds.X[ds.test])
        p_val = models.predict(fit, ds.X[ds.val]) if len(ds.val) else np.zeros(0)
        best, nfeat = fit.best_iteration, fit.n_features
    return {
        "p_test": p_test,
        "p_val": p_val,
        "best_iteration": best,
        "n_features": nfeat,
        "fit_seconds": round(time.time() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["median", "M0", "M1"])
    ap.add_argument("--splits", nargs="+", default=None, help="default: all")
    ap.add_argument("--paired-only", action="store_true",
                    help="restrict every arm to rows with complete 3D features, "
                         "so 2D and 3D arms are scored on the identical subset")
    ap.add_argument("--tag", default=None, help="suffix for the output files")
    ap.add_argument("--n-jobs", type=int, default=None,
                    help="override XGBoost n_jobs. Speed only: verified to leave "
                         "predictions bit-identical (max |diff| 0.0e+00 between "
                         "n_jobs 3 and 6), so it does not touch the frozen "
                         "configs/model.yaml lineage. Set it to the machine's "
                         "PHYSICAL core count -- this box has 8 physical cores "
                         "behind 16 SMT threads and n_jobs=16 measured 22-28x "
                         "SLOWER than n_jobs=8.")
    args = ap.parse_args()

    cfg = load_config("model.yaml")
    if args.n_jobs:
        cfg["xgboost"]["n_jobs"] = args.n_jobs
        print(f"XGBoost n_jobs override: {args.n_jobs} (speed only; predictions "
              f"are unchanged -- verified bit-identical across n_jobs)")
    boot = cfg["evaluation"]["bootstrap"]
    seeds = list(cfg["seeds"])
    splits = args.splits or dataset.available_splits()
    tag = f"_{args.tag}" if args.tag else ""

    OUT.mkdir(parents=True, exist_ok=True)
    PRED.mkdir(parents=True, exist_ok=True)

    # the 3D-paired cohort: rows M4 can actually use. EXPERIMENTS.md asks for
    # "all feasible models on same 3D-paired cohort with identical split
    # assignments", so the mask comes from the solvent3d block, once, for all arms.
    paired_mask = None
    if args.paired_only:
        # intersect over every 3D block any requested arm uses, so all arms are
        # scored on identical rows even when they use different 3D blocks
        needed = {b for m in args.models
                  for b in dataset.MODEL_FEATURE_SETS.get(m, [])
                  if b.split(":")[0] in dataset.THREE_D_BLOCKS}
        needed = needed or {"solvent3d"}
        paired_mask = np.ones(len(dataset.load_cohort()), bool)
        for block in sorted({b.split(":")[0] for b in needed}):
            Xb, _ = dataset.load_block(block)
            paired_mask &= np.isfinite(Xb).all(axis=1)
            print(f"  {block}: {int(np.isfinite(Xb).all(axis=1).sum())} complete rows")
        print(f"3D-paired cohort: {int(paired_mask.sum())} rows")

    rows: list[dict] = []
    stored: dict[tuple[str, str], dict] = {}   # (split, model) -> seed-averaged test pred
    truth: dict[str, dict] = {}

    for split in splits:
        # one Dataset per feature set, but split assignments come from the same file
        per_model_ds = {}
        for model in args.models:
            blocks = "M0" if model == "median" else model   # median needs no features
            ds = dataset.build(split, blocks)
            if paired_mask is not None:
                ds.split[~paired_mask] = dataset.EXCLUDED
            per_model_ds[model] = ds

        ref = per_model_ds[args.models[0]]
        g_test = ref.cohort["inchikey_skeleton"].to_numpy()[ref.test]
        truth[split] = {"y_test": ref.y[ref.test], "groups": g_test,
                        "n_test": len(ref.test)}

        for model in args.models:
            ds = per_model_ds[model]
            if len(ds.test) == 0:
                print(f"  {split:44s} {model:12s} SKIP (no test rows)")
                continue
            if not np.array_equal(ds.test, ref.test):
                raise RuntimeError(
                    f"{model} on {split}: test rows differ from {args.models[0]}. "
                    "Arms must be scored on identical rows -- use --paired-only."
                )
            use_seeds = [seeds[0]] if model == "median" else seeds
            preds = []
            for seed in use_seeds:
                r = run_one(ds, model, seed, cfg)
                preds.append(r["p_test"])
                np.savez_compressed(
                    PRED / f"{split}__{model}__seed{seed}{tag}.npz",
                    test_index=ds.test, p_test=r["p_test"],
                    val_index=ds.val, p_val=r["p_val"],
                    y_test=ds.y[ds.test],
                )
                for part, idx, p in (("test", ds.test, r["p_test"]),
                                     ("val", ds.val, r["p_val"])):
                    if len(idx) == 0:
                        continue
                    rows.append({
                        "cohort": "3d_paired" if paired_mask is not None else "full",
                        "split": split, "family": split_families([split]).popitem()[0],
                        "model": model, "seed": seed, "part": part,
                        **metrics.score(ds.y[idx], p),
                        "best_iteration": r["best_iteration"],
                        "n_features": r["n_features"],
                        "fit_seconds": r["fit_seconds"],
                        "n_train": len(ds.train), "n_val": len(ds.val),
                    })
                print(f"  {split:44s} {model:12s} seed{seed} "
                      f"MAE {metrics.mae(ds.y[ds.test], r['p_test']):.4f} "
                      f"({r['fit_seconds']}s)")
            stored[(split, model)] = {
                "mean": np.mean(preds, axis=0),
                "per_seed": preds,
                "seeds": use_seeds,
            }

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(OUT / f"metrics{tag}.csv", index=False)

    # ---- seed-averaged test metrics with a group bootstrap CI ----------------
    pooled = []
    for (split, model), s in sorted(stored.items()):
        y, g = truth[split]["y_test"], truth[split]["groups"]
        rec = {"cohort": "3d_paired" if paired_mask is not None else "full",
               "split": split, "model": model, "n_seeds": len(s["seeds"]),
               **metrics.score(y, s["mean"])}
        n_groups = len(np.unique(g))
        rec["n_groups"] = n_groups
        if n_groups >= boot["min_groups"]:
            ci = metrics.group_bootstrap(
                y, s["mean"], g, metric="mae",
                n_resamples=boot["n_resamples"], seed=boot["seed"])
            rec |= {"mae_lo": ci.lo, "mae_hi": ci.hi}
        else:
            rec |= {"mae_lo": None, "mae_hi": None}
        per_seed = [metrics.mae(y, p) for p in s["per_seed"]]
        rec["mae_seed_min"] = float(np.min(per_seed))
        rec["mae_seed_max"] = float(np.max(per_seed))
        pooled.append(rec)
    pooled_df = pd.DataFrame(pooled)
    pooled_df.to_csv(OUT / f"pooled{tag}.csv", index=False)

    # ---- paired comparisons -------------------------------------------------
    # Reported two ways on purpose: on the seed-averaged prediction, and per seed.
    # These can disagree, and when they do the honest answer is "not separated".
    comps = []
    for (split, model), s in sorted(stored.items()):
        refs = REFERENCE_ARM.get(model)
        refs = (refs,) if (refs is None or isinstance(refs, str)) else tuple(refs)
        for other in {"median", *refs} - {None, model}:
            if (split, other) not in stored:
                continue
            y, g = truth[split]["y_test"], truth[split]["groups"]
            if len(np.unique(g)) < boot["min_groups"]:
                continue
            o = stored[(split, other)]
            ci = metrics.paired_group_bootstrap(
                y, s["mean"], o["mean"], g, metric="mae",
                n_resamples=boot["n_resamples"], seed=boot["seed"])
            # same test, seed by seed
            per_seed_sep = []
            for pa in s["per_seed"]:
                for pb in o["per_seed"]:
                    c = metrics.paired_group_bootstrap(
                        y, pa, pb, g, metric="mae",
                        n_resamples=max(200, boot["n_resamples"] // 4),
                        seed=boot["seed"])
                    per_seed_sep.append(c.excludes_zero)
            comps.append({
                "cohort": "3d_paired" if paired_mask is not None else "full",
                "split": split, "model": model, "vs": other,
                "d_mae": ci.point, "d_mae_lo": ci.lo, "d_mae_hi": ci.hi,
                "n_groups": ci.n_groups,
                "separated_seed_averaged": bool(ci.excludes_zero),
                "separated_all_seed_pairs": bool(all(per_seed_sep)) if per_seed_sep else None,
                "n_seed_pairs": len(per_seed_sep),
            })
    comp_df = pd.DataFrame(comps)
    comp_df.to_csv(OUT / f"comparisons{tag}.csv", index=False)

    write_json(OUT / f"manifest{tag}.json", {
        "models": args.models,
        "splits": splits,
        "seeds": seeds,
        "paired_only": bool(args.paired_only),
        "noise_floor_log_units": cfg["evaluation"]["noise_floor_log_units"],
        "n_runs": int(len(metrics_df[metrics_df.part == "test"])),
        "inputs_sha256": {
            "configs/model.yaml": sha256(CONFIGS / "model.yaml"),
            "configs/data.yaml": sha256(CONFIGS / "data.yaml"),
            "cohort.csv": sha256(COHORT_CSV),
            "split_assignments.csv": sha256(DATA_PROCESSED / "split_assignments.csv"),
            "features_manifest.json": sha256(FEATURE_DIR / "features_manifest.json"),
        },
        "environment": env.fingerprint(),
    })

    print(f"\n{len(metrics_df)} metric rows -> {OUT}")
    test = pooled_df.sort_values(["split", "mae"])
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(test[["split", "model", "mae", "mae_lo", "mae_hi", "rmse",
                    "spearman", "n", "n_groups"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
