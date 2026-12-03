#!/usr/bin/env python
"""Stage 3 -- M2, the monomer Transformer.

    python scripts/07_train_m2.py --splits neardup_component_seed0 --seeds 0
    python scripts/07_train_m2.py                      # every split, every seed

Outputs mirror results/05_tabular/ so the arms can be compared directly:
    results/07_m2/metrics.csv, pooled.csv, comparisons.csv, diagnostics.csv
    results/07_m2/predictions/<split>__M2__seed<k>.npz
Paired comparisons reuse the stored M0/M1/median predictions from stage 05 and
assert that the test rows are identical before comparing anything.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cycpep import dataset, env, metrics, monomer_lm  # noqa: E402
from cycpep.paths import (  # noqa: E402
    COHORT_CSV,
    CONFIGS,
    DATA_PROCESSED,
    RESULTS,
    load_config,
    sha256,
    write_json,
)

OUT = RESULTS / "07_m2"
PRED = OUT / "predictions"
TABULAR_PRED = RESULTS / "05_tabular" / "predictions"


def load_stage05(split: str, model: str, seeds: list[int]):
    """Seed-averaged test predictions of an arm from stage 05, or None."""
    preds, index = [], None
    for s in seeds:
        p = TABULAR_PRED / f"{split}__{model}__seed{s}.npz"
        if not p.exists():
            continue
        with np.load(p) as z:
            if index is None:
                index = z["test_index"]
            elif not np.array_equal(index, z["test_index"]):
                raise RuntimeError(f"{p.name}: test rows differ between seeds")
            preds.append(z["p_test"])
    if not preds:
        return None, None
    return np.mean(preds, axis=0), index


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None, help="override, for smoke tests")
    ap.add_argument("--device", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    cfg = load_config("model.yaml")
    m2cfg = dict(cfg["m2"])
    if args.epochs:
        m2cfg["epochs"] = args.epochs
    boot = cfg["evaluation"]["bootstrap"]
    seeds = args.seeds if args.seeds is not None else list(cfg["seeds"])
    splits = args.splits or dataset.available_splits()
    tag = f"_{args.tag}" if args.tag else ""

    OUT.mkdir(parents=True, exist_ok=True)
    PRED.mkdir(parents=True, exist_ok=True)
    seq = monomer_lm.load_sequences()

    rows, diags, stored, truth = [], [], {}, {}
    for split in splits:
        ds = dataset.build(split, "M0")       # features unused; split + keys only
        keys = ds.cohort["structure_key"].to_numpy()
        tr, va, te = ds.train, ds.val, ds.test
        if len(te) == 0 or len(tr) == 0:
            print(f"  {split:44s} SKIP (empty fold)")
            continue
        g_test = ds.cohort["inchikey_skeleton"].to_numpy()[te]
        truth[split] = {"y": ds.y[te], "groups": g_test}

        preds = []
        for seed in seeds:
            cached = PRED / f"{split}__M2__seed{seed}{tag}.npz"
            if cached.exists():
                # resume: a finished fit is never repeated. The stored file carries
                # its own test_index, which is checked before it is trusted.
                with np.load(cached) as z:
                    if not np.array_equal(z["test_index"], te):
                        raise RuntimeError(f"{cached.name} was written for "
                                           "different test rows; delete and rerun")
                    preds.append(z["p_test"])
                rows.append({"cohort": "full", "split": split, "model": "M2",
                             "seed": seed, "part": "test",
                             **metrics.score(ds.y[te], preds[-1]),
                             "resumed": True})
                print(f"  {split:44s} M2 seed{seed} MAE "
                      f"{metrics.mae(ds.y[te], preds[-1]):.4f} (cached)")
                continue
            t0 = time.time()
            fit = monomer_lm.fit_m2(
                keys[tr], ds.y[tr], keys[va], ds.y[va], seq, m2cfg,
                seed=seed, device=args.device, verbose=args.verbose)
            p_test, diag = monomer_lm.predict_m2(fit, keys[te], seq)
            p_val, _ = monomer_lm.predict_m2(fit, keys[va], seq) if len(va) \
                else (np.zeros(0), {})
            secs = round(time.time() - t0, 1)
            preds.append(p_test)

            np.savez_compressed(
                PRED / f"{split}__M2__seed{seed}{tag}.npz",
                test_index=te, p_test=p_test, val_index=va, p_val=p_val,
                y_test=ds.y[te])
            rows.append({
                "cohort": "full",
                "split": split, "model": "M2", "seed": seed, "part": "test",
                **metrics.score(ds.y[te], p_test),
                "best_epoch": fit.best_epoch, "epochs_run": fit.epochs_run,
                "best_val_mae": fit.best_val_mae,
                "model_selection": fit.model_selection, "n_params": fit.n_params,
                "vocab_size": len(fit.vocab), "device": fit.device,
                "fit_seconds": secs, "n_train": len(tr), "n_val": len(va),
            })
            if len(va):
                rows.append({
                    "cohort": "full",
                    "split": split, "model": "M2", "seed": seed, "part": "val",
                    **metrics.score(ds.y[va], p_val),
                    "best_epoch": fit.best_epoch, "epochs_run": fit.epochs_run,
                    "best_val_mae": fit.best_val_mae,
                    "model_selection": fit.model_selection, "n_params": fit.n_params,
                    "vocab_size": len(fit.vocab), "device": fit.device,
                    "fit_seconds": secs, "n_train": len(tr), "n_val": len(va),
                })
            diags.append({"split": split, "seed": seed,
                          "train_unknown_fraction": fit.train_unknown_fraction,
                          **diag})
            print(f"  {split:44s} M2 seed{seed} MAE "
                  f"{metrics.mae(ds.y[te], p_test):.4f} "
                  f"(epoch {fit.best_epoch}, {secs}s, "
                  f"oov {diag['frac_rows_with_any_unknown']:.1%}, "
                  f"rot spread {diag['median_rotation_spread']})")
        stored[split] = {"mean": np.mean(preds, axis=0), "per_seed": preds,
                         "test_index": te}

    pd.DataFrame(rows).to_csv(OUT / f"metrics{tag}.csv", index=False)
    pd.DataFrame(diags).to_csv(OUT / f"diagnostics{tag}.csv", index=False)

    pooled, comps = [], []
    for split, s in sorted(stored.items()):
        y, g = truth[split]["y"], truth[split]["groups"]
        rec = {"cohort": "full", "split": split, "model": "M2", "n_seeds": len(s["per_seed"]),
               **metrics.score(y, s["mean"]), "n_groups": len(np.unique(g))}
        if rec["n_groups"] >= boot["min_groups"]:
            ci = metrics.group_bootstrap(y, s["mean"], g, n_resamples=boot["n_resamples"],
                                         seed=boot["seed"])
            rec |= {"mae_lo": ci.lo, "mae_hi": ci.hi}
        per_seed = [metrics.mae(y, p) for p in s["per_seed"]]
        rec |= {"mae_seed_min": float(np.min(per_seed)),
                "mae_seed_max": float(np.max(per_seed))}
        pooled.append(rec)

        for other in ("median", "M0", "M1"):
            p_other, idx = load_stage05(split, other, list(cfg["seeds"]))
            if p_other is None:
                continue
            if not np.array_equal(idx, s["test_index"]):
                raise RuntimeError(
                    f"{split}: stage-05 {other} test rows differ from M2's")
            if rec["n_groups"] < boot["min_groups"]:
                continue
            ci = metrics.paired_group_bootstrap(
                y, s["mean"], p_other, g, n_resamples=boot["n_resamples"],
                seed=boot["seed"])
            comps.append({"cohort": "full", "split": split, "model": "M2",
                          "vs": other,
                          "d_mae": ci.point, "d_mae_lo": ci.lo, "d_mae_hi": ci.hi,
                          "n_groups": ci.n_groups,
                          "separated_seed_averaged": bool(ci.excludes_zero)})

    pd.DataFrame(pooled).to_csv(OUT / f"pooled{tag}.csv", index=False)
    pd.DataFrame(comps).to_csv(OUT / f"comparisons{tag}.csv", index=False)
    write_json(OUT / f"manifest{tag}.json", {
        "splits": splits, "seeds": seeds, "m2_config": m2cfg,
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
        print(pd.DataFrame(pooled)[
            ["split", "model", "mae", "mae_lo", "mae_hi", "spearman", "n"]
        ].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
