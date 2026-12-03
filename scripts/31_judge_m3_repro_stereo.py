#!/usr/bin/env python
"""M3 reproducibility and the stereochemistry ablation, judged together.

    python scripts/31_judge_m3_repro_stereo.py

Two questions, and the first one sets the resolution limit for the second:

  1. **Reproducibility.** ``--tag repeat1`` retrains M3 at the *same* seeds with
     the same code, so any movement is non-determinism, not seed choice.  That
     matters because this project has twice caught M3 moving: 0.22 MAE on an
     early retrain, and up to 0.053 MAE between the two script-25 runs.  The
     number this prints is the yardstick: a claim smaller than it is noise.
  2. **Does stereochemistry matter?**  ``M3-nostereo`` rebuilds the graphs with
     no chirality and no E/Z.  The cohort's 6,861 structures collapse to 3,214
     connectivity skeletons, so if the two arms score the same, the graph model
     is not using the stereo information it was handed.

The stereo effect is reported against BOTH yardsticks -- the same-seed repeat
spread and the between-seed spread -- because an effect smaller than the model's
own run-to-run movement cannot be attributed to stereochemistry.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from cycpep import dataset, metrics  # noqa: E402
from cycpep.paths import load_config  # noqa: E402

M3 = ROOT / "results" / "09_m3"
PRED = M3 / "predictions"
OUT = ROOT / "results" / "31_m3_repro_stereo"
NOISE_FLOOR = 0.445


def load(split: str, arm: str, seed: int, tag: str = ""):
    f = PRED / f"{split}__{arm}__seed{seed}{tag}.npz"
    if not f.exists():
        return None
    d = np.load(f)
    return d["test_index"], d["p_test"], d["y_test"]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    nb = load_config("model.yaml")["evaluation"]["bootstrap"]
    n_res = int(nb["n_resamples"]) if isinstance(nb, dict) else int(nb)

    mm = pd.read_csv(M3 / "metrics.csv")
    splits = sorted(mm.split.unique())
    seeds = sorted(mm.seed.unique())
    print(f"{len(splits)} splits - M3 seeds {seeds}")

    # ---------------- 1. reproducibility -----------------------------------
    rep = []
    for split in splits:
        for s in seeds:
            a = load(split, "M3", s)
            b = load(split, "M3", s, "_repeat1")
            if a is None or b is None:
                continue
            (ia, pa, ya), (ib, pb, yb) = a, b
            assert np.array_equal(ia, ib), f"{split}/seed{s}: rows differ"
            assert np.allclose(ya, yb), f"{split}/seed{s}: labels differ"
            rep.append({
                "split": split, "seed": s, "n_test": len(ya),
                "mae_run1": metrics.METRICS["mae"](ya, pa),
                "mae_run2": metrics.METRICS["mae"](ya, pb),
                "bit_identical": bool(np.array_equal(pa, pb)),
                "max_abs_pred_diff": float(np.max(np.abs(pa - pb))),
            })
    rdf = pd.DataFrame(rep)
    if len(rdf):
        rdf["dmae"] = rdf.mae_run2 - rdf.mae_run1
        rdf.to_csv(OUT / "reproducibility.csv", index=False)
        nid = int(rdf.bit_identical.sum())
        print(f"\n=== 1. same-seed refit ({len(rdf)} pairs) ===")
        print(f"  bit-identical {nid}/{len(rdf)}")
        print(f"  |dMAE| median {rdf.dmae.abs().median():.4f} - max "
              f"{rdf.dmae.abs().max():.4f}")
        print(f"  largest single-prediction move {rdf.max_abs_pred_diff.max():.4f} log")
        repro_yard = float(rdf.dmae.abs().max())
    else:
        print("\n=== 1. reproducibility: no _repeat1 predictions (queue unfinished) ===")
        repro_yard = float("nan")

    # ---------------- 2. seed spread ---------------------------------------
    t = mm[mm.part == "test"] if "part" in mm else mm
    sp = (t.groupby("split").mae.agg(["mean", "std", "min", "max", "count"])
          .rename(columns={"count": "n_seeds"}))
    sp["range"] = sp["max"] - sp["min"]
    sp.to_csv(OUT / "seed_spread.csv")
    print(f"\n=== 2. spread across seeds ({len(seeds)} seeds) ===")
    print(f"  per-split MAE range: median {sp.range.median():.4f} - max "
          f"{sp.range.max():.4f}")
    seed_yard = float(sp.range.max())

    # ---------------- 3. stereo ablation -----------------------------------
    rows = []
    for split in splits:
        ds = dataset.build(split, "M1")
        gall = ds.groups("skeleton")
        A, B, te, y = [], [], None, None
        for s in seeds:
            a = load(split, "M3", s)
            b = load(split, "M3-nostereo", s, "_nostereo")
            if a is None or b is None:
                continue
            if te is None:
                te, y = a[0], a[2]
            assert np.array_equal(a[0], te) and np.array_equal(b[0], te), \
                f"{split}/seed{s}: the two arms have different rows"
            assert np.allclose(b[2], y), f"{split}/seed{s}: labels differ"
            A.append(a[1]); B.append(b[1])
        if not A:
            continue
        groups = gall[te]
        iv = metrics.paired_group_bootstrap(
            y, np.mean(B, 0), np.mean(A, 0), groups, n_resamples=n_res)
        rows.append({
            "split": split, "n_seeds": len(A), "n_test": len(y),
            "mae_M3": metrics.METRICS["mae"](y, np.mean(A, 0)),
            "mae_nostereo": metrics.METRICS["mae"](y, np.mean(B, 0)),
            "dmae_nostereo_minus_M3": iv.point, "lo": iv.lo, "hi": iv.hi,
            "separated": iv.excludes_zero, "n_groups": iv.n_groups,
        })
        print(f"  {split} done")
    sdf = pd.DataFrame(rows)
    sdf.to_csv(OUT / "stereo_ablation.csv", index=False)

    print(f"\n=== 3. stereochemistry removed (positive = removing it hurts) ===")
    print(f"{'split':44s} {'M3':>8s} {'nostereo':>8s} {'delta':>9s}  separated")
    for r in rows:
        print(f"{r['split']:44s} {r['mae_M3']:8.4f} {r['mae_nostereo']:8.4f} "
              f"{r['dmae_nostereo_minus_M3']:+9.4f}  "
              f"{'yes' if r['separated'] else 'no'}")
    if len(sdf):
        d = sdf.dmae_nostereo_minus_M3
        print(f"\n  median {d.median():+.4f} | separated "
              f"{int(sdf.separated.sum())}/{len(sdf)} splits")
        print(f"  yardsticks: max same-seed refit move {repro_yard:.4f} - "
              f"max across-seed range {seed_yard:.4f} - "
              f"measured noise floor {NOISE_FLOOR}")
        big = int((d.abs() > repro_yard).sum()) if repro_yard == repro_yard else -1
        print(f"  splits where the stereo effect exceeds the refit jitter: {big}/{len(sdf)}")
    print(f"\n-> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
