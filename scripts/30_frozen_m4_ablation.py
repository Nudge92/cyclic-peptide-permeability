#!/usr/bin/env python
"""A confound-free version of the M4 (3D) ablation.

    python scripts/30_frozen_m4_ablation.py

The --no-m4 run in script 25 retrains every branch, and M3 is not
bit-reproducible: measured here, M3 alone moves up to 0.053 MAE between two
runs of identical code, which is larger than any fusion shift the ablation
produced.  So that comparison cannot separate "M4 removed" from "M3 landed
somewhere else".

``branch_mean`` has no meta-learner -- it is the plain mean of the branch test
predictions -- so it can be recomputed from the *same* saved predictions with
and without M4.  Identical M1/M2/M3 columns, nothing retrained, no jitter:
the only thing that differs is whether M4 is in the mean.  That makes it the
one arm where the 3D question gets a clean answer.

It answers one arm, not all four.  A clean ablation of the other three needs
the branch out-of-fold predictions cached so a second fusion can be fit on
frozen branches; script 25 does not save them today.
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

PRED = ROOT / "results" / "25_m5_oof" / "predictions"
OUT = ROOT / "results" / "30_frozen_m4_ablation"
NOISE_FLOOR = 0.445
WITH = ("M1", "M2", "M3", "M4")
WITHOUT = ("M1", "M2", "M3")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    nb = load_config("model.yaml")["evaluation"]["bootstrap"]
    n_res = int(nb["n_resamples"]) if isinstance(nb, dict) else int(nb)

    splits = sorted({f.name.split("__")[0] for f in PRED.glob("*.npz")})
    rows = []
    for split in splits:
        ds = dataset.build(split, "M1")
        gall = ds.groups("skeleton")
        seeds = sorted({int(f.name.split("seed")[-1].split(".")[0])
                        for f in PRED.glob(f"{split}__M1__seed?.npz")})

        # load the branches, asserting the rows and labels line up
        te = y = None
        B: dict[str, list[np.ndarray]] = {b: [] for b in WITH}
        for b in WITH:
            for s in seeds:
                d = np.load(PRED / f"{split}__{b}__seed{s}.npz")
                if te is None:
                    te, y = d["test_index"], d["y_test"]
                assert np.array_equal(d["test_index"], te), f"{split}/{b}/{s}: row mismatch"
                assert np.allclose(d["y_test"], y), f"{split}/{b}/{s}: label mismatch"
                B[b].append(d["p_test"])
        groups = gall[te]

        # seed-averaged branch columns, then the two means
        col = {b: np.mean(B[b], axis=0) for b in WITH}
        p_with = np.mean([col[b] for b in WITH], axis=0)
        p_without = np.mean([col[b] for b in WITHOUT], axis=0)
        # the ONLY difference is whether M4 is in the mean; prove it
        assert not np.array_equal(p_with, p_without), "the two means are identical = M4 never entered the average"
        chk = (sum(col[b] for b in WITHOUT) + col["M4"]) / 4
        assert np.allclose(p_with, chk), "the mean was computed wrongly"

        iv = metrics.paired_group_bootstrap(y, p_without, p_with, groups,
                                           n_resamples=n_res)
        rows.append({
            "split": split, "n_test": len(y), "n_groups": iv.n_groups,
            "mae_with_M4": metrics.METRICS["mae"](y, p_with),
            "mae_without_M4": metrics.METRICS["mae"](y, p_without),
            "dmae_without_minus_with": iv.point, "lo": iv.lo, "hi": iv.hi,
            "separated": iv.excludes_zero,
        })
        print(f"  {split} done")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "frozen_branch_mean.csv", index=False)

    print("\n=== branch_mean: identical branch predictions, M4 in vs M4 out ===")
    print(f"{'split':34s} {'with M4':>9s} {'no M4':>9s} {'delta':>9s}  separated")
    for r in rows:
        print(f"{r['split']:34s} {r['mae_with_M4']:9.4f} "
              f"{r['mae_without_M4']:9.4f} {r['dmae_without_minus_with']:+9.4f}"
              f"  {'yes' if r['separated'] else 'no'}")
    n = int(df.separated.sum())
    print(f"\npositive = removing M4 makes it worse. median "
          f"{df.dmae_without_minus_with.median():+.4f}"
          f" | separated on {n}/{len(df)} splits | measured noise floor {NOISE_FLOOR}")
    print(f"-> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
