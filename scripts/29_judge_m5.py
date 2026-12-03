#!/usr/bin/env python
"""Judge M5's four fusion methods against the single branches.

    python scripts/29_judge_m5.py

Reads the 210 prediction files from scripts/25_train_m5_oof.py (7 splits x 3
seeds x 10 arms) and answers three questions the brief asks:

  1. does any fusion beat the best single branch?
  2. does the fusion that carries M4's 3D information beat the one that does
     not?  The brief forbids declaring M5 complete without M4's 3D info, so the
     comparison has to be stated either way, including if 3D loses.
  3. do the two *_oofembed_CONTROL arms fail?  They are a deliberate negative
     control: stacking per-fold encoder embeddings is unsound because each
     fold's encoder has its own coordinate system.  If they came out fine, the
     control would not be testing anything.

Every comparison is a paired group bootstrap on skeleton groups, using the
project's own ``metrics.paired_group_bootstrap`` rather than a second
implementation.  Reported two ways, because this project has measured that the
two can disagree:
  * seed-averaged predictions (the usual headline), and
  * each seed separately, counting how many of the 3 seeds agree.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from cycpep import dataset, metrics  # noqa: E402
from cycpep.paths import load_config  # noqa: E402

PRED = ROOT / "results" / "25_m5_oof" / "predictions"
OUT = ROOT / "results" / "29_m5_judgement"
NOISE_FLOOR = 0.445      # replicate spread, measured on 50 structures run twice

#: (arm, reference) pairs. Each says what the comparison is FOR.
COMPARISONS = [
    ("stack", "M3", "does fusion beat the best single branch"),
    ("branch_mean", "M3", "does a simple mean beat the best single branch"),
    ("feat_fusion", "M3", "does feature concatenation beat the best single branch"),
    ("mlp_fusion", "M3", "does the MLP head beat the best single branch"),
    ("stack", "M2", "does fusion beat the second branch"),
    ("feat_fusion", "stack", "feature concatenation vs prediction stacking"),
    ("mlp_fusion", "stack", "MLP head vs prediction stacking"),
    ("feat_fusion_oofembed_CONTROL", "feat_fusion", "negative control: with out-of-fold embeddings injected"),
    ("mlp_fusion_oofembed_CONTROL", "mlp_fusion", "negative control: with out-of-fold embeddings injected"),
    # the 4D question on its own terms: M4-ensemble is M1's features plus the
    # 64 trajectory columns, so M4 vs M1 IS the contribution of the 4D block.
    ("M4", "M1", "what the 4D block adds to M1"),
    ("M3", "M2", "graph model vs sequence model"),

    # --- the brief's required ablation: take M4's 3D information out of the
    # fusion entirely (branch prediction AND the raw 64 4D columns) and see
    # whether the fusion gets measurably worse.  Run with --no-m4 --tag noM4.
    ("stack@noM4", "stack", "3D removed: prediction stacking"),
    ("branch_mean@noM4", "branch_mean", "3D removed: simple mean"),
    ("feat_fusion@noM4", "feat_fusion", "3D removed: feature concatenation"),
    ("mlp_fusion@noM4", "mlp_fusion", "3D removed: MLP head"),
    # positive control for that ablation.  M3 is not touched by --no-m4, so any
    # movement here is pure retraining jitter -- the yardstick the fusion
    # differences above have to beat to mean anything.
    ("M3@noM4", "M3", "positive control: how far an untouched M3 moves on retraining alone"),
    # negative control: M1/M2/M4 are deterministic fits, so these must be 0.
    ("M1@noM4", "M1", "negative control: deterministic branches must move by 0"),
    ("M4@noM4", "M4", "negative control: deterministic branches must move by 0"),
]

#: files are ``{split}__{arm}__seed{n}.npz`` or ``..._noM4.npz``; the arm label
#: carries the variant so both runs sit in one table.
TAIL_RE = re.compile(r"^seed(?P<seed>\d+)(?P<var>_noM4)?\.npz$")


def index_predictions() -> dict:
    """(split, arm_label, seed) -> path, for every prediction file on disk."""
    idx, skipped = {}, []
    for f in sorted(PRED.glob("*.npz")):
        parts = f.name.split("__")
        if len(parts) != 3:
            skipped.append(f.name)
            continue
        m = TAIL_RE.match(parts[2])
        if m is None:
            skipped.append(f.name)
            continue
        label = parts[1] + ("@noM4" if m["var"] else "")
        key = (parts[0], label, int(m["seed"]))
        assert key not in idx, f"duplicate key {key}"
        idx[key] = f
    assert not skipped, f"prediction files whose name could not be parsed: {skipped}"
    return idx


INDEX: dict = {}


def load(split: str, arm: str, seed: int):
    f = INDEX.get((split, arm, seed))
    if f is None:
        return None
    d = np.load(f)
    return d["test_index"], d["p_test"], d["y_test"]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    nb = load_config("model.yaml")["evaluation"]["bootstrap"]
    n_res = int(nb["n_resamples"]) if isinstance(nb, dict) else int(nb)

    INDEX.update(index_predictions())
    splits = sorted({k[0] for k in INDEX})
    arms = sorted({k[1] for k in INDEX})
    seeds = sorted({k[2] for k in INDEX})
    print(f"{len(INDEX)} files - {len(splits)} splits - {len(arms)} arms "
          f"· seed {len(seeds)}")

    # the untouched branches must be bit-identical between the two runs.  This
    # is cheaper and stricter than a bootstrap, and it is what tells us the
    # --no-m4 switch did not reach anything it should not have.
    same, diff = [], []
    for (sp, lab, sd), f in sorted(INDEX.items()):
        if not lab.endswith("@noM4"):
            continue
        base = INDEX.get((sp, lab[:-5], sd))
        if base is None:
            continue
        a, b = np.load(f)["p_test"], np.load(base)["p_test"]
        (same if np.array_equal(a, b) else diff).append((sp, lab[:-5], sd))
    det = {"M1", "M2", "M4"}
    broke = [t for t in diff if t[1] in det]
    print(f"  bit-identical across the two runs {len(same)} / differing {len(diff)}")
    assert not broke, f"a deterministic branch moved: {broke[:5]}"
    print(f"  deterministic branches (M1/M2/M4) "
          f"{sum(1 for t in same if t[1] in det)}"
          f"/{3 * len(splits) * len(seeds)} bit-identical")

    # --- per-arm MAE, seed-averaged, with a group-bootstrap CI ---------------
    pooled, comp = [], []
    for split in splits:
        ds = dataset.build(split, "M1")
        groups_all = ds.groups("skeleton")
        # the rows every arm was scored on
        ref = load(split, "M1", seeds[0])
        if ref is None:
            continue
        te, _, y = ref
        groups = groups_all[te]

        # collect each arm's predictions, asserting identical rows
        P = {}
        for arm in arms:
            per_seed = []
            for s in seeds:
                got = load(split, arm, s)
                if got is None:
                    continue
                idx, p, yy = got
                assert np.array_equal(idx, te), f"{split}/{arm}/seed{s}: rows differ"
                assert np.allclose(yy, y), f"{split}/{arm}/seed{s}: labels differ"
                per_seed.append(p)
            if per_seed:
                P[arm] = np.array(per_seed)          # (n_seeds, n_test)

        for arm, ps in P.items():
            iv = metrics.group_bootstrap(y, ps.mean(0), groups,
                                         n_resamples=n_res)
            pooled.append({"split": split, "model": arm, "n_seeds": len(ps),
                           "n_test": len(y), "mae_seedavg": iv.point,
                           "lo": iv.lo, "hi": iv.hi, "n_groups": iv.n_groups,
                           "mae_per_seed_sd": float(
                               np.std([metrics.METRICS["mae"](y, p) for p in ps], ddof=1))
                           if len(ps) > 1 else np.nan})

        for arm, refarm, why in COMPARISONS:
            if arm not in P or refarm not in P:
                continue
            # (a) seed-averaged
            iv = metrics.paired_group_bootstrap(
                y, P[arm].mean(0), P[refarm].mean(0), groups, n_resamples=n_res)
            # (b) every seed pair, to see whether the seeds agree
            per = []
            for i in range(len(P[arm])):
                for j in range(len(P[refarm])):
                    pv = metrics.paired_group_bootstrap(
                        y, P[arm][i], P[refarm][j], groups, n_resamples=n_res)
                    per.append(pv)
            n_sep = sum(1 for v in per if v.excludes_zero)
            comp.append({
                "split": split, "arm": arm, "reference": refarm, "why": why,
                "dmae_seedavg": iv.point, "lo": iv.lo, "hi": iv.hi,
                "separated_seedavg": iv.excludes_zero,
                "n_seed_pairs": len(per), "n_pairs_separated": n_sep,
                "pair_dmae_min": min(v.point for v in per),
                "pair_dmae_max": max(v.point for v in per),
            })
        print(f"  {split} done")

    pd.DataFrame(pooled).to_csv(OUT / "pooled.csv", index=False)
    cdf = pd.DataFrame(comp)
    cdf.to_csv(OUT / "comparisons.csv", index=False)

    # ---------------- report -------------------------------------------------
    pl = pd.DataFrame(pooled)
    print("\n=== MAE per arm (seed-averaged, median over the 7 splits) ===")
    med = pl.groupby("model").mae_seedavg.median().sort_values()
    for m, v in med.items():
        mark = "  <- below the noise floor" if v < NOISE_FLOOR else ""
        print(f"  {m:32s} {v:.4f}{mark}")
    print(f"  (replicate noise floor {NOISE_FLOOR})")

    print("\n=== comparison: positive = the arm is worse than the reference ===")
    for (arm, refarm), g in cdf.groupby(["arm", "reference"], sort=False):
        sep = int(g.separated_seedavg.sum())
        pairs = int(g.n_pairs_separated.sum()); tot = int(g.n_seed_pairs.sum())
        print(f"  {arm:32s} vs {refarm:12s} median dMAE "
              f"{g.dmae_seedavg.median():+.4f}"
              f" | separated (seed-averaged) {sep}/{len(g)} splits"
              f" | separated (all seed pairs) {pairs}/{tot}")
    print(f"\n-> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
