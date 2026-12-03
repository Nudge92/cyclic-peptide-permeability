#!/usr/bin/env python
"""M3 reproducibility, seed spread, stereochemistry and determinism, judged on
three pods.

    python scripts/32_judge_m3_pod.py

Why this is separate from script 31
-----------------------------------
Script 31 reads ``results/09_m3`` (local .venv, RTX 4060 Ti). The results here
come from ``results/32_m3_pod`` (RunPod, RTX 2000 Ada), and the two sets cannot
be paired: on a different machine with different CUDA kernels the same seed does
not return the same number. That fact is itself what section 3 measures. So the
two are not mixed, and 31 is not edited.

What I got wrong in script 31
-----------------------------
It compared each stereo effect against the **largest jitter over all splits** and
reported "0/20". One noisy split then hides the effect on every other split,
which is far too conservative. Here each split is compared **against its own
jitter**, and a sign test checks the direction separately. A sign test ignores
magnitude, so it does not move when the yardstick changes.

Why the work is split over three machines
-----------------------------------------
The shards are split by data split, so all four comparisons close inside one
machine. In case the machine still moved the result, the script (1) asserts that
the input hashes and the environment are identical on all three machines and
(2) prints every aggregate per shard as well.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from cycpep import dataset, metrics  # noqa: E402
from cycpep.paths import load_config  # noqa: E402

POD = ROOT / "results" / "32_m3_pod"
OUT = ROOT / "results" / "32_judge_pod"
NOISE_FLOOR = 0.445          # replicate floor from 50 structures measured twice
SHARDS = ("A", "B", "C")


# --------------------------------------------------------------------------
def index_pod() -> tuple[dict, dict]:
    """(split, arm, seed, tag) -> path, and split -> shard."""
    idx: dict[tuple, Path] = {}
    where: dict[str, str] = {}
    pat = re.compile(r"^(?P<split>.+?)__(?P<arm>M3(?:-nostereo)?)__"
                     r"seed(?P<seed>\d+)_pod(?P<tag>|_nostereo|_repeat|_det_a|_det_b)\.npz$")
    for sh in SHARDS:
        d = POD / sh / "predictions"
        if not d.is_dir():
            print(f"  [{sh}] missing - skipped")
            continue
        n = 0
        for f in sorted(d.glob("*.npz")):
            m = pat.match(f.name)
            assert m, f"could not parse the name: {sh}/{f.name}"
            key = (m["split"], m["arm"], int(m["seed"]), m["tag"])
            assert key not in idx, f"duplicate: {key} ({sh} and {where.get(m['split'])})"
            idx[key] = f
            prev = where.setdefault(m["split"], sh)
            assert prev == sh, f"split {m['split']} appears on both {prev} and {sh}"
            n += 1
        print(f"  [{sh}] npz {n} - splits {len({k[0] for k in idx if where[k[0]]==sh})}")
    return idx, where


def check_same_inputs() -> None:
    """Did all three machines use the same cohort, split table and environment?"""
    ref = None
    for sh in SHARDS:
        f = POD / sh / "manifest_pod.json"
        if not f.exists():
            continue
        m = json.loads(f.read_text())
        got = {"inputs": m["inputs_sha256"], "env": m["environment"]["packages"],
               "py": m["environment"]["python"],
               "rdkit": m["environment"]["rdkit_version"],
               "m3cfg": m["m3_config"]}
        if ref is None:
            ref, ref_sh = got, sh
        else:
            for k in got:
                assert got[k] == ref[k], (
                    f"{k} differs between {sh} and {ref_sh}:\n"
                    f"  {ref_sh}: {ref[k]}\n  {sh}: {got[k]}")
    assert ref is not None, "no manifest was found at all"
    print(f"  inputs and environment identical on all machines (py {ref['py']}, rdkit {ref['rdkit']}, "
          f"torch {ref['env']['torch']})")


def load(idx, split, arm, seed, tag):
    f = idx.get((split, arm, seed, tag))
    if f is None:
        return None
    d = np.load(f)
    return d["test_index"], d["p_test"], d["y_test"]


def pair(idx, split, seed, tag_a, tag_b, arm_a="M3", arm_b="M3"):
    a = load(idx, split, arm_a, seed, tag_a)
    b = load(idx, split, arm_b, seed, tag_b)
    if a is None or b is None:
        return None
    (ia, pa, ya), (ib, pb, yb) = a, b
    assert np.array_equal(ia, ib), f"{split}/seed{seed}: evaluation rows differ"
    assert np.allclose(ya, yb), f"{split}/seed{seed}: labels differ"
    return ya, pa, pb


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    nb = load_config("model.yaml")["evaluation"]["bootstrap"]
    n_res = int(nb["n_resamples"]) if isinstance(nb, dict) else int(nb)

    print("=== 0. check what came back ===")
    idx, where = index_pod()
    check_same_inputs()
    splits = sorted(where)
    print(f"  splits {len(splits)} - predictions {len(idx)}")

    # ---- 1. same-seed refit (determinism OFF) ---------------------------
    rows = []
    for sp in splits:
        for s in (0, 1, 2):
            r = pair(idx, sp, s, "", "_repeat")
            if r is None:
                continue
            y, pa, pb = r
            rows.append({
                "shard": where[sp], "split": sp, "seed": s, "n_test": len(y),
                "mae_run1": metrics.METRICS["mae"](y, pa),
                "mae_run2": metrics.METRICS["mae"](y, pb),
                "bit_identical": bool(np.array_equal(pa, pb)),
                "max_abs_pred_diff": float(np.max(np.abs(pa - pb))),
            })
    rep = pd.DataFrame(rows)
    assert len(rep), "there are no reproducibility pairs"
    rep["abs_dmae"] = (rep.mae_run2 - rep.mae_run1).abs()
    rep.to_csv(OUT / "01_reproducibility.csv", index=False)
    print(f"\n=== 1. same-seed refit, determinism OFF ({len(rep)} pairs) ===")
    print(f"  bit-identical {int(rep.bit_identical.sum())}/{len(rep)}")
    print(f"  |dMAE| median {rep.abs_dmae.median():.4f} - max {rep.abs_dmae.max():.4f}")
    print(f"  largest move in a single prediction {rep.max_abs_pred_diff.max():.4f} log")
    for sh, g in rep.groupby("shard"):
        print(f"    [{sh}] bit-identical {int(g.bit_identical.sum())}/{len(g)} - "
              f"|dMAE| max {g.abs_dmae.max():.4f}")
    # the jitter of a split is that split's own yardstick
    jitter = rep.groupby("split").abs_dmae.max()

    # ---- 2. does --deterministic actually fix it ------------------------
    rows = []
    for sp in splits:
        r = pair(idx, sp, 0, "_det_a", "_det_b")
        if r is None:
            continue
        y, pa, pb = r
        rows.append({
            "shard": where[sp], "split": sp,
            "bit_identical": bool(np.array_equal(pa, pb)),
            "max_abs_pred_diff": float(np.max(np.abs(pa - pb))),
            "dmae": metrics.METRICS["mae"](y, pb) - metrics.METRICS["mae"](y, pa),
        })
    det = pd.DataFrame(rows)
    det.to_csv(OUT / "02_determinism.csv", index=False)
    print(f"\n=== 2. --deterministic run twice ({len(det)} pairs) ===")
    if len(det):
        print(f"  bit-identical {int(det.bit_identical.sum())}/{len(det)} - "
              f"largest move {det.max_abs_pred_diff.max():.3e}")
        # Positive control: does this "bit-identical" check actually catch a
        # difference? The OFF pairs of section 1 must NOT pass the same check.
        off_id = int(rep.bit_identical.sum())
        print(f"  positive control: under the same check only {off_id}/{len(rep)} "
              f"determinism-OFF pairs are identical -> the check does catch a "
              f"difference" if off_id < len(rep) else
              "  POSITIVE CONTROL FAILED: the OFF pairs are all identical too "
              "-> the check does not work")

    # ---- 3. spread across seeds (seeds 0-4) ----------------------------
    rows = []
    for sp in splits:
        v = []
        for s in range(5):
            r = load(idx, sp, "M3", s, "")
            if r is None:
                continue
            v.append(metrics.METRICS["mae"](r[2], r[1]))
        if v:
            rows.append({"shard": where[sp], "split": sp, "n_seeds": len(v),
                         "mae_mean": float(np.mean(v)), "mae_sd": float(np.std(v, ddof=1)),
                         "mae_min": float(np.min(v)), "mae_max": float(np.max(v)),
                         "range": float(np.max(v) - np.min(v))})
    see = pd.DataFrame(rows)
    see.to_csv(OUT / "03_seed_spread.csv", index=False)
    print(f"\n=== 3. spread across seeds 0-4 ===")
    print(f"  per-split MAE range: median {see.range.median():.4f} - max {see.range.max():.4f}")
    print(f"  per-split sd: median {see.mae_sd.median():.4f}")

    # ---- 4. stereochemistry removed ------------------------------------
    rows = []
    for sp in splits:
        ds = dataset.build(sp, "M1")
        gall = ds.groups("skeleton")
        A, B, te, y = [], [], None, None
        for s in range(5):
            a = load(idx, sp, "M3", s, "")
            b = load(idx, sp, "M3-nostereo", s, "_nostereo")
            if a is None or b is None:
                continue
            if te is None:
                te, y = a[0], a[2]
            assert np.array_equal(a[0], te) and np.array_equal(b[0], te), \
                f"{sp}/seed{s}: the two arms have different rows"
            assert np.allclose(b[2], y), f"{sp}/seed{s}: labels differ"
            A.append(a[1]); B.append(b[1])
        if not A:
            continue
        iv = metrics.paired_group_bootstrap(
            y, np.mean(B, 0), np.mean(A, 0), gall[te], n_resamples=n_res)
        rows.append({
            "shard": where[sp], "split": sp, "n_seeds": len(A), "n_test": len(y),
            "mae_M3": metrics.METRICS["mae"](y, np.mean(A, 0)),
            "mae_nostereo": metrics.METRICS["mae"](y, np.mean(B, 0)),
            "dmae": iv.point, "lo": iv.lo, "hi": iv.hi,
            "separated": iv.excludes_zero, "n_groups": iv.n_groups,
            "own_jitter": float(jitter.get(sp, np.nan)),
        })
        print(f"  {sp} done")
    ste = pd.DataFrame(rows)
    ste["beats_own_jitter"] = ste.dmae.abs() > ste.own_jitter
    ste.to_csv(OUT / "04_stereo_ablation.csv", index=False)

    print("\n=== 4. stereochemistry removed (positive = removing it hurts) ===")
    print(f"{'split':44s} {'M3':>8s} {'nostereo':>8s} {'delta':>9s} "
          f"{'jitter':>8s} separated over-jitter")
    for r in rows:
        print(f"{r['split']:44s} {r['mae_M3']:8.4f} {r['mae_nostereo']:8.4f} "
              f"{r['dmae']:+9.4f} {r['own_jitter']:8.4f} "
              f"{'yes' if r['separated'] else 'no ':>9s} "
              f"{'yes' if abs(r['dmae'])>r['own_jitter'] else 'no':>11s}")
    d = ste.dmae
    print(f"\n  median {d.median():+.4f} - separated "
          f"{int(ste.separated.sum())}/{len(ste)} - exceeds its own jitter "
          f"{int(ste.beats_own_jitter.sum())}/{len(ste)}")
    try:
        from scipy.stats import binomtest
        pos = int((d > 0).sum())
        bt = binomtest(pos, len(d), 0.5)
        print(f"  sign test on the direction: positive {pos}/{len(d)} - "
              f"p = {bt.pvalue:.4g} (ignores magnitude, so the choice of "
              f"yardstick cannot move it)")
    except Exception as e:                                   # noqa: BLE001
        print(f"  sign test could not run: {e}")
    print(f"  yardsticks: measured noise floor {NOISE_FLOOR} - median seed "
          f"range {see.range.median():.4f} - median refit jitter "
          f"{jitter.median():.4f}")
    for sh, g in ste.groupby("shard"):
        print(f"    [{sh}] median {g.dmae.median():+.4f} - positive "
              f"{int((g.dmae>0).sum())}/{len(g)} - separated "
              f"{int(g.separated.sum())}/{len(g)}")

    print(f"\n-> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
