#!/usr/bin/env python
"""Split-conformal prediction intervals, and what they actually cover.

    python scripts/17_uncertainty.py

The design is declared in `configs/uncertainty.yaml`, written before any coverage
number existed. Nothing is refitted: the quantile comes from the stored validation
predictions of the frozen configuration, and the coverage from the stored test
predictions, so this script cannot tune anything.

Two numbers matter, and they are different questions:

  * coverage on the same split it was calibrated on -- does the method work at all
  * coverage on a held-out publication, calibrated elsewhere -- does an interval
    transfer to the case a user would actually want one for

The second has no validation fold of its own, which is itself the finding.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cycpep.intervals import conformal_quantile, one_per_group  # noqa: E402
from cycpep.paths import COHORT_CSV, RESULTS, load_config, write_json  # noqa: E402

OUT = RESULTS / "17_uncertainty"
PRED = RESULTS / "05_tabular" / "predictions"


def main() -> int:
    cfg = load_config("uncertainty.yaml")
    cohort = pd.read_csv(COHORT_CSV)
    y_all = cohort["target"].to_numpy(dtype=float)
    skel = cohort["inchikey_skeleton"].to_numpy()
    alphas = [float(a) for a in cfg["alphas"]]
    arms = list(cfg["arms"])
    pick_seed = int(cfg["coverage"]["group_pick_seed"])
    tol = float(cfg["judgement"]["as_calibrated_within"])

    files = sorted(PRED.glob("*.npz"))
    if not files:
        print("no stored tabular predictions; run scripts/05_train_tabular.py first")
        return 1

    rows, pub_rows = [], []
    quantiles: dict[tuple[str, float], list[float]] = {}
    pubs: dict[tuple[str, str, int], dict] = {}

    for f in files:
        split, model, rest = f.stem.split("__", 2)
        if model not in arms or not rest.startswith("seed"):
            continue
        after = rest[4:]
        seed = int(after.split("_")[0])
        if after[len(str(seed)):].lstrip("_"):      # tagged runs are separate cohorts
            continue
        with np.load(f) as z:
            te, p_te = z["test_index"], z["p_test"]
            va, p_va = z["val_index"], z["p_val"]
        r_te = np.abs(y_all[te] - p_te)
        g_te = skel[te]
        keep = one_per_group(g_te, pick_seed)

        if len(va) == 0:
            # nothing to calibrate on; held for the transfer test below
            pubs[(split, model, seed)] = {"r_te": r_te, "keep": keep}
            continue

        r_va = np.abs(y_all[va] - p_va)
        for alpha in alphas:
            q = conformal_quantile(r_va, alpha)
            quantiles.setdefault((model, alpha), []).append(q)
            rows.append({
                "split": split, "model": model, "seed": seed, "alpha": alpha,
                "nominal": 1 - alpha, "n_cal": len(r_va), "n_test": len(r_te),
                "q_half_width": q,
                "coverage_all_rows": float((r_te <= q).mean()),
                "coverage_one_per_group": float((r_te[keep] <= q).mean()),
                "n_groups": int(keep.sum()),
                "median_abs_residual_test": float(np.median(r_te)),
            })

    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "coverage.csv", index=False)

    # ---- transfer: a quantile calibrated where data exists, used where it does not
    for (split, model, seed), d in sorted(pubs.items()):
        for alpha in alphas:
            qs = quantiles.get((model, alpha), [])
            if not qs:
                continue
            q = float(np.median(qs))
            pub_rows.append({
                "split": split, "model": model, "seed": seed, "alpha": alpha,
                "nominal": 1 - alpha, "q_half_width_borrowed": q,
                "n_calibration_splits_borrowed_from": len(qs),
                "n_test": len(d["r_te"]),
                "coverage_all_rows": float((d["r_te"] <= q).mean()),
                "coverage_one_per_group": float((d["r_te"][d["keep"]] <= q).mean()),
                "n_groups": int(d["keep"].sum()),
                "median_abs_residual_test": float(np.median(d["r_te"])),
            })
    pub = pd.DataFrame(pub_rows)
    pub.to_csv(OUT / "coverage_transfer.csv", index=False)

    def family(s: str) -> str:
        return ("publication_holdout" if s.startswith("publication_holdout_")
                else s.rsplit("_seed", 1)[0])

    summary = {"declared": cfg["declared"], "method": cfg["method"],
               "alphas": alphas, "arms": arms, "tolerance": tol,
               "calibrated_splits": int(df.split.nunique()) if len(df) else 0,
               "transfer_splits": int(pub.split.nunique()) if len(pub) else 0}

    print("\ncalibrated on the same split's validation fold "
          "(coverage: all rows / one per skeleton group)\n")
    if len(df):
        df["family"] = df.split.map(family)
        g = df.groupby(["model", "alpha", "family"]).agg(
            n=("split", "size"), q=("q_half_width", "mean"),
            cov_all=("coverage_all_rows", "mean"),
            cov_grp=("coverage_one_per_group", "mean")).reset_index()
        g["within_tolerance"] = (g.cov_all - (1 - g.alpha)).abs() <= tol
        print(g.round(3).to_string(index=False))
        g.to_csv(OUT / "coverage_by_family.csv", index=False)
        summary["within_tolerance_fraction"] = float(g.within_tolerance.mean())

    print("\nborrowed quantile, applied to each held-out publication "
          "(these folds have no validation data of their own)\n")
    if len(pub):
        h = pub.groupby(["model", "alpha"]).agg(
            n=("split", "size"), q=("q_half_width_borrowed", "mean"),
            cov_all=("coverage_all_rows", "mean"),
            cov_min=("coverage_all_rows", "min"),
            cov_max=("coverage_all_rows", "max")).reset_index()
        print(h.round(3).to_string(index=False))
        summary["transfer_coverage_min"] = float(pub.coverage_all_rows.min())
        summary["transfer_coverage_mean"] = float(pub.coverage_all_rows.mean())
        worst = pub.loc[pub.coverage_all_rows.idxmin()]
        summary["transfer_worst_split"] = str(worst.split)

    write_json(OUT / "summary.json", summary)
    print(f"\n-> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
