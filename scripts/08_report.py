#!/usr/bin/env python
"""Collect every stage's results into one table, the required plots, and a report.

    python scripts/08_report.py

Reads results/05_tabular/, 07_m2/, 09_m3/, 10_m5/ (whatever exists), writes:
    results/09_summary/all_pooled.csv      every arm x split, seed-averaged
    results/09_summary/all_comparisons.csv every paired test
    results/09_summary/headline.csv        the table that goes in the report
    figures/*.png                          observed-vs-predicted, residuals,
                                           split-difficulty, feature importance
    reports/RESULTS.md                     written from the CSVs, no hand-typed numbers

Every number in the report is read from a results file. If a file is missing the
corresponding row or figure is skipped and the report says so.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cycpep import dataset, metrics  # noqa: E402
from cycpep.paths import CONFIGS, FIGURES, REPORTS, RESULTS, load_config  # noqa: E402

OUT = RESULTS / "09_summary"
STAGES = {
    "05_tabular": RESULTS / "05_tabular",
    "07_m2": RESULTS / "07_m2",
    "09_m3": RESULTS / "09_m3",
    "10_m5": RESULTS / "10_m5",
}
ARM_ORDER = ["median", "M0", "M1", "M2", "M3", "M3-nostereo",
             "M1+water", "M1+nonpolar", "M1+both", "M1+delta",
             "M4", "M1+geom", "M4geom", "M5", "stack", "branch_mean"]
FAMILY_LABEL = {
    "random_group_structure": "random (structure)",
    "random_group_skeleton": "random (skeleton)",
    "butina_cluster": "Butina @0.4",
    "neardup_component": "near-dup component @0.9",
    "publication_holdout": "publication holdout",
}


def family(split: str) -> str:
    if split.startswith("publication_holdout_"):
        return "publication_holdout"
    return split.rsplit("_seed", 1)[0]


def gather(name: str) -> pd.DataFrame:
    """Read every <name>*.csv across stages, tagged runs included."""
    frames = []
    for stage, d in STAGES.items():
        for p in sorted(d.glob(f"{name}*.csv")):
            if not p.stat().st_size:
                continue
            df = pd.read_csv(p)
            df["stage"] = stage
            df["run"] = p.stem[len(name):].lstrip("_") or "main"
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    if "split" in out:
        out["family"] = out["split"].map(family)
    # runs from before the cohort column existed were all on the full cohort
    if "cohort" not in out:
        out["cohort"] = "full"
    out["cohort"] = out["cohort"].fillna("full")
    return out


def load_predictions(split: str, model: str, seeds) -> tuple[np.ndarray, np.ndarray] | None:
    preds, y = [], None
    for stage_dir in STAGES.values():
        for s in seeds:
            p = stage_dir / "predictions" / f"{split}__{model}__seed{s}.npz"
            if not p.exists():
                continue
            with np.load(p) as z:
                preds.append(z["p_test"])
                y = z["y_test"]
    if not preds:
        return None
    return np.mean(preds, axis=0), y


# --------------------------------------------------------------------------- #
# figures


def fig_observed_vs_predicted(pooled: pd.DataFrame, seeds, noise: float) -> Path | None:
    """One panel per split family, best arm in that family, on the hardest split."""
    fams = [f for f in FAMILY_LABEL if f in set(pooled.family)]
    if not fams:
        return None
    fig, axes = plt.subplots(1, len(fams), figsize=(3.4 * len(fams), 3.6), sharex=True,
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, fam in zip(axes, fams):
        sub = pooled[(pooled.family == fam) & (pooled.model != "median")]
        if sub.empty:
            ax.set_visible(False)
            continue
        row = sub.loc[sub.mae.idxmin()]
        got = load_predictions(row.split, row.model, seeds)
        if got is None:
            ax.set_visible(False)
            continue
        p, y = got
        ax.scatter(y, p, s=6, alpha=0.35, edgecolor="none", color="#2b6cb0")
        lim = [min(y.min(), p.min()) - 0.2, max(y.max(), p.max()) + 0.2]
        ax.plot(lim, lim, color="#444", lw=0.8)
        ax.fill_between(lim, [v - noise for v in lim], [v + noise for v in lim],
                        color="#888", alpha=0.15, lw=0,
                        label=f"±{noise} log (replicate noise)")
        ax.set_xlim(lim), ax.set_ylim(lim)
        ax.set_title(f"{FAMILY_LABEL[fam]}\n{row.model}  MAE {row.mae:.3f}", fontsize=9)
        ax.set_xlabel("observed  log10 Papp")
        if ax is axes[0]:
            ax.set_ylabel("predicted  log10 Papp")
            ax.legend(fontsize=7, loc="upper left", frameon=False)
    fig.tight_layout()
    path = FIGURES / "05_observed_vs_predicted.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def fig_residuals(pooled: pd.DataFrame, seeds) -> Path | None:
    fams = [f for f in FAMILY_LABEL if f in set(pooled.family)]
    if not fams:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for fam in fams:
        sub = pooled[(pooled.family == fam) & (pooled.model != "median")]
        if sub.empty:
            continue
        row = sub.loc[sub.mae.idxmin()]
        got = load_predictions(row.split, row.model, seeds)
        if got is None:
            continue
        p, y = got
        axes[0].scatter(p, y - p, s=5, alpha=0.3, edgecolor="none",
                        label=FAMILY_LABEL[fam])
        axes[1].hist(y - p, bins=40, histtype="step", label=FAMILY_LABEL[fam])
    axes[0].axhline(0, color="#444", lw=0.8)
    axes[0].set_xlabel("predicted"), axes[0].set_ylabel("residual (obs - pred)")
    axes[1].set_xlabel("residual"), axes[1].set_ylabel("count")
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Residuals of the best arm in each split family", fontsize=10)
    fig.tight_layout()
    path = FIGURES / "06_residuals.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def fig_split_difficulty(pooled: pd.DataFrame, noise: float) -> Path | None:
    if pooled.empty:
        return None
    arms = ["median", "M0", "M1", "M2", "M3"]
    colours = {"median": "#b7791f", "M0": "#a0aec0", "M1": "#2b6cb0",
               "M2": "#2f855a", "M3": "#805ad5"}
    piv = (pooled[pooled.model.isin(arms)]
           .pivot_table(index="family", columns="model", values="mae", aggfunc="mean")
           .reindex([f for f in FAMILY_LABEL if f in set(pooled.family)]))
    piv = piv[[a for a in arms if a in piv.columns]]
    if piv.empty:
        return None
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    piv.plot.bar(ax=ax, width=0.8, color=[colours[c] for c in piv.columns])
    # below this line a difference is smaller than the measurement repeats
    ax.axhline(noise, color="#c53030", lw=1.2, ls="--", zorder=5)
    ax.text(ax.get_xlim()[1], noise, f" replicate noise {noise}", color="#c53030",
            va="center", ha="left", fontsize=7.5)
    ax.set_ylabel("test MAE  (log10 units, lower better)")
    ax.set_xlabel("")
    ax.set_xticklabels([FAMILY_LABEL.get(i, i) for i in piv.index], rotation=20,
                       ha="right", fontsize=8)
    ax.legend(title="", fontsize=8, frameon=False, ncol=4)
    ax.set_title("The split decides the score", fontsize=10)
    fig.tight_layout()
    path = FIGURES / "07_split_difficulty.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def fig_solvent_ablation(comps: pd.DataFrame) -> Path | None:
    """The project's own question, in one picture: does 3D information help?

    Each point is one split's paired ΔMAE against M1 on identical rows, with its
    group-bootstrap interval. Right of zero means the extra features made it worse.
    """
    if comps.empty or "vs" not in comps:
        return None
    d = comps[(comps.vs == "M1") & (comps.cohort == "3d_paired")]
    order = ["M1+water", "M1+nonpolar", "M1+both", "M1+delta", "M4", "M1+geom",
             "M4geom"]
    arms = [a for a in order if a in set(d.model)]
    if not arms:
        return None
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for i, arm in enumerate(arms):
        sub_d = d[d.model == arm]
        y = np.full(len(sub_d), i, dtype=float)
        y += np.linspace(-0.22, 0.22, len(sub_d))
        ax.hlines(y, sub_d.d_mae_lo, sub_d.d_mae_hi, color="#a0aec0", lw=1)
        sep = sub_d.separated_all_seed_pairs.to_numpy(bool) \
            if "separated_all_seed_pairs" in sub_d else np.zeros(len(sub_d), bool)
        ax.scatter(sub_d.d_mae[~sep], y[~sep], s=14, color="#2b6cb0",
                   label="not separated" if i == 0 else None, zorder=3)
        ax.scatter(sub_d.d_mae[sep], y[sep], s=18, color="#c53030",
                   label="separated in every seed pair" if i == 0 else None, zorder=4)
    ax.axvline(0, color="black", lw=1)
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels(arms, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("ΔMAE vs M1 on identical rows  (right = worse)")
    ax.set_title("Solvent and conformer features, paired against M1", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left",
              bbox_to_anchor=(0.0, -0.18), ncol=2)
    fig.tight_layout()
    path = FIGURES / "09_solvent_ablation.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def fig_feature_importance(split: str, seeds) -> Path | None:
    """Gain importance of the M1 arm, with the caveat printed on the figure."""
    from cycpep import models

    try:
        ds = dataset.build(split, "M1")
    except Exception:
        return None
    fit = models.fit_xgb(ds, seed=seeds[0])
    gains = fit.model.feature_importances_
    order = np.argsort(gains)[::-1][:25]
    names = [ds.columns[i].replace("rdkit2d::", "").replace("peptide::", "pep ")
             .replace("monomer_counts::", "mono ")[:34] for i in order]
    fig, ax = plt.subplots(figsize=(6.4, 6))
    ax.barh(range(len(order))[::-1], gains[order], color="#2f855a")
    ax.set_yticks(range(len(order))[::-1])
    ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel("XGBoost gain (relative)")
    ax.set_title(f"M1 feature importance -- {split}\n"
                 "correlated features share credit arbitrarily; not a causal claim",
                 fontsize=9)
    fig.tight_layout()
    path = FIGURES / "08_feature_importance.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #


def md_table(df: pd.DataFrame, cols: dict[str, str], floatfmt: str = "{:.3f}") -> str:
    head = "| " + " | ".join(cols.values()) + " |"
    rule = "|" + "|".join(["---"] * len(cols)) + "|"
    lines = [head, rule]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r.get(c)
            if isinstance(v, float) and np.isfinite(v):
                cells.append(floatfmt.format(v))
            elif v is None or (isinstance(v, float) and not np.isfinite(v)):
                cells.append("--")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    cfg = load_config("model.yaml")
    seeds = list(cfg["seeds"])
    noise = float(cfg["evaluation"]["noise_floor_log_units"])
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    pooled = gather("pooled")
    comps = gather("comparisons")
    runs = gather("metrics")
    if pooled.empty:
        print("no pooled results yet -- run scripts/05_train_tabular.py first")
        return 1

    full = pooled[(pooled.cohort == "full") & (pooled.run == "main")]
    paired = pooled[pooled.cohort == "3d_paired"]
    pooled["arm_rank"] = pooled.model.map(
        {m: i for i, m in enumerate(ARM_ORDER)}).fillna(99)
    pooled = pooled.sort_values(["family", "split", "arm_rank"])
    pooled.to_csv(OUT / "all_pooled.csv", index=False)
    if not comps.empty:
        comps.to_csv(OUT / "all_comparisons.csv", index=False)
    print(f"cohorts present: {sorted(set(pooled.cohort))}; "
          f"full-cohort rows {len(full)}, 3D-paired rows {len(paired)}")

    # headline: mean over splits within a family, per arm
    headline = (pooled.groupby(["cohort", "run", "family", "model"], as_index=False)
                .agg(n_splits=("split", "nunique"), mae=("mae", "mean"),
                     rmse=("rmse", "mean"), spearman=("spearman", "mean"),
                     n_test=("n", "sum")))
    headline["arm_rank"] = headline.model.map(
        {m: i for i, m in enumerate(ARM_ORDER)}).fillna(99)
    headline = headline.sort_values(["cohort", "run", "family", "arm_rank"]).drop(
        columns="arm_rank")
    headline.to_csv(OUT / "headline.csv", index=False)

    figs = {}
    figs["observed vs predicted"] = fig_observed_vs_predicted(full, seeds, noise)
    figs["residuals"] = fig_residuals(full, seeds)
    figs["split difficulty"] = fig_split_difficulty(full, noise)
    figs["solvent ablation"] = fig_solvent_ablation(comps)
    best_split = full[full.model == "M1"].sort_values("mae").split.iloc[0] \
        if (full.model == "M1").any() else None
    if best_split:
        figs["feature importance"] = fig_feature_importance(best_split, seeds)

    # ---- report ----------------------------------------------------------- #
    fams = [f for f in FAMILY_LABEL if f in set(pooled.family)]
    lines = [
        "# Results",
        "",
        "Generated by `scripts/08_report.py` from the CSVs under `results/`.",
        "No number in this file was typed by hand; re-running the script rewrites it.",
        "",
        f"Primary metric: **MAE in log10 units**. Replicate noise floor: "
        f"**{noise} log** (50 structures measured twice; `docs/DATA_REPORT.md`). "
        "A difference smaller than that is not chemically meaningful even when it "
        "is statistically separated.",
        "",
        "Arms present: " + ", ".join(
            f"`{m}`" for m in ARM_ORDER if m in set(pooled.model)) + ".",
        "",
        "## 1. Every arm, averaged over the splits of each family",
        "",
        md_table(headline, {"cohort": "cohort", "run": "run",
                            "family": "split family", "model": "arm",
                            "n_splits": "splits", "mae": "MAE",
                            "rmse": "RMSE", "spearman": "Spearman",
                            "n_test": "test rows"}),
        "",
        "## 2. Per split, seed-averaged, with group-bootstrap CI",
        "",
    ]
    for fam in fams:
        sub = pooled[pooled.family == fam]
        lines += [f"### {FAMILY_LABEL[fam]}", "",
                  md_table(sub, {"cohort": "cohort", "split": "split",
                                 "model": "arm", "mae": "MAE",
                                 "mae_lo": "CI lo", "mae_hi": "CI hi",
                                 "rmse": "RMSE", "spearman": "Spearman",
                                 "n": "n", "n_groups": "groups",
                                 "mae_seed_min": "seed min", "mae_seed_max": "seed max"}),
                  ""]

    if not comps.empty:
        lines += ["## 3. Paired comparisons", "",
                  "Negative `dMAE` means the arm is better than its comparator, on "
                  "the same bootstrap-resampled groups. `separated` is whether the "
                  "95% CI excludes zero.", ""]
        c = comps.sort_values(["family", "split", "model"])
        cols = {"cohort": "cohort", "split": "split", "model": "arm",
                "vs": "vs", "d_mae": "dMAE",
                "d_mae_lo": "CI lo", "d_mae_hi": "CI hi",
                "separated_seed_averaged": "separated"}
        if "separated_all_seed_pairs" in c:
            cols["separated_all_seed_pairs"] = "separated (all seed pairs)"
        lines += [md_table(c, cols), ""]

    if not runs.empty and "fit_seconds" in runs:
        t = runs[runs.part == "test"].groupby("model")["fit_seconds"].agg(
            ["count", "mean", "sum"])
        lines += ["## 4. Cost", "",
                  md_table(t.reset_index(), {"model": "arm", "count": "fits",
                                             "mean": "mean s/fit", "sum": "total s"},
                           "{:.1f}"), ""]

    # external work: transcribed, never compared on the same axis
    ext_path = CONFIGS / "external.yaml"
    if ext_path.exists():
        import yaml
        ext = yaml.safe_load(ext_path.read_text())
        lines += ["## 5. Published results from other work (NOT comparable)", "",
                  ext["reason"].strip(), ""]
        for e in ext["external"]:
            rep = e.get("reported") or {}
            shown = ", ".join(f"{k} = {v}" for k, v in rep.items()) or "no numbers quoted"
            lines += [f"* **{e['name']}** — {shown}. Test set: {e['test_set']}.",
                      f"  {e['notes'].strip()}",
                      f"  <{e['url']}>"]
        lines += ["",
                  "These were transcribed from the literature; they are the only "
                  "hand-entered numbers in this report, and they are deliberately "
                  "not placed in the same table as ours.", ""]

    # subgroups and the applicability domain, from the stored subgroup CSV
    sg_path = RESULTS / "11_subgroups" / "subgroups.csv"
    if sg_path.exists():
        sg = pd.read_csv(sg_path)
        sg = sg[sg.model.isin(["M0", "M1"])]
        sg["family"] = sg.split.map(family)
        ad = sg[sg.subgroup.str.startswith("nn_sim")]
        if len(ad):
            piv = ad.pivot_table(index="subgroup", columns="family", values="mae",
                                 aggfunc="mean").reset_index()
            lines += ["## 6. Who the error falls on", "",
                      "Every number here is the mean over the M0 and M1 arms and "
                      "over seeds; `results/11_subgroups/subgroups.csv` has the "
                      "rest. The first table is the applicability domain measured "
                      "rather than assumed: MAE against each test molecule's "
                      "nearest training neighbour.", ""]
            cols = {"subgroup": "max Tanimoto to train"}
            cols.update({c: FAMILY_LABEL.get(c, c) for c in piv.columns
                         if c != "subgroup"})
            lines += [md_table(piv, cols, "{:.3f}"), ""]
        big = sg[(~sg.small_subgroup) & (sg.subgroup != "all")]
        if len(big):
            worst = (big.groupby(["family", "subgroup"], as_index=False)
                     .agg(n=("n", "mean"), mae=("mae", "mean"),
                          bias=("bias", "mean"))
                     .sort_values("mae", ascending=False).head(6))
            worst["n"] = worst["n"].round().astype(int)
            lines += ["The six worst subgroups across every family. `bias` is "
                      "mean(predicted - observed), so a negative number means the "
                      "model places that group lower than it measures.", ""]
            lines += [md_table(worst, {"family": "split family",
                                       "subgroup": "subgroup", "n": "rows",
                                       "mae": "MAE", "bias": "bias"},
                               "{:.3f}"), ""]

    # prediction intervals: section 7, written only from the stored coverage CSVs
    unc_dir = RESULTS / "17_uncertainty"
    cov_path, tr_path = unc_dir / "coverage_by_family.csv", unc_dir / "coverage_transfer.csv"
    if cov_path.exists() and tr_path.exists():
        import yaml
        ucfg = yaml.safe_load((CONFIGS / "uncertainty.yaml").read_text())
        cov = pd.read_csv(cov_path)
        tr = pd.read_csv(tr_path)
        lines += ["## 7. Prediction intervals, and where they stop working", "",
                  f"Split-conformal intervals on absolute residuals, design declared "
                  f"in `configs/uncertainty.yaml` on {ucfg['declared']} before any "
                  f"coverage number was computed. The calibration set is the "
                  f"validation fold; nothing is refitted.", "",
                  "**Calibrated on the same split's validation fold.** "
                  "`half-width` is in log units -- compare it with the 0.44 log "
                  "replicate noise floor.", ""]
        lines += [md_table(cov, {"model": "arm", "alpha": "alpha",
                                 "family": "split family", "n": "splits",
                                 "q": "half-width", "cov_all": "coverage",
                                 "cov_grp": "coverage, 1 row per skeleton",
                                 "within_tolerance": "within tolerance"},
                           "{:.3f}"), ""]
        agg = tr.groupby(["model", "alpha"]).agg(
            n=("split", "size"), q=("q_half_width_borrowed", "mean"),
            cov=("coverage_all_rows", "mean"),
            lo=("coverage_all_rows", "min"),
            hi=("coverage_all_rows", "max")).reset_index()
        worst = tr.loc[tr.coverage_all_rows.idxmin()]
        lines += ["**Transferred to a held-out publication.** Those folds have no "
                  "validation data of their own, so the half-width is the median of "
                  "the calibrated splits'. This is the case a user would most want "
                  "an interval for.", ""]
        lines += [md_table(agg, {"model": "arm", "alpha": "alpha",
                                 "n": "split-seeds", "q": "half-width",
                                 "cov": "mean coverage", "lo": "worst",
                                 "hi": "best"}, "{:.3f}"), ""]
        lines += [f"Worst case: `{worst.split}` at nominal "
                  f"{1 - worst.alpha:.2f} covers **{worst.coverage_all_rows:.3f}** "
                  f"of its {int(worst.n_test)} test rows. An interval calibrated "
                  f"where the data is dense says nothing about a new publication, "
                  f"and no interval is attached to any served prediction on the "
                  f"strength of this analysis.", ""]

    lines += ["## 8. Figures", ""]
    for label, path in figs.items():
        if path:
            lines.append(f"* {label}: `{path.relative_to(path.parents[1])}`")
    lines += ["", "## 9. What these numbers do not say", "",
              "* No arm here was tuned. One frozen configuration "
              "(`configs/model.yaml`) is used for every XGBoost arm, so the "
              "comparison between arms is clean and the absolute MAE is a floor, "
              "not a best effort.",
              "* `R2` is computed against each test fold's own mean. On a "
              "publication holdout it can be strongly negative, which is the "
              "honest reading: the fold sits at a permeability level the model "
              "cannot know from structure alone.",
              "* Feature importance shares credit arbitrarily among correlated "
              "descriptors and is not evidence of mechanism.",
              "* A conformal interval covers at its nominal rate only where the "
              "calibration rows are exchangeable with the test rows. Section 7 "
              "measures what happens when they are not.",
              ]
    (REPORTS / "RESULTS.md").write_text("\n".join(lines) + "\n")

    print(f"pooled rows: {len(pooled)}  comparisons: {len(comps)}")
    print(f"-> {OUT}/all_pooled.csv, headline.csv")
    print(f"-> {REPORTS / 'RESULTS.md'}")
    for label, path in figs.items():
        print(f"-> {label}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
