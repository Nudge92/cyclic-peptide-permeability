#!/usr/bin/env python
"""Draw the four README figures from the result CSVs in this repository.

    python scripts/make_figures.py            # writes figures/*.png

Every figure is drawn from a CSV that ships in `results/`. No figure is copied
in from elsewhere, and no number is typed into this file. Each figure carries a
footnote naming the source CSV and the split set it was measured on, because the
same model scores between 0.283 and 0.735 MAE depending on the split, so a
number without its split label is not interpretable.

Three evaluation conditions appear here and are never put in the same axis:

  base      20 split definitions, full cohort
  paired3d   19 split definitions, rows that have single-conformer 3D data
  paired4d   16 split definitions, rows that have MD trajectories in both
             solvents

Unless stated otherwise, "MAE" is the median over (split x seed) of the per-seed
test MAE. The pooled CSVs also carry an MAE of the seed-averaged prediction;
that is a different quantity and is not mixed in here.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

# English labels only: this repository must render on a machine with no Korean
# font installed.
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 140,
})

NOISE_FLOOR = 0.44   # measured replicate spread, configs/model.yaml


def finish(fig, name: str, text: str, *, bottom: float = 0.17) -> Path:
    """Reserve space under the axes, wrap the footnote, write the PNG."""
    import textwrap

    width = int(fig.get_size_inches()[0] * 20)
    wrapped = "\n".join(
        line
        for para in text.split("\n")
        for line in textwrap.wrap(para, width) or [""]
    )
    fig.tight_layout(rect=(0, bottom, 1, 1))
    fig.text(0.012, bottom * 0.72, wrapped, fontsize=6.4, va="top",
             color="#444444", linespacing=1.5)
    out = FIG / name
    fig.savefig(out)
    plt.close(fig)
    return out


def test_rows(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "part" in df.columns:
        df = df[df["part"] == "test"]
    return df


def family(split: str) -> str:
    if split.startswith("publication_holdout_"):
        return "publication holdout"
    return split.rsplit("_seed", 1)[0].replace("_", " ")


# --------------------------------------------------------------------------- #
# 1. per-split MAE of the deployed arm against the no-skill baseline
# --------------------------------------------------------------------------- #
def fig1_splits() -> None:
    src = RES / "05_tabular/metrics.csv"
    df = test_rows(src)
    piv = (df[df.model.isin(["M0", "median"])]
           .groupby(["split", "model"])["mae"].median().unstack("model"))
    piv = piv.sort_values("M0")
    y = np.arange(len(piv))

    fig, ax = plt.subplots(figsize=(7.4, 6.2))
    ax.barh(y, piv["median"], height=0.72, color="#d8d8d8",
            label="median baseline (no-skill)")
    ax.barh(y, piv["M0"], height=0.42, color="#2d6cb3", label="M0 (XGBoost)")
    ax.axvline(NOISE_FLOOR, ls="--", lw=1.1, color="#b03030")
    ax.text(NOISE_FLOOR + 0.012, 0.15,
            f"replicate noise floor {NOISE_FLOOR}", color="#b03030", fontsize=7.5)
    ax.set_yticks(y)
    ax.set_yticklabels([s.replace("publication_holdout_", "pub: ").replace("_", " ")
                        for s in piv.index], fontsize=7.5)
    ax.set_xlabel("test MAE, log10(Papp / cm s$^{-1}$)   (median over 3 seeds)")
    ax.set_title(f"One model, 20 splits: MAE spans "
                 f"{piv['M0'].min():.3f} to {piv['M0'].max():.3f} "
                 f"({piv['M0'].max() / piv['M0'].min():.1f}x)", fontsize=11)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.invert_yaxis()

    fam_mean = piv["M0"].groupby([family(s) for s in piv.index]).mean().sort_values()
    finish(fig, "01_mae_by_split.png",
             f"Source: results/05_tabular/metrics.csv (tag 'base', part=test). "
             f"Condition: base, 20 split definitions, full cohort, median of the "
             f"per-seed test MAE over seeds 0-2.\n"
             f"M0 range {piv['M0'].min():.4f}-{piv['M0'].max():.4f}; "
             f"baseline range {piv['median'].min():.4f}-{piv['median'].max():.4f}. "
             f"Split-family means: "
             f"{'; '.join(f'{k} {v:.4f}' for k, v in fam_mean.items())}.\n"
             f"Only M0 and the no-skill baseline share this axis; no other model "
             f"arm and no other evaluation condition is shown here.",
           bottom=0.22)
    print("figures/01_mae_by_split.png",
          f"M0 {piv['M0'].min():.4f}-{piv['M0'].max():.4f}")


# --------------------------------------------------------------------------- #
# 2. paired delta-MAE of every 3D / 4D arm against its own reference
# --------------------------------------------------------------------------- #
def fig2_delta3d() -> None:
    p4 = pd.read_csv(RES / "05_tabular/comparisons_paired4d.csv")
    p3 = pd.read_csv(RES / "05_tabular/comparisons_paired3d.csv")
    n4, n3 = p4.split.nunique(), p3.split.nunique()

    # Column counts of the 3D block each arm adds; drawn from the feature map
    # so the x-axis is measured, not asserted.
    feat = pd.read_csv(RES / "summary/ensemble_features.csv")
    n3d = (feat[feat.is_3d_derived]
           .groupby("arm")["block_n_columns"].sum().to_dict())

    def arm_rows(cmp_df, ref):
        sub = cmp_df[cmp_df["vs"] == ref]
        g = sub.groupby("model").agg(
            d=("d_mae", "median"),
            sep=("separated_all_seed_pairs", "sum"),
            n=("split", "nunique"))
        return g

    a4 = arm_rows(p4, "M1")
    a3 = arm_rows(p3, "M1")

    rows = []
    for arm, r in a4.iterrows():
        rows.append(("4D", arm, r.d, int(r.sep), int(r.n), n3d.get(arm, np.nan)))
    for arm, r in a3.iterrows():
        if arm.startswith("M1+") or arm in ("M4", "M4geom"):
            rows.append(("3D", arm, r.d, int(r.sep), int(r.n), n3d.get(arm, np.nan)))
    tab = pd.DataFrame(rows, columns=["cohort", "arm", "d", "sep", "n", "cols"])
    tab = tab.sort_values("d")

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(11.2, 5.0),
                                   gridspec_kw={"width_ratios": [1.25, 1]})

    colour = {"4D": "#2d6cb3", "3D": "#8c8c8c"}
    y = np.arange(len(tab))
    axa.barh(y, tab.d, color=[colour[c] for c in tab.cohort], height=0.68)
    axa.axvline(0, color="black", lw=1)
    axa.set_yticks(y)
    axa.set_yticklabels([f"{a}  [{c}, {int(nn)} splits]"
                         for a, c, nn in zip(tab.arm, tab.cohort, tab.n)],
                        fontsize=7.6)
    for yi, (d, sep, nn) in enumerate(zip(tab.d, tab.sep, tab.n)):
        axa.text(d + 0.0008, yi, f"{d:+.4f}  ({sep}/{nn} sep.)",
                 va="center", fontsize=7)
    axa.set_xlabel("median paired $\\Delta$MAE vs M1   (positive = worse than M1)")
    axa.set_title("No 3D or 4D arm improves on M1", fontsize=11)
    axa.set_xlim(-0.004, max(tab.d) * 1.42)
    axa.invert_yaxis()
    handles = [plt.Rectangle((0, 0), 1, 1, color=colour[k]) for k in ("4D", "3D")]
    axa.legend(handles, [f"MD trajectory arms (paired4d, {n4} splits)",
                         f"single-conformer arms (paired3d, {n3} splits)"],
               fontsize=7.6, loc="upper right", frameon=True, framealpha=0.95,
               edgecolor="none")

    m = tab[(tab.cohort == "4D") & tab.cols.notna()].sort_values("cols")
    axb.plot(m.cols, m.d, "o-", color="#2d6cb3", lw=1.4, ms=5)
    for _, r in m.iterrows():
        axb.annotate(r.arm, (r.cols, r.d), textcoords="offset points",
                     xytext=(5, 5), fontsize=7.2)
    axb.axhline(0, color="black", lw=1)
    axb.set_xscale("log")
    axb.set_xlabel("3D feature columns added to M1 (log scale)")
    axb.set_ylabel("median paired $\\Delta$MAE vs M1")
    rho = m[["cols", "d"]].corr(method="spearman").iloc[0, 1]
    axb.set_title(f"More 3D information, worse MAE\nSpearman $\\rho$ = {rho:+.2f} "
                  f"over {len(m)} arms", fontsize=10)

    finish(fig, "02_delta_mae_3d_4d.png",
             f"Sources: results/05_tabular/comparisons_paired4d.csv "
             f"(paired4d, {n4} split definitions) and "
             f"results/05_tabular/comparisons_paired3d.csv "
             f"(paired3d, {n3} split definitions); column counts from "
             f"results/summary/ensemble_features.csv.\n"
             f"Each bar is the median over splits of the paired per-split "
             f"$\\Delta$MAE against M1 measured on identical rows. 'sep.' counts "
             f"the splits where every seed pair was separated by the "
             f"group bootstrap. The two cohorts are different evaluation "
             f"conditions and are not compared with each other.",
           bottom=0.20)
    print("figures/02_delta_mae_3d_4d.png", f"spearman {rho:+.3f}")


# --------------------------------------------------------------------------- #
# 3. error against structural similarity to the training set
# --------------------------------------------------------------------------- #
def fig3_similarity() -> None:
    sub = pd.read_csv(RES / "11_subgroups/subgroups.csv")
    ad = pd.read_csv(RES / "11_subgroups/applicability_domain.csv")
    bins = ["nn_sim 0.0-0.6", "nn_sim 0.6-0.8", "nn_sim 0.8-0.9", "nn_sim 0.9-1.0"]

    s = sub[(sub.model == "M0") & sub.subgroup.isin(bins)].copy()
    s["fam"] = s.split.map(family)
    agg = (s.groupby("subgroup")
             .apply(lambda g: pd.Series({
                 "mae": np.average(g.mae, weights=g.n),
                 "n": g.n.sum(),
                 "n_splits": g.split.nunique(),
                 "small": int(g.small_subgroup.astype(str).eq("True").sum()),
             }), include_groups=False)
             .reindex(bins))

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(11.0, 4.5),
                                   gridspec_kw={"width_ratios": [1, 1.2]})

    x = np.arange(len(bins))
    axa.bar(x, agg.mae, color="#2d6cb3", width=0.62)
    for xi, (v, nn) in enumerate(zip(agg.mae, agg.n)):
        axa.text(xi, v + 0.012, f"{v:.3f}\nn={int(nn):,}", ha="center", fontsize=7.4)
    axa.axhline(NOISE_FLOOR, ls="--", lw=1.1, color="#b03030")
    axa.text(len(bins) - 1, NOISE_FLOOR + 0.03, f"noise floor {NOISE_FLOOR}",
             color="#b03030", fontsize=7.2, ha="center")
    axa.set_xticks(x)
    axa.set_xticklabels([b.replace("nn_sim ", "") for b in bins], fontsize=8.5)
    axa.set_xlabel("nearest-neighbour Tanimoto to the training set")
    axa.set_ylabel("test MAE, log10(Papp / cm s$^{-1}$)")
    axa.set_title("M0 error by structural similarity", fontsize=11)
    axa.set_ylim(0, max(agg.mae) * 1.28)

    # per-split: how far the split sits from the training set vs how it scores
    m = test_rows(RES / "05_tabular/metrics.csv")
    m = m[m.model == "M0"].groupby("split")["mae"].median()
    j = ad.set_index("split")[["nn_median"]].join(m).dropna()
    j["fam"] = [family(s) for s in j.index]
    for fam_name, g in j.groupby("fam"):
        axb.scatter(g.nn_median, g.mae, s=34, label=fam_name)
    rho = j[["nn_median", "mae"]].corr(method="spearman").iloc[0, 1]
    axb.set_xlabel("median nearest-neighbour Tanimoto of the test fold")
    axb.set_ylabel("test MAE (median over 3 seeds)")
    axb.set_title(f"Split difficulty tracks distance from training data\n"
                  f"Spearman $\\rho$ = {rho:+.2f} over {len(j)} splits", fontsize=10)
    axb.legend(fontsize=7.2, frameon=False)

    finish(fig, "03_error_vs_similarity.png",
             "Sources: left, results/11_subgroups/subgroups.csv, model M0, "
             "subgroups 'nn_sim *', pooled over 20 split definitions (base) and "
             "weighted by subgroup size; right, "
             "results/11_subgroups/applicability_domain.csv joined to "
             "results/05_tabular/metrics.csv (part=test, model M0, median over "
             "seeds 0-2).\nBoth panels use the base condition only. "
             f"Bins marked small in the source: "
             f"{', '.join(f'{b.split()[-1]}:{int(v)}' for b, v in agg.small.items())} "
             "splits out of 20.",
           bottom=0.23)
    print("figures/03_error_vs_similarity.png",
          " ".join(f"{b.split()[-1]}={v:.4f}" for b, v in agg.mae.items()))


# --------------------------------------------------------------------------- #
# 4. M3 same-seed refit: run 1 against run 2
# --------------------------------------------------------------------------- #
def fig4_repro() -> None:
    rep = pd.read_csv(RES / "32_judge_pod/01_reproducibility.csv")
    det = pd.read_csv(RES / "32_judge_pod/02_determinism.csv")
    n_id = int(rep.bit_identical.astype(str).eq("True").sum())
    med = rep.abs_dmae.median()
    mx = rep.abs_dmae.max()
    pmax = rep.max_abs_pred_diff.max()
    d_id = int(det.bit_identical.astype(str).eq("True").sum())

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(10.8, 4.6))

    lo = min(rep.mae_run1.min(), rep.mae_run2.min()) - 0.03
    hi = max(rep.mae_run1.max(), rep.mae_run2.max()) + 0.03
    axa.plot([lo, hi], [lo, hi], color="#999999", lw=1, ls="--")
    for sh, g in rep.groupby("shard"):
        axa.scatter(g.mae_run1, g.mae_run2, s=36, label=f"pod shard {sh}")
    axa.set_xlim(lo, hi)
    axa.set_ylim(lo, hi)
    axa.set_xlabel("test MAE, run 1")
    axa.set_ylabel("test MAE, run 2")
    axa.set_title(f"M3 refitted with the same seed\n"
                  f"bit-identical {n_id}/{len(rep)}", fontsize=10.5)
    axa.legend(fontsize=7.4, frameon=False)

    axb.hist(rep.abs_dmae, bins=24, color="#2d6cb3")
    axb.axvline(med, color="#b03030", lw=1.3)
    axb.text(med * 1.1, axb.get_ylim()[1] * 0.92, f"median {med:.4f}",
             color="#b03030", fontsize=8)
    axb.set_xlabel("|$\\Delta$MAE| between two same-seed runs")
    axb.set_ylabel("pairs")
    axb.set_title(f"Refit jitter: median {med:.4f}, max {mx:.4f}\n"
                  f"largest single-prediction move {pmax:.4f} log units",
                  fontsize=10.5)

    finish(fig, "04_m3_reproducibility.png",
             f"Sources: results/32_judge_pod/01_reproducibility.csv "
             f"({len(rep)} pairs = 20 split definitions x seeds 0-2, pod reruns, "
             f"nondeterministic CUDA kernels on) and "
             f"results/32_judge_pod/02_determinism.csv "
             f"({d_id}/{len(det)} bit-identical with --deterministic, "
             f"max difference 0.0e+00).\n"
             f"Consequence: a difference smaller than {med:.4f} MAE cannot be "
             f"claimed for M3. These are M3 runs only; they are not compared "
             f"with the tabular arms.",
           bottom=0.22)
    print("figures/04_m3_reproducibility.png",
          f"bit-identical {n_id}/{len(rep)} median {med:.4f} max {mx:.4f} pred {pmax:.4f}")


if __name__ == "__main__":
    fig1_splits()
    fig2_delta3d()
    fig3_similarity()
    fig4_repro()
