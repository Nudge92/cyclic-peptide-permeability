#!/usr/bin/env python
"""Subgroup performance and applicability domain, from stored predictions.

    python scripts/11_subgroups.py                      # all arms it can find
    python scripts/11_subgroups.py --arms M0 M1 M2 M3

EXPERIMENTS.md asks for subgroup performance and for the train/test similarity and
applicability domain to be quantified. Nothing is refitted here: every number comes
from the prediction files written by stages 05/07/09/10, so this script is cheap
and can be rerun as more arms land.

Subgroups are the axes along which this cohort is actually heterogeneous:
    * macrocycle topology    Circle vs Lariat
    * peptide size           monomer count
    * nearest-neighbour similarity to the training fold (the AD axis)
    * residues of unknown D/L configuration (48 % of the cohort has at least one)
    * source publication
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cycpep import dataset, metrics, similarity  # noqa: E402
from cycpep.paths import COHORT_CSV, RESULTS, write_json  # noqa: E402

OUT = RESULTS / "11_subgroups"
PRED_DIRS = [RESULTS / "05_tabular" / "predictions",
             RESULTS / "07_m2" / "predictions",
             RESULTS / "09_m3" / "predictions",
             RESULTS / "10_m5" / "predictions"]
MIN_N = 25          # below this a subgroup MAE is noise; reported but flagged


def find_runs() -> pd.DataFrame:
    recs = []
    for d in PRED_DIRS:
        if not d.exists():
            continue
        for p in sorted(d.glob("*.npz")):
            stem = p.stem
            if "__" not in stem:
                continue
            split, model, rest = stem.split("__", 2)
            if "seed" not in rest:
                continue
            after = rest.split("seed", 1)[1]
            seed = after.split("_")[0]
            tag = after[len(seed):].lstrip("_")      # "" for the main run
            recs.append({"split": split, "model": model, "seed": int(seed),
                         "tag": tag, "path": str(p)})
    return pd.DataFrame(recs)


def seed_average(runs: pd.DataFrame, split: str, model: str, tag: str = ""):
    sub = runs[(runs.split == split) & (runs.model == model) & (runs.tag == tag)]
    if sub.empty:
        return None, None
    preds, idx, y = [], None, None
    for _, r in sub.iterrows():
        with np.load(r.path) as z:
            if idx is None:
                idx, y = z["test_index"], z["y_test"]
            elif not np.array_equal(idx, z["test_index"]):
                raise RuntimeError(f"{r.path}: test rows differ between seeds")
            preds.append(z["p_test"])
    return (np.mean(preds, axis=0), {"index": idx, "y": y})


def nn_similarity_to_train(ds, rows=None) -> np.ndarray:
    """Max Tanimoto from each molecule in `rows` to any training molecule.

    `rows` defaults to the whole test fold; a paired run scores a subset of it.
    """
    rows = ds.test if rows is None else np.asarray(rows)
    smis = ds.cohort["canonical_smiles"].to_numpy()
    fps_test = similarity.fingerprint_matrix(smis[rows])
    fps_train = similarity.fingerprint_matrix(smis[ds.train])
    sim = similarity.tanimoto_cross(fps_test, fps_train)
    return sim.max(axis=1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=None)
    ap.add_argument("--splits", nargs="+", default=None)
    ap.add_argument("--tag", default="",
                    help='prediction-file tag; "" is the main full-cohort run')
    args = ap.parse_args()

    runs = find_runs()
    if not runs.empty:
        runs = runs[runs.tag == args.tag]        # one run at a time, never mixed
    if runs.empty:
        print("no prediction files found -- run a training stage first")
        return 1
    arms = args.arms or [m for m in ["median", "M0", "M1", "M2", "M3", "M3-nostereo",
                                     "M1+water", "M1+nonpolar", "M1+both",
                                     "M1+delta", "M1+geom", "M4", "M4geom",
                                     "M5", "stack", "branch_mean"]
                         if m in set(runs.model)]
    splits = args.splits or sorted(set(runs.split))
    print(f"arms: {arms}\nsplits: {len(splits)}")

    cohort = pd.read_csv(COHORT_CSV)
    seqs_path = Path("data/processed/sequences.csv")
    shapes = None
    if seqs_path.exists():
        s = pd.read_csv(seqs_path, usecols=["structure_key", "shape", "n_monomers",
                                            "ring_size"])
        shapes = s.set_index("structure_key")

    rows, ad_rows = [], []
    for split in splits:
        ds = dataset.build(split, "M0")
        if len(ds.test) == 0:
            continue

        # Which rows this run actually scored. A paired run (--paired-only) scores
        # the subset of the test fold where every requested feature block exists,
        # so the stored index -- not the split definition -- decides what these
        # tables describe. Two guards replace the equality check that used to be
        # here: the stored rows must come from this split's test fold, and every
        # arm in one run must have scored the identical subset, or the arms are
        # not comparable to each other.
        stored, te_set = {}, set(int(i) for i in ds.test)
        for model in arms:
            p, meta = seed_average(runs, split, model, args.tag)
            if p is None:
                continue
            idx = np.asarray(meta["index"])
            outside = [int(i) for i in idx if int(i) not in te_set]
            if outside:
                raise RuntimeError(
                    f"{split}/{model}: {len(outside)} stored rows are not in this "
                    f"split's test fold (first: {outside[:5]})")
            stored[model] = (p, meta, idx)
        if not stored:
            continue
        ref_model, (_, _, te) = next(iter(stored.items()))
        for model, (_, _, idx) in stored.items():
            if not np.array_equal(idx, te):
                raise RuntimeError(
                    f"{split}: {model} scored {len(idx)} rows, {ref_model} scored "
                    f"{len(te)} -- arms in one run must share identical rows")

        info = cohort.iloc[te].reset_index(drop=True)
        nn = nn_similarity_to_train(ds, te)

        groups = {
            "all": np.ones(len(te), bool),
        }
        if shapes is not None:
            sh = shapes.reindex(info.structure_key)
            for label in ("Circle", "Lariat"):
                groups[f"shape={label}"] = (sh["shape"] == label).to_numpy()
            n_mon = sh["n_monomers"].to_numpy()
            groups["size<=6"] = n_mon <= 6
            groups["size 7-9"] = (n_mon >= 7) & (n_mon <= 9)
            groups["size>=10"] = n_mon >= 10
        groups["config_unknown=0"] = (info.seq_n_config_unknown == 0).to_numpy()
        groups["config_unknown>=1"] = (info.seq_n_config_unknown >= 1).to_numpy()
        groups["has_3d"] = info.has_3d_psa.astype(bool).to_numpy()
        groups["no_3d"] = ~info.has_3d_psa.astype(bool).to_numpy()
        for lo, hi in ((0.0, 0.6), (0.6, 0.8), (0.8, 0.9), (0.9, 1.01)):
            groups[f"nn_sim {lo:.1f}-{hi:.1f}"] = (nn >= lo) & (nn < hi)

        for model, (p, meta, _) in stored.items():
            y = meta["y"]
            for name, mask in groups.items():
                if mask.sum() == 0:
                    continue
                rows.append({
                    "split": split, "model": model, "subgroup": name,
                    "n": int(mask.sum()),
                    "mae": metrics.mae(y[mask], p[mask]),
                    "rmse": metrics.rmse(y[mask], p[mask]),
                    "spearman": metrics.spearman(y[mask], p[mask]),
                    "y_mean": float(y[mask].mean()),
                    "bias": float(np.mean(p[mask] - y[mask])),
                    "small_subgroup": bool(mask.sum() < MIN_N),
                })
        ad_rows.append({
            "split": split, "n_test": int(len(te)),
            "n_test_full_fold": int(len(ds.test)),
            "nn_median": float(np.median(nn)), "nn_min": float(nn.min()),
            "nn_max": float(nn.max()),
            "frac_ge_0.9": float((nn >= 0.9).mean()),
            "frac_ge_0.8": float((nn >= 0.8).mean()),
            "frac_lt_0.6": float((nn < 0.6).mean()),
        })

    OUT.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"subgroups{suffix}.csv", index=False)
    ad = pd.DataFrame(ad_rows)
    ad.to_csv(OUT / f"applicability_domain{suffix}.csv", index=False)

    df["family"] = df.split.str.replace(r"_seed\d+", "", regex=True).str.replace(
        r"publication_holdout_.*", "publication_holdout", regex=True)
    summary = (df[~df.small_subgroup]
               .groupby(["family", "model", "subgroup"], as_index=False)
               .agg(mae=("mae", "mean"), bias=("bias", "mean"), n=("n", "sum")))
    summary.to_csv(OUT / f"subgroups_by_family{suffix}.csv", index=False)
    write_json(OUT / f"summary{suffix}.json", {
        "arms": arms, "n_splits": len(splits),
        "n_subgroup_rows": int(len(df)),
        "applicability_domain": ad.to_dict(orient="records"),
    })

    print(f"\n{len(df)} subgroup rows -> {OUT}")
    for fam in summary.family.unique():
        sub = summary[(summary.family == fam) & (summary.subgroup.isin(
            ["all", "shape=Circle", "shape=Lariat", "nn_sim 0.0-0.6",
             "nn_sim 0.9-1.0", "config_unknown>=1"]))]
        if sub.empty:
            continue
        print(f"\n### {fam}")
        print(sub.pivot_table(index="subgroup", columns="model",
                              values="mae").round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
