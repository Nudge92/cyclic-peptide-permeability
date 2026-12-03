#!/usr/bin/env python
"""Stage 4 -- build the solvent3d_geom feature block from the downloaded .mol files.

    python scripts/15_build_3d_features.py
    python scripts/15_build_3d_features.py --workers 8

Produces data/processed/features/solvent3d_geom.npz with, per structure:

    <feature>_chcl3, <feature>_h2o          the per-solvent value
    d_<feature>                             water minus chloroform

for every feature in cycpep.geom3d.FEATURE_NAMES. A structure with a missing or
unreadable file for either solvent gets NaN across the block, which the dataset
layer turns into an exclusion rather than an imputation -- the missingness is by
source version, not at random.

What this block is NOT: an ensemble. One conformer per solvent means no variability
feature and no hydrogen-bond occupancy, whatever ARCHITECTURE.md asks for. The
manifest written here says so in its own words so that no later reader has to
infer it.
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cycpep import env, geom3d  # noqa: E402
from cycpep.paths import (  # noqa: E402
    COHORT_CSV,
    DATA_RAW,
    FEATURE_DIR,
    RESULTS,
    sha256,
    write_json,
)

MOL_DIR = DATA_RAW / "cycpeptmpdb_3d"
SOLVENTS = {"chcl3": "_CHCl3", "h2o": "_H2O"}


def one_structure(args) -> tuple[int, dict | None, str]:
    """Geometry for both solvents of one structure, or a reason it is unavailable."""
    row, src_id = args
    vals = {}
    for solvent, suffix in SOLVENTS.items():
        path = MOL_DIR / solvent / f"CycPeptMPDB_ID_{src_id}{suffix}.mol"
        if not path.exists():
            return row, None, f"missing {solvent}"
        try:
            g = geom3d.from_molfile(path)
        except ValueError as exc:
            return row, None, f"{solvent}: {exc}"
        vals[solvent] = g.as_dict()

    if vals["chcl3"]["n_atoms"] != vals["h2o"]["n_atoms"]:
        # the same molecule in two solvents must have the same atoms; if not, the
        # pairing is wrong and a difference feature would be meaningless
        return row, None, "atom count differs between solvents"

    out = {}
    for name in geom3d.FEATURE_NAMES:
        out[f"{name}_chcl3"] = vals["chcl3"][name]
        out[f"{name}_h2o"] = vals["h2o"][name]
        out[f"d_{name}"] = vals["h2o"][name] - vals["chcl3"][name]
    return row, out, "ok"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    cohort = pd.read_csv(COHORT_CSV, usecols=["structure_key", "src_ID",
                                              "has_3d_psa", "pep_heavy_atoms"])
    jobs = [(i, int(r.src_ID)) for i, r in cohort.iterrows()
            if bool(r.has_3d_psa)]
    print(f"{len(cohort)} structures, {len(jobs)} with a 3D source id")

    columns = [f"{n}_{s}" for n in geom3d.FEATURE_NAMES for s in ("chcl3", "h2o")]
    columns += [f"d_{n}" for n in geom3d.FEATURE_NAMES]
    columns = sorted(set(columns))
    X = np.full((len(cohort), len(columns)), np.nan)
    col_index = {c: i for i, c in enumerate(columns)}

    reasons: dict[str, int] = {}
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row, vals, reason in pool.map(one_structure, jobs, chunksize=16):
            done += 1
            if vals is None:
                reasons[reason] = reasons.get(reason, 0) + 1
            else:
                for k, v in vals.items():
                    X[row, col_index[k]] = v
            if done % 1000 == 0:
                print(f"  {done}/{len(jobs)}  {done / (time.time() - t0):.0f}/s")

    complete = np.isfinite(X).all(axis=1)
    # The atom-count columns exist only as a consistency check; they are constant
    # per molecule and must not be fed to a model as a "3D" feature. The first
    # build kept d_n_atoms by accident and it measured exactly zero on all 6,560
    # complete rows -- i.e. the chloroform and water files really do describe the
    # same molecule. That is worth asserting rather than carrying as a dead column.
    i_dn = columns.index("d_n_atoms")
    bad = int((X[complete, i_dn] != 0).sum())
    if bad:
        raise RuntimeError(
            f"{bad} molecules have different atom counts in the two solvent files; "
            "the per-solvent pairing is wrong and every d_ feature is meaningless")
    drop = [c for c in columns if c.startswith("n_atoms") or c == "d_n_atoms"]
    keep_idx = [i for i, c in enumerate(columns) if c not in drop]
    X_keep = X[:, keep_idx]
    cols_keep = [columns[i] for i in keep_idx]

    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FEATURE_DIR / "solvent3d_geom.npz",
                        X=X_keep, columns=np.array(cols_keep))

    # how much do the two solvents actually differ? if they did not, M4 would have
    # nothing to test, so this goes in the manifest as a measured number
    d_cols = [i for i, c in enumerate(cols_keep) if c.startswith("d_")]
    d_abs = np.abs(X_keep[np.ix_(complete, d_cols)])
    diffs = {cols_keep[d_cols[j]]: {
        "median_abs": float(np.median(d_abs[:, j])),
        "p95_abs": float(np.percentile(d_abs[:, j], 95)),
        "frac_exactly_zero": float((d_abs[:, j] == 0).mean()),
    } for j in range(len(d_cols))}

    manifest = {
        "block": "solvent3d_geom",
        "n_rows": int(X_keep.shape[0]),
        "n_columns": int(X_keep.shape[1]),
        "columns": cols_keep,
        "n_rows_complete": int(complete.sum()),
        "missing_is_random": False,
        "missing_reasons": reasons,
        "dropped_columns": drop,
        "source": "CycPeptMPDB per-solvent .mol files (heavy atoms only, ONE "
                  "minimum-energy conformer per solvent)",
        "not_computable": {
            "hbond_occupancy": "needs hydrogen positions and an ensemble; the "
                               "n_polar_contacts features are a geometric proxy "
                               "for opportunity, not an occupancy",
            "ensemble_variability": "needs more than one conformer per solvent; "
                                    "the database provides exactly one",
        },
        "caveats": [
            "SASA is computed on heavy atoms only and is therefore systematically "
            "smaller than an all-atom SASA; only differences between solvents and "
            "rankings across molecules are meaningful.",
            "SASA uses a deterministic 256-point golden-spiral sphere, so the same "
            "input always gives the same number.",
        ],
        "solvent_differences": diffs,
        "inputs_sha256": {"cohort.csv": sha256(COHORT_CSV)},
        "environment": env.fingerprint(),
        "seconds": round(time.time() - t0, 1),
    }
    write_json(FEATURE_DIR / "solvent3d_geom_manifest.json", manifest)
    write_json(RESULTS / "15_3d_features" / "summary.json", manifest)

    print(f"\nblock written: {X_keep.shape[0]} x {X_keep.shape[1]}, "
          f"{int(complete.sum())} complete rows")
    if reasons:
        print("unavailable:", reasons)
    print("\nwater minus chloroform, median |difference|:")
    for name, rec in sorted(diffs.items(), key=lambda kv: -kv[1]["median_abs"])[:8]:
        print(f"  {name:38s} {rec['median_abs']:10.4f}  "
              f"(p95 {rec['p95_abs']:.4f}, exactly zero "
              f"{rec['frac_exactly_zero']:.1%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
