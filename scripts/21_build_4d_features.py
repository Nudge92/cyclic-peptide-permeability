#!/usr/bin/env python
"""Build the ``cycpep4d_summary`` feature block from CycPeptMPDB-4D's own CSV.

    python scripts/21_build_4d_features.py

These are REAL ensemble-derived numbers: the dataset authors computed them over
100 MD frames per peptide per solvent, so unlike ``solvent3d`` (one minimum-energy
conformer per solvent) they already carry ensemble information. What they do NOT
carry is per-frame spread -- standard deviation, flexibility, H-bond occupancy --
because the CSV publishes means only. Those need the 1.7 GB trajectory archive and
are built by a separate script.

Building this block first is deliberate: it is free, it needs no trajectories, and
it answers "do ensemble means help at all?" before any paid compute is spent on
the per-frame features.

Source: https://zenodo.org/records/21274695  (v3, 2026-07-09, CC-BY-4.0)
Linked to our cohort by ``CycPeptMPDB_ID``; that join was verified to preserve
stereochemistry exactly (1,500/1,500 full InChIKey match in a sample).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw_4d" / "CycPeptMPDB-4D.csv"
OUT = ROOT / "data" / "processed" / "features" / "cycpep4d_summary.npz"
MAN = ROOT / "data" / "processed" / "features" / "cycpep4d_summary_manifest.json"

#: Per-solvent ensemble descriptors published in the 4D CSV.
WATER = ["Water_avgRMSD_All", "Water_avgRMSD_BackBone", "Water_avgGR",
         "Water_3D_SASA", "Water_3D_NPSA", "Water_3D_PSA",
         "Water_Desolvation_Free_Energy"]
HEXANE = ["Hexane_avgRMSD_All", "Hexane_avgRMSD_BackBone", "Hexane_avgGR",
          "Hexane_3D_SASA", "Hexane_3D_NPSA", "Hexane_3D_PSA"]
#: water-minus-hexane, only for descriptors that exist in both solvents
PAIRED = [("Water_avgRMSD_All", "Hexane_avgRMSD_All"),
          ("Water_avgRMSD_BackBone", "Hexane_avgRMSD_BackBone"),
          ("Water_avgGR", "Hexane_avgGR"),
          ("Water_3D_SASA", "Hexane_3D_SASA"),
          ("Water_3D_NPSA", "Hexane_3D_NPSA"),
          ("Water_3D_PSA", "Hexane_3D_PSA")]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


if not RAW.exists():
    sys.exit(f"missing {RAW} -- download it first (see configs/data.yaml)")

cohort = pd.read_csv(ROOT / "data" / "processed" / "cohort.csv")
four = pd.read_csv(RAW)
four["CycPeptMPDB_ID"] = four.CycPeptMPDB_ID.astype(str)
assert four.CycPeptMPDB_ID.is_unique, "4D CSV has duplicate CycPeptMPDB_ID"

missing_cols = [c for c in WATER + HEXANE if c not in four.columns]
assert not missing_cols, f"4D CSV is missing expected columns: {missing_cols}"

# One cohort structure can carry several source rows (replicates merged at
# cohort build time). Explode, join, then average the 4D descriptors over the
# matching source rows -- and record how often that actually happens.
pairs = []
for i, ids in zip(cohort.index, cohort.source_ids.astype(str)):
    for x in ids.split("|"):
        pairs.append((i, x.strip()))
link = pd.DataFrame(pairs, columns=["row", "CycPeptMPDB_ID"])
j = link.merge(four, on="CycPeptMPDB_ID", how="inner")
n_multi = int((j.groupby("row").size() > 1).sum())

cols = WATER + HEXANE
agg = j.groupby("row")[cols].mean()

X = np.full((len(cohort), len(cols) + len(PAIRED)), np.nan, dtype=np.float64)
X[agg.index.to_numpy(), : len(cols)] = agg.to_numpy()
for k, (w, h) in enumerate(PAIRED):
    X[:, len(cols) + k] = X[:, cols.index(w)] - X[:, cols.index(h)]
columns = [f"c4d::{c}" for c in cols] + [f"c4d::d_{w.replace('Water_', '')}"
                                         for w, _ in PAIRED]
assert X.shape[1] == len(columns), "column count mismatch"

complete = ~np.isnan(X).any(axis=1)
n_complete = int(complete.sum())

# Missingness is by publication, not at random -- record it so no later step can
# treat these NaNs as ignorable.
src = cohort["src_Source"] if "src_Source" in cohort.columns else pd.Series("?", index=cohort.index)
by_pub = (pd.DataFrame({"src": src, "has4d": complete})
          .groupby("src").has4d.agg(["sum", "size"]))
by_pub["pct"] = (100 * by_pub["sum"] / by_pub["size"]).round(1)
zero = sorted(by_pub[by_pub["sum"] == 0].index.tolist())

np.savez_compressed(OUT, X=X, columns=np.array(columns, dtype=object))
man = {
    "block": "cycpep4d_summary",
    "built_by": "scripts/21_build_4d_features.py",
    "source": {
        "name": "CycPeptMPDB-4D",
        "doi": "10.5281/zenodo.21274695",
        "version": "v3 (2026-07-09)",
        "licence": "CC-BY-4.0",
        "csv_sha256": sha256(RAW),
        "what_these_numbers_are": (
            "means over 100 MD frames per peptide per solvent, computed by the "
            "dataset authors; per-frame spread is NOT in this CSV"),
    },
    "join": {
        "key": "CycPeptMPDB_ID",
        "stereochemistry_preserved": True,
        "evidence": "1500/1500 full InChIKey match in a sample; 0 skeleton-only matches",
        "cohort_rows_with_several_source_rows": n_multi,
        "aggregation_across_source_rows": "mean",
    },
    "shape": list(X.shape),
    "columns": columns,
    "n_rows_complete": n_complete,
    "n_rows_missing": int(len(cohort) - n_complete),
    "missing_is_random": False,
    "missing_by_publication": {
        "note": "4D covers only 5 publications; the rest have no MD data at all",
        "publications_with_zero_coverage": zero,
        "per_publication": {k: {"with_4d": int(r["sum"]), "total": int(r["size"]),
                                "pct": float(r["pct"])}
                            for k, r in by_pub.iterrows()},
    },
    "not_available_here": ["per-frame standard deviation", "conformational flexibility",
                           "conformational variance", "H-bond occupancy",
                           "intramolecular H-bond count"],
    "npz_sha256": None,
}
man["npz_sha256"] = sha256(OUT)
MAN.write_text(json.dumps(man, indent=2, ensure_ascii=False))

print(f"wrote {OUT.relative_to(ROOT)}  shape {X.shape}")
print(f"  complete rows {n_complete:,} / {len(cohort):,}  "
      f"({100*n_complete/len(cohort):.1f}%)")
print(f"  cohort rows matching several 4D source rows: {n_multi}")
print(f"  publications with ZERO 4D coverage ({len(zero)}): {', '.join(zero[:6])}"
      + (" ..." if len(zero) > 6 else ""))
print(f"  columns: {len(columns)}  ({len(cols)} native + {len(PAIRED)} water-minus-hexane)")
