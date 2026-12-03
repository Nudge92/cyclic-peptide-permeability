#!/usr/bin/env python
"""Turn the extracted trajectory features into a cohort-aligned feature block.

    python scripts/24_build_4d_traj_block.py

Reads results/23_4d_traj/traj_features.csv (one row per peptide per solvent) and
writes data/processed/features/cycpep4d_traj.npz aligned to cohort row order,
plus a manifest recording provenance, coverage and what is NOT in it.

Column layout, so the model arms can select slices by prefix:
    w4d::<name>   water ensemble
    h4d::<name>   hexane ensemble
    d4d::<name>   hexane minus water   (the solvent-response, which is the
                  quantity the project's hypothesis is actually about)
``n_donors`` is a property of the molecule, not of the solvent, so it appears
once under ``m4d::`` rather than three times.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "results" / "23_4d_traj" / "traj_features.csv"
OUT = ROOT / "data" / "processed" / "features" / "cycpep4d_traj.npz"
MAN = ROOT / "data" / "processed" / "features" / "cycpep4d_traj_manifest.json"

#: solvent-dependent descriptors (everything except molecule-level metadata)
PER_SOLVENT = [
    "rg_mean", "rg_std", "asphericity_mean", "asphericity_std",
    "sasa_total_mean", "sasa_total_std", "sasa_polar_mean", "sasa_polar_std",
    "sasa_apolar_mean", "frac_sasa_polar_mean", "polar_shielding_ratio",
    "rmsd_to_first_mean", "rmsd_to_first_max", "rmsf_mean", "rmsf_max",
    "conformational_variance", "hbond_count_mean", "hbond_count_std",
    "hbond_occupancy_max", "hbond_occupancy_mean_over_pairs",
    "n_persistent_hbonds",
]
MOLECULE_LEVEL = ["n_donors"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


if not SRC.exists():
    sys.exit(f"missing {SRC} -- run scripts/23_extract_4d_traj.py first")

raw = pd.read_csv(SRC)
err = raw.error.astype(str)
failed = raw[(err != "") & (err != "nan")]
assert len(failed) == 0, f"{len(failed)} extraction rows carry an error; fix those first"
raw["cycpeptmpdb_id"] = raw.cycpeptmpdb_id.astype(str)

wat = raw[raw.solvent == "H2O"].set_index("cycpeptmpdb_id")
hex_ = raw[raw.solvent == "Hexane"].set_index("cycpeptmpdb_id")
both = wat.index.intersection(hex_.index)
assert len(both) > 0, "no peptide has both solvents"
wat, hex_ = wat.loc[both], hex_.loc[both]

# n_donors must agree between solvents -- it is the same molecule. If it does
# not, the two files are not the same peptide and every delta would be noise.
mismatch = int((wat.n_donors.values != hex_.n_donors.values).sum())
assert mismatch == 0, (
    f"{mismatch} peptides have a different donor count in water vs hexane; "
    "the solvent pairing is wrong and every d4d:: column would be meaningless")
atom_mismatch = int((wat.n_atoms.values != hex_.n_atoms.values).sum())
assert atom_mismatch == 0, f"{atom_mismatch} peptides differ in atom count across solvents"

per_id = pd.DataFrame(index=both)
for c in PER_SOLVENT:
    per_id[f"w4d::{c}"] = wat[c].values
    per_id[f"h4d::{c}"] = hex_[c].values
    per_id[f"d4d::{c}"] = hex_[c].values - wat[c].values
for c in MOLECULE_LEVEL:
    per_id[f"m4d::{c}"] = wat[c].values
columns = list(per_id.columns)

cohort = pd.read_csv(ROOT / "data" / "processed" / "cohort.csv")
X = np.full((len(cohort), len(columns)), np.nan)
n_multi = 0
lut = per_id.to_dict("index")
for i, ids in enumerate(cohort.source_ids.astype(str)):
    hits = [lut[x.strip()] for x in ids.split("|") if x.strip() in lut]
    if not hits:
        continue
    if len(hits) > 1:
        n_multi += 1
    X[i] = np.mean([[h[c] for c in columns] for h in hits], axis=0)

complete = ~np.isnan(X).any(axis=1)
src_col = cohort["src_Source"] if "src_Source" in cohort.columns else pd.Series("?", index=cohort.index)
by_pub = pd.DataFrame({"src": src_col, "has": complete}).groupby("src").has.agg(["sum", "size"])
zero = sorted(by_pub[by_pub["sum"] == 0].index.tolist())

np.savez_compressed(OUT, X=X, columns=np.array(columns, dtype=object))
man = {
    "block": "cycpep4d_traj",
    "built_by": "scripts/24_build_4d_traj_block.py",
    "source": {
        "name": "CycPeptMPDB-4D", "doi": "10.5281/zenodo.21274695",
        "version": "v3 (2026-07-09)", "licence": "CC-BY-4.0",
        "zip_md5_published": "f607ae79244a455c4d27bc334a5e3884",
        "frames_per_peptide_per_solvent": 100,
        "solvents": ["water", "hexane"],
        "hydrogens_present": True,
        "traj_features_csv_sha256": sha256(SRC),
    },
    "computed_by": {
        "module": "src/cycpep/traj4d.py",
        "sasa": "Shrake-Rupley, 256 deterministic points, GPU float32 "
                "(agrees with the CPU reference to 3.5e-06)",
        "hbond": "geometric D-H...A, D...A <= 3.5 A and angle >= 120 deg, "
                 "intra-residue pairs excluded; donors found by H within 1.25 A "
                 "of N/O in frame 1",
        "element_source": "atom name, NOT the PDB element column -- that column "
                          "is blank in 38% of this dataset's files",
    },
    "shape": list(X.shape),
    "columns": columns,
    "column_groups": {"w4d": "water ensemble", "h4d": "hexane ensemble",
                      "d4d": "hexane minus water", "m4d": "molecule level"},
    "n_rows_complete": int(complete.sum()),
    "n_rows_missing": int((~complete).sum()),
    "missing_is_random": False,
    "cohort_rows_matching_several_4d_entries": n_multi,
    "publications_with_zero_coverage": zero,
    "not_available": [
        "CHCl3 (only 6 peptides in the archive, kept out of the block)",
        "per-frame energies / MMPBSA beyond the dataset's own water value",
    ],
    "npz_sha256": None,
}
man["npz_sha256"] = sha256(OUT)
MAN.write_text(json.dumps(man, indent=2, ensure_ascii=False))

print(f"wrote {OUT.relative_to(ROOT)}  shape {X.shape}")
print(f"  {len(both):,} 4D entries present in both solvents")
print(f"  complete cohort rows {int(complete.sum()):,} / {len(cohort):,} "
      f"({100*complete.mean():.1f}%)")
print(f"  cohort rows matching more than one 4D entry: {n_multi}")
print(f"  {len(zero)} publications with no 4D data at all")
print(f"  {len(columns)} columns = per-solvent {len(PER_SOLVENT)} x 3 + {len(MOLECULE_LEVEL)}")
