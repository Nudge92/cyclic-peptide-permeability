#!/usr/bin/env python
"""Stage 2 -- build the feature store. No learned transforms, no training.

    python scripts/04_build_features.py

Writes data/processed/features/<block>.npz and features_manifest.json.
Row order is the cohort's row order and is checked by sha256 of the structure-key
column, so a feature matrix can never be silently paired with a different cohort.
"""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cycpep import chem, env, features, monomers  # noqa: E402
from cycpep.paths import (  # noqa: E402
    COHORT_CSV,
    FEATURE_DIR,
    PEPTIDE_CSV,
    RESULTS,
    load_config,
    sha256,
    write_json,
)

OUT = RESULTS / "04_features"


def key_hash(keys: pd.Series) -> str:
    return hashlib.sha256("\n".join(keys.astype(str)).encode()).hexdigest()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    cohort = pd.read_csv(COHORT_CSV)
    n = len(cohort)
    row_hash = key_hash(cohort["structure_key"])

    mols = []
    for smi in cohort["canonical_smiles"]:
        m = Chem_MolFromSmiles(smi)
        mols.append(m)

    manifest: dict = {
        "built_by": "scripts/04_build_features.py",
        "environment": env.fingerprint(),
        "cohort_csv_sha256": sha256(COHORT_CSV),
        "n_rows": n,
        "row_key_sha256": row_hash,
        "blocks": {},
        "rules": [
            "no cross-row statistics: no scaling, imputation, variance filter or "
            "vocabulary fitted on all rows",
            "descriptors recomputed from SMILES, not read from the source CSV",
            "chirality is on in the fingerprint: this dataset contains diastereomers",
        ],
    }

    # ------------------------------------------------------------- rdkit2d
    t0 = time.time()
    names = features.rdkit_descriptor_names()
    X = np.full((n, len(names)), np.nan, dtype=np.float64)
    for i, m in enumerate(mols):
        X[i] = features.rdkit_descriptors(m, names)
    nan_per_col = np.isnan(X).sum(axis=0)
    save_block(
        manifest, "rdkit2d", X, names,
        {
            "dropped_descriptors": features.DESCRIPTOR_BLOCKLIST,
            "n_columns_with_any_nan": int((nan_per_col > 0).sum()),
            "columns_with_nan": {names[i]: int(c) for i, c in enumerate(nan_per_col) if c},
            "max_abs_finite": float(np.nanmax(np.abs(X))),
            "seconds": round(time.time() - t0, 1),
        },
    )

    # -------------------------------------------------------- morgan_chiral
    t0 = time.time()
    fcfg = cfg["features"]["morgan"]
    B = np.zeros((n, fcfg["n_bits"]), dtype=np.uint8)
    for i, m in enumerate(mols):
        B[i] = features.morgan_bits(m, fcfg["radius"], fcfg["n_bits"], fcfg["use_chirality"])
    density = float(B.mean())
    # a split-independent check that chirality is actually being used
    probe_a = Chem_MolFromSmiles("C[C@H](N)C(=O)NC")
    probe_b = Chem_MolFromSmiles("C[C@@H](N)C(=O)NC")
    chiral_differs = bool(
        (features.morgan_bits(probe_a, fcfg["radius"], fcfg["n_bits"], True)
         != features.morgan_bits(probe_b, fcfg["radius"], fcfg["n_bits"], True)).any()
    )
    save_block(
        manifest, "morgan_chiral", B, [f"mfp_{i}" for i in range(fcfg["n_bits"])],
        {**fcfg, "bit_density": density, "n_always_zero_bits": int((B.sum(axis=0) == 0).sum()),
         "chirality_changes_fingerprint": chiral_differs,
         "seconds": round(time.time() - t0, 1)},
    )
    assert chiral_differs, "chiral Morgan FP does not distinguish enantiomeric probes"

    # ------------------------------------------------------------- peptide
    pnames = features.peptide_descriptor_names()
    P = np.vstack([features.peptide_descriptors(m, pnames) for m in mols])
    seq_cols = [c for c in cohort.columns if c.startswith("seq_")]
    S = cohort[seq_cols].to_numpy(dtype=np.float64)
    save_block(
        manifest, "peptide", np.hstack([P, S]), pnames + seq_cols,
        {"structural_from_smarts": pnames, "sequence_from_source_metadata": seq_cols,
         "n_nan": int(np.isnan(np.hstack([P, S])).sum())},
    )

    # ------------------------------------------------------ monomer_counts
    raw = pd.read_csv(PEPTIDE_CSV, low_memory=False, usecols=["ID", "Sequence"])
    seq_by_id = dict(zip(raw["ID"], raw["Sequence"]))
    ann = monomers.build_annotation()
    vocab = sorted(ann["symbol"].astype(str))
    M = np.zeros((n, len(vocab) + 1), dtype=np.int16)
    n_unknown_rows = 0
    for i, ids in enumerate(cohort["source_ids"]):
        first_id = int(str(ids).split("|")[0])
        seq = chem.parse_sequence(seq_by_id[first_id]) or []
        M[i] = features.monomer_count_vector(seq, vocab)
        if M[i, -1] > 0:
            n_unknown_rows += 1
    save_block(
        manifest, "monomer_counts", M, vocab + ["__unknown__"],
        {
            "vocabulary_source": "CycPeptMPDB_Monomer_All.csv (385 published symbols)",
            "vocabulary_is_split_independent": True,
            "n_rows_with_unknown_symbol": n_unknown_rows,
            "n_symbols_never_used": int((M[:, :-1].sum(axis=0) == 0).sum()),
            "caveat": "ARCHITECTURE.md requires M2's vocabulary to be fitted on train "
                      "only. Restrict columns to symbols present in the training rows "
                      "at model-fit time; this store keeps all published symbols.",
        },
    )

    # ---------------------------------------------------------- solvent3d
    V = np.vstack([
        features.solvent3d_vector(a, b)
        for a, b in zip(cohort["chcl3_3dpsa"], cohort["h2o_3dpsa"])
    ])
    have = ~np.isnan(V).any(axis=1)
    save_block(
        manifest, "solvent3d", V, features.SOLVENT3D_NAMES,
        {
            "n_rows_complete": int(have.sum()),
            "n_rows_missing": int((~have).sum()),
            "missing_is_random": False,
            "source": "CHCl3_3DPSA / H2O_3DPSA columns of CycPeptMPDB (single "
                      "minimum-energy conformer per solvent, heavy atoms only)",
            "not_available": ["ensemble variability", "H-bond occupancy", "SASA", "Rg"],
            "delta_stats": {
                "mean": float(np.nanmean(V[:, 2])),
                "sd": float(np.nanstd(V[:, 2])),
                "min": float(np.nanmin(V[:, 2])),
                "max": float(np.nanmax(V[:, 2])),
            },
        },
    )

    write_json(FEATURE_DIR / "features_manifest.json", manifest)
    rows = [{"block": k, **{kk: vv for kk, vv in v.items() if not isinstance(vv, (dict, list))}}
            for k, v in manifest["blocks"].items()]
    pd.DataFrame(rows).to_csv(OUT / "block_summary.csv", index=False)

    print(f"[04] feature store -> {FEATURE_DIR}")
    for k, v in manifest["blocks"].items():
        print(f"     {k:16s} shape={tuple(v['shape'])} dtype={v['dtype']}")
    return 0


def Chem_MolFromSmiles(smi: str):
    from rdkit import Chem

    m = Chem.MolFromSmiles(smi)
    if m is None:
        raise ValueError(f"cohort contains an unparseable canonical SMILES: {smi[:60]}")
    return m


def save_block(manifest: dict, name: str, X: np.ndarray, columns: list[str],
               info: dict) -> None:
    assert X.shape[1] == len(columns), f"{name}: {X.shape[1]} cols vs {len(columns)} names"
    path = FEATURE_DIR / f"{name}.npz"
    np.savez_compressed(path, X=X, columns=np.array(columns, dtype=object))
    manifest["blocks"][name] = {
        "path": f"data/processed/features/{name}.npz",
        "shape": list(X.shape),
        "dtype": str(X.dtype),
        "sha256": sha256(path),
        **info,
    }


if __name__ == "__main__":
    raise SystemExit(main())
