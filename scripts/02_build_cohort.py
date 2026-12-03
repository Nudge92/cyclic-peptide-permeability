#!/usr/bin/env python
"""Stage 1 -- build the modelling cohort from the audited raw CSV.

One row per stereo-aware structure. Target = CycPeptMPDB's PAMPA column, which is
already log10(Papp / cm s^-1); it is NOT transformed again here.

    python scripts/02_build_cohort.py

Outputs
    data/processed/cohort.csv
    data/processed/cohort_meta.json      provenance + environment fingerprint
    data/processed/monomer_annotation.csv
    results/02_cohort/*.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cycpep import chem, env, monomers  # noqa: E402
from cycpep.paths import (  # noqa: E402
    COHORT_CSV,
    DATA_PROCESSED,
    PEPTIDE_CSV,
    RESULTS,
    load_config,
    sha256,
    verify_raw,
    write_json,
)

OUT = RESULTS / "02_cohort"

KEEP_META = [
    "ID",
    "Source",
    "Year",
    "Version",
    "Original_Name_in_Source_Literature",
    "Structurally_Unique_ID",
    "Monomer_Length",
    "Monomer_Length_in_Main_Chain",
    "Molecule_Shape",
]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    verify_raw(cfg)
    tgt = cfg["target"]["column"]

    df = pd.read_csv(PEPTIDE_CSV, low_memory=False)
    n_all = len(df)

    # ---- exclusion 1: no target -------------------------------------------
    has_t = df[tgt].notna()

    # ---- exclusion 2: censored --------------------------------------------
    cen = cfg["censoring"]
    assert cen["policy"] == "drop", "censoring policy changed; declare the analysis first"
    flag = pd.Series(False, index=df.index)
    for c in cen["flag_columns"]:
        flag |= df[c].notna()
    sentinel = np.isclose(df[tgt], cen["sentinel_value"], equal_nan=False)
    censored = flag | sentinel

    # ---- exclusion 3: unparseable ----------------------------------------
    parsed = [chem.parse(s) for s in df["SMILES"].astype(str)]
    ok = np.array([p.ok for p in parsed])
    df["canonical_smiles"] = [p.canonical_smiles for p in parsed]
    df["inchikey"] = [p.inchikey for p in parsed]
    df["inchikey_skeleton"] = df["inchikey"].str.slice(0, 14)

    keep = has_t.to_numpy() & ~censored.to_numpy() & ok
    rows = df.loc[keep].copy()
    funnel = {
        "all_entries": int(n_all),
        "has_target": int(has_t.sum()),
        "minus_censored": int((has_t & ~censored).sum()),
        "minus_unparseable": int(keep.sum()),
    }

    # ---- per-row structure features --------------------------------------
    ann = monomers.build_annotation()
    ann.to_csv(DATA_PROCESSED / "monomer_annotation.csv", index=False)
    d_map = dict(zip(ann["symbol"], ann["is_d"]))
    dknown_map = dict(zip(ann["symbol"], ann["is_d_known"]))
    nme_map = dict(zip(ann["symbol"], ann["is_n_methyl_symbol"]))

    unknown_symbols: set[str] = set()
    feat_rows = []
    for idx, p in zip(rows.index, [parsed[i] for i in rows.index]):
        seq = chem.parse_sequence(df.at[idx, "Sequence"])
        f = chem.peptide_features(p.mol)
        if seq is None:
            f.update({"seq_len": np.nan, "seq_n_d": np.nan, "seq_frac_d": np.nan,
                      "seq_n_nmethyl_symbol": np.nan, "seq_frac_nmethyl_symbol": np.nan,
                      "seq_n_distinct": np.nan, "seq_n_unknown_symbol": np.nan,
                      "seq_n_config_unknown": np.nan})
        else:
            unknown = [s for s in seq if s not in d_map]
            unknown_symbols.update(unknown)
            n = len(seq)
            n_d = sum(bool(d_map.get(s, False)) for s in seq)
            n_me = sum(bool(nme_map.get(s, False)) for s in seq)
            f.update(
                {
                    "seq_len": n,
                    "seq_n_d": n_d,
                    "seq_frac_d": n_d / n if n else 0.0,
                    "seq_n_nmethyl_symbol": n_me,
                    "seq_frac_nmethyl_symbol": n_me / n if n else 0.0,
                    "seq_n_distinct": len(set(seq)),
                    "seq_n_unknown_symbol": len(unknown),
                    "seq_n_config_unknown": sum(
                        not bool(dknown_map.get(s, False)) for s in seq
                    ),
                }
            )
        feat_rows.append(f)
    feats = pd.DataFrame(feat_rows, index=rows.index)
    rows = pd.concat([rows, feats], axis=1)

    # ---- group to one row per structure ----------------------------------
    key = cfg["cohort"]["structure_key"]
    gcol = {"inchikey_full": "inchikey", "inchikey_skeleton": "inchikey_skeleton"}[key]

    agg_rows = []
    for gkey, sub in rows.groupby(gcol, sort=True):
        sub = sub.sort_values("ID")
        vals = sub[tgt].astype(float)
        first = sub.iloc[0]
        rec = {
            "structure_key": gkey,
            "inchikey": first["inchikey"],
            "inchikey_skeleton": first["inchikey_skeleton"],
            "canonical_smiles": first["canonical_smiles"],
            "target": float(vals.mean()),
            "n_obs": int(len(sub)),
            "target_min": float(vals.min()),
            "target_max": float(vals.max()),
            "target_spread": float(vals.max() - vals.min()),
            "sources": "|".join(sorted(set(sub["Source"].astype(str)))),
            "n_sources": int(sub["Source"].nunique()),
            "primary_source": str(sub["Source"].iloc[0]),
            "source_ids": "|".join(str(i) for i in sub["ID"]),
            "has_3d_psa": bool(
                pd.notna(first["CHCl3_3DPSA"]) and pd.notna(first["H2O_3DPSA"])
            ),
            "chcl3_3dpsa": float(first["CHCl3_3DPSA"]) if pd.notna(first["CHCl3_3DPSA"]) else np.nan,
            "h2o_3dpsa": float(first["H2O_3DPSA"]) if pd.notna(first["H2O_3DPSA"]) else np.nan,
        }
        for c in KEEP_META:
            rec[f"src_{c}"] = first[c]
        for c in feats.columns:
            rec[c] = first[c]
        agg_rows.append(rec)

    cohort = pd.DataFrame(agg_rows).sort_values("structure_key").reset_index(drop=True)
    funnel["unique_structures"] = int(len(cohort))

    # 3D-PSA is a single-conformer descriptor pair; delta is the M4 signal
    cohort["delta_3dpsa"] = cohort["h2o_3dpsa"] - cohort["chcl3_3dpsa"]

    # sanity: the target must not have been transformed twice
    lo, hi = cfg["target"]["plausible_range"]
    assert cohort["target"].between(lo, hi).all(), "target outside the verified range"
    assert np.isfinite(cohort["target"]).all()

    cohort.to_csv(COHORT_CSV, index=False)

    # ---- reports ----------------------------------------------------------
    pd.DataFrame(list(funnel.items()), columns=["step", "rows"]).to_csv(
        OUT / "funnel.csv", index=False
    )
    multi = cohort[cohort["n_obs"] > 1].sort_values("target_spread", ascending=False)
    multi[["structure_key", "n_obs", "sources", "target", "target_min", "target_max",
           "target_spread"]].to_csv(OUT / "replicates.csv", index=False)
    cross = cohort[cohort["n_sources"] > 1]
    cross[["structure_key", "sources", "n_obs", "target_spread"]].to_csv(
        OUT / "cross_publication_structures.csv", index=False
    )
    src = (
        cohort.groupby("primary_source")
        .agg(n=("target", "size"), mean=("target", "mean"), sd=("target", "std"))
        .sort_values("n", ascending=False)
    )
    src.to_csv(OUT / "source_counts.csv")

    meta = {
        "built_by": "scripts/02_build_cohort.py",
        "environment": env.fingerprint(),
        "config_sha256": sha256(Path(__file__).resolve().parents[1] / "configs" / "data.yaml"),
        "raw_peptide_csv_sha256": sha256(PEPTIDE_CSV),
        "target": {
            "column": tgt,
            "definition": cfg["target"]["definition"],
            "transformed_further": False,
            "aggregation_across_replicates": cfg["cohort"]["replicate_aggregation"],
        },
        "funnel": funnel,
        "structure_key": key,
        "n_structures": int(len(cohort)),
        "n_with_3d_psa": int(cohort["has_3d_psa"].sum()),
        "n_replicated_structures": int((cohort["n_obs"] > 1).sum()),
        "n_cross_publication_structures": int(len(cross)),
        "replicate_spread_log": {
            "median": float(multi["target_spread"].median()) if len(multi) else None,
            "p90": float(multi["target_spread"].quantile(0.9)) if len(multi) else None,
            "max": float(multi["target_spread"].max()) if len(multi) else None,
        },
        "monomer_annotation": monomers.annotation_summary(ann),
        "unknown_monomer_symbols": sorted(unknown_symbols),
        "target_stats": {
            "mean": float(cohort["target"].mean()),
            "sd": float(cohort["target"].std()),
            "min": float(cohort["target"].min()),
            "max": float(cohort["target"].max()),
        },
        "cohort_csv_sha256": sha256(COHORT_CSV),
    }
    write_json(DATA_PROCESSED / "cohort_meta.json", meta)

    print(f"[02] cohort -> {COHORT_CSV}  rows={len(cohort)}  cols={cohort.shape[1]}")
    for k, v in funnel.items():
        print(f"     {k:24s} {v:6d}")
    print(f"     with 3D-PSA pair       {meta['n_with_3d_psa']:6d}")
    print(f"     replicated structures  {meta['n_replicated_structures']:6d}"
          f"  (median spread {meta['replicate_spread_log']['median']} log)")
    print(f"     cross-publication      {meta['n_cross_publication_structures']:6d}")
    if unknown_symbols:
        print(f"     WARNING unknown monomer symbols: {sorted(unknown_symbols)[:10]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
