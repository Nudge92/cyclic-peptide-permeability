#!/usr/bin/env python
"""Stage 1 -- data audit. Measures the source; changes nothing.

Writes results/01_audit/*.csv and results/01_audit/summary.json. Every number in
docs/DATA_REPORT.md must come from these files.

    python scripts/01_audit_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cycpep import chem, env  # noqa: E402
from cycpep.paths import (  # noqa: E402
    MONOMER_CSV,
    PEPTIDE_CSV,
    RESULTS,
    load_config,
    verify_raw,
    write_json,
)

OUT = RESULTS / "01_audit"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    checksums = verify_raw(cfg)
    summary: dict = {
        "environment": env.fingerprint(),
        "raw_checksums": checksums,
        "config_source_version": cfg["source"]["version"],
    }

    df = pd.read_csv(PEPTIDE_CSV, low_memory=False)
    summary["shape"] = {"rows": int(df.shape[0]), "cols": int(df.shape[1])}
    exp = cfg["source"]["expected"]
    summary["shape_matches_config"] = (
        df.shape[0] == exp["n_rows"] and df.shape[1] == exp["n_cols"]
    )

    # ---------------------------------------------------------------- 1. target
    tgt = cfg["target"]["column"]
    t = df[tgt]
    lo, hi = cfg["target"]["plausible_range"]
    summary["target"] = {
        "column": tgt,
        "definition": cfg["target"]["definition"],
        "n_nonnull": int(t.notna().sum()),
        "n_null": int(t.isna().sum()),
        "min": float(t.min()),
        "max": float(t.max()),
        "mean": float(t.mean()),
        "std": float(t.std()),
        "median": float(t.median()),
        "outside_plausible_range": int(((t < lo) | (t > hi)).sum()),
        # If the column were a natural log of cm/s, Papp would be e^median;
        # if log10, 10^median. Only one is a physically possible PAMPA value.
        "implied_papp_if_log10": float(10 ** t.median()),
        "implied_papp_if_ln": float(np.exp(t.median())),
        "anchor_id1": {
            "name": str(df.loc[df["ID"] == 1, "Original_Name_in_Source_Literature"].iloc[0]),
            "pampa": float(df.loc[df["ID"] == 1, tgt].iloc[0]),
        },
    }

    # ---------------------------------------------------------- 2. assay mixing
    assay_cols = ["PAMPA", "Caco2", "MDCK", "RRCK"]
    counts = {c: int(df[c].notna().sum()) for c in assay_cols}
    counts["Permeability(any)"] = int(df["Permeability"].notna().sum())
    summary["assay_counts"] = counts

    mix_rows = []
    for c in assay_cols:
        same = np.isclose(df["Permeability"], df[c], equal_nan=False)
        mix_rows.append(
            {
                "assay": c,
                "n_assay_rows": int(df[c].notna().sum()),
                "n_permeability_equals_assay": int((same & df[c].notna()).sum()),
            }
        )
    pd.DataFrame(mix_rows).to_csv(OUT / "assay_mixing.csv", index=False)
    no_pampa = df["PAMPA"].isna()
    summary["permeability_column_is_mixed"] = {
        "rows_without_pampa_but_with_permeability": int(
            (no_pampa & df["Permeability"].notna()).sum()
        ),
        "of_those_filled_from": {
            c: int((no_pampa & np.isclose(df["Permeability"], df[c], equal_nan=False)).sum())
            for c in ["Caco2", "MDCK", "RRCK"]
        },
    }

    # paired assay disagreement
    paired = []
    for c in ["Caco2", "MDCK", "RRCK"]:
        m = df["PAMPA"].notna() & df[c].notna()
        if m.sum() == 0:
            continue
        d = (df.loc[m, c] - df.loc[m, "PAMPA"]).astype(float)
        paired.append(
            {
                "other_assay": c,
                "n_paired": int(m.sum()),
                "mean_diff": float(d.mean()),
                "sd_diff": float(d.std()),
                "max_abs_diff": float(d.abs().max()),
                "pearson_r": float(np.corrcoef(df.loc[m, "PAMPA"], df.loc[m, c])[0, 1])
                if m.sum() > 2
                else float("nan"),
            }
        )
    pd.DataFrame(paired).to_csv(OUT / "assay_paired_disagreement.csv", index=False)
    summary["assay_paired_disagreement"] = paired

    # ------------------------------------------------------------ 3. censoring
    cen = cfg["censoring"]
    flag = pd.Series(False, index=df.index)
    for c in cen["flag_columns"]:
        flag |= df[c].notna()
    sentinel = np.isclose(df[tgt], cen["sentinel_value"], equal_nan=False)
    has_t = df[tgt].notna()
    summary["censoring"] = {
        "n_detection_limit_flagged": int(flag.sum()),
        "n_detection_limit_flagged_with_pampa": int((flag & has_t).sum()),
        "n_at_sentinel": int((sentinel & has_t).sum()),
        "n_sentinel_not_flagged": int((sentinel & has_t & ~flag).sum()),
        "n_union_with_pampa": int(((flag | sentinel) & has_t).sum()),
        "n_below_minus8_after_removal": int(
            (df.loc[has_t & ~(flag | sentinel), tgt] < -8).sum()
        ),
    }
    df.loc[flag, ["ID", "Source", tgt, "Detection_Limit_1", "Detection_Limit_2"]].to_csv(
        OUT / "censored_rows.csv", index=False
    )
    notes = (
        df.loc[flag, "Detection_Limit_1"].dropna().astype(str).value_counts().head(25)
    )
    notes.to_csv(OUT / "censoring_note_text.csv", header=["n"])

    # ------------------------------------------------- 4. structures / dedup
    parsed = [chem.parse(s) for s in df["SMILES"].astype(str)]
    df["_ok"] = [p.ok for p in parsed]
    df["_canonical_smiles"] = [p.canonical_smiles for p in parsed]
    df["_inchikey"] = [p.inchikey for p in parsed]
    summary["structures"] = {
        "n_parse_fail": int((~df["_ok"]).sum()),
        "n_with_stereo_marks": int(
            df["SMILES"].astype(str).str.contains(r"@|/|\\", regex=True).sum()
        ),
        "n_unique_canonical_smiles": int(df["_canonical_smiles"].nunique()),
        "n_unique_inchikey": int(df["_inchikey"].nunique()),
        "n_unique_inchikey_skeleton": int(
            df["_inchikey"].dropna().str.slice(0, 14).nunique()
        ),
        "n_structurally_unique_id": int(df["Structurally_Unique_ID"].nunique()),
    }
    if (~df["_ok"]).any():
        df.loc[~df["_ok"], ["ID", "SMILES"]].to_csv(OUT / "parse_failures.csv", index=False)

    # does the source's own structure id agree with a stereo-aware InChIKey?
    g = df.dropna(subset=["_inchikey"]).groupby("_inchikey")["Structurally_Unique_ID"].nunique()
    g2 = df.dropna(subset=["_inchikey"]).groupby("Structurally_Unique_ID")["_inchikey"].nunique()
    summary["structure_key_agreement"] = {
        "inchikeys_spanning_multiple_source_ids": int((g > 1).sum()),
        "source_ids_spanning_multiple_inchikeys": int((g2 > 1).sum()),
    }

    # replicate conflicts on the target
    use = df[has_t & ~(flag | sentinel) & df["_inchikey"].notna()]
    rep = use.groupby("_inchikey")[tgt].agg(["count", "min", "max", "mean", "std"])
    rep["spread"] = rep["max"] - rep["min"]
    multi = rep[rep["count"] > 1].sort_values("spread", ascending=False)
    multi.to_csv(OUT / "replicate_conflicts.csv")
    summary["replicates"] = {
        "n_structures_with_target": int(len(rep)),
        "n_structures_measured_more_than_once": int(len(multi)),
        "median_spread_log": float(multi["spread"].median()) if len(multi) else None,
        "p90_spread_log": float(multi["spread"].quantile(0.9)) if len(multi) else None,
        "max_spread_log": float(multi["spread"].max()) if len(multi) else None,
        "n_spread_gt_1log": int((multi["spread"] > 1).sum()) if len(multi) else 0,
    }

    # -------------------------------------------------- 5. publication skew
    src = (
        use.groupby("Source")
        .agg(n=(tgt, "size"), mean=(tgt, "mean"), sd=(tgt, "std"),
             min=(tgt, "min"), max=(tgt, "max"), year=("Year", "first"))
        .sort_values("n", ascending=False)
    )
    src["share"] = src["n"] / src["n"].sum()
    src["cum_share"] = src["share"].cumsum()
    src.to_csv(OUT / "source_skew.csv")
    summary["publication_skew"] = {
        "n_sources": int(len(src)),
        "largest_source": str(src.index[0]),
        "largest_share": float(src["share"].iloc[0]),
        "top2_share": float(src["cum_share"].iloc[1]),
        "top5_share": float(src["cum_share"].iloc[4]),
        "between_source_mean_spread_log": float(src["mean"].max() - src["mean"].min()),
        "median_within_source_sd_log": float(src["sd"].median()),
        "n_sources_ge_50": int((src["n"] >= 50).sum()),
    }

    # ------------------------------------------- 6. leakage candidate scan
    num = use.select_dtypes(include=[np.number])
    corr = {}
    for c in num.columns:
        if c in {tgt, "ID", "Structurally_Unique_ID", "Version"}:
            continue
        v = num[c]
        m = v.notna() & np.isfinite(v)
        if m.sum() < 50 or v[m].nunique() < 2:
            continue
        corr[c] = float(np.corrcoef(v[m], use.loc[m, tgt])[0, 1])
    cs = pd.Series(corr).sort_values(key=np.abs, ascending=False)
    excl = set(cfg["exclude"]["assay_readouts"])
    out = pd.DataFrame({"column": cs.index, "pearson_r_with_target": cs.values})
    out["n_nonnull"] = [int(use[c].notna().sum()) for c in cs.index]
    out["excluded_as_assay_readout"] = [c in excl for c in cs.index]
    out.to_csv(OUT / "leakage_scan.csv", index=False)
    summary["leakage_scan_top10"] = out.head(10).to_dict("records")

    # ---------------------------------------------- 7. numeric pathologies
    path_rows = []
    for c in num.columns:
        v = num[c].astype(float).to_numpy()
        n_nan = int(np.isnan(v).sum())
        n_inf = int(np.isinf(v).sum())
        amax = float(np.nanmax(np.abs(v))) if np.isfinite(v).any() else float("nan")
        if n_inf or amax > 1e12:
            path_rows.append({"column": c, "n_nan": n_nan, "n_inf": n_inf, "max_abs": amax})
    pd.DataFrame(path_rows).to_csv(OUT / "numeric_pathologies.csv", index=False)
    summary["numeric_pathologies"] = path_rows

    # ------------------------------------------------------- 8. 3D coverage
    summary["three_d_coverage"] = {
        c: {
            "n_nonnull": int(df[c].notna().sum()),
            "n_nonnull_in_usable_cohort": int(use[c].notna().sum()),
        }
        for c in ["CHCl3_3DPSA", "H2O_3DPSA"]
    }
    byver = df.groupby("Version").agg(
        n=("ID", "size"),
        n_h2o_3dpsa=("H2O_3DPSA", lambda s: int(s.notna().sum())),
        n_chcl3_3dpsa=("CHCl3_3DPSA", lambda s: int(s.notna().sum())),
    )
    byver.to_csv(OUT / "three_d_coverage_by_version.csv")
    summary["three_d_coverage_by_version"] = byver.reset_index().to_dict("records")

    # ------------------------------- 9. sequence / monomer annotation checks
    seqs = [chem.parse_sequence(s) for s in df["Sequence"]]
    df["_seq_ok"] = [s is not None for s in seqs]
    lens = np.array([len(s) if s else -1 for s in seqs])
    summary["sequence"] = {
        "n_parse_fail": int((~df["_seq_ok"]).sum()),
        "len_matches_monomer_length": int(
            (lens == df["Monomer_Length"].to_numpy()).sum()
        ),
    }
    # reliability of the symbol-based N-methyl flag vs the structural SMARTS count
    ok = df["_ok"].to_numpy() & df["_seq_ok"].to_numpy()
    sym_nme, smarts_nme, sym_d = [], [], []
    for i, (p, s) in enumerate(zip(parsed, seqs)):
        if not ok[i]:
            continue
        sym_nme.append(sum(chem.symbol_is_n_methyl(x) for x in s))
        sym_d.append(sum(chem.symbol_is_d(x) for x in s))
        smarts_nme.append(chem.count_matches(p.mol, chem.N_METHYL_AMIDE))
    sym_nme = np.array(sym_nme)
    smarts_nme = np.array(smarts_nme)
    summary["nmethyl_annotation_check"] = {
        "n_compared": int(len(sym_nme)),
        "exact_agreement_frac": float((sym_nme == smarts_nme).mean()),
        "pearson_r": float(np.corrcoef(sym_nme, smarts_nme)[0, 1]),
        "mean_symbol": float(sym_nme.mean()),
        "mean_smarts": float(smarts_nme.mean()),
        "note": "symbol flag counts N-methyl monomers; SMARTS counts N-methyl amide "
                "matches in the structure. Disagreement is expected where a monomer is "
                "N-alkylated but not N-methylated, or methylated off the backbone.",
    }
    summary["d_amino_acid_annotation"] = {
        "n_rows_with_any_d": int((np.array(sym_d) > 0).sum()),
        "mean_d_per_peptide": float(np.mean(sym_d)),
        "monomer_table_n_symbols": int(pd.read_csv(MONOMER_CSV, low_memory=False).shape[0]),
    }

    # ---------------------------------------------------- 10. cohort funnel
    funnel = [
        ("all entries", int(len(df))),
        ("has PAMPA value", int(has_t.sum())),
        ("minus censored", int((has_t & ~(flag | sentinel)).sum())),
        ("minus unparseable", int((has_t & ~(flag | sentinel) & df["_ok"]).sum())),
        ("unique structures (InChIKey)", int(use["_inchikey"].nunique())),
    ]
    pd.DataFrame(funnel, columns=["step", "rows"]).to_csv(OUT / "cohort_funnel.csv", index=False)
    summary["cohort_funnel"] = dict(funnel)

    write_json(OUT / "summary.json", summary)
    print(f"[01] wrote {OUT}")
    for k, v in funnel:
        print(f"     {k:34s} {v:6d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
