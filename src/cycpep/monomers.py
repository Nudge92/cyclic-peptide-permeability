"""Monomer-level annotation built from the source monomer table.

The D/L flag is not guessed from the symbol alone. For each of the 385 monomer
symbols the flag is taken from ``IUPAC_Condensed`` when that field states a
configuration (``H-D-Ala-OH``), and only falls back to the symbol convention
(``dL``, ``Me_dA``) when the field is ``N.D``. Each symbol therefore carries the
provenance of its own flag, and the fallback count is reported rather than hidden.
"""
from __future__ import annotations

import re

import pandas as pd

from .chem import symbol_is_d, symbol_is_n_methyl
from .paths import MONOMER_CSV

_IUPAC_D = re.compile(r"(?:^|[-\[(])D-")
_IUPAC_L = re.compile(r"(?:^|[-\[(])L-")
_MISSING = {"N.D", "N.D.", "nan", "", "None"}


def load_monomer_table() -> pd.DataFrame:
    m = pd.read_csv(MONOMER_CSV, low_memory=False)
    m.columns = [c.replace("﻿", "") for c in m.columns]
    return m


def build_annotation() -> pd.DataFrame:
    """One row per monomer symbol: is_d, is_n_methyl, provenance of each flag."""
    m = load_monomer_table()
    rows = []
    for _, r in m.iterrows():
        sym = str(r["Symbol"])
        iupac = str(r.get("IUPAC_Condensed", ""))
        has_iupac = iupac.strip() not in _MISSING
        # In this table L-configuration is implicit: "H-D-Ala-OH" marks D, while
        # "H-Ala-OH" is the L (or achiral) form and carries no prefix. So a present
        # IUPAC string is informative either way; only "N.D" forces a fallback.
        if has_iupac:
            is_d, src, known = bool(_IUPAC_D.search(iupac)), "iupac", True
        elif symbol_is_d(sym):
            # the "d" prefix is the database's own convention and is unambiguous
            is_d, src, known = True, "symbol_prefix", True
        else:
            # placeholder symbols (Mono57), caps (ac-) and backbone-modified
            # residues carry no configuration anywhere in the source. They are
            # coded is_d=False so the count is well defined, and flagged unknown
            # so that "not D" is never mistaken for "measured as L".
            is_d, src, known = False, "unknown", False
        rows.append(
            {
                "symbol": sym,
                "natural_analog": r.get("Natural_Analog"),
                "monomer_type": r.get("Monomer_Type"),
                "iupac_condensed": iupac if has_iupac else None,
                "is_d": bool(is_d),
                "is_d_known": bool(known),
                "is_d_source": src,
                "symbol_prefix_says_d": bool(symbol_is_d(sym)),
                "is_n_methyl_symbol": bool(symbol_is_n_methyl(sym)),
            }
        )
    out = pd.DataFrame(rows)
    if out["symbol"].duplicated().any():
        dup = out.loc[out["symbol"].duplicated(), "symbol"].tolist()
        raise RuntimeError(f"duplicate monomer symbols in source table: {dup}")
    return out


def annotation_summary(ann: pd.DataFrame) -> dict:
    return {
        "n_symbols": int(len(ann)),
        "n_is_d": int(ann["is_d"].sum()),
        "n_flag_from_iupac": int((ann["is_d_source"] == "iupac").sum()),
        "n_flag_from_symbol_prefix": int((ann["is_d_source"] == "symbol_prefix").sum()),
        "n_configuration_unknown": int((~ann["is_d_known"]).sum()),
        "n_disagree_iupac_vs_symbol": int(
            ((ann["is_d_source"] == "iupac") & (ann["is_d"] != ann["symbol_prefix_says_d"])).sum()
        ),
    }
