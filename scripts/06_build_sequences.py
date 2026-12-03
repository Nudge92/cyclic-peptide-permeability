#!/usr/bin/env python
"""Stage 3 -- monomer sequences with ring topology, for M2.

    python scripts/06_build_sequences.py

Writes data/processed/sequences.csv (one row per cohort structure) and
results/06_sequences/summary.json. Each row carries the monomer symbols in chain
order, which of them are in the macrocycle, and the HELM closure pattern, so the
M2 tokeniser never has to guess where the ring is.

Where a structure appears in several source rows, the row of ``primary_source`` is
used, and any disagreement between rows about the monomer sequence is counted and
reported rather than silently resolved.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cycpep import helm  # noqa: E402
from cycpep.paths import (  # noqa: E402
    COHORT_CSV,
    DATA_PROCESSED,
    PEPTIDE_CSV,
    RESULTS,
    sha256,
    verify_raw,
    write_json,
)

OUT_CSV = DATA_PROCESSED / "sequences.csv"


def main() -> int:
    verify_raw()
    cohort = pd.read_csv(COHORT_CSV)
    raw = pd.read_csv(PEPTIDE_CSV, usecols=["ID", "HELM", "Sequence", "Monomer_Length",
                                            "Monomer_Length_in_Main_Chain",
                                            "Molecule_Shape"])
    raw = raw.set_index("ID")

    rows, failures = [], []
    disagree_tokens = 0
    for _, c in cohort.iterrows():
        # cohort writes source_ids as "id|id|..." (scripts/02_build_cohort.py)
        src_ids = [int(x) for x in str(c["source_ids"]).split("|") if x.strip()]
        primary = int(c["src_ID"])
        try:
            p = helm.parse_helm(raw.at[primary, "HELM"], raw.at[primary, "Sequence"])
        except (ValueError, KeyError) as exc:
            failures.append({"structure_key": c["structure_key"], "error": str(exc)})
            continue

        # do the other source rows for this structure agree on the monomers?
        if len(src_ids) > 1:
            others = set()
            for sid in src_ids:
                if sid == primary or sid not in raw.index:
                    continue
                try:
                    q = helm.parse_helm(raw.at[sid, "HELM"], raw.at[sid, "Sequence"])
                except ValueError:
                    continue
                others.add(tuple(helm.canonical_rotation(q)))
            if others and tuple(helm.canonical_rotation(p)) not in others:
                disagree_tokens += 1

        rows.append({
            "structure_key": c["structure_key"],
            "src_ID": primary,
            "n_monomers": p.n,
            "ring_size": p.ring_size,
            "n_tail": p.n_tail,
            "pattern": p.pattern,
            "is_head_to_tail": p.is_head_to_tail,
            "shape": raw.at[primary, "Molecule_Shape"],
            "tokens": json.dumps(list(p.symbols)),
            "in_ring": json.dumps([int(b) for b in p.in_ring]),
            "ring_lo": p.ring_lo,
            "ring_hi": p.ring_hi,
            "n_rotations": len(helm.rotations(p)),
        })

    df = pd.DataFrame(rows)
    if len(df) != len(cohort):
        print(f"WARNING: {len(cohort) - len(df)} structures have no parsable HELM")
    df.to_csv(OUT_CSV, index=False)

    vocab = Counter(t for toks in df.tokens for t in json.loads(toks))
    summary = {
        "n_cohort": int(len(cohort)),
        "n_sequences": int(len(df)),
        "n_failed": len(failures),
        "failures": failures[:20],
        "n_structures_where_other_source_rows_disagree": int(disagree_tokens),
        "by_pattern": df["pattern"].value_counts().to_dict(),
        "by_shape": df["shape"].value_counts().to_dict(),
        "n_head_to_tail": int(df["is_head_to_tail"].sum()),
        "n_with_tail": int((df["n_tail"] > 0).sum()),
        "monomers_per_peptide": {
            "min": int(df.n_monomers.min()), "max": int(df.n_monomers.max()),
            "median": float(df.n_monomers.median()),
        },
        "ring_size": {"min": int(df.ring_size.min()), "max": int(df.ring_size.max())},
        "vocabulary_size_full_cohort": len(vocab),
        "n_symbols_occurring_once": int(sum(1 for v in vocab.values() if v == 1)),
        "top_20_monomers": vocab.most_common(20),
        "rotations_total": int(df.n_rotations.sum()),
        "inputs_sha256": {"cohort.csv": sha256(COHORT_CSV)},
    }
    write_json(RESULTS / "06_sequences" / "summary.json", summary)

    print(f"{len(df)} sequences -> {OUT_CSV}")
    for k in ("by_pattern", "by_shape", "n_head_to_tail", "n_with_tail",
              "vocabulary_size_full_cohort", "n_symbols_occurring_once",
              "n_structures_where_other_source_rows_disagree"):
        print(f"  {k}: {summary[k]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
