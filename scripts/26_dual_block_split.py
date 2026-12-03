#!/usr/bin/env python
"""A split that blocks skeleton sharing AND near-duplicates at the same time.

    python scripts/26_dual_block_split.py

Why this exists. The brief asks for a split that blocks "the same skeleton and
near-similar structures" together, and the review package measured why that is
not what we had:

    The near-duplicate component split at 0.9 guarantees that no test molecule
    has a train neighbour at Tanimoto >= 0.9. It does NOT guarantee that the
    same skeleton is absent from train. Chirality-aware Morgan fingerprints put
    some stereoisomers of one skeleton below 0.9, so they land on opposite
    sides. Measured on neardup_component_seed0: 312 of 1,029 test rows share an
    InChIKey skeleton with a training row.

So the grouping here is the connected components of the union graph

    edge(i, j)  <=>  Tanimoto(i, j) >= 0.9   OR   skeleton(i) == skeleton(j)

Whole components go to one side, which makes both guarantees hold at once. The
cost is coarser groups -- merging the two relations can only grow components --
and that cost is measured and reported rather than assumed away.

This writes a NEW split family. It does not touch the existing splits: the brief
also says the existing split results are to be preserved.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from cycpep import similarity, splits as splitmod  # noqa: E402
from cycpep.paths import DATA_PROCESSED, RESULTS, load_config  # noqa: E402

OUT = RESULTS / "26_dual_block"
SEEDS = (0, 1, 2)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config("data.yaml")
    thr = cfg["splits"]["neardup_threshold"]

    cohort = pd.read_csv(DATA_PROCESSED / "cohort.csv")
    n = len(cohort)
    mcfg = cfg["features"]["morgan"]
    bits = similarity.fingerprint_matrix(
        cohort["canonical_smiles"].tolist(),
        radius=mcfg["radius"], n_bits=mcfg["n_bits"],
        use_chirality=mcfg["use_chirality"])
    sim = similarity.tanimoto_matrix(bits)

    skel = cohort["inchikey_skeleton"].to_numpy()

    # --- the union graph -----------------------------------------------------
    from scipy.sparse import csr_matrix, coo_matrix
    from scipy.sparse.csgraph import connected_components

    near = csr_matrix(sim >= thr)
    # same-skeleton edges, built from the grouping rather than an n^2 compare
    codes = pd.factorize(skel)[0]
    rows, cols = [], []
    for _, idx in pd.Series(np.arange(n)).groupby(codes):
        a = idx.to_numpy()
        if len(a) > 1:
            rows.extend(np.repeat(a, len(a)))
            cols.extend(np.tile(a, len(a)))
    same_skel = coo_matrix((np.ones(len(rows), bool), (rows, cols)), shape=(n, n)).tocsr()
    union = (near + same_skel).astype(bool)

    n_comp, labels = connected_components(union, directed=False)
    sizes = np.bincount(labels, minlength=n_comp)
    order = {old: new for new, old in enumerate(np.argsort(-sizes, kind="stable"))}
    groups = np.array([order[v] for v in labels], dtype=np.int64)
    gsizes = np.bincount(groups)

    # how much coarser did it get?
    near_only = similarity.near_duplicate_components(sim, thr)
    near_sizes = np.bincount(near_only)
    print(f"near-duplicate only: {len(near_sizes):,} components, largest {near_sizes.max()} "
          f"({100*near_sizes.max()/n:.1f}%)")
    print(f"skeleton only      : {len(np.unique(skel)):,} skeletons")
    print(f"union              : {len(gsizes):,} components, largest {gsizes.max()} "
          f"({100*gsizes.max()/n:.1f}%)")

    # --- splits --------------------------------------------------------------
    props = cfg["splits"].get("proportions", {"train": 0.7, "val": 0.15, "test": 0.15})
    assign = pd.read_csv(DATA_PROCESSED / "split_assignments.csv")
    summary = []
    for seed in SEEDS:
        s = splitmod.cluster_split(groups, props, seed)
        splitmod.check_disjoint(s, groups)
        name = f"dualblock_seed{seed}"
        assign[name] = s

        te = np.where(s == 2)[0]
        tr = np.where(s == 0)[0]
        # the two guarantees, verified rather than asserted
        nn = similarity.nearest_neighbour_similarity(sim, te, tr)
        frac_ge = float((nn >= thr).mean()) if len(nn) else 0.0
        shared = set(skel[tr]) & set(skel[te])
        rows_shared = int(pd.Series(skel[te]).isin(shared).sum())
        summary.append({
            "split": name, "n_train": len(tr), "n_val": int((s == 1).sum()),
            "n_test": len(te),
            "frac_test_with_nn_ge_threshold": frac_ge,
            "nn_median": float(np.median(nn)) if len(nn) else None,
            "shared_skeletons": len(shared),
            "test_rows_sharing_a_train_skeleton": rows_shared,
        })
        print(f"  {name}: train {len(tr)} val {int((s==1).sum())} test {len(te)} | "
              f"NN>={thr} {frac_ge:.3f} | shared skeletons {len(shared)} | "
              f"test rows affected {rows_shared}")
        assert frac_ge == 0.0, f"{name}: near-duplicate blocking failed ({frac_ge})"
        assert rows_shared == 0, f"{name}: skeleton blocking failed ({rows_shared} rows)"

    assign.to_csv(DATA_PROCESSED / "split_assignments.csv", index=False)
    df = pd.DataFrame(summary)
    df.to_csv(OUT / "summary.csv", index=False)
    (OUT / "grouping.json").write_text(json.dumps({
        "rule": f"connected components of (Tanimoto >= {thr}) OR (same InChIKey skeleton)",
        "threshold": thr,
        "n_groups_union": int(len(gsizes)),
        "largest_group": int(gsizes.max()),
        "largest_group_share": float(gsizes.max() / n),
        "n_groups_neardup_only": int(len(near_sizes)),
        "largest_neardup_group": int(near_sizes.max()),
        "n_skeletons": int(len(np.unique(skel))),
        "why": "the near-duplicate split alone left 312 of 1,029 test rows sharing "
               "a skeleton with train on neardup_component_seed0",
    }, indent=2, ensure_ascii=False))
    print(f"\nboth guarantees hold. -> {OUT/'summary.csv'}")
    print("the existing splits are untouched; only three new columns were added.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
