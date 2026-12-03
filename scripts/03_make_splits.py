#!/usr/bin/env python
"""Stage 1 -- deterministic split manifest + similarity diagnostics.

    python scripts/03_make_splits.py

Writes data/processed/split_manifest.json (the only file downstream code may read
for split membership), data/processed/split_assignments.csv (human-readable) and
results/03_splits/*.csv.

The manifest stores, for every split, the realised proportions and the
train->test nearest-neighbour Tanimoto distribution. A split whose test molecules
all have a >=0.9 neighbour in train is not a generalisation test, and the manifest
says so in numbers instead of leaving it to be discovered later.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cycpep import env, similarity, splits  # noqa: E402
from cycpep.paths import (  # noqa: E402
    COHORT_CSV,
    DATA_PROCESSED,
    RESULTS,
    SPLIT_MANIFEST,
    load_config,
    sha256,
    write_json,
)

OUT = RESULTS / "03_splits"


def nn_stats(sim: np.ndarray, test_idx: np.ndarray, train_idx: np.ndarray) -> dict:
    nn = similarity.nearest_neighbour_similarity(sim, test_idx, train_idx)
    if len(nn) == 0:
        return {"n_test": 0}
    return {
        "n_test": int(len(nn)),
        "nn_tanimoto_median": float(np.median(nn)),
        "nn_tanimoto_mean": float(nn.mean()),
        "nn_tanimoto_max": float(nn.max()),
        "nn_tanimoto_p10": float(np.quantile(nn, 0.10)),
        "frac_test_with_nn_ge_0.9": float((nn >= 0.9).mean()),
        "frac_test_with_nn_ge_0.7": float((nn >= 0.7).mean()),
        "frac_test_with_nn_lt_0.4": float((nn < 0.4).mean()),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    cohort = pd.read_csv(COHORT_CSV)
    n = len(cohort)
    props = tuple(cfg["splits"]["proportions"])
    seeds = list(cfg["splits"]["seeds"])

    fcfg = cfg["features"]["morgan"]
    bits = similarity.fingerprint_matrix(
        cohort["canonical_smiles"].tolist(),
        radius=fcfg["radius"],
        n_bits=fcfg["n_bits"],
        use_chirality=fcfg["use_chirality"],
    )
    sim = similarity.tanimoto_matrix(bits)

    # global similarity picture (this is the applicability-domain baseline)
    off = sim.copy()
    np.fill_diagonal(off, -1.0)
    nn_any = off.max(axis=1)
    global_sim = {
        "n": int(n),
        "nn_tanimoto_median": float(np.median(nn_any)),
        "frac_with_nn_ge_0.9": float((nn_any >= 0.9).mean()),
        "frac_with_nn_ge_0.7": float((nn_any >= 0.7).mean()),
        "frac_with_nn_lt_0.4": float((nn_any < 0.4).mean()),
    }

    clusters = similarity.taylor_butina(sim, cfg["splits"]["butina_cutoff"])
    cohort["butina_cluster"] = clusters
    csize = np.bincount(clusters)
    cluster_info = {
        "cutoff_distance": cfg["splits"]["butina_cutoff"],
        "n_clusters": int(len(csize)),
        "largest_cluster": int(csize.max()),
        "largest_cluster_share": float(csize.max() / n),
        "n_singletons": int((csize == 1).sum()),
        "median_cluster_size": float(np.median(csize)),
    }
    pd.DataFrame({"cluster": np.arange(len(csize)), "size": csize}).to_csv(
        OUT / "butina_clusters.csv", index=False
    )

    neardup = similarity.near_duplicate_components(sim, cfg["splits"]["neardup_threshold"])
    cohort["neardup_component"] = neardup
    nsize = np.bincount(neardup)
    neardup_info = {
        "threshold": cfg["splits"]["neardup_threshold"],
        "n_components": int(len(nsize)),
        "largest_component": int(nsize.max()),
        "largest_component_share": float(nsize.max() / n),
        "n_singletons": int((nsize == 1).sum()),
        "median_component_size": float(np.median(nsize)),
    }
    pd.DataFrame({"component": np.arange(len(nsize)), "size": nsize}).to_csv(
        OUT / "neardup_components.csv", index=False
    )

    manifest: dict = {
        "built_by": "scripts/03_make_splits.py",
        "environment": env.fingerprint(),
        "cohort_csv_sha256": sha256(COHORT_CSV),
        "n_structures": int(n),
        "proportions_target": list(props),
        "morgan": fcfg,
        "global_similarity": global_sim,
        "butina": cluster_info,
        "neardup": neardup_info,
        "splits": {},
        "paired_3d": {},
    }

    assign = pd.DataFrame({"structure_key": cohort["structure_key"]})
    rows_report = []

    # ---------------------------------------------------- random group splits
    for key_name, group_ids in (
        ("structure", np.arange(n)),                       # one group per structure
        ("skeleton", cohort["inchikey_skeleton"].to_numpy()),  # stereoisomers together
    ):
        for seed in seeds:
            s = splits.random_group_split(group_ids, props, seed)
            splits.check_disjoint(s, group_ids)
            name = f"random_group_{key_name}_seed{seed}"
            assign[name] = s
            tr, te = np.where(s == 0)[0], np.where(s == 2)[0]
            rec = {
                "kind": "random_group",
                "group_key": key_name,
                "seed": seed,
                "counts": {"train": int((s == 0).sum()), "val": int((s == 1).sum()),
                           "test": int((s == 2).sum())},
                "proportions": splits.realised_proportions(s),
                **nn_stats(sim, te, tr),
            }
            manifest["splits"][name] = rec
            rows_report.append({"split": name, **{k: v for k, v in rec.items()
                                                  if not isinstance(v, dict)}})

    # ------------------------------------------------------- cluster splits
    for seed in seeds:
        s = splits.cluster_split(clusters, props, seed)
        splits.check_disjoint(s, clusters)
        name = f"butina_cluster_seed{seed}"
        assign[name] = s
        tr, te = np.where(s == 0)[0], np.where(s == 2)[0]
        rec = {
            "kind": "butina_cluster",
            "group_key": f"butina@{cfg['splits']['butina_cutoff']}",
            "seed": seed,
            "counts": {"train": int((s == 0).sum()), "val": int((s == 1).sum()),
                       "test": int((s == 2).sum())},
            "proportions": splits.realised_proportions(s),
            **nn_stats(sim, te, tr),
        }
        manifest["splits"][name] = rec
        rows_report.append({"split": name, **{k: v for k, v in rec.items()
                                              if not isinstance(v, dict)}})

    # ------------------------------------------- near-duplicate component splits
    for seed in seeds:
        s = splits.cluster_split(neardup, props, seed)
        splits.check_disjoint(s, neardup)
        name = f"neardup_component_seed{seed}"
        assign[name] = s
        tr, te = np.where(s == 0)[0], np.where(s == 2)[0]
        rec = {
            "kind": "neardup_component",
            "group_key": f"component@tanimoto>={cfg['splits']['neardup_threshold']}",
            "seed": seed,
            "counts": {"train": int((s == 0).sum()), "val": int((s == 1).sum()),
                       "test": int((s == 2).sum())},
            "proportions": splits.realised_proportions(s),
            **nn_stats(sim, te, tr),
        }
        # the guarantee this split family exists for
        assert rec["frac_test_with_nn_ge_0.9"] == 0.0, (
            "near-duplicate split failed its own guarantee: a test molecule has a "
            "train neighbour at or above the threshold"
        )
        manifest["splits"][name] = rec
        rows_report.append({"split": name, **{k: v for k, v in rec.items()
                                              if not isinstance(v, dict)}})

    # --------------------------------------------------- publication holdout
    source_sets = [set(str(s).split("|")) for s in cohort["sources"]]
    all_sources: dict[str, int] = {}
    for ss in source_sets:
        for s_ in ss:
            all_sources[s_] = all_sources.get(s_, 0) + 1
    min_n = cfg["splits"]["publication_holdout_min_n"]
    held = sorted([s for s, c in all_sources.items() if c >= min_n],
                  key=lambda s: -all_sources[s])
    manifest["publication_holdout"] = {
        "min_n": min_n,
        "n_sources_total": len(all_sources),
        "n_sources_held_out": len(held),
        "sources": held,
        "source_counts": all_sources,
    }
    for s_ in held:
        v = splits.publication_holdout(source_sets, s_)
        name = f"publication_holdout_{s_}"
        assign[name] = v
        tr, te = np.where(v == 0)[0], np.where(v == 2)[0]
        rec = {
            "kind": "publication_holdout",
            "held_out_source": s_,
            "counts": {"train": int(len(tr)), "val": 0, "test": int(len(te))},
            "n_cross_published_removed_from_train": int(
                sum(1 for i in te if len(source_sets[i]) > 1)
            ),
            "target_mean_train": float(cohort.loc[tr, "target"].mean()),
            "target_mean_test": float(cohort.loc[te, "target"].mean()),
            "target_mean_shift": float(
                cohort.loc[te, "target"].mean() - cohort.loc[tr, "target"].mean()
            ),
            **nn_stats(sim, te, tr),
        }
        manifest["splits"][name] = rec
        rows_report.append({"split": name, **{k: v for k, v in rec.items()
                                              if not isinstance(v, dict)}})

    # ------------------------------------------------------ paired 3D cohort
    # EXPERIMENTS.md: 3D comparisons must use ONE paired subset with the SAME
    # split assignment, so the 3D cohort is a mask over the splits above -- it is
    # never re-split, which would change which molecules are in test.
    paired = cohort["has_3d_psa"].to_numpy()
    manifest["paired_3d"] = {
        "n_paired": int(paired.sum()),
        "n_missing": int((~paired).sum()),
        "policy": "mask over the same split assignments; never re-split",
        "missingness_is_random": False,
        "missingness_note": (
            "3D-PSA exists only for CycPeptMPDB v1.0 rows. All 1,015 v1.2 entries "
            "(9 publications from 2023-2024) have none, so the paired subset is "
            "biased by publication, not missing at random."
        ),
        "per_split_test_coverage": {
            name: float(paired[np.where(assign[name].to_numpy() == 2)[0]].mean())
            for name in manifest["splits"]
            if (assign[name].to_numpy() == 2).sum() > 0
        },
    }

    assign.to_csv(DATA_PROCESSED / "split_assignments.csv", index=False)
    manifest["split_assignments_sha256"] = sha256(DATA_PROCESSED / "split_assignments.csv")
    manifest["n_splits"] = len(manifest["splits"])
    write_json(SPLIT_MANIFEST, manifest)
    pd.DataFrame(rows_report).to_csv(OUT / "split_summary.csv", index=False)

    print(f"[03] {len(manifest['splits'])} splits -> {SPLIT_MANIFEST}")
    print(f"     global: {global_sim['frac_with_nn_ge_0.9']:.3f} of structures have a "
          f"Tanimoto>=0.9 neighbour somewhere in the cohort")
    print(f"     butina@{cluster_info['cutoff_distance']}: {cluster_info['n_clusters']} clusters, "
          f"largest {cluster_info['largest_cluster']} ({cluster_info['largest_cluster_share']:.1%})")
    print(f"     neardup@{neardup_info['threshold']}: {neardup_info['n_components']} components, "
          f"largest {neardup_info['largest_component']} "
          f"({neardup_info['largest_component_share']:.1%})")
    for name in ["random_group_structure_seed0", "random_group_skeleton_seed0",
                 "butina_cluster_seed0", "neardup_component_seed0"]:
        r = manifest["splits"][name]
        print(f"     {name:34s} test={r['counts']['test']:5d} "
              f"nn_med={r['nn_tanimoto_median']:.3f} "
              f"frac>=0.9={r['frac_test_with_nn_ge_0.9']:.3f}")
    for s_ in held[:4]:
        r = manifest["splits"][f"publication_holdout_{s_}"]
        print(f"     LOSO {s_:22s} test={r['counts']['test']:5d} "
              f"nn_med={r['nn_tanimoto_median']:.3f} shift={r['target_mean_shift']:+.2f} log")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
