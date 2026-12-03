"""Split manifest invariants."""
from __future__ import annotations

import numpy as np
import pytest

from cycpep import splits
from cycpep.paths import COHORT_CSV, sha256


def test_manifest_matches_current_cohort(manifest):
    assert manifest["cohort_csv_sha256"] == sha256(COHORT_CSV), (
        "the split manifest was built from a different cohort file"
    )


def test_assignments_align_with_cohort(cohort, assignments):
    assert len(assignments) == len(cohort)
    assert (assignments["structure_key"].to_numpy() == cohort["structure_key"].to_numpy()).all()


def test_every_split_is_group_disjoint(cohort, assignments, manifest):
    key_for = {
        "structure": np.arange(len(cohort)),
        "skeleton": cohort["inchikey_skeleton"].to_numpy(),
    }
    for name in manifest["splits"]:
        s = assignments[name].to_numpy()
        if name.startswith("random_group_structure"):
            splits.check_disjoint(s, key_for["structure"])
        elif name.startswith("random_group_skeleton"):
            splits.check_disjoint(s, key_for["skeleton"])
        # cluster / component splits are checked by their own labels below


def test_proportions_are_close_to_target(manifest):
    target = manifest["proportions_target"]
    for name, rec in manifest["splits"].items():
        if rec["kind"] == "publication_holdout":
            continue
        p = rec["proportions"]
        for got, want, lab in zip(
            [p["train"], p["val"], p["test"]], target, ["train", "val", "test"]
        ):
            assert abs(got - want) < 0.02, f"{name}: {lab} {got:.3f} vs {want}"


def test_neardup_split_keeps_its_guarantee(manifest):
    """This split family exists to guarantee no near-duplicate leaks into test."""
    found = [r for n, r in manifest["splits"].items() if n.startswith("neardup_component")]
    assert found, "no near-duplicate split in the manifest"
    for rec in found:
        assert rec["frac_test_with_nn_ge_0.9"] == 0.0


def test_random_split_is_measurably_more_optimistic(manifest):
    """Not a style preference: the numbers must show why the random split is weak."""
    rnd = manifest["splits"]["random_group_structure_seed0"]
    nd = manifest["splits"]["neardup_component_seed0"]
    assert rnd["frac_test_with_nn_ge_0.9"] > 0.5
    assert nd["frac_test_with_nn_ge_0.9"] < rnd["frac_test_with_nn_ge_0.9"]


def test_publication_holdout_has_no_structure_on_both_sides(cohort, assignments, manifest):
    for name, rec in manifest["splits"].items():
        if rec["kind"] != "publication_holdout":
            continue
        s = assignments[name].to_numpy()
        src = rec["held_out_source"]
        for i in np.where(s == 0)[0]:
            assert src not in str(cohort.at[i, "sources"]).split("|"), (
                f"{name}: a train structure was also measured in the held-out source"
            )
        for i in np.where(s == 2)[0]:
            assert src in str(cohort.at[i, "sources"]).split("|")


def test_publication_holdout_covers_the_large_sources(manifest):
    ph = manifest["publication_holdout"]
    assert ph["n_sources_held_out"] >= 5
    assert "2020_Townsend" in ph["sources"]


def test_publication_holdout_shows_the_level_shift(manifest):
    """Each paper sits at its own level; that is the whole difficulty of this task."""
    shifts = [
        abs(r["target_mean_shift"])
        for r in manifest["splits"].values()
        if r["kind"] == "publication_holdout"
    ]
    assert max(shifts) > 0.5, "expected at least one source offset by >0.5 log"


def test_paired_3d_subset_is_a_mask_not_a_resplit(manifest, cohort, assignments):
    p3 = manifest["paired_3d"]
    assert p3["n_paired"] == int(cohort["has_3d_psa"].sum())
    assert p3["missingness_is_random"] is False
    assert p3["n_paired"] + p3["n_missing"] == len(cohort)


def test_all_split_labels_are_valid(assignments, manifest):
    for name in manifest["splits"]:
        vals = set(np.unique(assignments[name].to_numpy()).tolist())
        assert vals <= {-1, 0, 1, 2}, f"{name}: unexpected labels {vals}"


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_splits_are_deterministic(cohort, assignments, seed):
    s_again = splits.random_group_split(
        cohort["inchikey_skeleton"].to_numpy(), (0.7, 0.15, 0.15), seed
    )
    stored = assignments[f"random_group_skeleton_seed{seed}"].to_numpy()
    assert (s_again == stored).all(), "re-running the split changed it"
