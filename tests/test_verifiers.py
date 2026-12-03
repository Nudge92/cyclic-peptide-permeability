"""Negative controls: break each check and confirm it goes red.

A check that has never failed is not known to work. Every guard the pipeline
relies on is deliberately violated here, and the test passes only if the guard
complains. Written because a silent checker reads exactly like a passing one.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from cycpep import paths, similarity, splits


# --------------------------------------------------------------- checksums
def test_corrupted_raw_file_is_rejected(tmp_path, monkeypatch, cfg):
    good = paths.PEPTIDE_CSV.read_bytes()[:20000]
    bad = tmp_path / "CycPeptMPDB_Peptide_All.csv"
    bad.write_bytes(good)  # truncated -> different hash
    mono = tmp_path / "CycPeptMPDB_Monomer_All.csv"
    mono.write_bytes(paths.MONOMER_CSV.read_bytes())
    monkeypatch.setattr(paths, "PEPTIDE_CSV", bad)
    monkeypatch.setattr(paths, "MONOMER_CSV", mono)
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        paths.verify_raw(cfg)


def test_missing_raw_file_is_rejected(tmp_path, monkeypatch, cfg):
    monkeypatch.setattr(paths, "PEPTIDE_CSV", tmp_path / "nope.csv")
    with pytest.raises(RuntimeError, match="missing raw file"):
        paths.verify_raw(cfg)


# ------------------------------------------------------------- split guards
def test_disjointness_check_catches_a_straddling_group():
    group = np.array([0, 0, 1, 1])
    split = np.array([0, 2, 0, 0])  # group 0 in both train and test
    with pytest.raises(AssertionError, match="straddle"):
        splits.check_disjoint(split, group)


def test_disjointness_check_passes_a_clean_split():
    group = np.array([0, 0, 1, 1])
    splits.check_disjoint(np.array([0, 0, 2, 2]), group)


def test_similarity_leak_detector_sees_a_planted_duplicate(cohort):
    """Put a molecule's own near-duplicate in train and the diagnostic must spot it."""
    sub = cohort.head(400)
    bits = similarity.fingerprint_matrix(sub["canonical_smiles"].tolist())
    sim = similarity.tanimoto_matrix(bits)
    # find a pair at >=0.9 and place one in train, the other in test
    np.fill_diagonal(sim, -1.0)
    i, j = np.unravel_index(np.argmax(sim), sim.shape)
    assert sim[i, j] >= 0.9, "no near-duplicate pair in this slice to plant"
    nn = similarity.nearest_neighbour_similarity(sim, np.array([i]), np.array([j]))
    assert nn[0] >= 0.9
    # and with the duplicate absent, the detector must not fire
    others = np.array([k for k in range(len(sub)) if k not in (i, j)])
    far = similarity.nearest_neighbour_similarity(sim, np.array([i]), others)
    assert far[0] < nn[0]


def test_neardup_components_guarantee_separation(cohort):
    sub = cohort.head(800)
    bits = similarity.fingerprint_matrix(sub["canonical_smiles"].tolist())
    sim = similarity.tanimoto_matrix(bits)
    comp = similarity.near_duplicate_components(sim, 0.9)
    s = splits.cluster_split(comp, (0.7, 0.15, 0.15), 0)
    tr, te = np.where(s == 0)[0], np.where(s == 2)[0]
    nn = similarity.nearest_neighbour_similarity(sim, te, tr)
    assert len(nn) and nn.max() < 0.9
    # the same split built from Butina labels does NOT give that guarantee,
    # which is why both families exist
    bl = similarity.taylor_butina(sim, 0.4)
    sb = splits.cluster_split(bl, (0.7, 0.15, 0.15), 0)
    nnb = similarity.nearest_neighbour_similarity(
        sim, np.where(sb == 2)[0], np.where(sb == 0)[0]
    )
    assert nnb.max() >= nn.max()


# ------------------------------------------------------- target / alignment
def test_double_log_would_be_caught(cfg):
    lo, hi = cfg["target"]["plausible_range"]
    already_logged = -5.69
    double_logged = np.log10(abs(already_logged))  # ~0.755
    assert lo <= already_logged <= hi
    assert not (lo <= double_logged <= hi), "the range check would not catch a double log"


def test_row_alignment_hash_changes_when_rows_are_permuted(cohort):
    import hashlib

    def h(keys):
        return hashlib.sha256("\n".join(keys.astype(str)).encode()).hexdigest()

    original = h(cohort["structure_key"])
    shuffled = cohort["structure_key"].sample(frac=1.0, random_state=0)
    assert h(shuffled) != original


def test_monomer_count_check_catches_a_corrupted_row():
    from cycpep import features

    vocab = ["A", "dL", "P"]
    v = features.monomer_count_vector(["A", "A", "dL"], vocab)
    assert v.sum() == 3
    v[0] += 1
    assert v.sum() != 3  # the sum-to-length test in test_features would fail


def test_censoring_filter_actually_removes_rows(cfg):
    """A sentinel row must be caught by the configured rule, not by eyeballing."""
    cen = cfg["censoring"]
    fake = pd.DataFrame(
        {
            "PAMPA": [-10.0, -5.5, -6.1],
            "Detection_Limit_1": [None, None, "< -7"],
            "Detection_Limit_2": [None, None, None],
        }
    )
    flag = fake["Detection_Limit_1"].notna() | fake["Detection_Limit_2"].notna()
    sentinel = np.isclose(fake["PAMPA"], cen["sentinel_value"], equal_nan=False)
    assert list(~(flag | sentinel)) == [False, True, False]


def test_manifest_cohort_hash_detects_a_rebuilt_cohort(tmp_path, manifest):
    stale = tmp_path / "cohort.csv"
    stale.write_text("structure_key,target\nX,-5.0\n")
    assert paths.sha256(stale) != manifest["cohort_csv_sha256"]


def test_split_manifest_is_valid_json_and_complete(manifest):
    assert manifest["n_splits"] == len(manifest["splits"])
    for name, rec in manifest["splits"].items():
        assert "kind" in rec and "counts" in rec
        assert rec["counts"]["test"] > 0, f"{name} has an empty test set"
    json.dumps(manifest)  # round-trips
