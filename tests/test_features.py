"""Feature store invariants, including deployment parity."""
from __future__ import annotations

import hashlib

import numpy as np
import pytest
from rdkit import Chem

from cycpep import env, features
from cycpep.paths import COHORT_CSV, sha256
from conftest import load_block


def test_manifest_matches_current_cohort(feature_manifest):
    assert feature_manifest["cohort_csv_sha256"] == sha256(COHORT_CSV)


def test_row_alignment_hash(feature_manifest, cohort):
    h = hashlib.sha256("\n".join(cohort["structure_key"].astype(str)).encode()).hexdigest()
    assert feature_manifest["row_key_sha256"] == h, (
        "feature rows are not aligned with the current cohort rows"
    )


@pytest.mark.parametrize(
    "block", ["rdkit2d", "morgan_chiral", "peptide", "monomer_counts", "solvent3d"]
)
def test_block_shape_and_checksum(block, feature_manifest, cohort):
    X, cols = load_block(block)
    rec = feature_manifest["blocks"][block]
    assert X.shape == tuple(rec["shape"])
    assert X.shape[0] == len(cohort)
    assert len(cols) == X.shape[1]
    assert sha256(COHORT_CSV)  # cohort still present
    from cycpep.paths import FEATURE_DIR

    assert sha256(FEATURE_DIR / f"{block}.npz") == rec["sha256"]


def test_environment_gate_is_recorded_and_current(feature_manifest):
    env.assert_compatible(feature_manifest["environment"])


def test_environment_gate_actually_fires():
    """Negative control: a stale descriptor list must be rejected."""
    stale = {"rdkit_version": "2023.09.6", "n_desc_list": 210,
             "desc_list_sha256": "0" * 64}
    with pytest.raises(RuntimeError, match="descriptor list changed"):
        env.assert_compatible(stale)


def test_ipc_is_excluded(feature_manifest):
    _, cols = load_block("rdkit2d")
    assert "Ipc" not in cols
    assert "Ipc" in feature_manifest["blocks"]["rdkit2d"]["dropped_descriptors"]


def test_no_infinite_or_absurd_descriptors(feature_manifest):
    X, cols = load_block("rdkit2d")
    assert np.isfinite(X).all(), "non-finite descriptor survived"
    assert np.abs(X).max() < 1e6, f"descriptor magnitude {np.abs(X).max():.3g}"


def test_chirality_is_on(feature_manifest):
    assert feature_manifest["blocks"]["morgan_chiral"]["use_chirality"] is True
    assert feature_manifest["blocks"]["morgan_chiral"]["chirality_changes_fingerprint"]


def test_diastereomers_in_this_dataset_get_different_fingerprints(cohort):
    """Two cohort members sharing a skeleton but not a stereo key must differ."""
    dup = cohort[cohort.duplicated("inchikey_skeleton", keep=False)]
    assert len(dup) > 1, "expected stereoisomer pairs in this dataset"
    skel = dup["inchikey_skeleton"].iloc[0]
    pair = cohort[cohort["inchikey_skeleton"] == skel].head(2)
    bits = [
        features.morgan_bits(Chem.MolFromSmiles(s))
        for s in pair["canonical_smiles"]
    ]
    assert (bits[0] != bits[1]).any(), "fingerprint cannot tell two diastereomers apart"


def test_single_molecule_inference_reproduces_the_stored_row(cohort):
    """Deployment parity.

    Recomputing features for one molecule, with nothing but its SMILES, must give
    exactly the stored row. If it does not, a model trained on this store cannot be
    served -- the training matrix would hold something inference cannot rebuild.
    """
    X2d, names2d = load_block("rdkit2d")
    Xp, namesp = load_block("peptide")
    Xb, _ = load_block("morgan_chiral")
    pep_struct = [n for n in namesp if n.startswith("pep_")]
    rng = np.random.default_rng(0)
    for i in rng.choice(len(cohort), size=25, replace=False):
        mol = Chem.MolFromSmiles(cohort["canonical_smiles"].iloc[int(i)])
        got = features.rdkit_descriptors(mol, names2d)
        np.testing.assert_allclose(got, X2d[i], rtol=1e-9, atol=1e-9)
        gp = features.peptide_descriptors(mol, pep_struct)
        np.testing.assert_allclose(gp, Xp[i, : len(pep_struct)], rtol=1e-9, atol=1e-9)
        assert (features.morgan_bits(mol) == Xb[i]).all()


def test_feature_store_holds_no_cross_row_statistics(feature_manifest):
    """Columns must not be standardised: a z-scored block would have mean 0, sd 1."""
    X, _ = load_block("rdkit2d")
    means = np.abs(X.mean(axis=0))
    sds = X.std(axis=0)
    looks_scaled = ((means < 1e-6) & (np.abs(sds - 1) < 1e-6)).mean()
    assert looks_scaled < 0.05, "feature store appears to contain fitted scaling"
    assert "no cross-row statistics" in " ".join(feature_manifest["rules"])


def test_solvent3d_missingness_is_declared(feature_manifest, cohort):
    rec = feature_manifest["blocks"]["solvent3d"]
    assert rec["missing_is_random"] is False
    assert rec["n_rows_complete"] == int(cohort["has_3d_psa"].sum())
    X, cols = load_block("solvent3d")
    have = ~np.isnan(X).any(axis=1)
    assert int(have.sum()) == rec["n_rows_complete"]
    # the delta column must really be the difference of the other two
    np.testing.assert_allclose(X[have, 2], X[have, 1] - X[have, 0], atol=1e-9)


def test_monomer_vocabulary_is_from_the_published_table(feature_manifest):
    rec = feature_manifest["blocks"]["monomer_counts"]
    assert rec["n_rows_with_unknown_symbol"] == 0
    assert rec["vocabulary_is_split_independent"] is True
    _, cols = load_block("monomer_counts")
    assert cols[-1] == "__unknown__"
    assert len(cols) == 386


def test_monomer_counts_sum_to_sequence_length(cohort):
    M, _ = load_block("monomer_counts")
    Xp, namesp = load_block("peptide")
    seq_len = Xp[:, namesp.index("seq_len")]
    assert (M.sum(axis=1) == seq_len).all()
