"""Inference tests: the exported artifact must behave like the trained model.

These run against whatever is in artifacts/, so they skip on a clean checkout.
"""
from __future__ import annotations

import numpy as np
import pytest

from cycpep import dataset, predict

ARTS = predict.Predictor.available()
pytestmark = pytest.mark.skipif(
    not ARTS, reason="no exported artifact -- run scripts/12_export_model.py")


@pytest.fixture(scope="module")
def pred():
    return predict.Predictor(ARTS[0])


def test_artifact_carries_everything_needed_to_serve_it(pred):
    for key in ("model.joblib", "model_card.json", "schema.json",
                "ad_reference.npz"):
        assert (pred.dir / key).exists(), f"{key} missing from the artifact"
    assert pred.schema["output"]["units"] == "log10(Papp / cm s^-1)"
    assert pred.card["measured_on_held_out_test"]["n"] > 0
    assert pred.card["limits"], "a model card without stated limits is not a card"


def test_prediction_from_smiles_matches_the_training_matrix_row():
    """Deployment parity, end to end: artifact + SMILES == the stored features.

    This is the check that would fail if a feature block were quietly zero-filled
    at inference time.
    """
    p = predict.Predictor(ARTS[0])
    split = p.card["trained_on"]["split"]
    ds = dataset.build(split, p.card["arm"])
    rng = np.random.default_rng(0)
    for i in rng.choice(ds.test, size=5, replace=False):
        i = int(i)
        out = p.predict(ds.cohort["canonical_smiles"].iloc[i])
        assert out.ok, out.refusals
        direct = float(p.model.predict(p.pipeline.transform(ds.X[[i]]))[0])
        assert abs(out.value - direct) < 1e-5, (
            f"serving path disagrees with the training matrix: "
            f"{out.value} vs {direct}")


def test_a_training_molecule_is_recognised_as_in_domain(pred):
    ds = dataset.build(pred.card["trained_on"]["split"], pred.card["arm"])
    smi = ds.cohort["canonical_smiles"].iloc[int(ds.train[0])]
    out = pred.predict(smi)
    assert out.ok and out.nn_similarity == pytest.approx(1.0, abs=1e-6)


def test_unparsable_input_is_refused_not_guessed(pred):
    out = pred.predict("this is not a molecule")
    assert not out.ok and out.value is None and out.refusals


def test_empty_input_is_refused_not_flagged(pred):
    """An empty SMILES parses into a VALID zero-atom molecule -- RDKit does not
    return None for it.  Before 2026-12-01 the served model answered "" with a
    confident-looking -6.56 and only soft flags.  A molecule with no atoms is a
    refusal.  Found by scripts/37_test_deployment.py, not by reading the code."""
    for bad in ("", "   ", "\t", "\n"):
        out = pred.predict(bad)
        assert not out.ok, f"{bad!r} must be refused"
        assert out.value is None, f"{bad!r} must not carry a number"
        assert out.refusals, f"{bad!r} must say why"


def test_a_real_molecule_still_predicts_after_the_empty_gate(pred):
    """Positive control for the gate above: it must not refuse real input."""
    out = pred.predict("CC(C)C[C@@H]1NC(=O)[C@H](Cc2ccccc2)NC(=O)[C@@H](C)NC1=O")
    assert out.ok and out.value is not None


def test_an_unseen_element_is_refused_even_though_the_fingerprint_would_not_notice(pred):
    """The gate that exists because fingerprint similarity cannot see elements."""
    out = pred.predict("C[Si](C)(C)CCNC(=O)C1CCCNC1=O")
    assert not out.ok, "a silicon-containing molecule must not get a prediction"
    assert any("Si" in r for r in out.refusals)


def test_a_far_away_molecule_is_flagged(pred):
    out = pred.predict("CCO")           # ethanol: parses, nothing like a peptide
    assert out.ok, "a parsable in-element molecule should still get a number"
    assert out.nn_similarity < 0.5
    assert any("Tanimoto" in f for f in out.flags)
    assert any("heavy atoms" in f for f in out.flags)


def test_no_fabricated_per_molecule_uncertainty(pred):
    out = pred.predict("C1CNC(=O)CNC(=O)CNC(=O)CNC(=O)C1")
    d = out.as_dict()
    for forbidden in ("std", "sigma", "confidence", "ci", "interval", "probability"):
        assert not any(forbidden in k.lower() for k in d), (
            f"the prediction object exposes {forbidden!r}: that would be invented "
            "precision"
        )
    err = pred.measured_error()
    assert err["test_mae"] > 0 and len(err["test_mae_ci95"]) == 2


def test_environment_gate_is_checked_at_load(pred):
    assert pred.environment_ok, pred.environment_warning
    assert pred.schema["requires"]["descriptor_list_sha256"]


def test_m1_style_artifact_refuses_to_serve_from_smiles():
    """M1 holds monomer counts, which a SMILES cannot supply.

    The honest behaviour is a raised error, not 386 zeros.
    """
    p = predict.Predictor(ARTS[0])
    p.blocks = list(p.blocks) + ["monomer_counts"]
    from rdkit import Chem
    with pytest.raises(KeyError, match="cannot be computed from a SMILES"):
        p._features(Chem.MolFromSmiles("CCO"))


def test_the_peptide_block_is_refused_too_not_half_computed():
    """The trap this test exists for.

    `peptide` looks recomputable -- 19 of its columns come straight from the mol --
    but scripts/04_build_features.py appends eight ``seq_*`` columns taken from the
    source's monomer sequence. Recomputing only the RDKit half would hand the model
    a vector eight columns short, with every later block shifted, and it would
    return a number rather than fail.
    """
    p = predict.Predictor(ARTS[0])
    p.blocks = ["rdkit2d", "morgan_chiral", "peptide"]
    from rdkit import Chem
    with pytest.raises(KeyError, match="cannot be computed from a SMILES"):
        p._features(Chem.MolFromSmiles("CCO"))


def test_exported_schemas_do_not_claim_a_servability_they_lack():
    """Every artifact on disk must agree with what predict can actually rebuild."""
    import json

    from cycpep import features as feat

    checked = 0
    for art in predict.Predictor.available():
        schema = json.loads((art / "schema.json").read_text())
        blocks = schema["feature_blocks"]
        missing = [b for b in blocks if b not in feat.SMILES_ONLY_BLOCKS]
        assert schema["recompute_from_smiles"] == (not missing), art.name
        assert schema.get("blocks_not_recomputable_from_smiles", []) == missing, art.name
        if missing:
            card = json.loads((art / "model_card.json").read_text())
            assert any("NOT servable" in limit for limit in card["limits"]), \
                f"{art.name}: the card does not say it cannot be served"
        checked += 1
    assert checked, "no artifacts found to check"


# --------------------------------------------------------------------------- #
# The applicability statement (``support_status``), added 2026-12-02.
#
# Why these tests exist: before this field, the deployed model answered water
# (1 heavy atom), aspirin and a linear Gly-10 with a number and one or two
# soft flags, although the fitted rows contain NO linear peptide, nothing below
# 25 heavy atoms and nothing below 356 Da.  The spec (§1.4, §4.7) asks for a
# warning, not a hard refusal, so the number must keep coming -- which is why
# ``test_a_far_away_molecule_is_flagged`` above is left exactly as it was and
# every test here asserts the old behaviour alongside the new field.
# --------------------------------------------------------------------------- #

#: a cyclic octaglycine macrolactam: C16H24N8O8, 32 heavy atoms, 456.4 Da,
#: 24-atom macrocycle, 8 amides -- inside every measured range of the fitted
#: rows, yet nothing like them (checked with CalcMolFormula before use).
CYCLO_GLY8 = "O=C1CNC(=O)CNC(=O)CNC(=O)CNC(=O)CNC(=O)CNC(=O)CNC(=O)CN1"
#: the same ring chemistry two residues shorter: 342.3 Da, BELOW the fitted
#: minimum, so it must fall to ``unsupported`` on weight alone.
CYCLO_GLY6 = "O=C1CNC(=O)CNC(=O)CNC(=O)CNC(=O)CNC(=O)CN1"
LINEAR_ALA10 = ("C[C@@H](N)C(=O)N[C@@H](C)C(=O)N[C@@H](C)C(=O)N[C@@H](C)C(=O)"
                "N[C@@H](C)C(=O)N[C@@H](C)C(=O)N[C@@H](C)C(=O)N[C@@H](C)C(=O)"
                "N[C@@H](C)C(=O)N[C@@H](C)C(=O)O")
BORTEZOMIB = "CC(C)C[C@H](NC(=O)[C@@H](Cc1ccccc1)NC(=O)c1cnccn1)B(O)O"


@pytest.mark.parametrize("name,smiles", [
    ("water", "O"),
    ("aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
    ("linear Ala10", LINEAR_ALA10),
    ("bortezomib (boron)", BORTEZOMIB),
    ("cyclo-Gly6, under the weight floor", CYCLO_GLY6),
])
def test_molecules_the_cohort_says_nothing_about_are_marked_unsupported(
        pred, name, smiles):
    out = pred.predict(smiles)
    assert out.support_status == predict.UNSUPPORTED, (
        f"{name}: expected unsupported, got {out.support_status!r} "
        f"({out.support_reasons})")
    assert out.support_reasons, f"{name}: a verdict without a reason is not a verdict"


def test_a_cohort_molecule_is_supported(pred):
    """The positive control. Without it, a gate that always says 'unsupported'
    would pass every test above."""
    ds = dataset.build(pred.card["trained_on"]["split"], pred.card["arm"])
    out = pred.predict(ds.cohort["canonical_smiles"].iloc[int(ds.train[0])])
    assert out.support_status == predict.SUPPORTED, out.support_reasons
    assert out.support_reasons == []


def test_in_range_but_unlike_anything_fitted_is_unverified_not_unsupported(pred):
    """The middle verdict has to be reachable, or it is decoration."""
    out = pred.predict(CYCLO_GLY8)
    assert out.support_status == predict.UNVERIFIED, out.support_reasons
    assert out.nn_similarity < 0.5
    assert any("Tanimoto" in r for r in out.support_reasons)


def test_the_linear_peptide_hole_is_named_not_merely_flagged(pred):
    """The largest hole the audit found: a linear 10-mer passes the size gate
    with one soft flag, although the fitted rows hold zero linear peptides."""
    out = pred.predict(LINEAR_ALA10)
    assert out.ok and out.value is not None, "the number must still be returned"
    assert out.support_status == predict.UNSUPPORTED
    assert any(r.startswith("no macrocycle: training cohort has 0 linear peptides")
               for r in out.support_reasons), out.support_reasons


def test_a_refusal_is_also_reported_as_unsupported(pred):
    """A caller branching on one field must not read a refused molecule as
    merely unmeasured."""
    for bad in ("this is not a molecule", "", BORTEZOMIB,
                "C[Si](C)(C)CCNC(=O)C1CCCNC1=O"):
        out = pred.predict(bad)
        assert not out.ok
        assert out.support_status == predict.UNSUPPORTED
        assert out.support_reasons == out.refusals


def test_support_thresholds_are_read_from_the_artifact_not_written_in_the_code():
    """Move the stored range and the verdict must move with it.

    This is the test that fails if someone replaces the artifact lookup with a
    literal 12 / 356.5 / 2, which would then disagree with any re-export.
    """
    p = predict.Predictor(ARTS[0])
    assert p.support_ref is not None, (
        "artifacts/.../ad_support_reference.npz is missing -- run "
        "peptide_dd/scripts/phase1/p1_build_support_reference.py")
    for key in ("molwt_min", "molwt_max", "largest_ring_min", "n_amide_min",
                "n_fit_rows", "n_fit_rows_without_macrocycle",
                "nn_similarity_floor"):
        assert key in p.support_ref, key

    before = p.predict(LINEAR_ALA10)
    assert before.support_status == predict.UNSUPPORTED

    # pretend the cohort had contained linear peptides and low-weight molecules
    p.support_ref["largest_ring_min"] = 0
    p.support_ref["n_amide_min"] = 0
    p.support_ref["molwt_min"] = 0.0
    p.heavy_min, p.heavy_max = 0, 10_000
    after = p.predict(LINEAR_ALA10)
    assert after.support_status != predict.UNSUPPORTED, (
        "the verdict ignored the stored ranges, so it is hardcoded")
    assert after.value == before.value, "widening a range must not move the number"


def test_an_artifact_without_a_support_reference_says_so_instead_of_guessing():
    """No ad_support_reference.npz means the ranges were not checked. That is
    ``unverified`` with a reason, never a silent ``supported``."""
    p = predict.Predictor(ARTS[0])
    p.support_ref = None
    out = p.predict("O")                          # water: obviously out of domain
    assert out.ok and out.value is not None
    assert out.support_status == predict.UNVERIFIED
    assert any("ad_support_reference" in r for r in out.support_reasons)


def test_the_applicability_statement_does_not_move_the_number(pred):
    """In-suite version of P1's negative control.

    ``_support`` reads the molecule and the stored ranges only, so the served
    value must be bit-identical to calling the model directly.
    """
    from rdkit import Chem
    for smi in ("O", "CC(=O)Oc1ccccc1C(=O)O", LINEAR_ALA10, CYCLO_GLY8, "CCO"):
        out = pred.predict(smi)
        direct = float(pred.model.predict(
            pred.pipeline.transform(pred._features(Chem.MolFromSmiles(smi))))[0])
        assert out.value == direct, f"{smi}: {out.value} != {direct}"


def test_every_served_number_carries_its_assay_and_its_unit(pred):
    """Two permeability models in this project are trained on different assays,
    and the same molecules disagree between those assays by up to 4.83 log, so a
    number without its assay label cannot be used. Both labels come from the
    artifact's schema, not from this module."""
    out = pred.predict(CYCLO_GLY8)
    assert out.assay == pred.schema["output"]["name"].split(" ")[0] == "PAMPA"
    assert out.units == pred.schema["output"]["units"] == "log10(Papp / cm s^-1)"
    refused = pred.predict("this is not a molecule")
    assert refused.assay == out.assay and refused.units == out.units, (
        "a refusal must still say which assay it was refusing to predict")
