"""The data contract: raw provenance, target definition, exclusions."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cycpep.paths import PEPTIDE_CSV, load_config, verify_raw


def test_raw_checksums_match_config():
    verify_raw()  # raises on mismatch


def test_raw_shape_matches_contract(cfg):
    df = pd.read_csv(PEPTIDE_CSV, low_memory=False, nrows=5)
    assert list(df.columns)[:3] == ["ID", "Source", "Year"]
    exp = cfg["source"]["expected"]
    assert PEPTIDE_CSV.stat().st_size == exp["peptide_csv_bytes"]


def test_target_is_already_logged_not_transformed_again(cohort, cfg):
    """The cohort target must equal the raw PAMPA value, row for row."""
    raw = pd.read_csv(PEPTIDE_CSV, low_memory=False, usecols=["ID", "PAMPA"])
    by_id = dict(zip(raw["ID"], raw["PAMPA"]))
    singles = cohort[cohort["n_obs"] == 1].head(500)
    for _, r in singles.iterrows():
        rid = int(str(r["source_ids"]).split("|")[0])
        assert np.isclose(r["target"], by_id[rid]), f"target altered for source ID {rid}"


def test_target_in_verified_range(cohort, cfg):
    lo, hi = cfg["target"]["plausible_range"]
    assert cohort["target"].between(lo, hi).all()
    assert np.isfinite(cohort["target"]).all()


def test_log_base_is_log10_not_natural(cohort):
    """A natural-log target would imply physically impossible PAMPA permeabilities."""
    implied_log10 = 10 ** cohort["target"].median()
    implied_ln = np.exp(cohort["target"].median())
    assert 1e-9 < implied_log10 < 1e-3, implied_log10
    assert implied_ln > 1e-4, "if this fails the base assumption must be re-derived"


def test_replicates_are_averaged_not_duplicated(cohort):
    multi = cohort[cohort["n_obs"] > 1]
    assert len(multi) > 0
    assert (multi["target"] >= multi["target_min"] - 1e-9).all()
    assert (multi["target"] <= multi["target_max"] + 1e-9).all()
    assert cohort["structure_key"].is_unique


def test_censored_rows_are_absent(cohort):
    """No row may sit at the -10.00 sentinel, and none may be flagged censored."""
    raw = pd.read_csv(
        PEPTIDE_CSV,
        low_memory=False,
        usecols=["ID", "PAMPA", "Detection_Limit_1", "Detection_Limit_2"],
    )
    censored_ids = set(
        raw.loc[
            raw["Detection_Limit_1"].notna()
            | raw["Detection_Limit_2"].notna()
            | np.isclose(raw["PAMPA"], -10.0, equal_nan=False),
            "ID",
        ]
    )
    used_ids = {int(i) for ids in cohort["source_ids"] for i in str(ids).split("|")}
    assert not (used_ids & censored_ids), sorted(used_ids & censored_ids)[:10]
    assert not np.isclose(cohort["target"], -10.0).any()


def test_assay_mixed_and_readout_columns_never_reach_the_cohort(cohort, cfg):
    banned = set(cfg["exclude"]["assay_readouts"]) | {"Ipc"}
    present = banned & set(cohort.columns)
    assert not present, f"leakage columns present in cohort: {sorted(present)}"


def test_pampa_only_no_other_assay_values(cohort):
    """Values must come from PAMPA, never from the assay-mixed Permeability column."""
    raw = pd.read_csv(
        PEPTIDE_CSV, low_memory=False, usecols=["ID", "PAMPA", "Permeability"]
    )
    no_pampa_ids = set(raw.loc[raw["PAMPA"].isna(), "ID"])
    used_ids = {int(i) for ids in cohort["source_ids"] for i in str(ids).split("|")}
    assert not (used_ids & no_pampa_ids)


def test_stereochemistry_survives_canonicalisation(cohort):
    from rdkit import Chem

    sample = cohort["canonical_smiles"].head(300)
    assert sample.str.contains(r"@", regex=True).mean() > 0.9
    for smi in sample.head(50):
        m = Chem.MolFromSmiles(smi)
        assert m is not None
        again = Chem.MolToSmiles(m, isomericSmiles=True, canonical=True)
        assert again == smi, "canonical SMILES is not a fixed point"


def test_monomer_annotation_provenance(cohort_meta):
    ann = cohort_meta["monomer_annotation"]
    assert ann["n_symbols"] == 385
    # most flags must be read off the source's IUPAC field, not guessed
    assert ann["n_flag_from_iupac"] >= 200
    # and symbols with no configuration anywhere must be declared unknown rather
    # than quietly counted as L
    assert ann["n_configuration_unknown"] > 0
    assert (ann["n_flag_from_iupac"] + ann["n_flag_from_symbol_prefix"]
            + ann["n_configuration_unknown"]) == ann["n_symbols"]


def test_unknown_configuration_coverage_is_recorded(cohort):
    """How many peptides contain a residue of unknown configuration is a number,
    not an impression."""
    assert "seq_n_config_unknown" in cohort.columns
    frac = (cohort["seq_n_config_unknown"] > 0).mean()
    assert 0.0 <= frac <= 1.0


@pytest.mark.parametrize("field", ["definition", "direction"])
def test_target_definition_is_declared(cfg, field):
    assert cfg["target"][field]
    assert cfg["target"]["no_further_transform"] is True
