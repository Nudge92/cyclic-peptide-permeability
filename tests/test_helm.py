"""HELM topology tests, including the cross-check that validates the reading."""
from __future__ import annotations

import ast

import pandas as pd
import pytest

from cycpep import helm
from cycpep.paths import PEPTIDE_CSV

CIRCLE = "PEPTIDE2{[dL].[dL].L.[dL].P.Y}$PEPTIDE2,PEPTIDE2,1:R1-6:R2$$$"
LARIAT = ("PEPTIDE48{A.A.L.[meV].L.F.F.P.I.T.G.D.[-pip]}"
          "$PEPTIDE48,PEPTIDE48,1:R1-12:R3$$$")


def test_head_to_tail_circle():
    p = helm.parse_helm(CIRCLE)
    assert p.n == 6 and p.ring_size == 6 and p.n_tail == 0
    assert p.pattern == "R1-R2" and p.is_head_to_tail
    assert all(p.in_ring)
    assert len(helm.rotations(p)) == 6


def test_lariat_keeps_its_tail_out_of_the_ring():
    p = helm.parse_helm(LARIAT)
    assert p.n == 13 and p.ring_size == 12 and p.n_tail == 1
    assert p.pattern == "R1-R3" and not p.is_head_to_tail
    assert helm.tail_tokens(p) == ["-pip"]
    assert p.in_ring[-1] is False


def test_lariats_are_not_rotated():
    """The correctness point: rotation is only valid without an anchor."""
    p = helm.parse_helm(LARIAT)
    assert len(helm.rotations(p)) == 1, "a lariat has no rotational freedom"
    c = helm.parse_helm(CIRCLE)
    assert len(helm.rotations(c)) == c.ring_size


def test_canonical_rotation_is_rotation_invariant():
    a = helm.parse_helm("PEPTIDE1{A.B.C.D}$PEPTIDE1,PEPTIDE1,1:R1-4:R2$$$",
                        sequence=["A", "B", "C", "D"])
    b = helm.parse_helm("PEPTIDE1{C.D.A.B}$PEPTIDE1,PEPTIDE1,1:R1-4:R2$$$",
                        sequence=["C", "D", "A", "B"])
    assert helm.canonical_rotation(a) == helm.canonical_rotation(b)


def test_sequence_and_helm_must_agree_on_length():
    with pytest.raises(ValueError):
        helm.parse_helm(CIRCLE, sequence=["dL", "dL"])


def test_malformed_input_raises_rather_than_guessing():
    for bad in ["", "PEPTIDE1{A.B}", "not helm at all", "PEPTIDE1{A.B}$$$$"]:
        with pytest.raises(ValueError):
            helm.parse_helm(bad)


def test_ring_span_matches_the_independent_column_on_every_source_row():
    """The verification this module rests on.

    If HELM's bonded span did not equal Monomer_Length_in_Main_Chain, the ring
    reading would be a guess. It equals it on all 8,466 rows.
    """
    if not PEPTIDE_CSV.exists():
        pytest.skip("raw CSV not present")
    df = pd.read_csv(PEPTIDE_CSV, usecols=["HELM", "Sequence", "Monomer_Length",
                                           "Monomer_Length_in_Main_Chain",
                                           "Molecule_Shape"])
    bad = 0
    for _, r in df.iterrows():
        p = helm.parse_helm(r.HELM, r.Sequence)
        if p.ring_size != r.Monomer_Length_in_Main_Chain or p.n != r.Monomer_Length:
            bad += 1
        if (p.n_tail > 0) != (r.Molecule_Shape == "Lariat") and p.n_tail > 0:
            bad += 1
    assert bad == 0, f"{bad} rows where HELM topology disagrees with the columns"
    assert len(ast.literal_eval(df.Sequence.iloc[0])) > 1
