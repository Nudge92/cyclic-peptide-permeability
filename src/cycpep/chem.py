"""Structure handling for cyclic peptides.

Design rules, all of them load-bearing for this dataset:

* Stereochemistry is never dropped. The dataset contains diastereomer series whose
  permeability differs by orders of magnitude (Rezai 2006 is literally a
  diastereomer study), so canonical SMILES are always isomeric and fingerprints
  always chiral.
* No sanitisation that rewrites the molecule (no neutralising, no tautomer
  canonicalisation). Those change the measured species.
* Parsing failures are returned, not raised and not silently skipped: the caller
  records how many and which.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Iterable

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.inchi import MolToInchiKey

RDLogger.DisableLog("rdApp.*")

# ---------------------------------------------------------------- SMARTS

#: secondary amide N-H (a backbone donor): the thing N-methylation removes
BACKBONE_NH = Chem.MolFromSmarts("[NX3;H1][CX3](=[OX1])")
#: tertiary amide whose N carries a methyl: N-methylation
N_METHYL_AMIDE = Chem.MolFromSmarts("[CH3][NX3;H0]([#6])[CX3](=[OX1])")
#: any amide bond
AMIDE = Chem.MolFromSmarts("[NX3][CX3](=[OX1])")
#: ester (depsipeptide linkage)
ESTER = Chem.MolFromSmarts("[OX2;H0][CX3](=[OX1])")
#: disulfide
DISULFIDE = Chem.MolFromSmarts("[SX2][SX2]")

_D_SYMBOL = re.compile(r"^(?:Me_)?d[A-Z]")
_NME_SYMBOL = re.compile(r"^(?:me[A-Z]|Me_)")


@dataclass
class ParsedMol:
    ok: bool
    mol: Chem.Mol | None
    canonical_smiles: str | None
    inchikey: str | None
    error: str | None = None


def parse(smiles: str) -> ParsedMol:
    """Parse one SMILES with stereochemistry preserved."""
    if not isinstance(smiles, str) or not smiles.strip():
        return ParsedMol(False, None, None, None, "empty")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ParsedMol(False, None, None, None, "MolFromSmiles returned None")
    try:
        can = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
        key = MolToInchiKey(mol)
    except Exception as exc:  # pragma: no cover - defensive
        return ParsedMol(False, None, None, None, f"{type(exc).__name__}: {exc}")
    if not key:
        return ParsedMol(False, mol, can, None, "empty InChIKey")
    return ParsedMol(True, mol, can, key)


def largest_ring_size(mol: Chem.Mol) -> int:
    """Size of the largest SSSR ring.

    Caveat recorded on purpose: SSSR decomposes fused systems into small rings, so
    for a macrocycle bridged by a second ring this can under-report the macrocycle.
    It is a lower bound on the macrocycle size, and is used as such.
    """
    rings = mol.GetRingInfo().AtomRings()
    return max((len(r) for r in rings), default=0)


def ring_count(mol: Chem.Mol) -> int:
    return mol.GetRingInfo().NumRings()


def count_matches(mol: Chem.Mol, patt: Chem.Mol) -> int:
    return len(mol.GetSubstructMatches(patt, useChirality=False))


def peptide_features(mol: Chem.Mol) -> dict[str, float]:
    """Structure-derived peptide descriptors (M1). No curated metadata here."""
    n_amide = count_matches(mol, AMIDE)
    n_nh = count_matches(mol, BACKBONE_NH)
    n_nme = count_matches(mol, N_METHYL_AMIDE)
    return {
        "pep_n_amide": n_amide,
        "pep_n_backbone_nh": n_nh,
        "pep_n_nmethyl_amide": n_nme,
        "pep_frac_nmethyl": (n_nme / n_amide) if n_amide else 0.0,
        "pep_frac_nh": (n_nh / n_amide) if n_amide else 0.0,
        "pep_n_ester": count_matches(mol, ESTER),
        "pep_n_disulfide": count_matches(mol, DISULFIDE),
        "pep_largest_ring": largest_ring_size(mol),
        "pep_n_rings": ring_count(mol),
        "pep_n_stereocentres": rdMolDescriptors.CalcNumAtomStereoCenters(mol),
        "pep_n_unspec_stereocentres": rdMolDescriptors.CalcNumUnspecifiedAtomStereoCenters(mol),
        "pep_hbd": rdMolDescriptors.CalcNumHBD(mol),
        "pep_hba": rdMolDescriptors.CalcNumHBA(mol),
        "pep_tpsa": rdMolDescriptors.CalcTPSA(mol),
        "pep_clogp": Descriptors.MolLogP(mol),
        "pep_mw": Descriptors.MolWt(mol),
        "pep_rotb": rdMolDescriptors.CalcNumRotatableBonds(mol),
        "pep_heavy_atoms": mol.GetNumHeavyAtoms(),
        "pep_fsp3": rdMolDescriptors.CalcFractionCSP3(mol),
    }


# ---------------------------------------------------------------- sequence

def parse_sequence(value: str) -> list[str] | None:
    """The CSV's ``Sequence`` column is a Python-literal list of monomer symbols."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        seq = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return None
    if not isinstance(seq, list) or not all(isinstance(s, str) for s in seq):
        return None
    return seq


def symbol_is_d(symbol: str) -> bool:
    """D-configuration by CycPeptMPDB's symbol convention (``dL``, ``Me_dA``)."""
    return bool(_D_SYMBOL.match(symbol))


def symbol_is_n_methyl(symbol: str) -> bool:
    """N-methylation by symbol convention (``meL``, ``Me_dA``)."""
    return bool(_NME_SYMBOL.match(symbol))


def sequence_features(seq: Iterable[str]) -> dict[str, float]:
    seq = list(seq)
    n = len(seq)
    n_d = sum(symbol_is_d(s) for s in seq)
    n_me = sum(symbol_is_n_methyl(s) for s in seq)
    return {
        "seq_len": n,
        "seq_n_d": n_d,
        "seq_frac_d": (n_d / n) if n else 0.0,
        "seq_n_nmethyl_symbol": n_me,
        "seq_frac_nmethyl_symbol": (n_me / n) if n else 0.0,
        "seq_n_distinct": len(set(seq)),
    }
