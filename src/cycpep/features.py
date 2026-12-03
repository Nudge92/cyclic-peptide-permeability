"""Feature blocks. Each block is a pure function of one molecule.

Two rules that the rest of the project depends on:

1. **Nothing here looks at more than one molecule.** No scaling, no imputation, no
   variance filtering, no vocabulary fitting. Those are learned transforms and must
   be fitted on train only, inside the model pipeline. A feature store that already
   contains cross-row statistics cannot be made leak-free afterwards.
2. **Descriptors are recomputed from SMILES, never read from the source CSV.** The
   CSV ships a precomputed RDKit block of unknown version; a model trained on it
   could not be deployed, because at inference time there is no CSV. The cost of
   this choice is measured, not assumed (see docs/DATA_REPORT.md).
"""
from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

from . import chem, similarity

#: descriptors excluded by name, with the reason
DESCRIPTOR_BLOCKLIST = {
    "Ipc": "unbounded: reaches 1e108 on these peptides and destroys linear models",
}


def rdkit_descriptor_names() -> list[str]:
    return [n for n, _ in Descriptors._descList if n not in DESCRIPTOR_BLOCKLIST]


def rdkit_descriptors(mol: Chem.Mol, names: list[str] | None = None) -> np.ndarray:
    """2D descriptor vector. Failures become NaN, never 0 and never silently dropped."""
    names = names or rdkit_descriptor_names()
    vals = Descriptors.CalcMolDescriptors(mol, missingVal=float("nan"))
    out = np.array([vals.get(n, float("nan")) for n in names], dtype=np.float64)
    out[~np.isfinite(out)] = np.nan
    return out


def morgan_bits(mol: Chem.Mol, radius: int = 2, n_bits: int = 2048,
                use_chirality: bool = True) -> np.ndarray:
    gen = similarity.morgan_generator(radius, n_bits, use_chirality)
    return gen.GetFingerprintAsNumPy(mol).astype(np.uint8)


def peptide_descriptor_names() -> list[str]:
    probe = Chem.MolFromSmiles("CC(=O)NC")
    return sorted(chem.peptide_features(probe).keys())


#: Blocks that are a pure function of one SMILES string, and therefore the only
#: ones an exported artifact can rebuild at inference time.
#:
#: ``peptide`` is NOT one of them, which is easy to get wrong: its first 19 columns
#: come from :func:`peptide_descriptors` and a mol is enough, but
#: scripts/04_build_features.py appends eight ``seq_*`` columns taken from the
#: source's monomer sequence (seq_len, seq_n_d, ...). A server that recomputed only
#: the RDKit half would silently hand the model a short, misaligned vector.
SMILES_ONLY_BLOCKS = {"rdkit2d", "morgan_chiral"}


def peptide_descriptors(mol: Chem.Mol, names: list[str] | None = None) -> np.ndarray:
    names = names or peptide_descriptor_names()
    f = chem.peptide_features(mol)
    return np.array([f[n] for n in names], dtype=np.float64)


def monomer_count_vector(sequence: list[str], vocabulary: list[str]) -> np.ndarray:
    """Counts of each vocabulary symbol. Unknown symbols are counted separately."""
    index = {s: i for i, s in enumerate(vocabulary)}
    out = np.zeros(len(vocabulary) + 1, dtype=np.int16)
    for sym in sequence:
        out[index.get(sym, len(vocabulary))] += 1
    return out


def solvent3d_vector(chcl3_3dpsa: float, h2o_3dpsa: float) -> np.ndarray:
    """The paired-solvent block actually available from CycPeptMPDB.

    THREE numbers, not an ensemble. CycPeptMPDB stores a single minimum-energy
    conformer per solvent, so solvent-dependent *variability* and H-bond
    *occupancy* -- both named in ARCHITECTURE.md for M4 -- cannot be computed from
    it. What can be computed is the polar surface area in each solvent and their
    difference, which is the quantity the database itself publishes.
    """
    return np.array([chcl3_3dpsa, h2o_3dpsa, h2o_3dpsa - chcl3_3dpsa], dtype=np.float64)


SOLVENT3D_NAMES = ["chcl3_3dpsa", "h2o_3dpsa", "delta_3dpsa_h2o_minus_chcl3"]
