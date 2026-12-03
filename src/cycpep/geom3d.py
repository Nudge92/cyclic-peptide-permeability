"""Conformer geometry from CycPeptMPDB's per-solvent .mol files.

What these files are, and therefore what can honestly be computed from them:

    one minimum-energy conformer per solvent, **heavy atoms only**.

So this module computes quantities that survive the absence of hydrogens, and
refuses to compute the ones that do not:

    computable   radius of gyration; SASA (total, polar, apolar, fraction polar);
                 asphericity and the principal radii; a *geometric proxy* for
                 intramolecular hydrogen bonding, namely N/O...N/O contacts in the
                 3.0-3.5 A window that are not 1-2 or 1-3 bonded;
    NOT          hydrogen-bond *occupancy* (needs H positions and an ensemble),
                 ensemble variability of anything (needs more than one conformer).

Two consequences are stated wherever these features are used: SASA computed on a
heavy-atom-only structure is systematically smaller than an all-atom SASA, and the
H-bond number here counts geometric opportunity, not a time-averaged bond.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

#: van der Waals radii in angstrom (Bondi), for the elements present in this cohort
VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "F": 1.47, "Cl": 1.75,
       "Br": 1.85, "I": 1.98, "P": 1.80, "B": 1.92, "Si": 2.10, "Se": 1.90,
       "H": 1.20}
POLAR = {"N", "O"}
PROBE = 1.4                     # water probe, the usual convention
HB_MIN, HB_MAX = 3.0, 3.5       # heavy-atom donor-acceptor contact window


@dataclass
class Geometry:
    n_atoms: int
    rg: float
    asphericity: float
    r_principal_1: float
    r_principal_2: float
    r_principal_3: float
    sasa_total: float
    sasa_polar: float
    sasa_apolar: float
    frac_sasa_polar: float
    n_polar_contacts: float
    n_polar_contacts_per_polar_atom: float

    def as_dict(self) -> dict:
        return asdict(self)


def _sphere_points(n: int = 256) -> np.ndarray:
    """Deterministic quasi-uniform points on the unit sphere (golden spiral).

    Deterministic on purpose: a random Shrake-Rupley sampling would make the same
    molecule give slightly different SASA on every run, which would show up later
    as irreproducible features.
    """
    i = np.arange(n, dtype=float) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.column_stack([np.cos(theta) * np.sin(phi),
                            np.sin(theta) * np.sin(phi),
                            np.cos(phi)])


_SPHERE = _sphere_points(256)


def sasa(coords: np.ndarray, radii: np.ndarray, probe: float = PROBE,
         points: np.ndarray | None = None) -> np.ndarray:
    """Per-atom solvent-accessible surface area (Shrake-Rupley, fixed points)."""
    pts = _SPHERE if points is None else points
    r = radii + probe
    out = np.zeros(len(coords))
    for i in range(len(coords)):
        test = coords[i] + r[i] * pts
        d2 = ((test[:, None, :] - coords[None, :, :]) ** 2).sum(-1)
        d2[:, i] = np.inf                       # ignore the atom itself
        buried = (d2 < (r[None, :] ** 2)).any(axis=1)
        out[i] = 4 * np.pi * r[i] ** 2 * (~buried).mean()
    return out


def radius_of_gyration(coords: np.ndarray, masses: np.ndarray | None = None) -> float:
    w = np.ones(len(coords)) if masses is None else np.asarray(masses, float)
    centre = (coords * w[:, None]).sum(0) / w.sum()
    d2 = ((coords - centre) ** 2).sum(1)
    return float(np.sqrt((w * d2).sum() / w.sum()))


def principal_radii(coords: np.ndarray) -> tuple[float, float, float, float]:
    """Principal components of the gyration tensor, plus asphericity."""
    c = coords - coords.mean(0)
    tensor = (c[:, :, None] * c[:, None, :]).sum(0) / len(c)
    ev = np.sort(np.linalg.eigvalsh(tensor))[::-1]
    ev = np.clip(ev, 0, None)
    l1, l2, l3 = ev
    asph = float(l1 - 0.5 * (l2 + l3))
    return float(np.sqrt(l1)), float(np.sqrt(l2)), float(np.sqrt(l3)), asph


def polar_contacts(mol, coords: np.ndarray) -> tuple[int, int]:
    """N/O...N/O pairs in the H-bond distance window, excluding 1-2 and 1-3 bonds.

    A proxy for intramolecular hydrogen bonding, not a measurement of it: without
    hydrogens there is no donor geometry, and with one conformer there is no
    occupancy. Returns (contacts, polar atom count).
    """
    idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() in POLAR]
    if len(idx) < 2:
        return 0, len(idx)
    from rdkit import Chem

    dmat = Chem.GetDistanceMatrix(mol)       # topological, in bonds
    n = 0
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            i, j = idx[a], idx[b]
            if dmat[i, j] <= 2:              # bonded or geminal: not an H-bond
                continue
            d = float(np.linalg.norm(coords[i] - coords[j]))
            if HB_MIN <= d <= HB_MAX:
                n += 1
    return n, len(idx)


def from_molfile(path: str | Path) -> Geometry:
    """Compute every available geometric feature for one .mol file."""
    from rdkit import Chem

    mol = Chem.MolFromMolFile(str(path), sanitize=False, removeHs=False)
    if mol is None:
        raise ValueError(f"RDKit could not read {path}")
    if mol.GetNumConformers() == 0:
        raise ValueError(f"no conformer in {path}")
    mol.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(mol)                  # distance matrix needs ring info

    conf = mol.GetConformer()
    coords = np.array(conf.GetPositions(), dtype=float)
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    radii = np.array([VDW.get(s, 1.70) for s in symbols])
    masses = np.array([a.GetMass() for a in mol.GetAtoms()])

    per_atom = sasa(coords, radii)
    is_polar = np.array([s in POLAR for s in symbols])
    total = float(per_atom.sum())
    polar = float(per_atom[is_polar].sum())
    r1, r2, r3, asph = principal_radii(coords)
    contacts, n_polar_atoms = polar_contacts(mol, coords)

    return Geometry(
        n_atoms=len(coords),
        rg=radius_of_gyration(coords, masses),
        asphericity=asph,
        r_principal_1=r1, r_principal_2=r2, r_principal_3=r3,
        sasa_total=total, sasa_polar=polar, sasa_apolar=total - polar,
        frac_sasa_polar=float(polar / total) if total > 0 else float("nan"),
        n_polar_contacts=float(contacts),
        n_polar_contacts_per_polar_atom=(float(contacts / n_polar_atoms)
                                         if n_polar_atoms else 0.0),
    )


FEATURE_NAMES = [f.name for f in Geometry.__dataclass_fields__.values()]  # type: ignore[attr-defined]
