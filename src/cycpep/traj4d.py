"""Per-frame descriptors from CycPeptMPDB-4D molecular-dynamics trajectories.

CycPeptMPDB-4D (DOI 10.5281/zenodo.21274695, v3, CC-BY-4.0) ships 100 MD frames
per peptide per solvent as multi-MODEL PDB, water and hexane, solvent stripped.
Crucially it ships **hydrogens** -- 104-164 atoms per frame of which roughly half
are H. That is what makes real H-bond occupancy computable here; the older
single-conformer heavy-atom data in ``geom3d.py`` could only count N/O...N/O
contacts and had to call them an opportunity proxy.

Two traps this module exists to handle, both measured:

1. **The element column is empty in 38 % of files** (measured on a 400-file
   sample: Water 105/198, Hexane 45/202 -- and it differs between the two
   solvents of the *same* peptide). Reading columns 77-78 therefore classifies
   zero atoms in those files and yields empty SASA / H-bond features **without
   raising**. The element is instead taken from the atom name, which was checked
   against the populated column across the sample with **0 mismatches**.

2. **Nothing is loaded whole.** Frames are parsed one at a time from the zip
   member and reduced immediately; a peptide's coordinates never exceed
   100 x ~164 x 3 floats (~400 kB).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict

import numpy as np

from . import geom3d

#: Elements present in this dataset. Anything else is a parse error, not a guess.
ELEMENTS = {"C", "H", "N", "O"}
POLAR = {"N", "O"}

#: Hydrogen bonded to N/O sits at ~1.0 A; 1.25 A separates bonded from non-bonded
#: with a wide margin (the next contact is >= 1.8 A).
DH_BOND_MAX = 1.25
#: Geometric H-bond criterion (Baker-Hubbard style, the common convention).
HB_DA_MAX = 3.5          # donor heavy atom ... acceptor distance
HB_ANGLE_MIN = 120.0     # D-H...A angle in degrees

_ATOM_RE = re.compile(r"^(ATOM  |HETATM)")

# --------------------------------------------------------------------------
# SASA backend
#
# Shrake-Rupley is the whole cost of this module: measured 6.26 s of a 6.1 s
# file, with everything else (parse 7 ms, alignment 3 ms, H-bonds 12 ms) in the
# noise. A vectorised numpy version was NOT faster (0.9x -- it is memory bound).
# On the idle RTX 4060 Ti the same arithmetic runs 71x faster (6.26 s -> 0.09 s
# for 100 frames, 1.86 GiB of VRAM at chunk=25), and agrees with the CPU result
# to 3.5e-06, which is float32 rounding. The CPU path is kept as a fallback and
# as the reference the GPU path is checked against.
# --------------------------------------------------------------------------
_TORCH = None
_GPU_SPHERE = None


def _gpu():
    """Return the torch module if a CUDA device is usable, else None."""
    global _TORCH, _GPU_SPHERE
    if _TORCH is None:
        try:
            import torch
            _TORCH = torch if torch.cuda.is_available() else False
        except Exception:
            _TORCH = False
    return _TORCH or None


#: VRAM the SASA kernel may use for its intermediates, in bytes. The card has
#: 8 GiB and is shared with whatever else the user is running, so this is a
#: budget, not a limit discovered by crashing: at a fixed chunk of 25 the peak
#: measured 4,780 MiB on a 167-atom peptide and left only 949 MiB free, which
#: would not survive a larger molecule or a second GPU process.
SASA_VRAM_BUDGET = 1_500_000_000


def _chunk_for(n_atoms: int, n_points: int, budget: int = SASA_VRAM_BUDGET) -> int:
    """Frames per GPU batch so the intermediates stay inside ``budget``.

    The dominant tensor is (chunk, A, P, A) float32 and roughly six of that size
    live at once (test points, squared distances, the mask, the reduction).
    """
    per_frame = n_atoms * n_points * n_atoms * 4 * 6
    return max(1, min(25, int(budget // max(per_frame, 1))))


def sasa_frames_gpu(coords: np.ndarray, radii: np.ndarray, *,
                    probe: float = geom3d.PROBE, chunk: int | None = None,
                    points: np.ndarray | None = None) -> np.ndarray:
    """Per-atom SASA for every frame at once on the GPU. (n_frames, n_atoms).

    ``chunk`` defaults to whatever keeps the intermediates inside
    ``SASA_VRAM_BUDGET`` for this molecule's size.
    """
    global _GPU_SPHERE
    torch = _gpu()
    if torch is None:
        raise RuntimeError("no CUDA device")
    pts_np = geom3d._SPHERE if points is None else points
    dev = "cuda"
    if _GPU_SPHERE is None or _GPU_SPHERE.shape[0] != len(pts_np):
        _GPU_SPHERE = torch.tensor(pts_np, dtype=torch.float32, device=dev)
    sph = _GPU_SPHERE
    C = torch.tensor(np.ascontiguousarray(coords), dtype=torch.float32, device=dev)
    r = torch.tensor(radii + probe, dtype=torch.float32, device=dev)
    F, A, _ = C.shape
    if chunk is None:
        chunk = _chunk_for(A, len(pts_np))
    out = torch.empty((F, A), device=dev)
    eye = torch.eye(A, dtype=torch.bool, device=dev)
    for s in range(0, F, chunk):
        c = C[s:s + chunk]
        test = c[:, :, None, :] + r[None, :, None, None] * sph[None, None, :, :]
        d2 = ((test[:, :, :, None, :] - c[:, None, None, :, :]) ** 2).sum(-1)
        d2 = d2.masked_fill(eye[None, :, None, :], float("inf"))
        buried = (d2 < (r ** 2)[None, None, None, :]).any(-1)
        out[s:s + chunk] = 4 * np.pi * (r ** 2)[None, :] * (~buried).float().mean(-1)
    res = out.cpu().numpy()
    del C, r, out, eye
    torch.cuda.empty_cache()
    return res


def element_of(atom_name: str, element_col: str = "") -> str:
    """Element for one PDB atom, from the name -- NOT from columns 77-78.

    The element column is blank in 38 % of this dataset's files. The atom name's
    leading alphabetic character recovers it exactly (0 mismatches against every
    populated column in a 400-file sample).
    """
    col = element_col.strip().capitalize()
    if col in ELEMENTS:
        return col
    name = atom_name.strip()
    letters = re.sub(r"[^A-Za-z]", "", name)
    if not letters:
        raise ValueError(f"cannot read an element from atom name {atom_name!r}")
    e = letters[0].upper()
    if e not in ELEMENTS:
        raise ValueError(f"unexpected element {e!r} from atom name {atom_name!r}")
    return e


def parse_frames(text: str) -> tuple[np.ndarray, list[str], list[str], list[int]]:
    """Return (coords[n_frames, n_atoms, 3], elements, atom_names, residue_ids).

    Raises if the frames disagree on atom count -- that would silently misalign
    every per-atom quantity downstream.
    """
    frames: list[list[tuple[float, float, float]]] = []
    elements: list[str] = []
    names: list[str] = []
    resids: list[int] = []
    cur: list[tuple[float, float, float]] = []
    started = False
    for line in text.splitlines():
        if line.startswith("MODEL"):
            if started and cur:
                frames.append(cur)
            cur, started = [], True
        elif _ATOM_RE.match(line):
            cur.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
            if not frames and len(elements) < len(cur):
                names.append(line[12:16].strip())
                elements.append(element_of(line[12:16], line[76:78]))
                resids.append(int(line[22:26]))
        elif line.startswith("ENDMDL"):
            if cur:
                frames.append(cur)
            cur = []
    if cur:
        frames.append(cur)
    if not frames:
        raise ValueError("no MODEL frames found")
    n = len(frames[0])
    bad = [i for i, f in enumerate(frames) if len(f) != n]
    if bad:
        raise ValueError(f"frames disagree on atom count: first={n}, "
                         f"{len(bad)} frames differ (e.g. frame {bad[0]})")
    if len(elements) != n:
        raise ValueError(f"parsed {len(elements)} elements for {n} atoms")
    return np.asarray(frames, dtype=np.float64), elements, names, resids


def _kabsch_rmsd(p: np.ndarray, q: np.ndarray) -> float:
    """RMSD after optimal superposition (translation + rotation)."""
    pc = p - p.mean(0)
    qc = q - q.mean(0)
    v, _, wt = np.linalg.svd(pc.T @ qc)
    d = np.sign(np.linalg.det(v @ wt))
    r = v @ np.diag([1.0, 1.0, d]) @ wt
    diff = pc @ r - qc
    return float(np.sqrt((diff ** 2).sum() / len(p)))


def _align_all(coords: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Superpose every frame onto frame 0 using the masked atoms."""
    ref = coords[0][mask] - coords[0][mask].mean(0)
    out = np.empty_like(coords)
    for i, fr in enumerate(coords):
        sel = fr[mask]
        c = sel.mean(0)
        v, _, wt = np.linalg.svd((sel - c).T @ ref)
        d = np.sign(np.linalg.det(v @ wt))
        r = v @ np.diag([1.0, 1.0, d]) @ wt
        out[i] = (fr - c) @ r
    return out


def _donors(coords0: np.ndarray, elements: list[str]) -> list[tuple[int, int]]:
    """(hydrogen index, heavy donor index) for every H bonded to N or O."""
    el = np.asarray(elements)
    h_idx = np.flatnonzero(el == "H")
    heavy_polar = np.flatnonzero(np.isin(el, list(POLAR)))
    if len(h_idx) == 0 or len(heavy_polar) == 0:
        return []
    d = np.linalg.norm(coords0[h_idx][:, None, :] - coords0[heavy_polar][None, :, :], axis=-1)
    pairs = []
    for i, hi in enumerate(h_idx):
        j = int(np.argmin(d[i]))
        if d[i, j] <= DH_BOND_MAX:
            pairs.append((int(hi), int(heavy_polar[j])))
    return pairs


@dataclass
class TrajFeatures:
    n_frames: int
    n_atoms: int
    n_heavy: int
    # size / shape, per frame then summarised
    rg_mean: float
    rg_std: float
    asphericity_mean: float
    asphericity_std: float
    # surface
    sasa_total_mean: float
    sasa_total_std: float
    sasa_polar_mean: float
    sasa_polar_std: float
    sasa_apolar_mean: float
    frac_sasa_polar_mean: float
    polar_shielding_ratio: float
    # flexibility
    rmsd_to_first_mean: float
    rmsd_to_first_max: float
    rmsf_mean: float
    rmsf_max: float
    conformational_variance: float
    # hydrogen bonding (real, not a proxy -- hydrogens are present)
    n_donors: int
    hbond_count_mean: float
    hbond_count_std: float
    hbond_occupancy_max: float
    hbond_occupancy_mean_over_pairs: float
    n_persistent_hbonds: int

    def as_dict(self) -> dict:
        return asdict(self)


def features_from_text(text: str, *, sasa_points: int = 256,
                       sasa_stride: int = 1, use_gpu: bool = True) -> TrajFeatures:
    """All per-frame descriptors for one peptide in one solvent.

    ``sasa_stride`` computes SASA on every n-th frame only. SASA dominates the
    cost; the stride is the one knob that trades accuracy for time, and whatever
    it is set to is recorded in the manifest rather than left implicit.
    """
    coords, elements, _names, resids = parse_frames(text)
    el = np.asarray(elements)
    n_frames, n_atoms = coords.shape[:2]
    heavy = el != "H"
    radii = np.array([geom3d.VDW[e] for e in elements])
    is_polar = np.isin(el, list(POLAR))

    # ---- shape, every frame (cheap)
    rg = np.empty(n_frames)
    asph = np.empty(n_frames)
    for i in range(n_frames):
        rg[i] = geom3d.radius_of_gyration(coords[i])
        asph[i] = geom3d.principal_radii(coords[i])[3]

    # ---- surface, strided (expensive)
    sel = list(range(0, n_frames, max(1, sasa_stride)))
    pts = geom3d._sphere_points(sasa_points) if sasa_points != 256 else None
    sub = coords[sel]
    if use_gpu and _gpu() is not None:
        per_atom_all = sasa_frames_gpu(sub, radii, points=pts)
        free_polar = sasa_frames_gpu(np.ascontiguousarray(sub[:, is_polar, :]),
                                     radii[is_polar], points=pts).sum(1)
    else:
        per_atom_all = np.array([geom3d.sasa(c, radii, points=pts) for c in sub])
        free_polar = np.array([geom3d.sasa(c[is_polar], radii[is_polar],
                                           points=pts).sum() for c in sub])
    tot = per_atom_all.sum(1)
    pol = per_atom_all[:, is_polar].sum(1)
    apol = per_atom_all[:, ~is_polar].sum(1)
    frac_polar = np.divide(pol, tot, out=np.zeros_like(pol), where=tot > 0)

    # Polar shielding: how much of the polar surface the fold hides. 1.0 would
    # mean every polar atom is fully buried; 0.0 that none is.
    shield = np.divide(free_polar - pol, free_polar,
                       out=np.zeros_like(pol), where=free_polar > 0)

    # ---- flexibility
    aligned = _align_all(coords, heavy)
    ref = aligned[0]
    rmsd = np.array([np.sqrt(((aligned[i] - ref)[heavy] ** 2).sum() / heavy.sum())
                     for i in range(n_frames)])
    mean_struct = aligned.mean(0)
    rmsf = np.sqrt((((aligned - mean_struct) ** 2).sum(-1)).mean(0))

    # ---- hydrogen bonds, per frame
    donors = _donors(coords[0], elements)
    acc_idx = np.flatnonzero(is_polar)
    counts = np.zeros(n_frames)
    pair_hits: dict[tuple[int, int], int] = {}
    for f in range(n_frames):
        fr = coords[f]
        for h, d_at in donors:
            if len(acc_idx) == 0:
                continue
            da = np.linalg.norm(fr[acc_idx] - fr[d_at], axis=1)
            cand = acc_idx[(da <= HB_DA_MAX) & (acc_idx != d_at)]
            for a in cand:
                # exclude the donor's own residue: those are not a fold signal
                if resids[a] == resids[d_at]:
                    continue
                v1 = fr[d_at] - fr[h]
                v2 = fr[a] - fr[h]
                cosang = float(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12))
                ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
                if ang >= HB_ANGLE_MIN:
                    counts[f] += 1
                    key = (int(d_at), int(a))
                    pair_hits[key] = pair_hits.get(key, 0) + 1
    occ = np.array(sorted(pair_hits.values(), reverse=True)) / n_frames if pair_hits else np.array([])

    return TrajFeatures(
        n_frames=int(n_frames), n_atoms=int(n_atoms), n_heavy=int(heavy.sum()),
        rg_mean=float(rg.mean()), rg_std=float(rg.std()),
        asphericity_mean=float(asph.mean()), asphericity_std=float(asph.std()),
        sasa_total_mean=float(tot.mean()), sasa_total_std=float(tot.std()),
        sasa_polar_mean=float(pol.mean()), sasa_polar_std=float(pol.std()),
        sasa_apolar_mean=float(apol.mean()),
        frac_sasa_polar_mean=float(frac_polar.mean()),
        polar_shielding_ratio=float(shield.mean()),
        rmsd_to_first_mean=float(rmsd.mean()), rmsd_to_first_max=float(rmsd.max()),
        rmsf_mean=float(rmsf.mean()), rmsf_max=float(rmsf.max()),
        conformational_variance=float((rmsf ** 2).mean()),
        n_donors=len(donors),
        hbond_count_mean=float(counts.mean()), hbond_count_std=float(counts.std()),
        hbond_occupancy_max=float(occ[0]) if len(occ) else 0.0,
        hbond_occupancy_mean_over_pairs=float(occ.mean()) if len(occ) else 0.0,
        n_persistent_hbonds=int((occ >= 0.5).sum()) if len(occ) else 0,
    )
