"""Fingerprints, exact Tanimoto matrices and Taylor-Butina clustering.

The whole 6.9k x 6.9k Tanimoto matrix is ~188 MB in float32, so it is computed
exactly by one matrix product instead of being approximated or sampled. That
matters because the split diagnostics (max train->test similarity) are the numbers
that decide whether a reported score means anything on this dataset.
"""
from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator


def morgan_generator(radius: int = 2, n_bits: int = 2048, use_chirality: bool = True):
    return rdFingerprintGenerator.GetMorganGenerator(
        radius=radius, fpSize=n_bits, includeChirality=use_chirality
    )


def fingerprint_matrix(
    smiles: list[str], radius: int = 2, n_bits: int = 2048, use_chirality: bool = True
) -> np.ndarray:
    """(n, n_bits) uint8 matrix of binary Morgan bits."""
    gen = morgan_generator(radius, n_bits, use_chirality)
    out = np.zeros((len(smiles), n_bits), dtype=np.uint8)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"row {i}: unparseable SMILES in cohort: {smi[:60]}")
        fp = gen.GetFingerprintAsNumPy(mol)
        out[i] = fp.astype(np.uint8)
    return out


def tanimoto_matrix(bits: np.ndarray, block: int = 1024) -> np.ndarray:
    """Exact pairwise Tanimoto similarity, float32, blocked to bound memory."""
    x = bits.astype(np.float32)
    pop = x.sum(axis=1)
    n = x.shape[0]
    sim = np.empty((n, n), dtype=np.float32)
    for s in range(0, n, block):
        e = min(s + block, n)
        inter = x[s:e] @ x.T
        union = pop[s:e, None] + pop[None, :] - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            sim[s:e] = np.where(union > 0, inter / union, 0.0)
    np.fill_diagonal(sim, 1.0)
    return sim


def tanimoto_cross(bits_a: np.ndarray, bits_b: np.ndarray) -> np.ndarray:
    a = bits_a.astype(np.float32)
    b = bits_b.astype(np.float32)
    inter = a @ b.T
    union = a.sum(axis=1)[:, None] + b.sum(axis=1)[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, inter / union, 0.0).astype(np.float32)


def taylor_butina(sim: np.ndarray, cutoff_distance: float = 0.4) -> np.ndarray:
    """Taylor-Butina clustering from a similarity matrix.

    ``cutoff_distance`` 0.4 means molecules within Tanimoto similarity >= 0.6 of a
    cluster leader join that cluster. Leaders are chosen by descending neighbour
    count, which is the standard (deterministic) Butina ordering; ties are broken by
    index so the result does not depend on dict or set iteration order.

    Returns an int array of cluster labels, 0-based, ordered by cluster size.
    """
    thresh = 1.0 - cutoff_distance
    neighbour = sim >= thresh
    counts = neighbour.sum(axis=1)
    order = np.lexsort((np.arange(len(counts)), -counts))
    labels = np.full(sim.shape[0], -1, dtype=np.int64)
    cid = 0
    for leader in order:
        if labels[leader] != -1:
            continue
        members = np.where(neighbour[leader] & (labels == -1))[0]
        labels[members] = cid
        cid += 1
    assert (labels >= 0).all()
    # relabel largest cluster first for stable reporting
    sizes = np.bincount(labels)
    remap = {old: new for new, old in enumerate(np.argsort(-sizes, kind="stable"))}
    return np.array([remap[v] for v in labels], dtype=np.int64)


def near_duplicate_components(sim: np.ndarray, threshold: float = 0.9) -> np.ndarray:
    """Connected components of the graph "Tanimoto >= threshold".

    Unlike Butina, this gives a *guarantee*: if whole components are assigned to
    one side of a split, no test molecule can have a train neighbour at or above
    ``threshold``. Butina clusters are leader-centred spheres, so two molecules in
    different Butina clusters can still be near-identical -- measured on this
    dataset, 34% of a Butina test fold still had a >=0.9 train neighbour.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    adj = csr_matrix(sim >= threshold)
    n_comp, labels = connected_components(adj, directed=False)
    sizes = np.bincount(labels, minlength=n_comp)
    remap = {old: new for new, old in enumerate(np.argsort(-sizes, kind="stable"))}
    return np.array([remap[v] for v in labels], dtype=np.int64)


def nearest_neighbour_similarity(sim: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """For each row index, the maximum similarity to any column index."""
    if len(rows) == 0 or len(cols) == 0:
        return np.array([], dtype=np.float32)
    return sim[np.ix_(rows, cols)].max(axis=1)
