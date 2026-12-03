"""M3: a directed message-passing network (D-MPNN) over the molecular graph.

**Provenance, stated plainly:** this is the Chemprop *architecture*
(Yang et al., J. Chem. Inf. Model. 2019 -- messages on directed bonds, atom
readout, feed-forward head), implemented here in ~200 lines of PyTorch. It is
**not** the `chemprop` package: that is not installed, and installing it needs a
download the project has not approved. Where the published implementation differs
in detail -- its feature set, its scaling, its hyperparameters -- results here are
not interchangeable with published Chemprop numbers, and the report says so.

ARCHITECTURE.md asks for "stereochemical graph features", which matters more here
than in most datasets: the cohort's 6,861 structures collapse to 3,214
connectivity skeletons, so without stereo descriptors a quarter of the chemistry
is invisible to the model. Atom chiral tags and bond stereo are therefore part of
the featuriser, and ``include_stereo=False`` exists so the ablation can be run
rather than assumed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import os
import numpy as np

# Element list covers the cohort; anything else lands in the final "other" slot.
ELEMENTS = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B", "Si", "Se"]
DEGREES = [0, 1, 2, 3, 4, 5]
CHARGES = [-2, -1, 0, 1, 2]
NUM_HS = [0, 1, 2, 3, 4]
HYBRIDISATIONS = ["SP", "SP2", "SP3", "SP3D", "SP3D2", "UNSPECIFIED"]
BOND_TYPES = ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"]

# Atom stereo is encoded as the CIP label, not as RDKit's chiral tag.
#
# ``GetChiralTag()`` returns CW/CCW *relative to the order the neighbours happen
# to be listed in*, so renumbering the atoms of one molecule flips it while the
# stereochemistry is unchanged. Using it as a feature makes the model's input
# depend on how the SMILES was written; tests/test_dmpnn.py caught exactly that.
# ``_CIPCode`` (R/S) is a property of the molecule.
CIP_CODES = ["R", "S", "r", "s"]
# Bonds get the same treatment. RDKit reports double-bond stereo as
# STEREOCIS/STEREOTRANS, which is defined against a pair of reference atoms and
# therefore moves with the numbering; AssignCIPLabels writes an order-independent
# "E"/"Z" onto the bond, which is what is used here.
BOND_STEREO = ["E", "Z"]


def _onehot(value, choices) -> list[float]:
    """One-hot with an explicit overflow slot, so an unseen value is marked, not
    silently folded into the first category."""
    v = [0.0] * (len(choices) + 1)
    v[choices.index(value) if value in choices else len(choices)] = 1.0
    return v


def atom_features(atom, include_stereo: bool = True) -> list[float]:
    f = (
        _onehot(atom.GetSymbol(), ELEMENTS)
        + _onehot(atom.GetTotalDegree(), DEGREES)
        + _onehot(atom.GetFormalCharge(), CHARGES)
        + _onehot(atom.GetTotalNumHs(), NUM_HS)
        + _onehot(str(atom.GetHybridization()), HYBRIDISATIONS)
        + [float(atom.GetIsAromatic()), float(atom.IsInRing()),
           atom.GetMass() * 0.01]
    )
    if include_stereo:
        cip = atom.GetPropsAsDict().get("_CIPCode", None)
        f += _onehot(cip, CIP_CODES)
        # a stereocentre whose configuration the source never specified is a
        # third state, distinct from "R" and from "not a stereocentre"
        f += [float(atom.HasProp("_ChiralityPossible"))]
    return f


def bond_features(bond, include_stereo: bool = True) -> list[float]:
    f = (
        _onehot(str(bond.GetBondType()), BOND_TYPES)
        + [float(bond.GetIsConjugated()), float(bond.IsInRing())]
    )
    if include_stereo:
        cip = bond.GetPropsAsDict().get("_CIPCode", None)
        f += _onehot(cip, BOND_STEREO)
        # "stereo exists here but is unspecified" is its own state
        f += [float(str(bond.GetStereo()) != "STEREONONE")]
    return f


def prepare_mol(smiles: str):
    """Parse and assign order-independent stereo descriptors (CIP, E/Z)."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse: {smiles[:60]}")
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    try:
        Chem.AssignCIPLabels(mol)
    except Exception:          # older RDKit: AssignStereochemistry already set _CIPCode
        pass
    return mol


def feature_sizes(include_stereo: bool = True) -> tuple[int, int]:
    m = prepare_mol("C[C@H](N)C(=O)O")
    return (len(atom_features(m.GetAtomWithIdx(1), include_stereo)),
            len(bond_features(m.GetBondWithIdx(0), include_stereo)))


@dataclass
class MolGraph:
    """One molecule as directed bonds. ``rev[i]`` is the index of bond i reversed."""

    atoms: np.ndarray          # (n_atoms, f_atom)
    bonds: np.ndarray          # (n_bonds*2, f_bond)
    bond_src: np.ndarray       # (n_bonds*2,) origin atom of each directed bond
    bond_dst: np.ndarray       # (n_bonds*2,) target atom
    rev: np.ndarray            # (n_bonds*2,)

    @property
    def n_atoms(self) -> int:
        return len(self.atoms)


def featurise(smiles: str, include_stereo: bool = True) -> MolGraph:
    from rdkit import Chem

    mol = prepare_mol(smiles)
    af = np.array([atom_features(a, include_stereo) for a in mol.GetAtoms()],
                  dtype=np.float32)
    src, dst, bf = [], [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        f = bond_features(b, include_stereo)
        src += [i, j]
        dst += [j, i]
        bf += [f, f]
    if not bf:                                    # single-atom molecule
        n_bond_f = len(bond_features(
            Chem.MolFromSmiles("CC").GetBondWithIdx(0), include_stereo))
        return MolGraph(af, np.zeros((0, n_bond_f), np.float32),
                        np.zeros(0, np.int64), np.zeros(0, np.int64),
                        np.zeros(0, np.int64))
    rev = np.arange(len(src), dtype=np.int64) ^ 1   # pairs are adjacent: 0<->1, 2<->3
    return MolGraph(af, np.array(bf, np.float32), np.array(src, np.int64),
                    np.array(dst, np.int64), rev)


@dataclass
class GraphBatch:
    atoms: np.ndarray
    bonds: np.ndarray
    bond_src: np.ndarray
    bond_dst: np.ndarray
    rev: np.ndarray
    atom_batch: np.ndarray     # (n_atoms,) which molecule each atom belongs to
    n_mols: int


def collate(graphs: list[MolGraph]) -> GraphBatch:
    atoms, bonds, src, dst, rev, who = [], [], [], [], [], []
    a_off = b_off = 0
    for k, g in enumerate(graphs):
        atoms.append(g.atoms)
        bonds.append(g.bonds)
        src.append(g.bond_src + a_off)
        dst.append(g.bond_dst + a_off)
        rev.append(g.rev + b_off)
        who.append(np.full(g.n_atoms, k, dtype=np.int64))
        a_off += g.n_atoms
        b_off += len(g.bonds)
    return GraphBatch(
        np.concatenate(atoms), np.concatenate(bonds) if b_off else
        np.zeros((0, graphs[0].bonds.shape[1]), np.float32),
        np.concatenate(src), np.concatenate(dst), np.concatenate(rev),
        np.concatenate(who), len(graphs),
    )


def build_dmpnn(f_atom: int, f_bond: int, cfg: dict):
    import torch
    from torch import nn

    class DMPNN(nn.Module):
        """Messages live on directed bonds; a bond never sends back along itself."""

        def __init__(self) -> None:
            super().__init__()
            h = cfg["hidden"]
            self.W_i = nn.Linear(f_atom + f_bond, h, bias=False)
            self.W_h = nn.Linear(h, h, bias=False)
            self.W_o = nn.Linear(f_atom + h, h)
            self.depth = cfg["depth"]
            self.dropout = nn.Dropout(cfg["dropout"])
            self.act = nn.ReLU()
            layers, d = [], h
            for _ in range(cfg["ffn_layers"] - 1):
                layers += [nn.Linear(d, cfg["ffn_hidden"]), nn.ReLU(),
                           nn.Dropout(cfg["dropout"])]
                d = cfg["ffn_hidden"]
            layers += [nn.Linear(d, 1)]
            self.ffn = nn.Sequential(*layers)

        def forward(self, atoms, bonds, src, dst, rev, atom_batch, n_mols,
                    return_embedding: bool = False):
            n_atoms = atoms.shape[0]
            if bonds.shape[0] == 0:
                h_atom = self.act(self.W_o(
                    torch.cat([atoms, atoms.new_zeros(n_atoms, self.W_h.out_features)],
                              dim=1)))
            else:
                h0 = self.act(self.W_i(torch.cat([atoms[src], bonds], dim=1)))
                h = h0
                for _ in range(self.depth - 1):
                    # sum of incoming messages at each atom, then remove the
                    # reverse bond's own contribution: the D-MPNN exclusion
                    agg = h.new_zeros(n_atoms, h.shape[1]).index_add_(0, dst, h)
                    m = agg[src] - h[rev]
                    h = self.dropout(self.act(h0 + self.W_h(m)))
                agg = h.new_zeros(n_atoms, h.shape[1]).index_add_(0, dst, h)
                h_atom = self.dropout(self.act(self.W_o(torch.cat([atoms, agg], dim=1))))
            # mean over atoms per molecule
            pooled = h_atom.new_zeros(n_mols, h_atom.shape[1]).index_add_(
                0, atom_batch, h_atom)
            counts = h_atom.new_zeros(n_mols).index_add_(
                0, atom_batch, h_atom.new_ones(n_atoms)).clamp(min=1.0)
            emb = pooled / counts.unsqueeze(1)
            if return_embedding:
                return emb
            return self.ffn(emb).squeeze(-1)

    return DMPNN()


@dataclass
class M3Fit:
    model: object
    y_mean: float
    y_sd: float
    cfg: dict
    best_epoch: int
    best_val_mae: float
    epochs_run: int
    device: str
    seed: int
    n_params: int
    include_stereo: bool
    model_selection: str = "val_best"
    history: list = field(default_factory=list)


def _batch_to_torch(batch: GraphBatch, dev):
    import torch

    return (torch.tensor(batch.atoms, device=dev),
            torch.tensor(batch.bonds, device=dev),
            torch.tensor(batch.bond_src, device=dev),
            torch.tensor(batch.bond_dst, device=dev),
            torch.tensor(batch.rev, device=dev),
            torch.tensor(batch.atom_batch, device=dev),
            batch.n_mols)


def fit_m3(graphs_train, y_train, graphs_val, y_val, cfg: dict, *, seed: int = 0,
           device: str | None = None, include_stereo: bool = True,
           verbose: bool = False, deterministic: bool = False) -> M3Fit:
    """Fit the D-MPNN.

    ``deterministic`` is OFF by default so that every result produced before
    2026-12-01 stays reproducible as-is.  With it off, two fits at the SAME
    seed do NOT agree.  Measured on 3 RunPod RTX 2000 Ada machines over all 20
    splits x seeds 0-2 (60 pairs, ``results/32_judge_pod/01_reproducibility.csv``):
    0/60 bit-identical, |dMAE| median 0.0147 and up to 0.3779, and a single
    prediction moved up to 4.2497 log units.  With the flag ON, the same fit run
    twice is bit-identical in 20/20 splits, max difference 0.000e+00
    (``02_determinism.csv``) -- and the same equality test separates 0/60 of the
    OFF pairs, so the test does detect a difference when one exists.

    The cause is non-deterministic CUDA kernels -- the message-passing and
    readout aggregation in ``build_dmpnn`` use ``index_add_`` (4 call sites),
    which on CUDA sums with atomics in run-dependent order.  The test confirms
    the category of cause, not that one op: it shows determinism fixes it, not
    that index_add_ alone broke it.

    An earlier version of this docstring quoted 0.0097 / 0.1993 / 4.57 from a
    run that had used the wrong interpreter (miniforge, rdkit 2025.03.5 /
    numpy 2.3.4) instead of ``.venv``.  Those numbers are retracted; the ones
    above come from an environment verified identical on all three machines.
    Turning this on made a repeat fit bit-identical (max diff 0.000e+00) while
    the same test with it off differed by 0.332, so the control had power.
    """
    import torch
    from torch import nn

    if deterministic:
        # cuBLAS needs this set before its first handle is created; doing it
        # here is too late if torch has already run a matmul, so callers that
        # want determinism should also export it in the environment.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")

    y_train = np.asarray(y_train, dtype=np.float32)
    mu = float(y_train.mean()) if cfg.get("standardise_target", True) else 0.0
    sd = float(y_train.std()) if cfg.get("standardise_target", True) else 1.0
    sd = sd if sd > 1e-8 else 1.0

    f_atom = graphs_train[0].atoms.shape[1]
    f_bond = graphs_train[0].bonds.shape[1]
    model = build_dmpnn(f_atom, f_bond, cfg).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])
    lossfn = nn.L1Loss() if cfg.get("loss", "l1") == "l1" else nn.MSELoss()
    yt = torch.tensor((y_train - mu) / sd, device=dev)

    val_batches = []
    if len(graphs_val):
        bs = cfg["batch_size"]
        for s in range(0, len(graphs_val), bs):
            val_batches.append(_batch_to_torch(collate(graphs_val[s: s + bs]), dev))
        yv = np.asarray(y_val, dtype=np.float32)

    rng = np.random.default_rng(seed)
    n = len(graphs_train)
    best = {"mae": np.inf, "epoch": -1, "state": None}
    history = []
    epochs_trained = 0
    for epoch in range(cfg["epochs"]):
        model.train()
        order = rng.permutation(n)
        for s in range(0, n, cfg["batch_size"]):
            b = order[s: s + cfg["batch_size"]]
            batch = _batch_to_torch(collate([graphs_train[i] for i in b]), dev)
            opt.zero_grad()
            loss = lossfn(model(*batch), yt[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        epochs_trained = epoch + 1

        # Publication-holdout splits have no validation fold at all: train is every
        # other publication, test is the held-out one. There is then nothing to stop
        # early on and nothing to select a checkpoint with, so the fit runs the full
        # a-priori epoch budget and keeps the last weights. That is recorded as
        # model_selection="none_no_val_fold" rather than left to look like a
        # zero-epoch run.
        if not val_batches:
            continue
        model.eval()
        with torch.no_grad():
            pv = np.concatenate([model(*vb).cpu().numpy() for vb in val_batches])
        pv = pv * sd + mu
        mae = float(np.mean(np.abs(pv - yv)))
        history.append({"epoch": epoch, "val_mae": mae})
        if mae < best["mae"] - 1e-6:
            best = {"mae": mae, "epoch": epoch,
                    "state": {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}}
        if verbose and epoch % 10 == 0:
            print(f"    epoch {epoch:3d} val MAE {mae:.4f} (best {best['mae']:.4f})")
        if epoch - best["epoch"] >= cfg["patience"]:
            break

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    return M3Fit(model=model, y_mean=mu, y_sd=sd, cfg=dict(cfg),
                 best_epoch=int(best["epoch"]),
                 best_val_mae=float(best["mae"]) if val_batches else float("nan"),
                 epochs_run=epochs_trained, device=dev, seed=seed,
                 n_params=int(n_params), include_stereo=include_stereo,
                 model_selection="val_best" if val_batches else "none_no_val_fold",
                 history=history)


def predict_m3(fit: M3Fit, graphs) -> np.ndarray:
    import torch

    fit.model.eval()
    out, bs = [], fit.cfg["batch_size"]
    with torch.no_grad():
        for s in range(0, len(graphs), bs):
            batch = _batch_to_torch(collate(graphs[s: s + bs]), fit.device)
            out.append(fit.model(*batch).cpu().numpy())
    return np.concatenate(out) * fit.y_sd + fit.y_mean


def embed_m3(fit: M3Fit, graphs) -> np.ndarray:
    """Molecule embeddings (the layer the FFN head reads), for M5 late fusion."""
    import torch

    fit.model.eval()
    out, bs = [], fit.cfg["batch_size"]
    with torch.no_grad():
        for s in range(0, len(graphs), bs):
            batch = _batch_to_torch(collate(graphs[s: s + bs]), fit.device)
            out.append(fit.model(*batch, return_embedding=True).cpu().numpy())
    return np.concatenate(out)
