"""M2: a monomer-level Transformer over the macrocycle.

Three design points, each forced by something measured rather than chosen for
convenience:

1. **The vocabulary is fitted on train rows only** (ARCHITECTURE.md). 79 of the
   254 monomer symbols in the cohort occur exactly once, so a held-out peptide
   routinely contains a symbol the model has never seen. Those become ``<unk>``
   and the fraction is reported with every score -- it is part of the result, not
   a footnote.
2. **Rotation augmentation is applied only where it is valid.** A head-to-tail
   circle has no distinguished first monomer; a lariat does, because its tail
   hangs off one ring position. ``cycpep.helm`` decides, and 2,264 of 6,861
   structures are therefore never rotated.
3. **Evaluation averages over all rotations** for rotatable peptides, so the
   reported number does not depend on which traversal the source happened to
   write down.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import helm
from .paths import DATA_PROCESSED

PAD, UNK = 0, 1
SEG_PATTERN, SEG_RING, SEG_TAIL = 0, 1, 2


def load_sequences() -> pd.DataFrame:
    path = DATA_PROCESSED / "sequences.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing -- run scripts/06_build_sequences.py first"
        )
    df = pd.read_csv(path)
    df["tokens"] = df["tokens"].map(json.loads)
    df["in_ring"] = df["in_ring"].map(json.loads)
    return df.set_index("structure_key")


@dataclass
class Vocab:
    """Symbol -> id. ``<pad>`` is 0 and ``<unk>`` is 1 by construction."""

    stoi: dict[str, int] = field(default_factory=dict)
    patterns: dict[str, int] = field(default_factory=dict)
    min_count: int = 1

    @classmethod
    def fit(cls, token_lists, patterns, min_count: int = 1) -> "Vocab":
        from collections import Counter

        counts = Counter(t for toks in token_lists for t in toks)
        kept = sorted(s for s, c in counts.items() if c >= min_count)
        stoi = {"<pad>": PAD, "<unk>": UNK}
        for s in kept:
            stoi[s] = len(stoi)
        pat = {p: i for i, p in enumerate(sorted(set(patterns)))}
        return cls(stoi=stoi, patterns=pat, min_count=min_count)

    def __len__(self) -> int:
        return len(self.stoi)

    def encode(self, tokens) -> list[int]:
        return [self.stoi.get(t, UNK) for t in tokens]

    def unknown_fraction(self, tokens) -> float:
        if not len(tokens):
            return 0.0
        return float(sum(t not in self.stoi for t in tokens) / len(tokens))


def _ordered(row, rotation: int | None = None) -> tuple[list[str], list[int]]:
    """Flatten one peptide into (tokens, segment ids), optionally rotating the ring.

    Layout: ring monomers first (rotated when permitted), then tail monomers in
    chain order. The pattern token is prepended by the caller.
    """
    toks, ring_flags = list(row["tokens"]), list(row["in_ring"])
    ring = [t for t, r in zip(toks, ring_flags) if r]
    tail = [t for t, r in zip(toks, ring_flags) if not r]
    if rotation and bool(row["is_head_to_tail"]) and len(ring):
        k = rotation % len(ring)
        ring = ring[k:] + ring[:k]
    return ring + tail, [SEG_RING] * len(ring) + [SEG_TAIL] * len(tail)


def encode_batch(rows, vocab: Vocab, max_len: int, rotations=None):
    """-> (ids, segments, mask) as int64/bool numpy arrays of shape (n, max_len)."""
    n = len(rows)
    ids = np.zeros((n, max_len), dtype=np.int64)
    seg = np.zeros((n, max_len), dtype=np.int64)
    mask = np.zeros((n, max_len), dtype=bool)
    for i, row in enumerate(rows):
        rot = None if rotations is None else rotations[i]
        toks, segs = _ordered(row, rot)
        pat = vocab.patterns.get(row["pattern"], 0)
        seq_ids = [len(vocab) + pat] + vocab.encode(toks)   # pattern token first
        seq_seg = [SEG_PATTERN] + segs
        seq_ids, seq_seg = seq_ids[:max_len], seq_seg[:max_len]
        ids[i, : len(seq_ids)] = seq_ids
        seg[i, : len(seq_seg)] = seq_seg
        mask[i, : len(seq_ids)] = True
    return ids, seg, mask


def n_rotations(row) -> int:
    return int(len([0])) if not bool(row["is_head_to_tail"]) else int(row["ring_size"])


# --------------------------------------------------------------------------- #
# the network


def build_model(vocab: Vocab, cfg: dict):
    import torch
    from torch import nn

    class MonomerTransformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            n_tok = len(vocab) + max(1, len(vocab.patterns))
            d = cfg["d_model"]
            self.tok = nn.Embedding(n_tok, d, padding_idx=PAD)
            self.seg = nn.Embedding(3, d)
            self.pos = nn.Embedding(cfg["max_len"], d)
            enc = nn.TransformerEncoderLayer(
                d_model=d, nhead=cfg["n_heads"], dim_feedforward=cfg["d_ff"],
                dropout=cfg["dropout"], batch_first=True, norm_first=True,
                activation="gelu",
            )
            self.body = nn.TransformerEncoder(enc, num_layers=cfg["n_layers"])
            self.norm = nn.LayerNorm(d)
            self.head = nn.Sequential(
                nn.Linear(d, d), nn.GELU(), nn.Dropout(cfg["dropout"]), nn.Linear(d, 1)
            )

        def forward(self, ids, seg, mask, return_embedding: bool = False):
            pos = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
            h = self.tok(ids) + self.seg(seg) + self.pos(pos)
            h = self.body(h, src_key_padding_mask=~mask)
            h = self.norm(h)
            w = mask.unsqueeze(-1).float()
            pooled = (h * w).sum(1) / w.sum(1).clamp(min=1.0)   # masked mean
            if return_embedding:
                return pooled
            return self.head(pooled).squeeze(-1)

    return MonomerTransformer()


# --------------------------------------------------------------------------- #
# fit / predict


@dataclass
class M2Fit:
    model: object
    vocab: Vocab
    y_mean: float
    y_sd: float
    cfg: dict
    best_epoch: int
    best_val_mae: float
    epochs_run: int
    device: str
    seed: int
    n_params: int
    train_unknown_fraction: float
    model_selection: str = "val_best"
    history: list = field(default_factory=list)


def _rows(seq: pd.DataFrame, keys) -> list:
    missing = [k for k in keys if k not in seq.index]
    if missing:
        raise KeyError(f"{len(missing)} structures have no sequence, e.g. {missing[:3]}")
    return [seq.loc[k] for k in keys]


def fit_m2(
    keys_train,
    y_train,
    keys_val,
    y_val,
    seq: pd.DataFrame,
    cfg: dict,
    *,
    seed: int = 0,
    device: str | None = None,
    verbose: bool = False,
) -> M2Fit:
    """Train one M2 model. Only train rows shape the vocabulary and the scaler."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")

    rows_tr = _rows(seq, keys_train)
    rows_va = _rows(seq, keys_val) if len(keys_val) else []

    vocab = Vocab.fit([r["tokens"] for r in rows_tr],
                      [r["pattern"] for r in rows_tr],
                      min_count=int(cfg.get("min_symbol_count", 1)))

    y_train = np.asarray(y_train, dtype=np.float32)
    mu = float(y_train.mean()) if cfg.get("standardise_target", True) else 0.0
    sd = float(y_train.std()) if cfg.get("standardise_target", True) else 1.0
    sd = sd if sd > 1e-8 else 1.0

    model = build_model(vocab, cfg).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])
    lossfn = nn.L1Loss() if cfg.get("loss", "l1") == "l1" else nn.MSELoss()

    yt = torch.tensor((y_train - mu) / sd, device=dev)
    if len(rows_va):
        iv, sv, mv = encode_batch(rows_va, vocab, cfg["max_len"])
        Xv = (torch.tensor(iv, device=dev), torch.tensor(sv, device=dev),
              torch.tensor(mv, device=dev))
        yv = np.asarray(y_val, dtype=np.float32)

    rng = np.random.default_rng(seed)
    n = len(rows_tr)
    best = {"mae": np.inf, "epoch": -1, "state": None}
    history = []
    epochs_trained = 0
    for epoch in range(cfg["epochs"]):
        model.train()
        order = rng.permutation(n)
        # one fresh rotation per peptide per epoch; invalid rotations are no-ops
        rots = rng.integers(0, 64, size=n) if cfg.get("rotation_augmentation", True) \
            else None
        for s in range(0, n, cfg["batch_size"]):
            b = order[s: s + cfg["batch_size"]]
            ids, seg, mask = encode_batch(
                [rows_tr[i] for i in b], vocab, cfg["max_len"],
                rotations=None if rots is None else [rots[i] for i in b])
            opt.zero_grad()
            pred = model(torch.tensor(ids, device=dev), torch.tensor(seg, device=dev),
                         torch.tensor(mask, device=dev))
            loss = lossfn(pred, yt[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        epochs_trained = epoch + 1

        # No validation fold (publication holdout): nothing to early-stop on and no
        # checkpoint to select, so the full a-priori budget runs and the last weights
        # are kept. Recorded as model_selection="none_no_val_fold".
        if not len(rows_va):
            continue
        model.eval()
        with torch.no_grad():
            pv = model(*Xv).cpu().numpy() * sd + mu
        mae = float(np.mean(np.abs(pv - yv)))
        history.append({"epoch": epoch, "val_mae": mae})
        if mae < best["mae"] - 1e-6:
            best = {"mae": mae, "epoch": epoch,
                    "state": {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}}
        if verbose and epoch % 20 == 0:
            print(f"    epoch {epoch:3d} val MAE {mae:.4f} (best {best['mae']:.4f})")
        if epoch - best["epoch"] >= cfg["patience"]:
            break

    if best["state"] is not None:
        model.load_state_dict(best["state"])

    unk = float(np.mean([vocab.unknown_fraction(r["tokens"]) for r in rows_tr]))
    return M2Fit(
        model=model, vocab=vocab, y_mean=mu, y_sd=sd, cfg=dict(cfg),
        best_epoch=int(best["epoch"]),
        best_val_mae=float(best["mae"]) if len(rows_va) else float("nan"),
        epochs_run=epochs_trained, device=dev, seed=seed, n_params=int(n_params),
        train_unknown_fraction=unk,
        model_selection="val_best" if len(rows_va) else "none_no_val_fold",
        history=history,
    )


def predict_m2(fit: M2Fit, keys, seq: pd.DataFrame, *, average_rotations=True):
    """Predict. For rotatable peptides, average over every ring rotation.

    Returns (predictions, diagnostics). The diagnostics carry the fraction of
    monomers that were out of vocabulary and, for rotatable peptides, how much the
    prediction moves between rotations -- a direct read on whether the model
    learned the symmetry the augmentation was meant to teach.
    """
    import torch

    rows = _rows(seq, keys)
    fit.model.eval()
    dev = fit.device
    preds = np.zeros(len(rows))
    spread = np.full(len(rows), np.nan)

    for i, row in enumerate(rows):
        k = int(row["ring_size"]) if (average_rotations and row["is_head_to_tail"]) else 1
        ids, seg, mask = encode_batch([row] * k, fit.vocab, fit.cfg["max_len"],
                                      rotations=list(range(k)))
        with torch.no_grad():
            p = fit.model(torch.tensor(ids, device=dev), torch.tensor(seg, device=dev),
                          torch.tensor(mask, device=dev)).cpu().numpy()
        p = p * fit.y_sd + fit.y_mean
        preds[i] = float(p.mean())
        if k > 1:
            spread[i] = float(p.max() - p.min())

    diag = {
        "mean_unknown_fraction": float(
            np.mean([fit.vocab.unknown_fraction(r["tokens"]) for r in rows])),
        "frac_rows_with_any_unknown": float(
            np.mean([fit.vocab.unknown_fraction(r["tokens"]) > 0 for r in rows])),
        "n_rotatable": int(sum(bool(r["is_head_to_tail"]) for r in rows)),
        "median_rotation_spread": float(np.nanmedian(spread))
        if np.isfinite(spread).any() else None,
        "max_rotation_spread": float(np.nanmax(spread))
        if np.isfinite(spread).any() else None,
    }
    return preds, diag


def embed_m2(fit: M2Fit, keys, seq: pd.DataFrame) -> np.ndarray:
    """Peptide embeddings for M5 late fusion.

    Uses the canonical rotation, not the rotation average: an embedding has to be
    a single vector per peptide, and averaging embeddings over rotations would mix
    representations the model never pooled itself.
    """
    import torch

    rows = _rows(seq, keys)
    fit.model.eval()
    out = []
    for s in range(0, len(rows), 128):
        chunk = rows[s: s + 128]
        ids, seg, mask = encode_batch(chunk, fit.vocab, fit.cfg["max_len"])
        with torch.no_grad():
            e = fit.model(torch.tensor(ids, device=fit.device),
                          torch.tensor(seg, device=fit.device),
                          torch.tensor(mask, device=fit.device),
                          return_embedding=True).cpu().numpy()
        out.append(e)
    return np.concatenate(out)
