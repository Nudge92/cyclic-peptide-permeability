"""Monomer-Transformer (M2) tests.

M2 has two places where a mistake would not show up in the loss curve: the
vocabulary must be fitted on training rows only, and a ring rotation is valid only
for a head-to-tail circle. Both are checked here on hand-built sequences, plus the
tiny-batch smoke test that TASKS.md gate 3 asks for.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cycpep import monomer_lm as mlm

torch = pytest.importorskip("torch")

CFG = {"d_model": 32, "n_heads": 2, "n_layers": 1, "d_ff": 64, "dropout": 0.0,
       "max_len": 10, "batch_size": 4, "epochs": 2, "patience": 5, "lr": 1e-3,
       "weight_decay": 0.0, "loss": "l1", "standardise_target": True,
       "rotation_augmentation": True}


def _seq() -> pd.DataFrame:
    """Four peptides: two circles, one lariat, one carrying a test-only symbol."""
    rows = [
        {"structure_key": "circle_a", "tokens": ["A", "B", "C"],
         "in_ring": [True, True, True], "pattern": "Circle",
         "is_head_to_tail": True, "ring_size": 3},
        {"structure_key": "circle_b", "tokens": ["B", "C", "A"],
         "in_ring": [True, True, True], "pattern": "Circle",
         "is_head_to_tail": True, "ring_size": 3},
        {"structure_key": "lariat", "tokens": ["A", "B", "T"],
         "in_ring": [True, True, False], "pattern": "Lariat",
         "is_head_to_tail": False, "ring_size": 2},
        {"structure_key": "test_only", "tokens": ["A", "Z", "Z"],
         "in_ring": [True, True, True], "pattern": "Circle",
         "is_head_to_tail": True, "ring_size": 3},
    ]
    return pd.DataFrame(rows).set_index("structure_key")


def test_vocabulary_is_fitted_on_training_rows_only():
    seq = _seq()
    train = ["circle_a", "circle_b", "lariat"]
    vocab = mlm.Vocab.fit([list(seq.loc[k, "tokens"]) for k in train],
                          [seq.loc[k, "pattern"] for k in train])
    assert "Z" not in vocab.stoi, "a symbol only in the held-out row leaked in"
    assert vocab.encode(["Z"]) == [mlm.UNK]
    assert vocab.unknown_fraction(["A", "Z", "Z"]) == pytest.approx(2 / 3)
    assert vocab.unknown_fraction([]) == 0.0


def test_min_count_drops_rare_symbols_into_unk():
    toks = [["A", "A"], ["A", "B"]]
    v2 = mlm.Vocab.fit(toks, ["Circle"], min_count=2)
    assert "A" in v2.stoi and "B" not in v2.stoi
    v1 = mlm.Vocab.fit(toks, ["Circle"], min_count=1)
    assert "B" in v1.stoi


def test_layout_is_pattern_then_ring_then_tail_with_a_mask():
    seq = _seq()
    vocab = mlm.Vocab.fit([["A", "B", "T"]], ["Lariat"])
    ids, seg, mask = mlm.encode_batch([seq.loc["lariat"]], vocab, CFG["max_len"])
    assert seg[0, 0] == mlm.SEG_PATTERN
    assert list(seg[0, 1:4]) == [mlm.SEG_RING, mlm.SEG_RING, mlm.SEG_TAIL]
    assert mask[0, :4].all() and not mask[0, 4:].any()
    assert (ids[0, 4:] == mlm.PAD).all()
    assert ids[0, 0] >= len(vocab), "the pattern token must live above the symbols"


def test_rotation_permutes_the_ring_and_leaves_the_tail_alone():
    seq = _seq()
    vocab = mlm.Vocab.fit([["A", "B", "C"]], ["Circle"])
    a, _, _ = mlm.encode_batch([seq.loc["circle_a"]], vocab, CFG["max_len"],
                               rotations=[0])
    b, _, _ = mlm.encode_batch([seq.loc["circle_a"]], vocab, CFG["max_len"],
                               rotations=[1])
    assert not np.array_equal(a, b), "rotation 1 did nothing"
    assert sorted(a[0][a[0] != mlm.PAD]) == sorted(b[0][b[0] != mlm.PAD])


def test_a_lariat_is_never_rotated():
    """The tail anchors the ring, so a rotation would change the molecule."""
    seq = _seq()
    vocab = mlm.Vocab.fit([["A", "B", "T"]], ["Lariat"])
    out = [mlm.encode_batch([seq.loc["lariat"]], vocab, CFG["max_len"],
                            rotations=[k])[0] for k in range(4)]
    for other in out[1:]:
        assert np.array_equal(out[0], other), "a lariat was rotated"
    assert mlm.n_rotations(seq.loc["lariat"]) == 1
    assert mlm.n_rotations(seq.loc["circle_a"]) == 3


def test_truncation_keeps_the_pattern_token():
    seq = _seq()
    vocab = mlm.Vocab.fit([["A", "B", "C"]], ["Circle"])
    ids, seg, mask = mlm.encode_batch([seq.loc["circle_a"]], vocab, max_len=2)
    assert ids.shape == (1, 2) and mask.all()
    assert seg[0, 0] == mlm.SEG_PATTERN


def _tiny_fit(seed=0, n=48):
    """A target that composition decides, not length.

    An earlier version made y a linear function of ring size, which the model
    matched at epoch 0 -- so "the loss went down" could not be tested at all. Here
    each monomer carries its own weight, so the model has to learn the symbols.
    """
    rng = np.random.default_rng(seed)
    weights = {"A": 0.0, "B": 0.9, "C": -0.7, "D": 1.6}
    keys, rows, y = [], [], []
    for i in range(n):
        size = 3 + i % 4
        toks = list(rng.choice(list(weights), size=size))
        rows.append({"structure_key": f"p{i}", "tokens": toks,
                     "in_ring": [True] * size, "pattern": "Circle",
                     "is_head_to_tail": True, "ring_size": size})
        keys.append(f"p{i}")
        y.append(-7.0 + sum(weights[t] for t in toks) + rng.normal(0, 0.02))
    seq = pd.DataFrame(rows).set_index("structure_key")
    y = np.asarray(y)
    cut = int(n * 0.75)
    cfg = dict(CFG, epochs=120, patience=120, batch_size=8)
    fit = mlm.fit_m2(keys[:cut], y[:cut], keys[cut:], y[cut:], seq, cfg,
                     seed=seed, device="cpu")
    return fit, seq, keys, y, cut


def test_training_beats_a_constant_predictor_on_a_tiny_set():
    """Positive control: the only claim worth asserting is "better than nothing".

    Comparing the last epoch with the first is not enough -- on an easy target the
    first epoch is already near-optimal, which is how the earlier version of this
    test passed for the wrong reason.
    """
    fit, _, keys, y, cut = _tiny_fit()
    assert fit.history, "no validation history"
    assert fit.model_selection == "val_best"
    constant = float(np.median(y[:cut]))
    baseline = float(np.mean(np.abs(y[cut:] - constant)))
    assert fit.best_val_mae < 0.6 * baseline, \
        f"val MAE {fit.best_val_mae:.3f} vs constant baseline {baseline:.3f}"
    assert fit.best_val_mae <= fit.history[0]["val_mae"]


def test_prediction_averages_rotations_and_reports_the_spread():
    fit, seq, keys, _, cut = _tiny_fit()
    held = keys[cut:]
    p_avg, diag = mlm.predict_m2(fit, held, seq, average_rotations=True)
    p_one, _ = mlm.predict_m2(fit, held, seq, average_rotations=False)
    assert p_avg.shape == p_one.shape == (len(held),)
    assert np.isfinite(p_avg).all()
    assert diag["n_rotatable"] == len(held)
    assert diag["median_rotation_spread"] is not None
    assert diag["mean_unknown_fraction"] == 0.0
    # averaging must actually do something different from taking one rotation
    assert not np.allclose(p_avg, p_one), "the rotation average collapsed"


def test_unknown_symbols_are_reported_not_hidden():
    fit, seq, keys, _, _ = _tiny_fit()
    extra = pd.DataFrame([{"structure_key": "weird", "tokens": ["Q", "Q", "Q"],
                           "in_ring": [True] * 3, "pattern": "Circle",
                           "is_head_to_tail": True, "ring_size": 3}]
                         ).set_index("structure_key")
    both = pd.concat([seq, extra])
    _, diag = mlm.predict_m2(fit, ["weird"], both)
    assert diag["mean_unknown_fraction"] == 1.0
    assert diag["frac_rows_with_any_unknown"] == 1.0


def test_a_missing_sequence_raises_instead_of_predicting():
    fit, seq, _, _, _ = _tiny_fit()
    with pytest.raises(KeyError, match="no sequence"):
        mlm.predict_m2(fit, ["not_a_key"], seq)
