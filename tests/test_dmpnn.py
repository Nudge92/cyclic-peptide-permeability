"""D-MPNN correctness tests.

The ones that matter are invariances: a graph network that quietly depends on atom
ordering or on batch composition will still train and still produce plausible
numbers, so these are checked numerically rather than assumed.
"""
from __future__ import annotations

import numpy as np
import pytest

from cycpep import dmpnn

torch = pytest.importorskip("torch")
Chem = pytest.importorskip("rdkit.Chem")

SMI = "CC(=O)N[C@@H](CC1=CC=CC=C1)C(=O)N[C@H](C)C(=O)O"
CFG = {"hidden": 64, "depth": 3, "dropout": 0.0, "ffn_layers": 2, "ffn_hidden": 64,
       "batch_size": 8, "epochs": 2, "patience": 5, "lr": 1e-3,
       "weight_decay": 0.0, "loss": "l1", "standardise_target": True}


def _model(include_stereo=True, seed=0):
    torch.manual_seed(seed)
    fa, fb = dmpnn.feature_sizes(include_stereo)
    return dmpnn.build_dmpnn(fa, fb, CFG).eval()


def _predict(model, graphs):
    batch = dmpnn.collate(graphs)
    with torch.no_grad():
        return model(torch.tensor(batch.atoms), torch.tensor(batch.bonds),
                     torch.tensor(batch.bond_src), torch.tensor(batch.bond_dst),
                     torch.tensor(batch.rev), torch.tensor(batch.atom_batch),
                     batch.n_mols).numpy()


def test_reverse_bond_index_is_an_involution():
    g = dmpnn.featurise(SMI)
    assert np.array_equal(g.rev[g.rev], np.arange(len(g.rev)))
    assert np.array_equal(g.bond_src[g.rev], g.bond_dst)
    assert np.array_equal(g.bond_dst[g.rev], g.bond_src)


def test_the_reverse_bond_is_exactly_what_the_exclusion_removes():
    """agg[src[i]] sums bonds with dst == src[i]; rev[i] is one of them."""
    g = dmpnn.featurise(SMI)
    assert np.array_equal(g.bond_dst[g.rev], g.bond_src), (
        "the subtracted term must be an incoming bond at the message's origin"
    )
    assert len(g.bonds) == 2 * Chem.MolFromSmiles(SMI).GetNumBonds()


def test_prediction_is_invariant_to_atom_numbering():
    mol = Chem.MolFromSmiles(SMI)
    order = [int(i) for i in np.random.default_rng(0).permutation(mol.GetNumAtoms())]
    renumbered = Chem.MolToSmiles(Chem.RenumberAtoms(mol, order), canonical=False)
    m = _model()
    a = _predict(m, [dmpnn.featurise(SMI)])
    b = _predict(m, [dmpnn.featurise(renumbered)])
    assert np.allclose(a, b, atol=1e-4), f"atom order changed the output: {a} vs {b}"


def test_numbering_invariance_holds_across_real_cohort_molecules():
    """The single-molecule check above is not enough: run it on real peptides.

    These carry many stereocentres each, which is where an order-dependent
    descriptor would show up.
    """
    import pandas as pd

    from cycpep.paths import COHORT_CSV

    if not COHORT_CSV.exists():
        pytest.skip("cohort not built")
    smis = pd.read_csv(COHORT_CSV, usecols=["canonical_smiles"]).canonical_smiles
    rng = np.random.default_rng(1)
    pick = smis.iloc[rng.choice(len(smis), size=15, replace=False)]
    m = _model()
    for smi in pick:
        mol = Chem.MolFromSmiles(smi)
        order = [int(i) for i in rng.permutation(mol.GetNumAtoms())]
        other = Chem.MolToSmiles(Chem.RenumberAtoms(mol, order), canonical=False)
        a = _predict(m, [dmpnn.featurise(smi)])[0]
        b = _predict(m, [dmpnn.featurise(other)])[0]
        assert abs(a - b) < 1e-3, f"numbering changed the output by {abs(a-b):.2e}"


def test_prediction_is_invariant_to_batch_composition():
    others = ["CCO", "c1ccccc1", "CC(N)C(=O)O"]
    m = _model()
    alone = _predict(m, [dmpnn.featurise(SMI)])[0]
    graphs = [dmpnn.featurise(s) for s in others[:2]] + [dmpnn.featurise(SMI)] \
        + [dmpnn.featurise(others[2])]
    in_batch = _predict(m, graphs)[2]
    assert abs(alone - in_batch) < 1e-4, "pooling leaks between molecules in a batch"


def test_stereo_features_distinguish_stereoisomers():
    r = dmpnn.featurise("C[C@H](N)C(=O)O", include_stereo=True)
    s = dmpnn.featurise("C[C@@H](N)C(=O)O", include_stereo=True)
    assert not np.array_equal(r.atoms, s.atoms), "chirality is invisible to the model"


def test_without_stereo_the_enantiomers_become_identical():
    """The ablation has to be a real ablation."""
    r = dmpnn.featurise("C[C@H](N)C(=O)O", include_stereo=False)
    s = dmpnn.featurise("C[C@@H](N)C(=O)O", include_stereo=False)
    assert np.array_equal(r.atoms, s.atoms)
    assert np.array_equal(r.bonds, s.bonds)


def test_double_bond_stereo_is_captured():
    e = dmpnn.featurise("C/C=C/C", include_stereo=True)
    z = dmpnn.featurise(r"C/C=C\C", include_stereo=True)
    assert not np.array_equal(e.bonds, z.bonds)


def test_unparsable_smiles_raises():
    with pytest.raises(ValueError):
        dmpnn.featurise("not-a-molecule")


def test_overflow_slot_marks_unseen_values():
    v = dmpnn._onehot("Xx", dmpnn.ELEMENTS)
    assert v[-1] == 1.0 and sum(v) == 1.0


def test_training_reduces_the_loss_on_a_tiny_set():
    rng = np.random.default_rng(0)
    smis = ["CCO", "CCCO", "CCCCO", "c1ccccc1", "c1ccccc1C", "CC(=O)O",
            "CCN", "CCCN", "CC(C)C", "CCCCCC"] * 4
    graphs = [dmpnn.featurise(s) for s in smis]
    y = np.array([Chem.MolFromSmiles(s).GetNumAtoms() * 0.3 - 7 for s in smis])
    y = y + rng.normal(0, 0.05, len(y))
    cfg = dict(CFG, epochs=40, patience=40)
    fit = dmpnn.fit_m3(graphs[:30], y[:30], graphs[30:], y[30:], cfg, seed=0,
                       device="cpu")
    assert fit.history, "no validation history recorded"
    assert fit.history[-1]["val_mae"] < fit.history[0]["val_mae"], "not learning"
    p = dmpnn.predict_m3(fit, graphs[30:])
    assert p.shape == (10,) and np.isfinite(p).all()


def test_no_validation_fold_trains_the_full_budget_and_says_so():
    """Publication-holdout splits have no validation fold.

    The fit must then run the whole a-priori epoch budget and admit that no model
    selection happened. The earlier version reported ``epochs_run=0`` here, which
    read as "this model never trained" in the results tables, and
    ``best_val_mae=inf``, which is not a measurement.
    """
    smis = ["CCO", "CCCO", "CCCCO", "c1ccccc1", "c1ccccc1C", "CC(=O)O"] * 3
    graphs = [dmpnn.featurise(s) for s in smis]
    y = np.linspace(-7, -5, len(smis))
    cfg = dict(CFG, epochs=3, patience=2)

    fit = dmpnn.fit_m3(graphs, y, [], [], cfg, seed=0, device="cpu")
    assert fit.epochs_run == 3, "the full budget must be reported as trained"
    assert fit.model_selection == "none_no_val_fold"
    assert np.isnan(fit.best_val_mae), "there is no validation MAE to report"
    assert fit.history == []
    p = dmpnn.predict_m3(fit, graphs)
    assert np.isfinite(p).all() and p.std() > 0, "a trained model is not constant"

    # with a validation fold the flag flips back and selection happens
    with_val = dmpnn.fit_m3(graphs[:12], y[:12], graphs[12:], y[12:], cfg,
                            seed=0, device="cpu")
    assert with_val.model_selection == "val_best"
    assert np.isfinite(with_val.best_val_mae)
