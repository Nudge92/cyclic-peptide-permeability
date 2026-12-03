"""Inference from a SMILES string, with the gates that decide whether to answer.

The design rule here comes from earlier projects: a fingerprint-based
applicability domain cannot see an element it has no bit for, which produces
confident predictions on molecules containing atoms the model never met. So the
gate is layered, cheapest and most decisive first:

1. **parse** -- RDKit must read the molecule at all;
2. **element gate** -- any element absent from the training set is a refusal, not
   a warning, because no amount of fingerprint similarity can rescue it;
3. **size range** -- heavy-atom count outside the training range is flagged;
4. **similarity** -- nearest-neighbour Tanimoto to the training set, reported as a
   number, with the measured error at that similarity rather than a made-up
   confidence interval.

No gate here produces a probability or a per-molecule error bar. What the caller
gets is the prediction, the gates it passed or failed, and the error this model
measured on held-out molecules; turning that into a per-molecule interval would be
inventing precision the evaluation does not support.

Applicability statement (added 2026-12-02)
------------------------------------------
Layers 3 and 4 above are soft on purpose, and the consequence was measured: a
water molecule, aspirin and a linear Gly-10 all came back with a number and one
or two flags, even though the fitted cohort contains **no** linear peptide and
nothing below 25 heavy atoms or 356 Da.  Flags are easy to ignore and say
nothing about *whether this model class applies at all*.

So every ``Prediction`` now also carries ``support_status`` --
``"supported"`` / ``"unverified"`` / ``"unsupported"`` -- plus the reasons.
Three properties of that field are deliberate:

* it does **not** change ``ok`` and it does **not** change ``value``.  The
  design decision recorded in the tests (a parsable, in-element molecule still
  gets a number) is preserved; what changes is that the molecule now also
  carries a statement about whether that number is supported by any evaluation.
* every threshold is **read from the artifact**, not typed here: heavy-atom
  range, element set and target range from ``ad_reference.npz``, and the
  molecular-weight / macrocycle / amide ranges from
  ``ad_support_reference.npz`` (built by
  ``peptide_dd/scripts/phase1/p1_build_support_reference.py`` from the very rows
  the model was fitted on -- proved by rebuilding the fingerprint matrix and
  comparing it with the stored one).
* a hard refusal is reported as ``"unsupported"`` too, so a caller can branch on
  one field instead of three.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

from . import chem, env, features, similarity
from .paths import ROOT

ARTIFACTS = ROOT / "artifacts"

#: The three values ``Prediction.support_status`` may take, plus the value it
#: holds before any judgement has been made.  Kept as constants so a caller can
#: compare against them rather than against a spelling.
SUPPORTED = "supported"       #: inside every measured range of the fitted rows
UNVERIFIED = "unverified"     #: inside the ranges, but no similar training molecule
UNSUPPORTED = "unsupported"   #: outside a range the model was fitted on, or refused
UNJUDGED = "unknown"          #: no judgement reached (should not survive predict())


@dataclass
class Prediction:
    smiles: str
    ok: bool
    value: float | None = None
    units: str = "log10(Papp / cm s^-1)"
    assay: str = "PAMPA"
    support_status: str = UNJUDGED
    support_reasons: list[str] = field(default_factory=list)
    nn_similarity: float | None = None
    refusals: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


class Predictor:
    """A loaded artifact: model, fitted preprocessing, AD reference and card."""

    def __init__(self, directory: str | Path):
        import joblib

        self.dir = Path(directory)
        blob = joblib.load(self.dir / "model.joblib")
        self.model, self.pipeline = blob["model"], blob["pipeline"]
        self.card = json.loads((self.dir / "model_card.json").read_text())
        self.schema = json.loads((self.dir / "schema.json").read_text())
        with np.load(self.dir / "ad_reference.npz", allow_pickle=True) as z:
            self.train_fps = z["fingerprints"]
            self.elements = {str(e) for e in z["elements"]}
            self.heavy_min = int(z["heavy_atoms_min"])
            self.heavy_max = int(z["heavy_atoms_max"])
            self.y_min, self.y_max = float(z["y_min"]), float(z["y_max"])
        self.blocks = self.schema["feature_blocks"]

        # The assay and the unit are properties of the artifact, not of this
        # module: two permeability models in this project are trained on
        # different assays (PAMPA here; a Caco-2 model lives in another
        # repository) and the same data shows the two disagreeing by up to
        # 4.83 log, so a served number without its assay label is unusable.
        out_spec = self.schema.get("output", {})
        self.units = str(out_spec.get("units", "unknown"))
        # schema.json says output.name == "PAMPA permeability"; the first token
        # is the assay. Read, not hardcoded, so a re-export cannot drift from it.
        self.assay = str(out_spec.get("name", "")).split(" ")[0] or "unknown"

        # Ranges for the applicability statement. Absent file -> no judgement is
        # claimed (see _support); the file is written by
        # peptide_dd/scripts/phase1/p1_build_support_reference.py and never
        # replaces ad_reference.npz.
        self.support_ref: dict | None = None
        sup = self.dir / "ad_support_reference.npz"
        if sup.exists():
            with np.load(sup, allow_pickle=True) as z:
                self.support_ref = {
                    k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files
                }

        want = self.schema["requires"]["descriptor_list_sha256"]
        got = env.fingerprint()["desc_list_sha256"]
        self.environment_ok = want == got
        if not self.environment_ok:
            # the model was built against a different RDKit descriptor list; the
            # columns would silently shift (see rdkit descriptor version drift)
            self.environment_warning = (
                f"RDKit descriptor list changed since export "
                f"(expected {want[:12]}..., found {got[:12]}...). "
                "Predictions are not trustworthy in this environment."
            )
        else:
            self.environment_warning = None

    # ------------------------------------------------------------------ #

    @staticmethod
    def available() -> list[Path]:
        if not ARTIFACTS.exists():
            return []
        return sorted(p for p in ARTIFACTS.iterdir()
                      if (p / "model.joblib").exists())

    def _features(self, mol) -> np.ndarray:
        parts = []
        for b in self.blocks:
            if b == "rdkit2d":
                parts.append(features.rdkit_descriptors(mol))
            elif b == "morgan_chiral":
                parts.append(features.morgan_bits(mol).astype(float))
            else:
                # Deliberately no fallback, and deliberately no special case for
                # "peptide": monomer_counts needs the source's monomer sequence,
                # which a bare SMILES does not carry, and the stored peptide block
                # carries eight seq_* columns from that same sequence. Filling
                # either with zeros would serve a model hundreds of features short
                # of the one that was trained, and it would look like it worked.
                # That is why the exported arm is M0 -- see docs and STATUS.md.
                raise KeyError(
                    f"feature block {b!r} cannot be computed from a SMILES alone "
                    f"(only {sorted(features.SMILES_ONLY_BLOCKS)} can); "
                    "this artifact is not servable from SMILES input"
                )
        return np.hstack(parts).reshape(1, -1)

    def _support(self, mol, nn: float | None) -> tuple[str, list[str]]:
        """Is this molecule one the fitted rows say anything about?

        Pure measurement against the artifact's own ranges. It never touches the
        model, the pipeline or the feature vector, so it cannot move a value.
        """
        if self.support_ref is None:
            return UNVERIFIED, [
                "this artifact carries no ad_support_reference.npz, so the "
                "molecular-weight, macrocycle-size and amide-count ranges of the "
                "fitted rows could not be checked"
            ]
        s = self.support_ref
        reasons: list[str] = []

        ring = chem.largest_ring_size(mol)
        ring_min = int(s["largest_ring_min"])
        if ring < ring_min:
            reasons.append(
                f"no macrocycle: training cohort has "
                f"{int(s['n_fit_rows_without_macrocycle'])} linear peptides "
                f"(largest ring here {ring} atoms, smallest ring in the "
                f"{int(s['n_fit_rows'])} fitted rows {ring_min})"
            )

        n_amide = chem.count_matches(mol, chem.AMIDE)
        amide_min = int(s["n_amide_min"])
        if n_amide < amide_min:
            reasons.append(
                f"{n_amide} amide bond(s), below the {amide_min} seen in every "
                f"fitted row: this does not look like a peptide"
            )

        from rdkit.Chem import Descriptors
        mw = float(Descriptors.MolWt(mol))
        mw_lo, mw_hi = float(s["molwt_min"]), float(s["molwt_max"])
        if not (mw_lo <= mw <= mw_hi):
            reasons.append(
                f"molecular weight {mw:.1f} outside the fitted range "
                f"{mw_lo:.1f}-{mw_hi:.1f}"
            )

        heavy = mol.GetNumHeavyAtoms()
        if not (self.heavy_min <= heavy <= self.heavy_max):
            reasons.append(
                f"{heavy} heavy atoms outside the fitted range "
                f"{self.heavy_min}-{self.heavy_max}"
            )

        if reasons:
            return UNSUPPORTED, reasons

        floor = float(s["nn_similarity_floor"])
        if nn is not None and nn < floor:
            return UNVERIFIED, [
                f"inside every measured range, but the nearest fitted molecule is "
                f"only {nn:.2f} Tanimoto away (floor {floor:.2f}): no held-out "
                f"measurement supports a number for this chemistry"
            ]
        return SUPPORTED, []

    @staticmethod
    def _refuse(out: Prediction, message: str) -> Prediction:
        """One exit for every hard refusal, so support_status cannot be forgotten.

        A refusal is reported as ``unsupported`` as well as in ``refusals``: a
        caller that branches on one field must not silently treat a refused
        molecule as merely unmeasured.
        """
        out.refusals.append(message)
        out.support_status = UNSUPPORTED
        out.support_reasons = list(out.refusals)
        return out

    def predict(self, smiles: str) -> Prediction:
        from rdkit import Chem

        out = Prediction(smiles=smiles, ok=False, units=self.units,
                         assay=self.assay)
        if self.environment_warning:
            return self._refuse(out, self.environment_warning)

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return self._refuse(out, "RDKit cannot parse this SMILES.")

        # An empty or whitespace-only string parses into a VALID molecule with
        # zero atoms -- RDKit does not return None for it.  Without this gate the
        # model returned a confident-looking -6.56 for "" (measured 2026-12-01),
        # with only soft flags attached.  A molecule with no atoms is a refusal,
        # not a flagged prediction.
        if mol.GetNumAtoms() == 0:
            return self._refuse(
                out, "SMILES parses to a molecule with no atoms (empty input).")

        elems = {a.GetSymbol() for a in mol.GetAtoms()}
        unseen = sorted(elems - self.elements)
        if unseen:
            return self._refuse(
                out,
                f"contains element(s) absent from the training set: "
                f"{', '.join(unseen)}. The fingerprint cannot represent them, so "
                f"no prediction is given."
            )

        heavy = mol.GetNumHeavyAtoms()
        if not (self.heavy_min <= heavy <= self.heavy_max):
            out.flags.append(
                f"size outside the training range: {heavy} heavy atoms vs "
                f"{self.heavy_min}-{self.heavy_max} seen in training")

        fp = similarity.fingerprint_matrix([smiles])
        nn = float(similarity.tanimoto_cross(fp, self.train_fps).max())
        out.nn_similarity = nn
        if nn < 0.5:
            out.flags.append(
                f"nearest training molecule is only {nn:.2f} Tanimoto away; this is "
                "outside the chemistry the model was fitted on")

        # The applicability statement. Computed from the molecule and the stored
        # ranges only -- no model call -- and therefore cannot change `value`.
        out.support_status, out.support_reasons = self._support(mol, nn)

        X = self._features(mol)
        value = float(self.model.predict(self.pipeline.transform(X))[0])
        out.value = value
        out.ok = True

        if not (self.y_min <= value <= self.y_max):
            out.flags.append(
                f"prediction {value:.2f} is outside the training target range "
                f"[{self.y_min:.2f}, {self.y_max:.2f}]")
        return out

    # ------------------------------------------------------------------ #

    def measured_error(self) -> dict:
        """What this model actually scored on held-out data. Not a per-molecule CI."""
        m = self.card["measured_on_held_out_test"]
        return {"test_mae": m["mae"], "test_mae_ci95": m["mae_ci95"],
                "test_n": m["n"], "baseline_mae": m["median_baseline_mae"],
                "split": self.card["trained_on"]["split"]}
