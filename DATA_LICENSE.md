# Data and model licensing

## 1. CycPeptMPDB (primary dataset) — treated as not redistributable

**No open licence is declared.** The project home, download, usage and contact
pages carry no licence statement or redistribution terms (checked 2026-11).

The absence of a licence is not permission. Without an explicit grant, default
copyright applies. This project therefore treats the dataset as
**"usable for research with citation, not redistributable."**

### What that excludes from this repository

| Item | Reason |
|---|---|
| `data/processed/cohort.csv` (6,861 structures + measurements) | plain redistribution |
| `predictions.csv`, `predictions_final_models.csv` | the `y_true` column holds raw measurements |
| `predictions_index.csv` | index for the two files above; meaningless alone |
| cohort SMILES in `deployment_test.csv` | masked; the rest of the file is published |
| extracted 4D features (`traj_features.csv`) | row-aligned to cohort labels |

Instead, the sha256 of the cohort file is recorded in every manifest
(`d143f382bb89a19a7781…`), so anyone holding the same file can confirm identity.

### Where an aggregate was a single measurement — and what was redacted

The rule above is "aggregates may be published, per-molecule rows may not".
Those two meet whenever a group holds one molecule: **an aggregate over `n = 1`
is that molecule's measured value**, and a group's `min` or `max` is one
molecule's measured value whatever `n` is. A check before publication found
every such cell, and all of them were redacted from this repository. The full
list, cell by cell, is in [`results/WITHHELD.md`](results/WITHHELD.md); in
summary:

| File | Cells redacted |
|---|---|
| `results/01_audit/source_skew.csv` | `min` and `max` for all 41 publications; `mean` for the one publication with `n = 1` |
| `results/02_cohort/source_counts.csv` | `mean` for the one publication with `n = 1` |
| `results/11_subgroups/subgroups.csv`, `subgroups_paired3d.csv` | `y_mean` in every row of the five (split, subgroup) cells with `n = 1` |
| `results/01_audit/summary.json` | `target.min`, `target.max`, and the Cyclosporine A anchor value |
| `results/01_audit/censoring_note_text.csv` | the four source notes that describe one molecule each |
| `artifacts/.../model_card.json`, `docs/MODEL_CARD.md` | the fitted target range |

Each redacted cell holds the literal string `withheld` (or a short marker in
JSON) rather than a blank, so a reader can tell a withheld value from one that
was never computed. **The redaction is to this public repository only** — the
private research copies are unchanged, which is why no reported metric and no
figure moves: nothing in this repository reads a redacted cell, and the
regenerated figures are byte-identical.

What is still published, and why it is not an individual measurement:

* `mean` and `sd` for groups with `n >= 2`, and the cohort `mean`, `median` and
  `std` over 7,298 rows. A mean over two or more molecules is not any one
  molecule's value, and with `min` and `max` gone a small group can no longer be
  reconstructed from it.
* One `(split, subgroup)` cell with `n = 2` (`random_group_structure_seed1`,
  `nn_sim 0.0-0.6`). Its `y_mean` is the mean of two measurements; neither is
  recoverable from it.
* `mae` and `bias` for the `n = 1` cells. For a single row `bias` is
  `predicted − observed`, and the prediction is not published, so the
  observation cannot be recovered from it.
* `max_abs_diff` in `results/01_audit/assay_paired_disagreement.csv`: the
  largest *disagreement* between two assays over 41–256 paired molecules, not a
  permeability value.
* Descriptor ranges (molecular weight, ring size, amide count, heavy atoms).
  These are computed from structure, not measured, and the served input gate
  needs them.

## 2. CycPeptMPDB-4D (MD trajectories) — CC BY 4.0

| | |
|---|---|
| DOI | 10.5281/zenodo.21274695 (v3) |
| Paper | doi:10.1038/s41597-026-07984-9 (Scientific Data, 2026) |
| Licence | **CC BY 4.0 — redistribution permitted with attribution** |
| Contents | atomistic MD trajectories, 100 frames per peptide per environment |
| Scale | 10,320 files = 5,160 peptides × 2 solvents |

Redistribution is permitted, but the features extracted here are row-aligned to
CycPeptMPDB labels, so publishing them would route around §1. They are not
included. The archive is available at the DOI above and the extraction code is
in `scripts/23_extract_4d_traj.py`.

## 3. Trained model weights — withheld pending review

The **fitted model and the applicability-domain fingerprint reference are not
published**: `artifacts/M0_neardup_component_seed0/model.joblib` and
`ad_reference.npz` are withheld, and so is every file of
`artifacts/M1_neardup_component_seed0/`.

What `artifacts/` does ship is metadata only, and each file was inspected before
it was included: `model_card.json` (held-out scores and environment hash),
`schema.json` (the input/output contract), `model.json` (183 bytes of fit
settings — no trees, no coefficients) and `ad_support_reference.npz` (16 scalar
ranges, no fingerprints). The consequence is that this repository cannot run
inference; that is stated in the README rather than papered over with a stub.

Inspection of the withheld reference shows it contains Morgan fingerprints
(5,832 × 2,048 bits), the element set, the heavy-atom range and the label
**range only** — no SMILES and no per-molecule label. Morgan fingerprints are
hash-based, so structure recovery is not practical, and without
fingerprint–label pairs the dataset cannot be reconstructed. That label range is
two individual measurements, so it is **redacted from the published metadata**:
`model_card.json` and `MODEL_CARD.md` now carry a marker in place of the two
numbers (see [`results/WITHHELD.md`](results/WITHHELD.md)). The published
`ad_support_reference.npz` holds 16 scalars, all of them *computed descriptor*
ranges (molecular weight, ring size, amide count, heavy atoms) that the input
gate needs, and no measured permeability value at all.

Even so, a model fitted on a dataset with no redistribution grant may be read as
a derivative of it. **This repository therefore withholds the weights until that
question is settled**, rather than deciding it unilaterally. The consequence is
stated plainly in the README: inference requires a locally held artifact.

## 4. Code — MIT

See `LICENSE`. It covers the code only, not the data and not the weights.

## 5. Dependencies

RDKit (BSD-3), PyTorch (BSD-3), scikit-learn (BSD-3), XGBoost (Apache-2.0),
LightGBM (MIT), pandas (BSD-3), NumPy (BSD-3), SciPy (BSD-3), Streamlit
(Apache-2.0). All redistributable; none are vendored here.
