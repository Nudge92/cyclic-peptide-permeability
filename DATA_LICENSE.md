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

### What aggregation does, and does not, hide

The rule above is "aggregates may be published, per-molecule rows may not". A
check of the published tables shows where those two meet, and the answer is
recorded here rather than left for a reader to find:

* `results/01_audit/source_skew.csv` gives `n`, `mean`, `sd`, `min` and `max`
  of the target for each of 41 source publications. **A group's `min` and `max`
  are each one molecule's measured value**, and for the five publications with
  `n <= 3` the whole group is recoverable from `n`, `mean`, `min` and `max`
  (`2015_Lewis` has `n = 1`, so its mean *is* that measurement).
* `results/11_subgroups/subgroups.csv` and `subgroups_paired3d.csv` report
  `y_mean` per (split, subgroup) cell. **Five cells have `n = 1`**, so their
  `y_mean` is a single measurement: -5.63, -6.81, -6.10, -6.39 and -5.05.

None of these values carries a structure, an identifier or a molecule name; each
is attributable only to a source publication, which is where the measurement was
originally reported. They are of the order of tens of numbers out of 6,861, so
they are not a usable portion of the dataset. They are listed because "no
individual measurements are published" would otherwise be a stronger claim than
the files support.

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

Inspection of that reference shows it contains Morgan fingerprints
(5,832 × 2,048 bits), the element set, the heavy-atom range and the label
**range only** (`y_min = -9.46`, `y_max = -3.90`) — no SMILES and no individual
measurements. Morgan fingerprints are hash-based, so structure recovery is not
practical, and without fingerprint–label pairs the dataset cannot be
reconstructed.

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
