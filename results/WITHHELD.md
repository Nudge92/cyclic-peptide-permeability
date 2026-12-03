# Files withheld from the public repository

CycPeptMPDB carries no declared open licence, so this project treats it as **not redistributable**. Model weights are withheld pending a redistribution review (see `DATA_LICENSE.md`).

| Path | Reason |
|---|---|
| `predictions.csv` | contains y_true (raw PAMPA measurements) |
| `predictions_final_models.csv` | contains y_true |
| `predictions_index.csv` | index for the two files above |
| `artifacts/M0_neardup_component_seed0/model.joblib` | fitted model weights -- pending redistribution review |
| `artifacts/M0_neardup_component_seed0/ad_reference.npz` | AD reference: Morgan fingerprints of 5,832 training molecules |
| `artifacts/M1_neardup_component_seed0/` (all files) | same, and M1 cannot be served from a SMILES string anyway |
| `data/` | source cohort and 4D features -- not redistributable |

These files exist in the private review package, which is not published.

`artifacts/` is not withheld wholesale: the metadata files (`model_card.json`,
`schema.json`, `model.json`, `ad_support_reference.npz`) are published after
inspection, and hold aggregate scores and *computed descriptor* ranges only --
no fingerprints, no identifiers, no measured permeability value. The one measured
range the card used to carry (`trained_on.target_range`) is redacted; see below.
See `DATA_LICENSE.md` §3.

`deployment_test.csv` keeps every row; only the SMILES of cohort molecules are
masked. Its `value` column is a **prediction**, not a measurement, and no
measured value appears in that file.

## Cells redacted: where an aggregate was a single measurement

An aggregate over `n = 1` is one molecule's measured value, and a group's `min`
or `max` is one molecule's measured value at any `n`. A check before publication
listed every such cell in this repository, and all of them are now redacted.
Each redacted cell holds the literal string `withheld` (or a short marker in
JSON), not a blank, so a withheld value is distinguishable from one that was
never computed.

| File | Cells | Count | Why |
|---|---|---:|---|
| `results/01_audit/source_skew.csv` | `min`, `max` of each source publication | 82 | each endpoint is one molecule's measured `log10(Papp)` |
| `results/01_audit/source_skew.csv` | `mean` of the one publication with `n = 1` | 1 | the mean *is* that measurement |
| `results/02_cohort/source_counts.csv` | `mean` of the one publication with `n = 1` | 1 | same |
| `results/11_subgroups/subgroups.csv` | `y_mean` of the 5 `(split, subgroup)` cells with `n = 1`, in every model row | 25 | the cell mean *is* that measurement |
| `results/11_subgroups/subgroups_paired3d.csv` | the same 5 cells, 10 arms each | 50 | same |
| `results/01_audit/censoring_note_text.csv` | the source note text of the 4 notes with `n = 1` | 4 | a single molecule's censoring note, quoting its detection limit |
| `results/01_audit/summary.json` | `target.min`, `target.max` | 2 | the cohort extremes are two individual measurements |
| `results/01_audit/summary.json` | `target.anchor_id1.pampa` | 1 | a measured value next to a molecule name (Cyclosporine A); the published literature value can be used to re-run that units check |
| `artifacts/M0_neardup_component_seed0/model_card.json` | `trained_on.target_range` | 1 | both endpoints are individual measurements |
| `docs/MODEL_CARD.md` | the "Target range seen" row | 1 | the same two numbers in prose |

**168 cells in 8 files.** The scripts that produce these files
(`scripts/01_audit_data.py`, `scripts/11_subgroups.py`,
`scripts/12_export_model.py`) are published unchanged and still compute the
values, so anyone who holds the licensed source data and reruns the pipeline
will see them locally. What is redacted is the published copy, not the
measurement.

The redaction applies to this public repository only;
the private research copies are unchanged, as is every figure and every reported
metric -- nothing in this repository reads a redacted cell, and the four figures
regenerate byte-identically after the redaction.

What is still published is listed in `DATA_LICENSE.md` §1, with the reason each
item is not an individual measurement: means and standard deviations for groups
of two or more, the cohort mean/median/std over 7,298 rows, `mae` and `bias` for
the `n = 1` cells (the prediction is not published, so the observation cannot be
recovered), the largest assay-to-assay *disagreement* over 41-256 paired
molecules, and descriptor ranges that are computed rather than measured.
