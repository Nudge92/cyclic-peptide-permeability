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
inspection, and hold aggregate ranges and scores only -- no fingerprints, no
identifiers, no individual measurements. See `DATA_LICENSE.md` §3.

`deployment_test.csv` keeps every row; only the SMILES of cohort molecules are masked.

## Where an aggregate is a single measurement

Two published tables aggregate by group, and some groups hold one molecule, so
the aggregate equals that molecule's measured value. These were found by a
check before publication and are kept rather than blanked, because blanking them
would alter a result table; what changes is that the exposure is stated:

| Table | Cells | What is exposed |
|---|---|---|
| `results/01_audit/source_skew.csv` | `min` / `max` of each of 41 publications; the full group where `n <= 3` (5 publications, `2015_Lewis` has `n = 1`) | individual measured `log10(Papp)` values |
| `results/11_subgroups/subgroups.csv`, `subgroups_paired3d.csv` | 5 (split, subgroup) cells with `n = 1` | `y_mean` = -5.63, -6.81, -6.10, -6.39, -5.05 |

No structure, identifier or molecule name accompanies any of them, and each is
attributable only to the source publication that first reported it. See
`DATA_LICENSE.md` section 1.
