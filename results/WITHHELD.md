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
