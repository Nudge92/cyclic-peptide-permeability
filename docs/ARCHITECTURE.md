# Architecture

## Model families

| Family | Representation | Method | Written here? |
|---|---|---|---|
| M0 | RDKit 2D descriptors + chirality-aware Morgan fingerprint | XGBoost | package call |
| M1 | M0 + peptide (27) and monomer-count (386) features | XGBoost | package call |
| M2 | Monomer sequence from HELM | Transformer encoder | **own PyTorch** |
| M3 | Atom/bond graph | Directed message passing (D-MPNN) | **own PyTorch, not Chemprop** |
| M4 | M1 + 3D/4D features, seven arms | XGBoost | package call |
| M5 | M1–M4 branches | mean / ridge stack / feature fusion / MLP fusion | **own** |

Feature block composition is declared in `src/cycpep/dataset.py`
(`MODEL_FEATURE_SETS`) and published as `results/summary/ensemble_features.csv`.

## The M4 ladder

Common base for every arm: `rdkit2d + morgan_chiral + peptide + monomer_counts`.

| Arm | Added block | Question it answers |
|---|---|---|
| M4-static | `solvent3d` | does a single minimum-energy conformer's PSA help? |
| M4-summary | `cycpep4d_summary` | do the dataset's published per-solvent means help? |
| M4-water | `cycpep4d_traj:water` | water ensemble alone |
| M4-hexane | `cycpep4d_traj:hexane` | hexane ensemble alone |
| M4-delta | `cycpep4d_traj:delta` | solvent response alone |
| M4-ensemble | `cycpep4d_traj` | both ensembles |
| M4-all3d | all of the above | are the 3D sources complementary? |

Each arm is judged against **two** references — M1 (does 3D add anything to 2D?)
and M4-static (does a 100-frame ensemble beat one conformer?). Dropping either
reference makes the comparison unanswerable.

## 4D features

Extracted per peptide per solvent from 100 frames, read **sequentially** so the
trajectory is never held in RAM in full.

| Group | Features |
|---|---|
| Size / shape | radius of gyration (mean, sd), asphericity (mean, sd) |
| Surface | total / polar / apolar SASA (mean, sd), polar fraction, **polar shielding ratio** |
| Flexibility | RMSD to first frame (mean, max), RMSF (mean, max), conformational variance |
| Hydrogen bonding | intramolecular H-bond count, **occupancy** across frames |

SASA is computed on the GPU (71× speedup). Column prefixes `w4d::`, `h4d::`,
`d4d::`, `m4d::` split the block into water, hexane, solvent-response and
solvent-independent slices, so the per-solvent arms are **subsets of one
extraction** rather than separate pipelines.

## M5 fusion

Out-of-fold predictions from the four branches are stacked with
`GroupKFold(n=5)` grouped on `inchikey_skeleton`. Without that grouping, molecules
sharing a skeleton land on both sides of a fold and the meta-learner fits
optimistically.

Four heads are fitted on the same OOF matrix: simple mean, ridge stack (on
predictions only), feature fusion (predictions + 4D features), and an MLP.

### Branch embeddings cannot be stacked — measured, not assumed

Branch *predictions* are stackable: each fold's model estimates the same y, so
the columns mean the same thing. Branch *embeddings* are not: dimension 5 of
fold 1's encoder and dimension 5 of fold 2's encoder are unrelated coordinates.

Rather than asserting this, it is run as a standing **negative control**:
injecting OOF embeddings moves feat_fusion from 0.4119 to 0.9218 and mlp_fusion
from 0.4796 to 3.1342.

## Evaluation

23 split definitions, seeds 0–4, paired group bootstrap on skeleton groups.
Tuning budget is **zero** — one a-priori XGBoost configuration for every tabular
arm, which makes test-set tuning impossible by construction and also means no
arm is at its own optimum.
