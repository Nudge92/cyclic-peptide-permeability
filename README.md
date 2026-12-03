# Cyclic Peptide Permeability Prediction

Machine learning models for cyclic peptide permeability prediction.

The research question: cyclic peptides change shape between polar and nonpolar
solvents, so their exposed polarity changes too. Does that conformational
information predict membrane permeability better than ordinary 2D descriptors?

The answer measured here is **no**. Features taken from public molecular
dynamics ensembles did not improve on a plain XGBoost model, and the damage grew
with the amount of 3D information added. The repository keeps that result as it
was measured. It is a negative result, reported with the controls that make it
readable.

The endpoint is PAMPA apparent permeability, as `log10(Papp / cm s^-1)`. It is
not cell uptake and not oral bioavailability.

> **How to read every number below.** The same model scores MAE **0.277** on one
> split and **1.982** on another, a 7.2x range. A number without its evaluation
> condition means nothing here, so every number carries one. Three conditions
> appear, and they are never mixed in one table or one axis:
>
> | Tag | Splits | Rows scored |
> |---|---:|---|
> | `base` | 20 split definitions | full cohort |
> | `paired3d` | **19** split definitions | rows with single-conformer 3D data |
> | `paired4d` | **16** split definitions | rows with MD trajectories in both solvents |
>
> Unless a table says otherwise, MAE is the **median over (split x seed) of the
> per-seed test MAE**, seeds 0-2. The pooled CSVs also carry the MAE of the
> seed-averaged prediction; that is a different quantity and is not mixed in.

Install and run: see [Install and run](#install-and-run). This repository ships
the code but **cannot run inference on its own** - see
[What this repository cannot do](#what-this-repository-cannot-do).

---

## Data

| | |
|---|---|
| Source | CycPeptMPDB v1.2 (PAMPA rows only) |
| Assay | PAMPA, target `log10(Papp / cm s^-1)` |
| Cohort | 8,466 entries -> 7,298 with a target -> 6,925 after dropping censored rows -> **6,861 unique structures** |
| 3D source | CycPeptMPDB-4D v3: 5,160 peptides x 2 solvents (water, hexane) = **10,320 trajectory files**, 100 frames each |
| Replicate noise floor | **0.44 log units**, measured from structures assayed twice |
| Split definitions | 23 built, 20 used in the benchmark |

Funnel: `results/02_cohort/funnel.csv`. Per-publication counts:
`results/02_cohort/source_counts.csv`. Audit of the source table, including the
assay-mixing and leakage scans: `results/01_audit/`.

The MD trajectories are **precomputed public simulations**. No simulation was
run in this project. They were reduced to per-molecule features by
`scripts/23_extract_4d_traj.py` (10,320 files, 0 failures).

### Splits

Five families, because a random split of this cohort is not a test of anything:
2.5 structures share one InChIKey skeleton on average.

| Family | What it blocks | n |
|---|---|---:|
| `random_group_structure` | the same structure | 3 seeds |
| `random_group_skeleton` | the same InChIKey skeleton | 3 seeds |
| `neardup_component` | connected components at Tanimoto >= 0.9 | 3 seeds |
| `butina_cluster` | Butina clusters | 3 seeds |
| `publication_holdout` | one source publication at a time | 8 |
| `dualblock` | skeleton **and** near-duplicate together | 3 seeds |

`results/03_splits/split_summary.csv` records, for every split, the test fold's
nearest-neighbour Tanimoto to its own training fold. `results/26_dual_block/`
records that the dual-blocked family holds both guarantees at once, which the
near-duplicate family alone does not: on `neardup_component_seed0`, 312 of 1,029
test rows still shared a skeleton with a training row.

### What is **not** in this repository

Raw assay records, cohort structures, joined features and per-molecule
predictions are **not published**. CycPeptMPDB declares no open licence, so this
project treats it as not redistributable. See
[Data sources and licences](#data-sources-and-licences) and
`results/WITHHELD.md`. Only aggregate tables are published; no row here pairs a
molecular identifier with a measurement.

An aggregate stops hiding a measurement when its group holds one molecule, and a
group's `min` or `max` is one molecule's value at any group size. Every such cell
was found and redacted before publication — 168 cells in 8 files, each replaced
by the marker `withheld` and listed one by one in
[`results/WITHHELD.md`](results/WITHHELD.md). No figure and no reported metric
depends on a redacted cell: the four figures regenerate byte-identically after
the redaction.

---

## Models

Six families. One a-priori XGBoost configuration is used for every tabular arm
(`configs/model.yaml`, frozen before any test row was read), so two tabular arms
differ **only** in which feature blocks they see. No hyperparameter search was
run. That buys a weaker absolute score and a cleaner comparison.

| Arm | Input | Columns | How it is trained | Code |
|---|---|---:|---|---|
| `median` | nothing | 0 | constant train median; the no-skill reference | `src/cycpep/models.py` |
| **M0** | SMILES only: RDKit 2D descriptors + chiral Morgan bits | 216 + 2,048 = **2,264** | XGBoost, early stopping on the validation fold only | `models.py`, `features.py` |
| **M1** | M0 + peptide descriptors + monomer counts | + 27 + 386 = **2,677** | same XGBoost config as M0 | `models.py`, `chem.py`, `monomers.py` |
| **M2** | monomer sequence from HELM | vocabulary of 254 symbols, max 18 tokens | Transformer encoder written here: 2 layers, d=128, 4 heads, L1 loss, early stopping on validation MAE, ring-rotation augmentation and test-time rotation averaging | `src/cycpep/monomer_lm.py` (353 lines) |
| **M3** | atom/bond graph | learned | directed message-passing network written here: hidden 300, depth 3, 2-layer FFN head, L1 loss, 80 epochs, patience 15. Sizes follow published Chemprop defaults so the architecture is recognisable; this is **our own implementation, not the chemprop package** | `src/cycpep/dmpnn.py` (402 lines) |
| **M4** | M1 + a 3D block | + 3 to + 119 | same XGBoost config as M1 | `models.py`, `geom3d.py`, `traj4d.py` |
| **M5** | the M1-M4 branch outputs | 4 branches | four late-fusion heads over out-of-fold branch predictions: simple mean, ridge stacking, feature concatenation, MLP. Inner folds are grouped by skeleton, so a stereoisomer cannot sit on both sides | `scripts/25_train_m5_oof.py` |

The 3D blocks, and how many columns each adds to M1
(`results/summary/ensemble_features.csv`):

| Arm | 3D block | Columns | Condition |
|---|---|---:|---|
| `M4-static` | single-conformer polar surface area per solvent + difference | 3 | `paired4d` |
| `M4-summary` | published per-solvent summary statistics | 19 | `paired4d` |
| `M4-water` / `M4-hexane` / `M4-delta` | 100-frame MD ensemble, one solvent or the difference | 64 each | `paired4d` |
| `M4-ensemble` | both MD ensembles | 64 | `paired4d` |
| `M4-all3d` | every 3D source at once | 119 | `paired4d` |
| `M1+geom` | single-conformer geometry descriptors | 33 | `paired3d` |

Rules the feature code enforces (`src/cycpep/features.py`):

* every block is a pure function of **one** molecule. No scaling, imputation or
  vocabulary fitting happens there; those are learned transforms and are fitted
  inside the model pipeline on training rows only;
* descriptors are recomputed from SMILES, never read from the source CSV, so an
  exported model can be served;
* exactly two blocks are a pure function of a SMILES string: `rdkit2d` and
  `morgan_chiral`. That fact decides which arm can be deployed (see
  [Deployment model](#deployment-model-m0)).

Training entry points: `scripts/05_train_tabular.py` (M0, M1, M4),
`scripts/07_train_m2.py`, `scripts/09_train_m3.py`,
`scripts/25_train_m5_oof.py`. The GPU queue that ran M3 on rented machines is in
`scripts/runpod/`.

---

## Results

All four figures are regenerated from the CSVs in `results/` by
`scripts/make_figures.py`. Nothing is copied in from elsewhere and no number is
typed into that script. Each figure carries its source CSV and its split
condition as a footnote.

### 1. Split choice moves the score more than model choice does

![MAE by split](figures/01_mae_by_split.png)

*Condition: `base`, 20 split definitions, full cohort, seeds 0-2.*

M0 ranges from 0.2772 (`random_group_structure_seed1`) to 1.9823
(`publication_holdout_2013_CHUGAI`). Split-family means: random structure
0.2841, near-duplicate 0.3477, skeleton 0.3610, Butina 0.4178, publication
holdout 0.7415. The easiest family is easiest because it does **not** block
scaffolds: its train and test folds share 260-282 skeletons.

### 2. Model families are not distinguishable on this data

*Condition: `base`, 20 split definitions, full cohort, median over 60 runs
(20 splits x seeds 0-2). Source: `results/05_tabular/metrics.csv`,
`results/07_m2/metrics.csv`, `results/09_m3/metrics.csv`, all `part=test`.*

| Arm | MAE | RMSE | R² | Spearman |
|---|---:|---:|---:|---:|
| M0 | **0.4001** | 0.5324 | 0.5581 | 0.7511 |
| M3 (local GPU) | 0.4031 | 0.5845 | 0.4705 | 0.7471 |
| M2 | 0.4034 | 0.5825 | 0.5128 | 0.7241 |
| M1 | 0.4059 | 0.5425 | 0.5521 | 0.7581 |
| median baseline | 0.6807 | 0.8692 | -0.0195 | n/a |

The spread across four model families is **0.0058 MAE**, smaller than M3's own
same-seed refit jitter of 0.0147 (see [Validation](#validation)). Paired
per-split comparison on identical rows
(`results/05_tabular/comparisons.csv`): M1 beats M0 by 0.0034 MAE on the median
split and is separated by the group bootstrap on **0 of 20** splits when every
seed pair must agree.

### 3. Adding 3D ensemble features did not improve predictive performance

![Delta MAE of the 3D and 4D arms](figures/02_delta_mae_3d_4d.png)

*Condition: `paired4d`, **16** split definitions, rows with MD trajectories in
both solvents, seeds 0-2. Source: `results/05_tabular/metrics_paired4d.csv` and
`comparisons_paired4d.csv`.*

| Arm | MAE | RMSE | R² | Spearman | paired ΔMAE vs M1 | separated (all seed pairs) |
|---|---:|---:|---:|---:|---:|---:|
| **M1 (2D reference)** | **0.3475** | 0.4708 | 0.6413 | 0.7684 | reference | - |
| M4-static | 0.3488 | 0.4674 | 0.6340 | 0.7629 | +0.0030 | 0/16 |
| M4-summary | 0.3541 | 0.4705 | 0.6352 | 0.7386 | +0.0115 | 5/16 |
| M4-water | 0.3599 | 0.4797 | 0.6247 | 0.7306 | +0.0166 | 4/16 |
| M4-ensemble | 0.3612 | 0.4827 | 0.6057 | 0.7150 | +0.0246 | 9/16 |
| M4-hexane | 0.3631 | 0.4842 | 0.6178 | 0.7262 | +0.0179 | 5/16 |
| M4-all3d | 0.3654 | 0.4857 | 0.5923 | 0.7181 | +0.0287 | 9/16 |
| M4-delta | 0.3660 | 0.4866 | 0.6059 | 0.7251 | +0.0207 | 7/16 |
| median baseline | 0.5707 | 0.7627 | -0.0750 | n/a | | |

In this condition every 3D arm scores worse than the 2D reference, and the
paired loss increases with the number of 3D columns added (Spearman
rho = +0.91). That rho is seven arms in one condition: an ordering observed
here, not a dose-response established. The group bootstrap separates individual
arms from M1 on 0/16 splits (M4-static) to 9/16 (M4-ensemble, M4-all3d), so what
this table supports is "no arm improved on 2D", not a measured size for each
gap. The solvent-response features - the ones the hypothesis rested on - are
among the worst-scoring arms here.

The single-conformer arms were tested separately, on a different row set:
*condition `paired3d`, **19** split definitions,
`results/05_tabular/comparisons_paired3d.csv`.* There, `M1+geom` (33 geometry
columns) is **worse** than M1 by +0.0247 MAE on the median split and separated
on all seed pairs of **10 of 19** splits. It is the clearest 3D effect measured
in this project, and it points the wrong way.

### 4. Ensembles and fusion did not improve on the best single branch

*Condition: 7 split definitions x seeds 0-2 = 21 runs, out-of-fold stacking,
rows with 4D data. Source: `results/25_m5_oof/metrics_all21.csv`, summarised in
`results/summary/fusion_arm_summary.csv`; adjudication in
`results/29_m5_judgement/comparisons.csv`.*

| Arm | MAE (median of 21) | MAE mean | sd | RMSE mean | R² mean | Spearman mean |
|---|---:|---:|---:|---:|---:|---:|
| branch_mean (simple average) | **0.4079** | 0.4576 | 0.196 | 0.5982 | 0.267 | 0.557 |
| feat_fusion (concatenation) | 0.4119 | 0.4779 | 0.232 | 0.6378 | 0.166 | 0.507 |
| stack (ridge) | 0.4123 | 0.4747 | 0.233 | 0.6348 | 0.172 | 0.506 |
| M3 (best single branch here) | 0.4209 | 0.4912 | 0.231 | 0.6640 | 0.062 | 0.513 |
| M4 | 0.4421 | 0.4991 | 0.173 | 0.6356 | 0.155 | 0.547 |
| M1 | 0.4499 | 0.4820 | 0.177 | 0.6156 | 0.201 | 0.569 |
| M2 | 0.4642 | 0.5193 | 0.260 | 0.7005 | -0.031 | 0.429 |
| mlp_fusion | 0.4796 | 0.5134 | 0.207 | 0.6764 | 0.044 | 0.465 |
| feat_fusion + OOF embeddings (**negative control**) | 0.9218 | 14.99 | 42.4 | 19.22 | -8378 | 0.316 |
| mlp_fusion + OOF embeddings (**negative control**) | 3.1342 | 27.12 | 79.5 | 35.44 | -32639 | 0.177 |

Paired, per split: the simple average beats M3 by 0.0149 MAE on the median
split, and the group bootstrap separates the two on **3 of 7** splits - but only
**2 of those 3** favour the average; on `publication_holdout_2021_Kelly` the
separation runs the other way (+0.0893, M3 better). The median advantage is also
the same size as M3's own same-seed refit jitter (0.0147), so this data cannot
tell a fusion head from retraining noise. **The most complex head, the MLP, is
the worst.**

Both negative controls failed loudly, which is what licenses the reading that
this protocol can tell a useless feature from a useful one.

Removing the 3D branch from the ensemble entirely, by re-averaging the frozen
branch predictions so no model is retrained (`scripts/30_frozen_m4_ablation.py`,
`results/30_frozen_m4_ablation/frozen_branch_mean.csv`, 7 splits): the median
change is **-0.0051 MAE**, i.e. removing 3D slightly *helps*, separated on 5 of
7 splits, positive on only 2 of 7.

---

## Validation

### Error against structural similarity to the training set

![Error vs similarity](figures/03_error_vs_similarity.png)

*Condition: `base`, 20 split definitions, model M0. Source:
`results/11_subgroups/subgroups.csv` (left, weighted by subgroup size) and
`results/11_subgroups/applicability_domain.csv` joined to
`results/05_tabular/metrics.csv` (right).*

| Nearest-neighbour Tanimoto to training | MAE | n test rows |
|---|---:|---:|
| 0.0 - 0.6 | **0.9498** | 3,154 |
| 0.6 - 0.8 | 0.4627 | 5,206 |
| 0.8 - 0.9 | 0.3227 | 5,728 |
| 0.9 - 1.0 | 0.2964 | 4,610 |

Below Tanimoto 0.6 the model is more than twice the replicate noise floor
(0.44) and worse than the no-skill baseline on several splits. Across the 20
splits, the median nearest-neighbour similarity of the test fold correlates with
that split's MAE at Spearman rho = -0.79. **Permeability prediction here works
on chemistry close to the training set and does not transfer.**

### M3 reproducibility: what size of difference may be claimed

![M3 reproducibility](figures/04_m3_reproducibility.png)

*Condition: pod reruns of M3, 20 split definitions x seeds 0-2 = 60 pairs.
Source: `results/32_judge_pod/01_reproducibility.csv`,
`02_determinism.csv`, `03_seed_spread.csv`.*

| Measurement | Value |
|---|---|
| Bit-identical pairs, same seed, same machine, determinism off | **0 / 60** |
| \|ΔMAE\| between two identical runs, median / max | **0.0147** / 0.3779 |
| Largest move in a single molecule's prediction | **4.2497 log units** |
| With `--deterministic` | **20 / 20** bit-identical, max difference 0.0e+00 |
| Spread over seeds 0-4, per-split MAE range, median | 0.0450 |

**A difference smaller than 0.0147 MAE cannot be claimed for M3.** Fixing the
seed is not enough; the nondeterministic CUDA kernels have to be switched off,
and that was verified rather than assumed. The check itself was positively
controlled: the same bit-identical test applied to the determinism-off pairs
returns 0/60, so it does detect a difference when there is one.

This yardstick is used throughout: the spread across four model families
(0.0058) and the fusion advantage (0.0149) are both at or below it.

### Stereochemistry ablation

*Condition: pod reruns, M3 vs M3 with chirality and E/Z removed from the graph
(6,861 structures collapse to 3,214 connectivity skeletons), seeds 0-4. Source:
`results/32_judge_pod/04_stereo_ablation.csv`. Positive Δ means removing
stereochemistry hurts.*

| Split family | n | median Δ | positive | sign-test p | separated | beats its own refit jitter |
|---|---:|---:|---:|---:|---:|---:|
| Within distribution | 12 | +0.0265 | **12/12** | **0.0005** | 12/12 | 9/12 |
| Publication holdouts | 8 | +0.0341 | 6/8 | 0.29 | 6/8 | 3/8 |

Inside the training distribution, M3 uses stereochemistry. Outside it, this data
cannot say. Each split is judged against **its own** refit jitter, not against
the global maximum; judging against the global maximum was an earlier error of
this project and is recorded as such in `AI_ASSISTED_DEVELOPMENT.md`.

### Controls that are part of the protocol

| Control | What it protects against | Where |
|---|---|---|
| Negative control: out-of-fold embeddings injected into the fusion head | "no effect" that is really an insensitive measurement | `results/29_m5_judgement/comparisons.csv` |
| Negative control: deterministic branches must move by exactly 0 | an ablation that silently changed something else | same file |
| Positive control: an untouched M3 branch re-averaged | reading refit jitter as a treatment effect | same file |
| Frozen-branch re-averaging | refit jitter leaking into the 3D ablation | `scripts/30_frozen_m4_ablation.py` |
| Environment gate `env.assert_can_append()` | appending rows produced under a different library set | `src/cycpep/env.py` |
| Deliberately breaking each verifier | a check that silently never runs | `tests/test_verifiers.py` |

### Conformal prediction intervals were calibrated, then not shipped

`scripts/17_uncertainty.py` calibrated split-conformal intervals
(`results/17_uncertainty/`). They cover at their nominal rate on every split
that has a validation fold, and as low as **1.9 %** on
`publication_holdout_2013_CHUGAI`, which has none. An interval that cannot be
calibrated for the molecule in front of you is not shipped. The served
`Prediction` object therefore exposes no uncertainty field, and a test enforces
that.

### Test suite

Measured in this repository on 2026-12-03, with `pytest` reading `pytest.ini`:

```
71 passed, 102 skipped, 0 failed      (173 collected)
```

The same 173 tests, run in the private working repository where the source data
and the model artifact are present:

```
173 passed, 0 skipped, 0 failed
```

The 102 skips are the price of not redistributing the data. They are not
cosmetic: the skip hook in `tests/conftest.py` fires **only** for a missing path
under the project's `data/` or `artifacts/` directories; a `FileNotFoundError`
or `RuntimeError` about anything else still fails. That behaviour is itself
covered by a test.

---

## Limitations

* **This repository cannot run inference.** The weights and the
  applicability-domain fingerprint reference are withheld. See
  [What this repository cannot do](#what-this-repository-cannot-do).
* **No state-of-the-art claim.** No external benchmark was run and no published
  model was retrained for comparison.
* **The negative result is specific.** "MD ensemble features did not help" holds
  for these representations, this cohort, this protocol and these splits. It is
  not a general statement about 3D information.
* **PAMPA only.** The same source data shows PAMPA and Caco-2 disagreeing by up
  to 4.83 log units on 256 paired molecules
  (`results/01_audit/assay_paired_disagreement.csv`). Nothing here transfers to
  cell assays, uptake or bioavailability.
* **Censored measurements were dropped** (373 rows at a detection limit), so the
  low-permeability tail is under-represented.
  `scripts/13_censored_sensitivity.py` measures what that choice costs.
* **Stereochemistry is incomplete in the source.** D/L configuration is unstated
  for at least one residue in 48 % of the cohort, and M3 demonstrably uses
  stereochemistry inside the training distribution.
* **Generalisation across publications is poor.** On
  `publication_holdout_2013_CHUGAI` the deployed arm scores MAE 1.98 against a
  constant baseline's 0.97. The model is worse than guessing there.
* **No per-molecule uncertainty is served**, for the reason given above.
* **No independent retraining from scratch** was performed as part of the final
  external review.
* **Hyperparameters were never tuned.** Absolute scores would be higher with a
  search; the arm-to-arm comparison would be dirtier.
* **The recorded `self_verification.csv` test line is stale.** It says "160
  passed", from an earlier run; the suite now has 173 tests and all 173 pass in
  the working environment. The row is kept rather than edited.

---

## Install and run

Python **3.12.13**. The environment is pinned because the results depend on it.

```bash
git clone <this repository>
cd cyclic-peptide-permeability
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`torch` is deliberately left out of `requirements.txt`: the measured build is
`2.6.0+cu124`, which is not on PyPI. Install it from the matching index if you
need M2, M3 or M5:

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```

`streamlit` is likewise not pinned here; install it only if you want the
application: `pip install streamlit`.

### Why RDKit is pinned to exactly 2026.03.4

`rdkit==2026.3.4` is an exact pin, not a floor. `Descriptors._descList` has had
**208, 210 and 217** entries across RDKit releases. Code that builds a
descriptor block against one list and runs against another does not raise; it
returns different numbers in the same column positions. So:

* `src/cycpep/env.py` hashes the descriptor-name list and records the sha256 in
  every manifest and every exported artifact
  (`c2f5cfec352b5ec78f981e6df71d541a45e93852d32325695e965ad561de5147`, 217
  descriptors, one blocked by name);
* `Predictor.__init__` compares that hash on load and refuses to be trusted when
  it differs;
* `env.assert_can_append()` refuses to add rows to a results directory that a
  different environment produced.

This project was bitten by exactly this: a 72-minute queue once ran under a
conda base interpreter instead of the project venv, and the existing guard
passed because the descriptor-list hash happened to be identical across those
two releases. Two conclusions were retracted. The full account is in
`AI_ASSISTED_DEVELOPMENT.md`.

### Run the tests

```bash
export PYTHONPATH=src
python -m pytest tests          # do not add -q: pytest.ini already sets it
```

### Regenerate the figures

Everything needed for this is in the repository:

```bash
PYTHONPATH=src python scripts/make_figures.py
```

### Run a prediction

```bash
export PYTHONPATH=src
python -c "
from cycpep.predict import Predictor
p = Predictor('artifacts/M0_neardup_component_seed0')
r = p.predict('CC(C)C[C@@H]1NC(=O)[C@H](C)NC(=O)[C@@H](CC(C)C)NC(=O)[C@H](C)NC1=O')
print(r.value, r.units, r.support_status, r.support_reasons)
"
```

Or the Streamlit application, which adds batch input, element and size gates and
a similarity flag:

```bash
PYTHONPATH=src streamlit run app/app.py
```

Both need `artifacts/M0_neardup_component_seed0/model.joblib` and
`ad_reference.npz`, which this repository does not ship. See below -
[The application, running locally](#the-application-running-locally) shows what
the page does once those two files are in place.

### Reproduce the pipeline

The stages run in order and each writes its own directory under `results/`,
together with a manifest holding the input sha256 sums and the environment
fingerprint.

| Step | Script |
|---|---|
| audit the source table | `scripts/01_audit_data.py` |
| build the cohort | `scripts/02_build_cohort.py` |
| build the 23 splits | `scripts/03_make_splits.py` |
| build the feature blocks | `scripts/04_build_features.py` |
| train M0 / M1 / M4 / baseline | `scripts/05_train_tabular.py` |
| train M2 | `scripts/07_train_m2.py` |
| train M3 | `scripts/09_train_m3.py` |
| extract the 4D features | `scripts/23_extract_4d_traj.py`, `24_build_4d_traj_block.py` |
| train M5 with out-of-fold stacking | `scripts/25_train_m5_oof.py` |
| adjudicate M5 | `scripts/29_judge_m5.py` |
| the 3D ablation without retraining | `scripts/30_frozen_m4_ablation.py` |
| judge M3 reproducibility and stereochemistry | `scripts/32_judge_m3_pod.py` |
| export a deployable artifact | `scripts/12_export_model.py` |

The data stages need CycPeptMPDB, which you must obtain yourself under its own
terms (see below). The GPU queue used for M3 is in `scripts/runpod/`.

---

## Deployment model (M0)

**M0 is the exported arm, and the reason is a serving constraint, not a score.**

### Why not M1-M5

1. **Nothing beats M0 by a measurable margin.** Paired, per split, on identical
   rows: M1 vs M0 is separated by the group bootstrap on **0 of 19** splits in
   the `paired3d` condition and **0 of 20** in `base`, when every seed pair must
   agree. M2 and M3 are both *worse* than M0 on the median split (+0.0121 and
   +0.0074 MAE, condition `base`). The whole family spread, 0.0058 MAE, sits
   below M3's own refit jitter of 0.0147.
2. **M1 cannot be served from a SMILES string.** Its `monomer_counts` block is
   386 columns derived from the source's monomer sequence, and its `peptide`
   block appends 8 `seq_*` columns from that same sequence. A SMILES string does
   not carry a monomer sequence. Filling those 394 columns with zeros would hand
   the model a vector hundreds of features short of the one it was trained on,
   and it would look like it worked. `Predictor._features` raises instead.
3. **M0's two blocks are a pure function of the SMILES string.** `rdkit2d` (216)
   and `morgan_chiral` (2,048) = 2,264 columns, all recomputable at inference
   time. That is the entire argument.
4. M2 needs a HELM monomer sequence; M3 and M5 need a GPU and do not reproduce
   bit-for-bit without `--deterministic`.

### What the exported artifact scored

*Condition: a **single** held-out split, `neardup_component_seed0`, seed 0;
5,832 fitted structures, 1,029 test structures. This is one split, not a
benchmark average. Source: `artifacts/M0_neardup_component_seed0/model_card.json`.*

| MAE | 95 % CI | RMSE | R² | Spearman | median baseline MAE |
|---:|---|---:|---:|---:|---:|
| **0.3385** | 0.3129 - 0.3654 | 0.4767 | 0.6789 | 0.8307 | 0.6657 |

The `limits` list inside that same `model_card.json` quotes
`publication_holdout_2013_CHUGAI` as "MAE 1.96 vs 0.97". That is the **mean**
over the three seeds; [Results section 1](#results) quotes the **median** of the
same three runs, 1.9823. Two conventions, both stated, neither adjusted to match
the other.

### What the served model does before it answers

`src/cycpep/predict.py` and `app.py`:

* parse the SMILES; an unparsable string is refused, and so is the empty string,
  which RDKit parses into a *valid* zero-atom molecule (that bug shipped once
  and is now a regression test);
* refuse elements the model never saw. The training set holds
  `{Br, C, Cl, F, N, O, S}`; silicon and boron are refused outright, because a
  fingerprint-similarity check alone cannot see them;
* compare heavy-atom count, molecular weight, macrocycle size and amide count
  against the ranges of the fitted rows and return a `support_status` of
  `supported` / `unverified` / `unsupported` with its reasons. **Every threshold
  is read from the artifact, never typed into the code;**
* report nearest-neighbour Tanimoto to the training set;
* report the assay and the unit from the artifact schema, because a permeability
  number without its assay label is unusable - this data shows PAMPA and Caco-2
  disagreeing by up to 4.83 log;
* return **no** uncertainty interval, for the reason given in
  [Validation](#validation).

The support judgement never changes `ok` and never changes `value`. It is a
separate statement about whether that number is supported by anything measured.

### The application, running locally

The screenshots below were taken from `app/app.py` running on a machine that
holds the withheld weights. They are in the repository because the repository
cannot produce them.

**What a clone of this repository gives you:** every script, the model and
feature code, all result CSVs, the four figures and the script that redraws
them, the test suite, and the deployment metadata (`model_card.json`,
`schema.json`, `model.json`, `ad_support_reference.npz`).

**What it does not give you:** `model.joblib` and `ad_reference.npz`. Without
those two files `Predictor.available()` finds nothing and the page stops at *"No
exported model found."* It does not fall back to a stub and it does not return a
number. Inference is a **local** capability of this project, not a public one,
and these screenshots are the evidence for the part you cannot run.

**A single prediction.**

![The application returning a prediction](docs/screenshots/app_01_predict.png)

The input is cyclosporine A, a marketed drug whose structure is public. The page
returns the value, the unit it is in, the conversion to Papp, and the Tanimoto
similarity to the nearest training molecule. That last number is **0.896** here,
so this is nearly a lookup rather than a generalisation - the page reports it
instead of hiding it. The sidebar names the arm, the split it was fitted on, and
the held-out MAE with its 95 % CI, so no number on the page is quoted without
its condition.

**An input the model refuses.**

![The element gate refusing an input](docs/screenshots/app_02_refusal.png)

A silicon-containing molecule is refused outright, not flagged. The Morgan
fingerprint has no bit for silicon, so a similarity check cannot see the
problem; that is why the element gate runs before the similarity gate.

**A list.**

![Batch prediction over four inputs](docs/screenshots/app_03_batch.png)

Four inputs: three answered, one refused, each with its nearest-neighbour
similarity - 0.896 for the cyclic peptide, 0.283 for a generic cyclic
tetraglycine, 0.146 for caffeine. A prediction at 0.146 similarity is an
extrapolation, and the column says so on the same row as the number.

No cohort molecule and no measured permeability value appears in any of these
screenshots. Every input was typed in by hand from a public reference structure.

---

## What this repository cannot do

**This repository cannot run inference on its own.** That is deliberate and it
is not hidden.

| Withheld file | Size | Why |
|---|---:|---|
| `artifacts/M0_neardup_component_seed0/model.joblib` | 2,049,161 B | a model fitted on a dataset with no redistribution grant may be read as a derivative of it |
| `artifacts/M0_neardup_component_seed0/ad_reference.npz` | 400,162 B | holds **Morgan fingerprints of 5,832 training molecules** (5,832 x 2,048 bits) |
| `artifacts/M1_neardup_component_seed0/` (all files) | ~2.3 MB | same, and M1 is not servable from SMILES anyway |
| `data/`, all per-molecule predictions | - | raw PAMPA measurements |

What **is** shipped, and why it is safe:

| Shipped | Content | Judgement |
|---|---|---|
| `artifacts/M0_neardup_component_seed0/ad_support_reference.npz` | 3,454 B. Inspected directly: 16 arrays, **all scalars or short strings** - molecular-weight min/max, largest-ring min/max, amide-count min/max, heavy-atom min/max, the fitted row count (5,832), a similarity floor, and provenance strings. **No fingerprints, no identifiers, no individual measurements.** | **Included.** These are aggregate ranges over 5,832 rows, which is the category this project publishes. The reason `ad_reference.npz` is withheld - a per-molecule fingerprint matrix - does not apply to it, and it documents the input gate the served model actually applies. |
| `model_card.json`, `schema.json`, `model.json` | the deployment contract, the environment hash and the held-out scores | **Included.** Aggregates and metadata only. One absolute path was replaced with `<repo-root>`. |

### What you need to make inference work

1. **The model weights.** Either request `model.joblib` and `ad_reference.npz`
   from the author, or rebuild them: obtain CycPeptMPDB under its own terms, run
   `scripts/02_build_cohort.py`, `03_make_splits.py`, `04_build_features.py`,
   `05_train_tabular.py`, then `12_export_model.py`. The split name and seed are
   in `model_card.json`, and the cohort sha256
   (`d143f382bb89a19a7781...`) lets you confirm you rebuilt the same cohort.
2. **The pinned environment**, or the descriptor hash gate will refuse to trust
   the result.

Partial artifacts are not shipped as a stub: `Predictor.__init__` loads
`model.joblib` first, so a directory without it fails immediately rather than
pretending.

---

## Data sources and licences

| | Terms | Status |
|---|---|---|
| **CycPeptMPDB v1.2** (PAMPA data) | **No licence declared.** The project home, download, usage and contact pages carry no licence statement or redistribution terms. | **Could not be confirmed.** A check in 2026-11 found no terms; a later attempt to reach the site failed with a TLS error, so **the current terms have not been verified by this project**. Absence of a licence is not permission, so the data is treated as *usable for research with citation, not redistributable*. |
| **CycPeptMPDB-4D v3** (MD trajectories) | **CC BY 4.0** - redistribution permitted with attribution. DOI [10.5281/zenodo.21274695](https://doi.org/10.5281/zenodo.21274695) | Confirmed. The archive is not mirrored here because the extracted features are row-aligned to CycPeptMPDB labels, which would route around the line above. |
| **This code** | **MIT** (`LICENSE`) | Covers the code only. Not the data and not the weights. |

Citations:

* CycPeptMPDB: doi:[10.1021/acs.jcim.2c01573](https://doi.org/10.1021/acs.jcim.2c01573)
* CycPeptMPDB-4D: doi:[10.1038/s41597-026-07984-9](https://doi.org/10.1038/s41597-026-07984-9)

Full reasoning, and the exact list of what was excluded: `DATA_LICENSE.md` and
`results/WITHHELD.md`.

Dependencies - RDKit (BSD-3), PyTorch (BSD-3), scikit-learn (BSD-3), XGBoost
(Apache-2.0), LightGBM (MIT), pandas, NumPy, SciPy (BSD-3), Streamlit
(Apache-2.0) - are all redistributable and none are vendored here.

---

## AI-assisted development

This project was built with AI coding agents, and `AI_ASSISTED_DEVELOPMENT.md`
records that honestly, including **nine errors the agent made** and how each one
surfaced. Two of them - a miscounted trajectory total and an empty-SMILES bug in
the served model - were caught only because the project owner asked for a
specific check.

The short version: the owner set the research question, approved scope and
spending, and made every judgement about what the results mean. The agents wrote
most of the implementation, ran the experiments, and drafted documentation.
Automation bought speed and did not reduce the verification burden; output
arrived faster than it could be checked, which is why the controls, asserts and
deliberate failure injection listed in [Validation](#validation) exist.

This is an independent portfolio project. It was not performed for, reviewed by
or endorsed by any employer.

---

## Repository map

```
src/cycpep/      18 modules: dmpnn.py (402 lines, D-MPNN), monomer_lm.py (353,
                 Transformer), traj4d.py (360, MD features), predict.py (315,
                 serving), dataset.py (264), chem.py, geom3d.py, helm.py,
                 features.py, models.py, splits.py, metrics.py, similarity.py,
                 intervals.py, monomers.py, env.py, paths.py, __init__.py
app/app.py       Streamlit front end for the exported model
scripts/         the numbered pipeline, plus make_figures.py
scripts/runpod/  the GPU queue used for M3 on rented machines
configs/         frozen experiment settings (model.yaml, data.yaml, ...)
tests/           173 tests over 15 files
results/         aggregate result tables, laid out exactly as the pipeline wrote
                 them; results/summary/ holds the flattened cross-stage tables
figures/         the four figures, regenerated from results/ by make_figures.py
docs/            ARCHITECTURE, DATA, RESULTS, ABLATION_STUDY, REPRODUCIBILITY,
                 MODEL_CARD, LIMITATIONS, DEVELOPMENT_LOG, NOT_GENERATED
docs/screenshots/  three captures of app/app.py running locally; not generated
                 by any script in this repository
artifacts/       metadata of the deployed arm; the weights are withheld
```

`docs/NOT_GENERATED.md` lists, deliberately, the figures and tables that were
**not** produced and the reason for each - for example, no per-epoch training
curve exists, because only per-run summaries were kept.

Two notes on reading the tree. `results/` keeps the pipeline's own stage
directories (`results/05_tabular/`, `results/32_judge_pod/`, ...) exactly as the
scripts wrote them, while `results/summary/` holds flattened cross-stage tables
assembled from them; where both carry a number, the stage directory is the
source. And a few comments inside `src/` and `configs/` still point to
`STATUS.md` and `docs/DATA_REPORT.md`, which are working documents of the
private repository and are not published; their public counterparts are the
files in `docs/`.
