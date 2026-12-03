# Results

Every number here comes from a CSV in `results/`, assembled from on-disk
experiment outputs. No retraining was done to produce this document.

## 1. Adding 4D ensemble features did not improve predictive performance

Matched cohort (rows with trajectories in **both** solvents), 16 splits,
median over 3 seeds. `results/summary/metrics.csv`, tag `_paired4d`.

The "vs M1" column below is the **difference between the two median MAEs**. It
is not the paired per-split ΔMAE, which is a different and more informative
quantity: the median over splits of the per-split difference measured on
identical rows. Both are reported, and they differ — the paired figures are
larger. They are in `results/05_tabular/comparisons_paired4d.csv` and in the
README's Results §3 table, together with how many splits the group bootstrap
separates.

| Arm | MAE ↓ | median − M1 median | paired ΔMAE vs M1 |
|---|---:|---:|---:|
| **M1 — 2D descriptors** | **0.3475** | reference | reference |
| M4-static — single-conformer PSA | 0.3488 | +0.0014 | +0.0030 |
| M4-summary — published per-solvent means | 0.3541 | +0.0066 | +0.0115 |
| M4-water — water ensemble | 0.3599 | +0.0124 | +0.0166 |
| M4-ensemble — both ensembles | 0.3612 | +0.0138 | +0.0246 |
| M4-hexane — hexane ensemble | 0.3631 | +0.0156 | +0.0179 |
| M4-all3d — every 3D source | 0.3654 | +0.0180 | +0.0287 |
| M4-delta — solvent response | 0.3660 | +0.0185 | +0.0207 |
| median baseline | 0.5707 | | |

All seven 3D arms score worse than the 2D reference here, and MAE rises as more
3D information is added. That ordering is seven arms in one condition — an
ordering observed, not a dose-response established — and the group bootstrap
separates the individual arms from M1 on between 0 and 9 of the 16 splits
(column in `comparisons_paired4d.csv`). What this table supports is "no 4D arm
improved on 2D". The solvent-response features — the ones the hypothesis rested
on — are the worst-scoring arms measured here.

## 2. Fusion does not clearly beat the best single branch

Seven splits × 3 seeds. `results/summary/fusion_arm_summary.csv`.

| Arm | median MAE | sd | Spearman |
|---|---:|---:|---:|
| branch_mean | 0.4079 | 0.196 | 0.557 |
| feat_fusion | 0.4119 | 0.232 | 0.507 |
| stack (ridge) | 0.4123 | 0.233 | 0.506 |
| **M3** | 0.4209 | 0.231 | 0.513 |
| M4 | 0.4421 | 0.173 | 0.547 |
| M1 | 0.4499 | 0.177 | 0.569 |
| M2 | 0.4642 | 0.260 | 0.429 |
| mlp_fusion | 0.4796 | 0.207 | 0.465 |
| feat_fusion + OOF embeddings (**control**) | 0.9218 | | 0.316 |
| mlp_fusion + OOF embeddings (**control**) | 3.1342 | | 0.177 |

The gap between the best fusion head and the best single branch is **0.0130**
as a difference of medians (**0.0149** as the median paired difference). The
paired bootstrap separates branch_mean from M3 on 3 of the 7 splits, and only 2
of those 3 favour the average: on `publication_holdout_2021_Kelly` the
separation runs the other way (+0.0893, M3 better). The median advantage is also
smaller than M3's own refit jitter (0.0147, §4). The most complex head is the worst. Both negative controls failed
badly, which is what licenses the reading that this protocol can tell a bad
feature from a good one.

## 3. Model families are not distinguishable on this data

All 20 split definitions, median over 3 seeds. `results/summary/metrics.csv`, tag `base`.

| Arm | MAE | Generation |
|---|---:|---|
| M0 | 0.4001 | G1 |
| M3 (local) | 0.4031 | G1 |
| M2 | 0.4034 | G1 |
| M3 (pod rerun) | 0.4044 | G2 |
| M1 | 0.4059 | G1 |
| median baseline | 0.6807 | G1 |

The spread across four model families is **0.0058**, smaller than the
same-seed refit jitter of 0.0147.

## 4. Reproducibility

| Measurement | Value |
|---|---|
| Bit-identical pairs, same seed refit, determinism off | **0 / 60** |
| \|ΔMAE\| median / max | 0.0147 / 0.3779 |
| Largest move in a single prediction | **4.2497 log units** |
| With `--deterministic` | **20 / 20** bit-identical, max diff 0.000e+00 |

See `REPRODUCIBILITY.md`.

## 5. Stereochemistry

Removing chirality and E/Z from the M3 graph (6,861 structures collapse to
3,214 connectivity skeletons). Positive Δ means removing it hurts, i.e. the
model was using it.

| Split family | n | median Δ | positive | sign test p | bootstrap-separated |
|---|---:|---:|---:|---:|---:|
| Within-distribution | 12 | +0.0265 | **12/12** | **0.0005** | 12/12 |
| Publication holdouts | 8 | +0.0341 | 6/8 | 0.29 | 6/8 |

**Inside the training distribution M3 uses stereochemistry. Outside it, this
data cannot say.** Difficulty does not explain the two negative splits: the
Spearman correlation between a split's MAE and its stereo effect is **−0.009
(p = 0.97)**, and the hardest holdout (Faris 2024, MAE 0.962) has the *largest*
positive effect (+0.1817).

## 6. Split difficulty dominates

Per-split mean of per-seed MAE for M3 (pod rerun):

| Easiest | MAE | Hardest | MAE |
|---|---:|---|---:|
| random_group_structure·s1 | 0.2889 | CHUGAI 2013 | 1.0587 |
| random_group_structure·s0 | 0.3011 | Faris 2024 | 0.9665 |
| random_group_structure·s2 | 0.3035 | Furukawa 2016 | 0.8164 |

A **3.66×** range. Reporting one average for "the model" is not meaningful here.
The easiest family is easiest because it does **not** block scaffolds: its train
and test sets share 260–282 skeletons (`results/summary/split_manifest.csv`).

> Note: `figures/01_mae_by_split.png` reports M0 per split, and its footnote
> gives the split-family means of the per-split medians (0.2841 → 0.7415). The
> mean of the per-seed MAEs over the same families runs 0.2849 → 0.7395. Those
> are different quantities; both are stated rather than mixed.
