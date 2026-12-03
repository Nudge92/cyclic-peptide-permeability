# Ablation study — the hypothesis was not supported

The hypothesis: *solvent-dependent 3D/4D structural information improves
generalisation*. It was tested four ways. None showed an improvement.

## 1. Matching the comparison first

3D features exist for only part of the cohort. Comparing naively would compare
"peptides that have 3D" against "everything". Every arm was therefore run on the
**same intersection**, enforced by an assert on row identity.

| Tag | Splits | Subset |
|---|---:|---|
| `_paired3d` | 19 | rows with single-conformer 3D geometry |
| `_paired4d` | 16 | rows with MD trajectories in both solvents |
| `_dualblock4d` | 3 | scaffold + near-duplicate dual-blocked splits |

## 2. 4D (MD trajectory) ablation

16 splits × 3 seeds, median. All seven 3D arms score worse than the 2D
reference, and MAE rises as more 3D information is added — an ordering over
seven arms in one condition, not a dose-response established. Full table in
`RESULTS.md` §1; chart in `figures/02_delta_mae_3d_4d.png`.

## 3. Single-conformer 3D ablation

`_paired3d`, 19 splits:

| Arm | MAE |
|---|---:|
| M0 | 0.3912 |
| M4 (two PSA columns) | 0.3938 |
| M1+geom (real geometry) | 0.3955 |
| M1+nonpolar | 0.3956 |
| **M1 (reference)** | **0.3956** |
| M1+delta | 0.3960 |
| M1+both | 0.3981 |
| M1+water | 0.4016 |
| M4geom | 0.4060 |

M1+geom differs from M1 by **0.0001** — two orders of magnitude below the
same-seed refit jitter (0.0147), so this comparison cannot separate the two
arms. On this data, adding real conformer geometry made no measurable
difference; it does not follow that conformer geometry carries no information.

## 4. Removing M4 from the fusion — a confound-free ablation

Of the fusion heads, only `branch_mean` has no meta-learner. So the saved branch
predictions can simply be **re-averaged** with and without M4, giving a
comparison with no retraining jitter in it at all.

Result: the sign flips by split. M4 helps the publication holdouts (Furukawa
+0.0231, Naylor +0.0239) and hurts near-duplicate and Kelly splits (−0.0121,
−0.0105, −0.0410). Median −0.0051; 5 of 7 splits separated by the bootstrap.
**Every |Δ| is under one tenth of the quoted noise floor.**

### Why this was necessary

In the *retrained* `--no-m4` comparison, the M3 branch — which M4 cannot touch —
moved by up to 0.0530, and the stack and feature-fusion changes tracked that
movement at r = +0.94 and +0.83. After removing M3's contribution the residual
was −0.0033 … +0.0012.

**Without that positive control, retraining jitter would have been read as the
M4 effect.**

## 5. Stereochemistry ablation

`M3-nostereo` rebuilds the graphs with no chirality and no E/Z: 6,861 structures
collapse to 3,214 connectivity skeletons. Results and the sign test are in
`RESULTS.md` §5.

### A yardstick error, corrected

The first adjudication compared each split's effect to the **global maximum**
refit jitter and reported "0/20" — a yardstick on which one high-jitter split
masks every other split's effect. The corrected analysis compares each split to
**its own** jitter and adds a sign test, which is independent of effect size and
therefore unaffected by the choice of yardstick.

## 6. Negative controls — they fired

For "no effect" to mean anything, the protocol has to be able to detect a bad
feature. Out-of-fold **embeddings**, which are not comparable across folds, were
injected deliberately:

| Control | MAE | vs the normal arm |
|---|---:|---|
| feat_fusion + OOF embeddings | 0.9218 | 2.2× worse |
| mlp_fusion + OOF embeddings | 3.1342 | 6.5× worse |

The controls failed hard, so the protocol discriminates. The 3D arms still did
not separate — which points more toward **redundancy with what 2D already
encodes** than toward active harm. These experiments cannot distinguish the two.
