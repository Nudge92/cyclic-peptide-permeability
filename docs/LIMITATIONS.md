# Known limitations

Every entry below is a **measured** limitation, not a disclaimer.

## 1. The 0.445 "noise floor" is not on the same scale as model MAE

This project repeatedly cites a replicate noise floor of 0.445 log. Checking its
definition against the source:

```
results/01_audit/summary.json, "replicates" block — 50 structures measured 2+ times
  median spread (max − min) = 0.445       max = 2.746       p90 = 1.818
```

(The per-structure table behind that block pairs an InChIKey with its
measurements, so it is withheld; see `results/WITHHELD.md`. The aggregate
figures above are published.)

**0.445 is the distance between two measurements. Model MAE is the distance
between a prediction and a label.** The distance from the midpoint of two
measurements to either one is half that — about **0.22**.

Consequences:

* Model MAE of 0.40 being below 0.445 must **not** be read as "the model is more
  accurate than the measurement". On a common scale the model (0.40) is roughly
  2× worse than measurement reproducibility (≈0.22).
* Figures and tables here quote 0.445 as the earlier runs did. Re-adjudicating
  would require recomputation that is outside the approved scope.
* **The direction of the conclusions does not change**: the 3D effects
  (+0.0014 … +0.0185) and the stereo effect (+0.0265) are far below 0.22 as well.

## 2. Every reported effect is the same order as refit noise

| Quantity | Size |
|---|---:|
| M3 same-seed refit \|ΔMAE\|, median | 0.0147 |
| Seed 0–4 MAE range, median | 0.0450 |
| 3D/4D effects | 0.0014 – 0.0185 |
| Stereochemistry effect, median | 0.0265 |

The conclusion is therefore **"no improvement was observed"**, not "3D is
harmful by X".

## 3. Machine and split family are fully confounded

Shard A took structure-based splits, B the publication holdouts, C the random
groups. Whether the machine moved the results **cannot be separated** from this
data. Each paired comparison closes within one machine, so the comparisons
themselves hold, and determinism held 20/20 on all three.

## 4. 4D coverage is not missing at random

Trajectories exist for **75.2 %** of the cohort (5,160 / 6,861), and the gaps
cluster by publication — some sources are absent entirely. So the matched
comparison is a statement about peptides that have trajectories, not about the
cohort. The `no_3d` subgroup was separately measured to be harder, meaning
missingness itself correlates with difficulty.

## 5. Scaffold blocking is guaranteed only in some split families

From `results/summary/split_manifest.csv`, column `skeleton_blocking_guaranteed`:

| Split family | train/test skeleton overlap |
|---|---:|
| random_group_skeleton ×3, dualblock ×3 | **0** (guaranteed by design) |
| 7 publication holdouts | 0 |
| **publication_holdout_2018_Naylor** | **2** |
| butina_cluster ×3 | 102 – 105 |
| neardup_component ×3 | 108 – 115 |
| random_group_structure ×3 | 260 – 282 |

Butina and near-duplicate splits divide by similarity cluster and near-duplicate
component, not by skeleton — **as designed**; that is why the dual-blocking
splits exist. But their scores must not be read as scaffold-blocked
generalisation.

Naylor's 2 overlaps are structures published in two papers. Naylor is also one
of the splits where the stereo effect exceeded its own jitter, so that reading
carries this caveat.

## 6. What could not be produced

* **Epoch-level learning curves** — per-epoch losses were never written to disk.
  Regenerating them means retraining, which is out of scope, and M3 retraining
  is not bit-reproducible, so new curves would not match the reported numbers.
* **Out-of-fold prediction matrices** — used as meta-learner input and never
  saved.
* **Feature importance / SHAP beyond M0 and M1** — only those two artifacts have
  stored weights.

See `NOT_GENERATED.md`.

## 7. External validity

* One data source, one assay family (PAMPA).
* Transfer to cellular permeability or oral absorption was **not measured**.
* Publication-holdout MAE spans 0.3986 – 1.0574, a 2.7× range. Expected
  performance on a new publication is somewhere in that range, not at an average.

## 8. Zero tuning budget

Every tabular arm uses **one a-priori XGBoost configuration**; no hyperparameter
search was run. This rules out test-set tuning by construction, but it also
means **no arm is at its own best**. "3D does not help" is a statement about this
configuration. A tuned 3D-specific model giving a different answer is not
excluded.

## 9. Built with an AI coding agent

Implementation, analysis and documentation were produced with Claude Code, under
human direction and review. Nine agent errors were caught by measurement and are
recorded in `AI_ASSISTED_DEVELOPMENT.md`. Automation bought speed; it did not
reduce the verification burden.
