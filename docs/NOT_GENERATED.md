# What could not be generated, and why

Nothing was substituted for a result that does not exist.

## 1. `oof_predictions.csv` — not recoverable

The out-of-fold matrix used to fit the meta-learners is a local variable in
`scripts/25_train_m5_oof.py`; only test predictions were written to disk.

Rebuilding it means refitting M1–M4 across 7 splits × 3 seeds × 5 folds (~420
fits). That is retraining, which is out of scope. It would also not be the same
matrix: M3 is not bit-reproducible, so the result would be a *different run*,
not a reproduction.

Provided instead: the OOF construction and leakage controls in
`ARCHITECTURE.md`, and measured evidence that the OOF scheme behaves — the
embedding negative control collapses from 0.41 to 0.92 and 0.48 to 3.13.

## 2. Epoch-level training history — not recorded

Training scripts never wrote per-epoch losses. What survives in `metrics.csv` is
`best_epoch`, `epochs_run` and `best_val_mae`.

`results/summary/training_history.csv` carries those per run (442 rows), and
`figures/` does not plot them as a learning curve, because they are not
one.

To produce real curves, add a per-epoch callback and retrain — preferably M2,
which **is** bit-reproducible, so new curves would not contradict the recorded
numbers. M3 would.

## 3. Feature importance beyond M0 and M1

Only those two artifacts have stored weights. The published
`feature_importance.csv` is read from the saved XGBoost model — no retraining
and no inference. Other arms, and all SHAP values, would require refitting.

## 4. Public inference

The trained weights are withheld pending a redistribution review
(`DATA_LICENSE.md` §3), so this repository **cannot serve predictions on its
own**. The application and its gates are included and tested; running them
requires a locally held artifact.

Three screenshots of the application are included
(`docs/screenshots/`, shown in the README). They were taken from `app/app.py`
running against a locally held artifact, with publicly known structures typed in
by hand: no cohort molecule, no measured value and no file path appears in them.
They are evidence that the application runs; they do not make this repository
able to serve predictions.

## 5. Open research questions

| Question | Status |
|---|---|
| Is 3D redundant with 2D, or actively harmful? | **Unresolved** — these experiments cannot separate the two |
| Why is the `no_3d` subgroup harder? | Unresolved |
| Why does CHUGAI 2013 collapse? | Unresolved |
| Why is the stereo effect unclear on holdouts? | Unresolved (6/8, p = 0.29) |
| Would a tuned 3D-specific model behave differently? | **Not tested** (zero tuning budget) |
