# Model card — M0 (research prototype)

## What it predicts

PAMPA apparent permeability of a cyclic peptide, as **log10(Papp / cm s⁻¹)**.
Not cellular uptake, not Caco-2, not oral bioavailability.

## Training

| | |
|---|---|
| Source | CycPeptMPDB v1.2, PAMPA rows only |
| Split | `neardup_component_seed0` |
| Fit rows | 5,832 |
| Trees | 676 |
| Representation | RDKit 2D descriptors + chirality-aware Morgan fingerprint |
| Algorithm | XGBoost, one a-priori configuration (no hyperparameter search) |
| Target range seen | **withheld** — the two endpoints are each one molecule's measured value ([`results/WITHHELD.md`](../results/WITHHELD.md)) |

## Measured performance — one held-out split

| MAE | 95 % CI | RMSE | R² | Spearman | n | median baseline |
|---:|---|---:|---:|---:|---:|---:|
| 0.3385 | [0.3129, 0.3654] | 0.4767 | 0.6789 | 0.8307 | 1,029 | 0.6656 |

**This is a single held-out split, not an overall benchmark.** Across 20 split
definitions the same family scores a median MAE of 0.4001, and on publication
holdouts the mean rises to about 0.7395. See `RESULTS.md`.

## Why M0 and not M1

M1's 386 monomer-count features require the source monomer sequence, which a
bare SMILES does not carry. Serving M1 would silently zero-fill a quarter of its
input. The code raises on that path and a test pins the behaviour. On
performance the two were never separated on any split.

## Input gates, in order of decisiveness

| Order | Condition | Action |
|---|---|---|
| 1 | RDKit cannot parse | **reject** |
| 2 | Molecule has zero atoms (empty input) | **reject** |
| 3 | Element absent from the training set (Si, B, …) | **reject** |
| 4 | Heavy-atom count outside 25–122 | flag |
| 5 | Nearest training molecule below 0.50 Tanimoto | flag |

Gate 3 rejects rather than flags because a fingerprint has no bit to represent
an unseen element.

Gate 2 was added after testing, not after reading the code: an empty string
parses into a **valid zero-atom molecule** in RDKit, and the model previously
returned −6.56 for it with only soft flags.

Measured behaviour (`results/summary/deployment_test.csv`):

| Input | Result |
|---|---|
| 3 cohort peptides | predicted (−5.65, −5.10, −6.27) |
| `C1CC(=O` / empty / arbitrary text / bad valence | **4/4 rejected** |
| silicon-containing, boron-containing | **rejected** |
| aspirin, caffeine | flagged, and predicted (−6.207, −6.205) |

> Aspirin and caffeine receive nearly the **same** value. Outside its domain the
> model regresses toward the mean. **Flagged predictions should not be used.**

## No per-molecule uncertainty

None is produced, because none has been validated. A test asserts that the
prediction object exposes no field that could be read as one. The application
shows the model's measured population error instead.

## Availability

The fitted weights and the applicability-domain reference are **not published**
pending a redistribution review (`DATA_LICENSE.md` §3). Inference therefore
requires a locally held artifact; the repository alone cannot serve predictions.
