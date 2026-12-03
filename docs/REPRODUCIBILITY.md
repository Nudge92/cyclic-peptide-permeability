# Reproducibility

## 1. Measurement setup

300 runs were executed across three rented RTX 2000 Ada machines, **sharded by
split**, so that all four comparisons close inside a single machine — no
comparison crosses hardware.

| Shard | Splits | Runs |
|---|---|---:|
| A | butina_cluster ×3, neardup_component ×3, CHUGAI 2013 | 105 |
| B | 7 publication holdouts (2016–2024) | 105 |
| C | random_group_skeleton ×3, random_group_structure ×3 | 90 |

All 300 outputs were retrieved and sha256-verified. The three manifests agree
exactly on the cohort hash, the split-assignment hash, the model config hash and
all twelve package versions (Python 3.12.13, RDKit 2026.03.4, torch 2.6.0+cu124).

## 2. The same seed does not reproduce

`results/summary/reproducibility_results.csv`

| | |
|---|---|
| Bit-identical pairs | **0 / 60** (20 splits × seeds 0–2) |
| \|ΔMAE\| median | 0.0147 |
| \|ΔMAE\| max | 0.3779 |
| Largest move in one prediction | **4.2497 log units** |
| Per machine | A 0/21 · B 0/21 · C 0/18 |

**"The seed is fixed, so it reproduces" does not hold for M3.** Any claimed
difference smaller than 0.0147 cannot be attributed to the model.

## 3. Cause and remedy

The cause is non-deterministic CUDA kernels: message passing and readout in
`build_dmpnn` use `index_add_` at four call sites, which sums with atomics in
run-dependent order on CUDA.

`fit_m3(..., deterministic=True)` enables
`torch.use_deterministic_algorithms(True)`, `cudnn.deterministic` and
`CUBLAS_WORKSPACE_CONFIG=:4096:8`.

| | Bit-identical | Max prediction diff |
|---|---|---|
| Determinism OFF | 0 / 60 | 4.2497 |
| Determinism ON | **20 / 20** | **0.000e+00** |

**Positive control:** the same equality test marks only 0/60 of the OFF pairs as
identical, so the 20/20 is not an artefact of a check that never fires.

This establishes the *category* of cause. It shows determinism fixes it; it does
not prove `index_add_` alone was responsible.

The flag defaults to **off** so that every result produced before 2026-12-01
still reproduces as recorded.

## 4. Changing the seed ≈ rerunning the same seed

| | Value |
|---|---|
| Seed 0–4 MAE range, median across splits | 0.0450 |
| Same-seed refit jitter, median across splits | 0.0279 |
| Ratio | **1.6×** |

Multi-seed averaging is therefore averaging **non-determinism** more than seed
choice.

## 5. A discarded run, kept on the record

The first attempt (72 minutes) was **discarded in full**: `python` resolved to a
conda base environment (3.12.11 / numpy 2.3.4 / rdkit 2025.03.5 / torch 2.5.1)
rather than the project `.venv` (3.12.13 / 1.26.4 / 2026.03.4 / 2.6.0).

The existing guard `env.assert_compatible()` **passed**, because
`desc_list_sha256` and `n_desc_list = 217` are *identical* across those two
RDKit releases. Neither the length nor the hash is a sufficient version
fingerprint.

Response: 170 predictions and 18 CSV/JSON files were quarantined, the frozen
copies restored (sha256 verified), and `env.assert_can_append()` added — it
compares Python, executable, RDKit, NumPy, torch and scikit-learn, and was
tested in **both** directions. The discarded run is still recorded in
`results/summary/reproducibility_results.csv` under `run_group=G2_local_discarded`.

The retracted figures (0.0097 / 0.1993 / 4.57) remain in the `fit_m3` docstring
as a retraction note. Which numbers were withdrawn, and why, is information the
next reader needs.

## 6. What reproducibility means here

Because `--deterministic` is opt-in and most published M3 numbers were produced
with it off, the honest statement is: **rerunning the same command reproduces
the numbers to within a median of 0.0147 MAE, not bit-for-bit.** Bit-level
reproduction requires the flag, and those numbers differ from the ones reported
here.
