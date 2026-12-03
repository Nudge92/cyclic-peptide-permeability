# Data

## CycPeptMPDB (primary)

| | |
|---|---|
| Version | v1.2, PAMPA rows only |
| Entries → cohort | 8,466 rows → **6,861 unique structures** |
| Target | log10(Papp / (cm/s)) |
| Filtering | target present → censored excluded → unparseable removed → deduplicated |
| Licence | none declared — treated as **not redistributable** |

The target is defined as log10(P in cm/s) only after verifying the source unit;
it is not log-transformed twice. Censored measurements (373 rows) were excluded
rather than converted into exact values.

Replicates: 50 structures were measured two or more times. The median spread
(max − min) is 0.445 log, the mean 0.709. **Note the scale caveat in
`LIMITATIONS.md` §1** — that spread is not directly comparable to model MAE.

## CycPeptMPDB-4D (trajectories)

| | |
|---|---|
| DOI | 10.5281/zenodo.21274695 (v3) · paper doi:10.1038/s41597-026-07984-9 |
| Licence | CC BY 4.0 |
| Extracted | **10,320 files** = 5,160 peptides × 2 solvents (water, hexane) |
| Frames | 100 per file (min = max = median) |
| Failures | **0** |
| Coverage | 5,160 / 6,861 = **75.2 %** of the cohort |
| Atom range | 66 – 167 |

These are **precomputed public simulations**. No MD was run in this project.

### A reported count that was wrong

An earlier version of this documentation said "10,200 files processed". That was
one **resumed segment**, not the total — the extraction ran in two passes and
the progress counter in `state.json` counts only the current pass
(`run.log` line 1: *"read 120 rows from the existing cache — resuming"*).

The true total is 10,320, confirmed independently four ways: the feature CSV row
count, the archive file count, 5,160 × 2, and 120 + 10,200. The assembly code
now asserts all of these agree. **No conclusion depended on the wrong number** —
the models always read the 10,320-row feature file.

### Cost estimated before downloading

A 40-file pilot measured 0.154 s per file and fitted
`seconds ~ a + b·n_atoms²`, projecting 0.49 h for the full archive. The measured
run took 0.47 h.

### Hydrogen atoms are present

Hydrogen-bond features are computed only because the trajectory PDBs carry
explicit hydrogens and topology. **No feature that could not be computed was
filled with a substitute value.**

## Splits

23 definitions in 5 families: random-group (by structure and by skeleton),
Butina cluster, near-duplicate component, 8 publication holdouts, and combined
scaffold × near-duplicate blocking. Seeds 0–4.

Which families actually block scaffolds is tabulated in `LIMITATIONS.md` §5 —
this matters, and it is not uniform.

## What is not in this repository

Raw assay records, individual predictions carrying `y_true`, joined 4D features,
and the trained weights. See `DATA_LICENSE.md` and `results/WITHHELD.md`.
Acquire the source data independently under its own terms.
