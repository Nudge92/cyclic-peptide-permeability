# Development log — failures, errors, open problems

## Questions closed, and left open

| Question | Status |
|---|---|
| Does the 4D ensemble beat the 2D baseline? | **Closed — no.** Seven arms, all worse |
| Does fusion beat the best single branch? | **Closed — not demonstrably.** 0.0130 gap (0.0149 paired); separated on 3 of 7 splits, 2 of them favouring the average, and the gap is below M3's refit jitter |
| Does M3 use stereochemistry? | **Closed within-distribution** (12/12, p = 0.0005); open on holdouts |
| Why is M3 non-deterministic? | **Closed to a category** — CUDA kernels; fixed by a flag |
| Why is the `no_3d` subgroup harder? | Open |
| Why does CHUGAI 2013 collapse? | Open — earlier analysis concluded "not identifiable" |
| Epoch-level training history | Not recoverable without retraining |

## Errors found and fixed

Each was caught by measurement, not by inspection.

1. **Wrong Python interpreter for a 72-minute queue.** The environment guard
   passed because the RDKit descriptor hash is identical across the two releases
   involved. Two conclusions were retracted, the outputs quarantined, and a
   stronger guard added and tested in both directions. After rerunning, both
   conclusions returned with the same sign — but they were re-established from
   new measurements rather than un-retracted.

2. **Ablation judged against the wrong yardstick** (global maximum jitter
   instead of per-split). Corrected, plus a size-independent sign test.

3. **`metrics.csv` overwritten down to one row** by running a single-split
   control through a script that rewrites the CSV wholesale. Restored from a
   frozen copy, sha256 verified.

4. **Local GPU shared with another job.** Yielded; the other job immediately
   claimed 6,784 MiB, so the contention was real.

5. **`pkill -f` killed its own ssh session** — the pattern matched the ssh
   command line.

6. **A watcher missed a finished job.** `grep -c` exits 1 on zero matches, so
   `|| echo -1` fired too and the idle value became `"0\n-1"`. Six minutes of
   paid GPU time. After fixing, the logic was checked with a positive and a
   negative case before being trusted.

7. **Two reported numbers were wrong**: "MAE of the seed-mean prediction" mixed
   with "mean of per-seed MAE" (3.8× vs 3.66×), and a trajectory count reported
   from a resumed segment (10,200) rather than the total (10,320).

8. **An empty-input bug in the served model.** An empty string parses into a
   valid zero-atom molecule in RDKit; the model answered −6.56 with soft flags.
   Fixed with a rejection gate plus two regression tests, which were checked by
   disabling the fix and confirming they fail.

9. **A build script deleted hand-written documents** via `rmtree` on its own
   output directory. Hand-written files now live outside it.

## Safeguards that came out of this

| Safeguard | Prevents |
|---|---|
| `env.assert_can_append()` | mixing environments in one results file |
| Positive control (untouched branch) | reading refit jitter as a treatment effect |
| Negative control (OOF embeddings) | "no effect" from an insensitive measurement |
| Frozen-branch re-averaging | retraining jitter inside an ablation |
| Breaking each verifier on purpose | a check that silently never runs |
| Asserts in the number-assembly code | a segment count reported as a total |
| Regression tests | a fixed bug returning |
| Generated output separated from hand-written files | automation deleting manual work |

## Retrieval and cost

Three rented GPUs ran 300 jobs for about **$1.9** total. Results were retrieved
and sha256-verified **before** any machine was shut down; the retrieval script
was tested against a still-running job first, which exposed a race condition
(local count 33 vs remote 32) while it was still cheap to fix.
