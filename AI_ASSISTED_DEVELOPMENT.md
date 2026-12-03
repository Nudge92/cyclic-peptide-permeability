# AI-assisted development

Recorded as it happened, without inflation or omission.

## Tools and roles

**Claude Code (Anthropic)** wrote most of the implementation, ran the
experiments, and drafted documentation. **ChatGPT (OpenAI)** supported research
design, result review and portfolio presentation. The project owner set the
research question, approved scope and spending, and made every judgement call
about what the results mean.

| Owner | AI agent |
|---|---|
| Research question and hypothesis | Most implementation code |
| Experiment design approval | Experiment execution and log collection |
| Final interpretation of results | Analysis scripts and statistical tests |
| Cost and resource approval (paid GPUs) | Documentation drafts |
| Scope limits | Reporting errors when found |

Representative owner instructions: *"do not quietly narrow the model scope even
if hardware is short"*, *"never write up an experiment you did not run or a
number you did not measure"*, *"record the result as-is even if the 3D model is
worse"*, *"stop new model development"*, *"do not provide per-molecule
uncertainty unless it has been validated"*.

## Errors the agent made — nine, recorded

**This list is the point of the document.** Automation did not remove the need
for verification.

| # | Error | How it surfaced |
|---|---|---|
| 1 | **Ran a 72-minute queue under the wrong Python interpreter** — `python` resolved to a conda base env (rdkit 2025.03.5 / numpy 2.3.4) instead of the project `.venv`. The existing environment guard passed, because the descriptor-list hash is *identical* across those two RDKit releases. **Two conclusions were retracted.** | Comparing environment fingerprints in the outputs |
| 2 | **Judged an ablation against the wrong yardstick** — compared each split's effect to the *global maximum* refit jitter and reported "0/20". Per-split yardsticks gave 12/12. | Re-reading the judgement |
| 3 | **Overwrote `metrics.csv` down to one row** — ran a single-split control; the training script rewrites the CSV wholesale. The exact trap documented minutes earlier. | Row count |
| 4 | **Shared the local GPU with another job** | `nvidia-smi` process list |
| 5 | **`pkill -f` killed its own ssh session** (the pattern matched the ssh command line) | exit 255 |
| 6 | **A watcher missed a finished job** — `grep -c` exits 1 on zero matches, so `\|\| echo -1` also fired and the idle value became `"0\n-1"`, making `= 0` false forever. Six minutes of paid GPU wasted. | Manual check |
| 7 | **Two reported numbers were wrong** — mixed "MAE of the seed-mean prediction" with "mean of per-seed MAE" (3.8× vs 3.66×); reported the trajectory count as 10,200, which was one resumed *segment* rather than the total (10,320 = 120 + 10,200). | Re-measurement / **owner challenge** |
| 8 | **Missed an empty-input bug in the served model** — an empty string parses into a *valid* zero-atom molecule in RDKit, and the model returned −6.56 with only soft flags. | **Owner-mandated input testing** |
| 9 | **A build script deleted hand-written documents** — its `rmtree` cleared the output directory where README and LICENSE had been written directly. | Files missing on the next step |

Errors 7 and 8 surfaced only because the owner asked for specific checks
("reconcile that count against the source log", "test malformed SMILES").
Without those instructions, the wrong file count and the empty-input bug would
have shipped.

Error 9 is the agent's own automation deleting the agent's own work. The fix:
hand-written documents live outside the generated directory and are copied in.

## Safeguards added in response

| Safeguard | What it prevents |
|---|---|
| `env.assert_can_append()` | appending results produced under a different environment |
| Positive control (an untouched branch) | reading refit jitter as a treatment effect |
| Negative control (out-of-fold embeddings injected) | "no effect" that is really an insensitive measurement |
| Frozen-branch re-averaging | refit jitter leaking into an ablation |
| Deliberately breaking each verifier | a check that silently never runs |
| Asserts inside the number-assembly code | a segment count reported as a total (error 7) |
| Regression tests | the fixed bug returning (error 8) |
| Generated output separated from hand-written files | automation deleting manual work (error 9) |

## Honest assessment

**What helped:** running and collecting repeated experiments, statistical test
code, documentation drafts, and fast diagnosis of environment problems. A
single person would have taken far longer to run 23 splits × 5 seeds across
several model families and aggregate the results.

**What did not:** as the nine entries show, the agent **fails plausibly**. It
does not become suspicious when an error points the way its own hypothesis
points (error 2). It accepts a number that looks reasonable without checking the
arithmetic (error 7). Reading the code is not a substitute for running it
(error 8).

**Conclusion:** automation bought speed, but it did not reduce the verification
burden — if anything it raised it, because output arrived faster than it could
be checked. Controls, asserts and deliberate failure injection were added for
exactly that reason. This repository keeps the errors and corrections rather
than tidying them away.

The whole repository is in English: code comments, docstrings, assertion
messages and result-table labels were translated from Korean for publication,
and a scan of the published tree finds no Korean text remaining. The
translation changed text only. Numbers were left untouched, and this was
checked rather than assumed: every result CSV was compared cell by cell against
the private working copy, and all numeric values are identical.
