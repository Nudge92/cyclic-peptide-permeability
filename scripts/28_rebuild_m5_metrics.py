#!/usr/bin/env python
"""Rebuild M5's metrics table from the saved per-arm prediction files.

    python scripts/28_rebuild_m5_metrics.py --out results/25_m5_oof/metrics_local.csv

Why this exists. ``scripts/25_train_m5_oof.py`` accumulates its metric rows in a
list and writes ``metrics.csv`` once, after every split has finished. A run
stopped partway therefore leaves no metrics file at all, even though every
prediction it produced is already on disk as
``predictions/<split>__<arm>__seed<k>.npz``. This recomputes the table from
those files, so a partial run is not a lost run.

The numbers here are not re-derived by a second code path: ``metrics.score`` is
the same function the training script calls, applied to the same stored
``y_test`` and ``p_test``. ``n_train`` and ``folds`` are read out of the run log
because the npz does not carry them; where the log does not say, the cell is
left empty rather than guessed. ``fit_seconds`` is per split-seed in the
original and is not recoverable per arm, so it is omitted entirely.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from cycpep import metrics  # noqa: E402

PRED = ROOT / "results" / "25_m5_oof" / "predictions"
LOG = ROOT / "results" / "25_m5_oof" / "run.log"
NAME_RE = re.compile(r"^(?P<split>.+?)__(?P<arm>[^_]+(?:_[^_]+)*)__seed(?P<seed>\d+)\.npz$")
HEAD_RE = re.compile(r"^(?P<split>\S+)\s+train (?P<ntr>\d+) test (?P<nte>\d+)")


def log_header() -> dict[str, dict[str, int]]:
    """n_train / n_test per split, as the run itself printed them."""
    out: dict[str, dict[str, int]] = {}
    if not LOG.exists():
        return out
    for line in LOG.read_text(errors="replace").splitlines():
        m = HEAD_RE.match(line.strip())
        if m:
            out[m["split"]] = {"n_train": int(m["ntr"]), "n_test": int(m["nte"])}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/25_m5_oof/metrics_local.csv")
    ap.add_argument("--machine", default="local_ryzen7700_rtx4060ti",
                    help="label recording WHICH machine produced these numbers")
    args = ap.parse_args()

    files = sorted(PRED.glob("*.npz"))
    if not files:
        sys.exit(f"no prediction files under {PRED}")
    head = log_header()

    rows, bad = [], []
    for f in files:
        m = NAME_RE.match(f.name)
        if not m:
            bad.append(f.name)
            continue
        d = np.load(f)
        y, p = d["y_test"], d["p_test"]
        assert y.shape == p.shape, f"{f.name}: y {y.shape} vs p {p.shape}"
        h = head.get(m["split"], {})
        # the stored test length must agree with what the run logged, or the
        # file does not belong to the split its name claims
        if "n_test" in h:
            assert len(y) == h["n_test"], (
                f"{f.name}: {len(y)} test rows but the log says {h['n_test']}")
        rows.append({"split": m["split"], "model": m["arm"], "seed": int(m["seed"]),
                     "part": "test", "machine": args.machine, "n": len(y),
                     "n_train": h.get("n_train", ""), **metrics.score(y, p)})
    if bad:
        print(f"{len(bad)} files do not match the naming rule - reported, not skipped: {bad[:5]}")

    df = pd.DataFrame(rows).sort_values(["split", "model", "seed"])
    key = df[["split", "model", "seed", "part"]]
    assert not key.duplicated().any(), "the split/model/seed/part key is duplicated"

    out = ROOT / args.out
    df.to_csv(out, index=False)
    n_ss = df.groupby(["split", "seed"]).ngroups
    print(f"{len(df)} rows / {n_ss} split-seed pairs / {df.model.nunique()} arms -> {out.relative_to(ROOT)}")
    print(f"  {df.split.nunique()} splits: {', '.join(sorted(df.split.unique()))}")
    miss = sorted(set(df.model.unique()))
    print(f"  arm: {', '.join(miss)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
