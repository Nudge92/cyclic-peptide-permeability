#!/usr/bin/env python
"""Extract per-frame trajectory features from CycPeptMPDB-4D, resumably.

    python scripts/23_extract_4d_traj.py              # all water + hexane
    python scripts/23_extract_4d_traj.py --limit 200  # a slice, for testing

Writes one row per (source, CycPeptMPDB_ID, solvent) to
``results/23_4d_traj/traj_features.csv``, appending as it goes. Re-running skips
whatever is already in that file, so an interrupted run costs only the work that
was actually lost -- the brief's cache/checkpoint requirement.

Nothing is held in memory across peptides: each zip member is read, reduced to
one row, and dropped. Measured RSS growth over 40 files was 11 MiB.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import signal
import sys
import time
import zipfile
from dataclasses import fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cycpep import traj4d  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ZIP = ROOT / "data" / "raw_4d" / "CycPeptMPDB-4D.zip"
OUT = ROOT / "results" / "23_4d_traj"
CSV_PATH = OUT / "traj_features.csv"
STATE = OUT / "state.json"

NAME_RE = re.compile(r"^(?P<src>.+)_(?P<pid>\d+)_(?P<env>H2O|Hexane|CHCl3)_Traj\.pdb$")

_stop = False


def _on_signal(signum, frame):
    global _stop
    _stop = True
    print(f"\n[{signum}] finishing the current file, then stopping safely "
          f"(rows already written are kept; the next run resumes)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="process at most N files")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--flush-every", type=int, default=25)
    args = ap.parse_args()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    if not ZIP.exists():
        raise SystemExit(f"missing {ZIP}")
    OUT.mkdir(parents=True, exist_ok=True)

    done: set[tuple[str, str, str]] = set()
    if CSV_PATH.exists():
        with open(CSV_PATH, newline="") as fh:
            for row in csv.DictReader(fh):
                done.add((row["source"], row["cycpeptmpdb_id"], row["solvent"]))
        print(f"read {len(done):,} rows from the existing cache - resuming")

    z = zipfile.ZipFile(ZIP)
    todo = []
    for info in z.infolist():
        if "/Trajectories/" not in info.filename or not info.filename.endswith(".pdb"):
            continue
        m = NAME_RE.match(info.filename.rsplit("/", 1)[1])
        if not m:
            print(f"  filename does not match the naming rule, skipped: {info.filename}")
            continue
        key = (m["src"], m["pid"], m["env"])
        if key in done:
            continue
        todo.append((info, key))
    todo.sort(key=lambda t: t[0].file_size)
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(todo):,} files to process ({len(done):,} already done)")
    if not todo:
        print("nothing to do."); return

    cols = ["source", "cycpeptmpdb_id", "solvent", "file"] + \
           [f.name for f in fields(traj4d.TrajFeatures)] + ["seconds", "error"]
    new_file = not CSV_PATH.exists()
    fh = open(CSV_PATH, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=cols)
    if new_file:
        w.writeheader()

    t_start = time.time()
    n_ok = n_err = 0
    for k, (info, key) in enumerate(todo, 1):
        src, pid, env = key
        row = {"source": src, "cycpeptmpdb_id": pid, "solvent": env,
               "file": info.filename, "error": ""}
        t0 = time.time()
        try:
            txt = z.read(info.filename).decode("utf-8", "replace")
            feat = traj4d.features_from_text(txt, sasa_stride=args.stride,
                                             use_gpu=not args.no_gpu)
            row.update(feat.as_dict())
            n_ok += 1
        except Exception as exc:                      # recorded, never silently skipped
            row["error"] = f"{type(exc).__name__}: {exc}"
            n_err += 1
        row["seconds"] = round(time.time() - t0, 4)
        w.writerow(row)
        if k % args.flush_every == 0 or k == len(todo):
            fh.flush(); os.fsync(fh.fileno())
            el = time.time() - t_start
            rate = k / el
            eta = (len(todo) - k) / rate if rate else 0
            print(f"  {k:5d}/{len(todo):,}  {rate:.1f} files/s  "
                  f"eta {eta/60:.0f} min  failed {n_err}", flush=True)
            STATE.write_text(json.dumps(
                {"processed": k, "ok": n_ok, "errors": n_err,
                 "elapsed_seconds": round(el, 1),
                 "files_per_second": round(rate, 3),
                 "updated": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=2))
        if _stop:
            print(f"stopped: saved {k} files.")
            break
    fh.close()
    el = time.time() - t_start
    print(f"\ndone {n_ok:,} / failed {n_err} / {el/60:.1f} min  -> {CSV_PATH}")
    if n_err:
        print("failed rows carry the reason in the error column; none were dropped silently.")


if __name__ == "__main__":
    main()
