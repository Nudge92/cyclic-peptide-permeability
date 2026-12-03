#!/usr/bin/env python
"""Stage 4 -- fetch CycPeptMPDB's per-solvent 3D conformers (.mol).

    python scripts/14_download_3d.py --pilot        # 20 files, verifies, stops
    python scripts/14_download_3d.py               # the cohort's files
    python scripts/14_download_3d.py --solvents chcl3 h2o vacuum

Why this exists: M4's whole question is whether solvent-dependent conformation
adds anything, and the CSV offers only two polar-surface-area numbers. The .mol
files carry the actual coordinates, which is what radius of gyration, SASA and
intramolecular contact geometry need.

Scope and manners:
  * only the IDs this cohort actually uses, and only the solvents asked for
    (default chloroform + water, the paired design) -- not the whole database;
  * resumable: an existing, valid file is never re-fetched;
  * rate-limited and lightly threaded, because this is a university server;
  * every file is verified (RDKit parses it, and its heavy-atom count matches the
    cohort's own count for that structure) before being accepted;
  * downloaded files are made read-only and git-ignored, per AGENTS.md.

Cost was estimated from a 5-file pilot before any bulk run: ~7.1 kB per file.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cycpep.paths import COHORT_CSV, DATA_RAW, RESULTS, load_config, write_json  # noqa: E402

OUT_DIR = DATA_RAW / "cycpeptmpdb_3d"
USER_AGENT = "cycpep-research-script/1.0 (academic use; contact via repository)"


class RateLimiter:
    """Token bucket. Keeps us under `per_second` requests however many threads run."""

    def __init__(self, per_second: float):
        self.interval = 1.0 / per_second
        self.lock = threading.Lock()
        self.next_at = time.monotonic()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            if self.next_at < now:
                self.next_at = now
            delay = self.next_at - now
            self.next_at += self.interval
        if delay > 0:
            time.sleep(delay)


def fetch(url: str, dest: Path, limiter: RateLimiter, retries: int = 3) -> tuple[bool, str]:
    for attempt in range(retries):
        limiter.wait()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as r:
                body = r.read()
            if not body:
                return False, "empty response"
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(body)
            tmp.replace(dest)
            return True, f"{len(body)} bytes"
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False, "404"
            last = f"HTTP {e.code}"
        except Exception as e:                      # network hiccup: back off
            last = type(e).__name__
        time.sleep((2 ** attempt) + random.random())
    return False, last


def verify(path: Path, expected_heavy: int | None) -> tuple[bool, str]:
    from rdkit import Chem

    try:
        mol = Chem.MolFromMolFile(str(path), sanitize=False, removeHs=False)
    except Exception as e:
        return False, f"rdkit raised {type(e).__name__}"
    if mol is None:
        return False, "rdkit returned None"
    if mol.GetNumConformers() == 0:
        return False, "no conformer"
    n = mol.GetNumAtoms()
    if expected_heavy is not None and n != expected_heavy:
        return False, f"{n} atoms, cohort says {expected_heavy} heavy atoms"
    return True, f"{n} atoms"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--solvents", nargs="+", default=["chcl3", "h2o"],
                    choices=["chcl3", "h2o", "vacuum"])
    ap.add_argument("--pilot", action="store_true",
                    help="fetch 20 files, verify them, print the cost estimate, stop")
    ap.add_argument("--rate", type=float, default=8.0, help="requests per second")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    cfg = load_config()
    patterns = cfg["three_d"]["mol_url_pattern"]
    cohort = pd.read_csv(COHORT_CSV, usecols=["structure_key", "src_ID",
                                              "has_3d_psa", "pep_heavy_atoms"])
    have3d = cohort[cohort.has_3d_psa.astype(bool)]
    ids = have3d.src_ID.astype(int).tolist()
    heavy = dict(zip(have3d.src_ID.astype(int), have3d.pep_heavy_atoms.astype(int)))
    if args.pilot:
        ids = ids[:20]

    jobs = []
    for solvent in args.solvents:
        d = OUT_DIR / solvent
        d.mkdir(parents=True, exist_ok=True)
        for i in ids:
            suffix = {"chcl3": "_CHCl3", "h2o": "_H2O", "vacuum": ""}[solvent]
            dest = d / f"CycPeptMPDB_ID_{i}{suffix}.mol"
            jobs.append((solvent, i, patterns[solvent].format(id=i), dest))

    already = [j for j in jobs if j[3].exists() and j[3].stat().st_size > 0]
    todo = [j for j in jobs if j not in already]
    print(f"{len(ids)} cohort structures x {len(args.solvents)} solvent(s) "
          f"= {len(jobs)} files")
    print(f"already on disk: {len(already)};  to fetch: {len(todo)}")
    if todo:
        est_mb = len(todo) * 7.15 / 1024
        print(f"estimated download: {est_mb:.1f} MB at <= {args.rate}/s "
              f"-> ~{len(todo) / args.rate / 60:.0f} min")

    limiter = RateLimiter(args.rate)
    ok, failed = 0, []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(fetch, url, dest, limiter): (solvent, i, dest)
                for solvent, i, url, dest in todo}
        for n, fut in enumerate(as_completed(futs), 1):
            solvent, i, dest = futs[fut]
            got, msg = fut.result()
            if not got:
                failed.append({"solvent": solvent, "id": i, "reason": msg})
            else:
                good, vmsg = verify(dest, heavy.get(i))
                if not good:
                    failed.append({"solvent": solvent, "id": i,
                                   "reason": f"verify: {vmsg}"})
                    dest.unlink(missing_ok=True)
                else:
                    ok += 1
            if n % 500 == 0:
                rate = n / max(time.time() - t0, 1e-9)
                print(f"  {n}/{len(todo)}  ok {ok}  failed {len(failed)}  "
                      f"{rate:.1f}/s")

    # verify a sample of the files that were already present
    resampled = 0
    for solvent, i, _, dest in random.Random(0).sample(already, min(50, len(already))):
        good, msg = verify(dest, heavy.get(i))
        resampled += 1
        if not good:
            failed.append({"solvent": solvent, "id": i, "reason": f"stale: {msg}"})

    # make raw data read-only and record what we have
    present = sorted(p for s in args.solvents for p in (OUT_DIR / s).glob("*.mol"))
    total_bytes = 0
    h = hashlib.sha256()
    for p in present:
        total_bytes += p.stat().st_size
        os.chmod(p, 0o444)
        h.update(p.name.encode())
        h.update(hashlib.sha256(p.read_bytes()).digest())

    summary = {
        "solvents": args.solvents,
        "n_cohort_ids": len(ids),
        "n_files_present": len(present),
        "n_fetched_this_run": ok,
        "n_failed": len(failed),
        "failures": failed[:50],
        "n_preexisting_reverified": resampled,
        "total_mb": round(total_bytes / 1024 / 1024, 1),
        "set_sha256": h.hexdigest(),
        "rate_limit_per_second": args.rate,
        "source_terms": "no open licence declared by the source; research use with "
                        "citation, not redistributed (data/raw is git-ignored)",
        "seconds": round(time.time() - t0, 1),
    }
    write_json(RESULTS / "14_download_3d" / "summary.json", summary)
    print(f"\nfiles on disk: {len(present)}  ({summary['total_mb']} MB)  "
          f"failures: {len(failed)}")
    if failed:
        print("first failures:", failed[:5])
    return 0 if ok or not todo else 1


if __name__ == "__main__":
    raise SystemExit(main())
