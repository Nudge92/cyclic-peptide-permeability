#!/usr/bin/env python
"""Sample this machine's resource use, one row per interval.

    python scripts/27_resource_log.py --interval 60 --minutes 240

The local brief asks for the machine to be measured (instruction 1) and for a
``resource_usage.csv`` in the review package. A single snapshot would not show
whether the 8 GB VRAM ceiling was ever hit, so this samples over time and
records every figure it can read, leaving blank what it cannot.

Nothing here is estimated. ``nvidia_smi_absent`` marks rows where the GPU query
failed rather than filling a number in.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "27_resources" / "resource_usage.csv"

FIELDS = ["timestamp", "load_1m", "load_5m", "load_15m", "n_cpu",
          "ram_total_mib", "ram_used_mib", "ram_available_mib",
          "gpu_util_pct", "vram_used_mib", "vram_total_mib", "gpu_temp_c",
          "gpu_procs", "disk_home_free_gib", "note"]


def _meminfo() -> dict[str, int]:
    d = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, _, v = line.partition(":")
        d[k] = int(v.split()[0]) // 1024          # kiB -> MiB
    return d


def _gpu() -> dict[str, object]:
    if not shutil.which("nvidia-smi"):
        return {"note": "nvidia_smi_absent"}
    try:
        q = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,"
             "temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20, check=True).stdout.split("\n")[0]
        util, used, total, temp = [x.strip() for x in q.split(",")]
        p = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20, check=True).stdout.strip()
        procs = ";".join(x.strip().replace(", ", ":") for x in p.splitlines() if x.strip())
        return {"gpu_util_pct": util, "vram_used_mib": used, "vram_total_mib": total,
                "gpu_temp_c": temp, "gpu_procs": procs, "note": ""}
    except Exception as exc:                       # recorded, not hidden
        return {"note": f"gpu_query_failed:{type(exc).__name__}"}


def sample() -> dict[str, object]:
    la = os.getloadavg()
    mi = _meminfo()
    du = shutil.disk_usage(Path.home())
    row = {f: "" for f in FIELDS}
    row.update({
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "load_1m": round(la[0], 2), "load_5m": round(la[1], 2),
        "load_15m": round(la[2], 2), "n_cpu": os.cpu_count(),
        "ram_total_mib": mi["MemTotal"], "ram_used_mib": mi["MemTotal"] - mi["MemAvailable"],
        "ram_available_mib": mi["MemAvailable"],
        "disk_home_free_gib": round(du.free / 2**30, 1),
    })
    row.update(_gpu())
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--minutes", type=float, default=0, help="0 = one sample and exit")
    args = ap.parse_args()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    new = not OUT.exists()
    with open(OUT, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        deadline = time.time() + args.minutes * 60
        n = 0
        while True:
            r = sample()
            w.writerow(r); fh.flush(); os.fsync(fh.fileno())
            n += 1
            if args.minutes <= 0 or time.time() >= deadline:
                break
            time.sleep(args.interval)
    print(f"{n} sample(s) -> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
