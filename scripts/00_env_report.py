#!/usr/bin/env python
"""Stage 0 -- record the machine and the environment. Run this first.

    python scripts/00_env_report.py
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cycpep import env  # noqa: E402
from cycpep.paths import RESULTS, write_json  # noqa: E402


def _sh(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def main() -> int:
    out = RESULTS / "00_env"
    out.mkdir(parents=True, exist_ok=True)

    total, used, free = shutil.disk_usage(Path.home())
    mem_kb = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                mem_kb = int(line.split()[1])
                break
    except OSError:
        pass

    gpu = _sh(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
               "--format=csv,noheader"])
    report = {
        "os": platform.platform(),
        "cpu_count": os.cpu_count(),
        "ram_gib": round(mem_kb / 1024 / 1024, 1) if mem_kb else None,
        "home_disk_free_gib": round(free / 1024**3, 1),
        "home_disk_total_gib": round(total / 1024**3, 1),
        "gpu": gpu,
        "venv": sys.prefix,
        **env.fingerprint(),
    }
    write_json(out / "environment.json", report)
    print(json.dumps(report, indent=2)[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
