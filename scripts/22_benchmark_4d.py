#!/usr/bin/env python
"""Small-scale benchmark before the full 4D trajectory extraction.

    python scripts/22_benchmark_4d.py --n 40

Required by the development brief before any large run: measure throughput, CPU,
RAM, GPU, VRAM and disk, then project the total time and decide whether the job
fits the machine. Writes results/22_benchmark_4d/summary.json.

This machine is shared: a binding-affinity featurisation job is using about five
of the eight physical cores, so the benchmark reports what is *available*, not
what the box could do idle, and the projection uses the measured rate rather
than a theoretical one.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
import zipfile
from pathlib import Path

import numpy as np
import psutil

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cycpep import traj4d  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ZIP = ROOT / "data" / "raw_4d" / "CycPeptMPDB-4D.zip"
OUT = ROOT / "results" / "22_benchmark_4d"


def gpu_state():
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        free, total = torch.cuda.mem_get_info()
        return {"name": torch.cuda.get_device_name(0),
                "vram_total_mib": round(total / 2**20),
                "vram_free_mib": round(free / 2**20),
                "vram_peak_alloc_mib": round(torch.cuda.max_memory_allocated() / 2**20)}
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="files to time")
    ap.add_argument("--stride", type=int, default=1, help="SASA frame stride")
    ap.add_argument("--no-gpu", action="store_true")
    args = ap.parse_args()

    if not ZIP.exists():
        raise SystemExit(f"missing {ZIP}")
    OUT.mkdir(parents=True, exist_ok=True)
    use_gpu = not args.no_gpu

    z = zipfile.ZipFile(ZIP)
    infos = [i for i in z.infolist()
             if "/Trajectories/" in i.filename and i.filename.endswith(".pdb")]
    # Cost scales with atom count, so sample across the size range rather than
    # at random: a random sample of a skewed distribution under-projects.
    infos.sort(key=lambda i: i.file_size)
    idx = np.linspace(0, len(infos) - 1, args.n).round().astype(int)
    sample = [infos[i] for i in dict.fromkeys(idx)]

    proc = psutil.Process(os.getpid())
    print(f"benchmarking {len(sample)} of {len(infos):,} archive trajectories "
          f"(sampled evenly across the size distribution)")
    print(f"GPU in use: {use_gpu} | SASA stride: {args.stride}")

    # warm-up: the first CUDA call pays context creation, which is not a per-file cost
    warm = z.read(sample[len(sample) // 2].filename).decode("utf-8", "replace")
    traj4d.features_from_text(warm, sasa_stride=args.stride, use_gpu=use_gpu)

    rows = []
    rss0 = proc.memory_info().rss
    t_all = time.time()
    for k, info in enumerate(sample, 1):
        t0 = time.time()
        txt = z.read(info.filename).decode("utf-8", "replace")
        f = traj4d.features_from_text(txt, sasa_stride=args.stride, use_gpu=use_gpu)
        dt = time.time() - t0
        rows.append({"file": info.filename, "zip_bytes": info.compress_size,
                     "raw_bytes": info.file_size, "n_atoms": f.n_atoms,
                     "n_frames": f.n_frames, "seconds": dt,
                     "hbond_count_mean": f.hbond_count_mean,
                     "n_donors": f.n_donors})
        if k % 10 == 0 or k == len(sample):
            print(f"  {k:3d}/{len(sample)}  last file {f.n_atoms} atoms {dt:.3f} s")
    total = time.time() - t_all

    sec = np.array([r["seconds"] for r in rows])
    atoms = np.array([r["n_atoms"] for r in rows])
    n_all = len(infos)
    # cost grows with atom count; fit seconds ~ a + b * atoms^2 and project with
    # the archive's real size distribution rather than with the sample mean
    A = np.column_stack([np.ones_like(atoms, float), atoms.astype(float) ** 2])
    coef, *_ = np.linalg.lstsq(A, sec, rcond=None)
    sizes_all = np.array([i.file_size for i in infos], float)
    # raw bytes track atom count linearly; map through the sample's relationship
    p = np.polyfit([r["raw_bytes"] for r in rows], atoms.astype(float), 1)
    atoms_all = np.polyval(p, sizes_all)
    proj = float((coef[0] + coef[1] * atoms_all ** 2).sum())

    summary = {
        "measured_on": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "machine": {
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cpus": psutil.cpu_count(logical=True),
            "load_average": list(os.getloadavg()),
            "ram_total_gib": round(psutil.virtual_memory().total / 2**30, 1),
            "ram_available_gib": round(psutil.virtual_memory().available / 2**30, 1),
            "disk_free_gib": round(psutil.disk_usage(str(ROOT)).free / 2**30, 1),
        },
        "gpu": gpu_state(),
        "settings": {"use_gpu": use_gpu, "sasa_stride": args.stride,
                     "sasa_points": 256},
        "sample": {
            "n_files": len(rows),
            "atoms_min": int(atoms.min()), "atoms_max": int(atoms.max()),
            "seconds_median": float(np.median(sec)),
            "seconds_mean": float(sec.mean()),
            "seconds_min": float(sec.min()), "seconds_max": float(sec.max()),
            "wall_seconds": total,
            "rss_growth_mib": round((proc.memory_info().rss - rss0) / 2**20, 1),
        },
        "projection_full_archive": {
            "n_trajectory_files": n_all,
            "model": "seconds ~ a + b * n_atoms^2, fitted on the sample",
            "coefficients": [float(coef[0]), float(coef[1])],
            "serial_seconds": proj,
            "serial_hours": proj / 3600,
            "note": "one process only; the GPU is the shared resource so running "
                    "several extractors at once would not multiply throughput",
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    import csv
    with open(OUT / "per_file.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    print(f"\nper file: median {np.median(sec)*1000:.0f} ms, "
          f"mean {sec.mean()*1000:.0f} ms, max {sec.max()*1000:.0f} ms "
          f"({atoms.min()}-{atoms.max()} atoms)")
    print(f"RSS growth: {summary['sample']['rss_growth_mib']} MiB")
    if summary["gpu"]:
        print(f"peak VRAM allocated: {summary['gpu']['vram_peak_alloc_mib']} MiB "
              f"/ free {summary['gpu']['vram_free_mib']} MiB")
    print(f"\nprojected for all {n_all:,} files: {proj/60:.0f} min "
          f"({proj/3600:.2f} h)")
    print(f"-> {OUT/'summary.json'}")


if __name__ == "__main__":
    main()
