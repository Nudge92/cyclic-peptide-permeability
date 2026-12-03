#!/usr/bin/env python
"""Fail unless this machine's library versions match the ones recorded locally.

    python runpod/check_env.py runpod/pin_critical.txt

Exists because of a trap this project has already been bitten by: RDKit's
``Descriptors._descList`` has had 208, 210 and 217 entries across releases, and
code that slices it to a fixed width keeps running on the wrong version -- it
just returns different numbers.  A table built on a mismatched pod would look
fine and be incomparable.  Platform and GPU are reported but NOT required to
match: the whole point of renting is that the machine differs, and the metrics
rows carry a ``machine`` column so that difference stays visible.
"""
from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

MUST_MATCH = ["python", "numpy", "pandas", "scipy", "sklearn", "xgboost",
              "lightgbm", "rdkit", "torch", "rdkit_descList_len"]


def observed() -> dict[str, object]:
    import torch
    from rdkit.Chem import Descriptors
    d: dict[str, object] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "rdkit_descList_len": len(Descriptors._descList),
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
    }
    for m in ["numpy", "pandas", "scipy", "sklearn", "xgboost", "lightgbm", "rdkit"]:
        d[m] = getattr(__import__(m), "__version__", "?")
    return d


def main() -> int:
    ref = json.loads(Path(sys.argv[1]).read_text())
    obs = observed()
    bad = []
    for k in MUST_MATCH:
        if k not in ref:
            continue
        if str(obs.get(k)) != str(ref[k]):
            bad.append((k, ref[k], obs.get(k)))
            print(f"  FAIL {k:20s} local {ref[k]}  !=  here {obs.get(k)}")
        else:
            print(f"  ok   {k:20s} {obs.get(k)}")
    print(f"\nmachine (does not need to match): {obs['platform']}")
    print(f"GPU: {obs['gpu']} | cuda available {obs['cuda_available']}")
    if not obs["cuda_available"]:
        print("no GPU visible. Decide whether to run with --device cpu.")
    if bad:
        print(f"\n{len(bad)} version mismatches - numbers produced here cannot be "
              f"compared with the local ones.")
        return 1
    print("\nversions match. The results will be comparable.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
