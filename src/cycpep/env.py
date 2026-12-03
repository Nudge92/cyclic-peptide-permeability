"""Environment fingerprint and version gate.

Why this exists: RDKit's descriptor list is not stable across releases
(``len(Descriptors._descList)`` has been 208, 210 and 217 in versions this machine
has held). A feature matrix built under one release and consumed under another
silently changes meaning -- the columns line up by position but not by identity.
Every artefact therefore carries this fingerprint, and loaders compare it.
"""
from __future__ import annotations

import importlib.metadata as md
import platform
import sys
from typing import Any

PACKAGES = (
    "rdkit",
    "numpy",
    "pandas",
    "scikit-learn",
    "scipy",
    "xgboost",
    "lightgbm",
    "torch",
    "pytest",
    "matplotlib",
)


def package_versions() -> dict[str, str]:
    out = {}
    for p in PACKAGES:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = "MISSING"
    return out


def rdkit_fingerprint() -> dict[str, Any]:
    from rdkit import rdBase
    from rdkit.Chem import Descriptors

    names = [n for n, _ in Descriptors._descList]
    return {
        "rdkit_version": rdBase.rdkitVersion,
        "n_desc_list": len(names),
        "desc_list_sha256": _sha_of_names(names),
    }


def _sha_of_names(names: list[str]) -> str:
    import hashlib

    return hashlib.sha256("\n".join(names).encode()).hexdigest()


def fingerprint() -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": package_versions(),
        **rdkit_fingerprint(),
    }


def assert_compatible(stored: dict[str, Any], *, strict_rdkit: bool = True) -> None:
    """Raise if the current environment cannot reproduce ``stored``.

    ``strict_rdkit`` compares the hash of the descriptor name list, not just the
    version string: that is what actually determines column identity.
    """
    cur = rdkit_fingerprint()
    if strict_rdkit and stored.get("desc_list_sha256") != cur["desc_list_sha256"]:
        raise RuntimeError(
            "RDKit descriptor list changed since this artefact was built.\n"
            f"  stored: rdkit={stored.get('rdkit_version')} "
            f"n={stored.get('n_desc_list')} sha={str(stored.get('desc_list_sha256'))[:12]}\n"
            f"  current: rdkit={cur['rdkit_version']} "
            f"n={cur['n_desc_list']} sha={cur['desc_list_sha256'][:12]}\n"
            "Descriptor columns would not mean the same thing. Rebuild the features "
            "or install the recorded RDKit version."
        )

#: What has to agree before new results may be appended to an existing set.
#: ``desc_list_sha256`` is NOT enough on its own: rdkit 2025.03.5 and 2026.03.4
#: both report 217 descriptors with the SAME sha, yet they featurise molecules
#: differently.  Measured 2026-12-01, after a queue silently ran under the
#: miniforge base interpreter (python 3.12.11 / numpy 2.3.4 / rdkit 2025.03.5)
#: instead of the project's .venv (3.12.13 / 1.26.4 / 2026.03.4) and produced
#: 170 prediction files that could not be compared with the 93 already there.
APPEND_MUST_MATCH = ("python", "executable", "rdkit_version",
                     "numpy", "torch", "scikit-learn")


def env_mismatch(stored: dict[str, Any]) -> list[str]:
    """Return human-readable lines for every APPEND_MUST_MATCH key that differs.

    Empty list means the current interpreter can extend ``stored``'s results.
    """
    cur = fingerprint()
    out = []
    for k in APPEND_MUST_MATCH:
        a = stored.get(k, stored.get("packages", {}).get(k))
        b = cur.get(k, cur.get("packages", {}).get(k))
        if a is None and b is None:
            continue
        if a != b:
            out.append(f"  {k}: recorded {a!r} != current {b!r}")
    return out


def assert_can_append(manifest_path, *, label: str = "") -> None:
    """Refuse to add results to a directory built by a different environment.

    No manifest yet means nothing to disagree with, so it passes.  Point this at
    the manifest the script itself writes, BEFORE training anything -- the cost
    of stopping here is seconds; the cost of finding out afterwards is the whole
    run, because mixed-environment rows cannot be compared with each other.
    """
    import json
    from pathlib import Path as _P

    f = _P(manifest_path)
    if not f.exists():
        return
    try:
        stored = json.loads(f.read_text()).get("environment", {})
    except (ValueError, OSError) as e:
        raise RuntimeError(f"cannot read {f}: {e}") from e
    bad = env_mismatch(stored)
    if bad:
        raise RuntimeError(
            f"the environment differs from what {f.name} recorded"
            f"{' (' + label + ')' if label else ''}:\n"
            + "\n".join(bad)
            + "\nMixing these rows with the existing results makes the "
              "comparison invalid. Run the recorded interpreter, or change "
              "--tag so the results go to a new directory."
        )
