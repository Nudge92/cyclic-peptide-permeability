"""Project paths and config loading. Single source of truth for file locations."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]

CONFIGS = ROOT / "configs"
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"
FIGURES = ROOT / "figures"
DOCS = ROOT / "docs"

CYCPEPT_DIR = DATA_RAW / "cycpeptmpdb"
PEPTIDE_CSV = CYCPEPT_DIR / "CycPeptMPDB_Peptide_All.csv"
MONOMER_CSV = CYCPEPT_DIR / "CycPeptMPDB_Monomer_All.csv"

COHORT_CSV = DATA_PROCESSED / "cohort.csv"
SPLIT_MANIFEST = DATA_PROCESSED / "split_manifest.json"
FEATURE_DIR = DATA_PROCESSED / "features"


def load_config(name: str = "data.yaml") -> dict[str, Any]:
    with open(CONFIGS / name, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def verify_raw(cfg: dict[str, Any] | None = None) -> dict[str, str]:
    """Fail loudly if the raw data is not the audited file.

    Returns the measured checksums. Raises RuntimeError on any mismatch, so that
    a silently re-downloaded or edited source file cannot flow into a result.
    """
    cfg = cfg or load_config()
    exp = cfg["source"]["expected"]
    measured = {}
    for key, path, want in (
        ("peptide_csv_sha256", PEPTIDE_CSV, exp["peptide_csv_sha256"]),
        ("monomer_csv_sha256", MONOMER_CSV, exp["monomer_csv_sha256"]),
    ):
        if not path.exists():
            raise RuntimeError(f"missing raw file: {path}")
        got = sha256(path)
        measured[key] = got
        if got != want:
            raise RuntimeError(
                f"checksum mismatch for {path.name}\n  expected {want}\n  measured {got}\n"
                "The raw data is not the audited version. Re-run the data audit "
                "(scripts/01_audit_data.py) before using it."
            )
    nbytes = PEPTIDE_CSV.stat().st_size
    if nbytes != exp["peptide_csv_bytes"]:
        raise RuntimeError(f"peptide CSV size {nbytes} != expected {exp['peptide_csv_bytes']}")
    return measured


def write_json(path: Path, obj: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, sort_keys=True)
        fh.write("\n")
    return path
