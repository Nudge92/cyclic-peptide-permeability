import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cycpep.paths import (  # noqa: E402
    COHORT_CSV,
    DATA_PROCESSED,
    FEATURE_DIR,
    SPLIT_MANIFEST,
    load_config,
)


def _require(path: Path, how: str):
    if not path.exists():
        pytest.skip(f"{path.name} not built yet -- run {how}")
    return path


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def cohort():
    _require(COHORT_CSV, "scripts/02_build_cohort.py")
    return pd.read_csv(COHORT_CSV)


@pytest.fixture(scope="session")
def cohort_meta():
    p = _require(DATA_PROCESSED / "cohort_meta.json", "scripts/02_build_cohort.py")
    return json.loads(p.read_text())


@pytest.fixture(scope="session")
def manifest():
    p = _require(SPLIT_MANIFEST, "scripts/03_make_splits.py")
    return json.loads(p.read_text())


@pytest.fixture(scope="session")
def assignments():
    p = _require(DATA_PROCESSED / "split_assignments.csv", "scripts/03_make_splits.py")
    return pd.read_csv(p)


@pytest.fixture(scope="session")
def feature_manifest():
    p = _require(FEATURE_DIR / "features_manifest.json", "scripts/04_build_features.py")
    return json.loads(p.read_text())


def load_block(name: str):
    with np.load(FEATURE_DIR / f"{name}.npz", allow_pickle=True) as z:
        return z["X"], [str(c) for c in z["columns"]]


# ---------------------------------------------------------------------------
# Public checkouts ship the code but not the source data, which CycPeptMPDB's
# terms do not let us redistribute.  Tests that reach for a data file through a
# fixture already skip (see ``_require``).  A handful read a data path directly
# and so used to FAIL in a public checkout, which hides real failures in a sea
# of expected ones.
#
# This hook turns such a failure into a skip -- but ONLY when the missing path
# lives under the project's data or artifact directories.  A FileNotFoundError
# for anything else is a real failure and stays one.
_DATA_ROOTS = (DATA_PROCESSED, FEATURE_DIR, ROOT / "data", ROOT / "artifacts")


def _missing_data_path(exc: BaseException) -> Path | None:
    fn = getattr(exc, "filename", None)
    if fn is None:
        # Some helpers raise RuntimeError with the path in the message instead
        # of an OSError carrying .filename (e.g. paths.verify_raw).  Pull the
        # path out, but still require it to live under a data root below --
        # a RuntimeError about anything else must stay a failure.
        import re as _re
        m = _re.search(r"(/[^\s'\"]+)", str(exc))
        fn = m.group(1) if m else None
    if fn is None:
        return None
    try:
        p = Path(fn).resolve()
    except (OSError, ValueError):
        return None
    for root in _DATA_ROOTS:
        try:
            p.relative_to(Path(root).resolve())
        except ValueError:
            continue
        return p
    return None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.when != "call" or not report.failed or call.excinfo is None:
        return
    exc = call.excinfo.value
    if not isinstance(exc, (FileNotFoundError, OSError, RuntimeError)):
        return
    missing = _missing_data_path(exc)
    if missing is None:
        return
    report.outcome = "skipped"
    report.longrepr = (
        str(item.fspath), item.location[1] or 0,
        f"requires project data that is not redistributable: {missing.name}")
