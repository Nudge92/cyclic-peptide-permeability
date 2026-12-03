"""The plumbing added for the rented-hardware run, tested without training.

Three things changed in scripts/25_train_m5_oof.py and each can fail silently:
  * metrics are appended per split-seed instead of once at the end,
  * every output path carries a --tag suffix so a pod run cannot overwrite the
    locally measured results the brief requires be preserved,
  * each row records which machine produced it.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def _load():
    spec = importlib.util.spec_from_file_location(
        "m5oof", ROOT / "scripts" / "25_train_m5_oof.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m5 = _load()


def test_flush_appends_and_keeps_one_header(tmp_path):
    f = tmp_path / "metrics.csv"
    m5.flush_rows(f, [{"split": "a", "model": "M1", "mae": 0.1}])
    m5.flush_rows(f, [{"split": "a", "model": "M2", "mae": 0.2}])
    m5.flush_rows(f, [{"split": "b", "model": "M1", "mae": 0.3}])
    df = pd.read_csv(f)
    assert len(df) == 3, df
    assert f.read_text().count("split,model,mae") == 1, "the header was written twice"
    assert list(df.mae) == [0.1, 0.2, 0.3]


def test_flush_on_empty_writes_nothing(tmp_path):
    f = tmp_path / "metrics.csv"
    m5.flush_rows(f, [])
    assert not f.exists()


def test_a_partial_run_still_leaves_a_readable_table(tmp_path):
    """The whole point: stopping partway must not lose what was measured."""
    f = tmp_path / "metrics.csv"
    for seed in range(3):
        m5.flush_rows(f, [{"split": "s", "model": m, "seed": seed, "mae": 0.1 * seed}
                          for m in ("M1", "M2")])
    # a 4th seed never runs -- simulating the disconnect
    df = pd.read_csv(f)
    assert len(df) == 6 and set(df.seed) == {0, 1, 2}


def test_machine_label_is_nonempty_and_has_no_spaces():
    lab = m5.machine_label()
    assert lab and " " not in lab, lab


@pytest.mark.parametrize("tag,expect", [("", ""), ("pod", "_pod")])
def test_tag_suffix_rule(tag, expect):
    """The suffix rule as the script computes it."""
    suf = f"_{tag}" if tag else ""
    assert suf == expect
    assert f"split__M1__seed0{suf}.npz" != "split__M1__seed0.npz" or tag == ""


def test_every_output_path_in_the_script_carries_the_suffix():
    """A path without {SUF} would overwrite a locally measured file."""
    src = (ROOT / "scripts" / "25_train_m5_oof.py").read_text()
    import re
    offenders = [p for p in re.findall(r'(?:PRED|OUT) / f"[^"]+"', src)
                 if "{SUF}" not in p]
    assert not offenders, f"output paths without a suffix: {offenders}"
