#!/usr/bin/env python
"""Does the deployed model (M0) and the app actually work? Brief items 4, 5, 6.

    python scripts/37_test_deployment.py

Nothing is trained here. A stored artifact is loaded and asked for predictions.
The result goes to review_package_v2/results/deployment_test.csv.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import fields
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from cycpep.predict import Prediction, Predictor  # noqa: E402

OUT = ROOT / "review_package_v2" / "results"
rows: list[dict] = []


def case(group: str, name: str, smiles: str, expect: str, p: Predictor) -> Prediction:
    t0 = time.time()
    try:
        pred = p.predict(smiles)
        err = ""
    except Exception as e:                                      # noqa: BLE001
        pred, err = None, f"{type(e).__name__}: {e}"
    ms = (time.time() - t0) * 1000
    d = {
        "group": group, "case": name, "smiles": smiles[:70],
        "expected": expect,
        "ok": None if pred is None else pred.ok,
        "value": None if pred is None else pred.value,
        "units": "" if pred is None else pred.units,
        "nn_similarity": None if pred is None else pred.nn_similarity,
        "refusals": "" if pred is None else " | ".join(pred.refusals),
        "flags": "" if pred is None else " | ".join(pred.flags),
        "exception": err, "ms": round(ms, 1),
    }
    rows.append(d)
    state = "rejected" if (pred and not pred.ok) else ("predicted" if pred else "exception")
    print(f"  [{state:4s}] {name:34s} "
          + (f"{pred.value:+.3f}" if pred and pred.value is not None else "—")
          + (f"  flags={d['flags']}" if d["flags"] else "")
          + (f"  refusals={d['refusals']}" if d["refusals"] else "")
          + (f"  {err}" if err else ""))
    return pred


def main() -> int:
    art = ROOT / "artifacts" / "M0_neardup_component_seed0"
    print(f"=== deployment artifact {art.name} ===")
    p = Predictor(art)
    print(f"  environment matches: {p.environment_ok} - training label range "
          f"[{p.y_min:.2f}, {p.y_max:.2f}] - heavy atoms [{p.heavy_min}, {p.heavy_max}]")
    print(f"  allowed elements {sorted(p.elements)}")

    # three real cohort molecules (from data/processed/cohort.csv)
    co = pd.read_csv(ROOT / "data/processed/cohort.csv",
                     usecols=["canonical_smiles", "target"]).dropna()
    real = co.sample(3, random_state=0)

    print("\n--- 1. valid input (real cyclic peptides from the cohort)")
    for i, r in enumerate(real.itertuples(), 1):
        pr = case("normal", f"cohort #{i} (measured {r.target:+.2f})",
                  r.canonical_smiles, "prediction returned", p)
        assert pr is not None and pr.ok, "a real cohort molecule was rejected"

    print("\n--- 2. malformed SMILES")
    for name, smi in [("unclosed bracket", "C1CC(=O"),
                      ("empty string", ""),
                      ("arbitrary text", "not_a_smiles_at_all"),
                      ("impossible valence", "C(C)(C)(C)(C)C")]:
        pr = case("invalid", name, smi, "rejected", p)
        bad = pr is not None and pr.ok
        assert not bad, f"malformed SMILES '{smi}' still returned a prediction"

    print("\n--- 3. outside the training range")
    for name, smi, why in [
            ("contains silicon (element unseen in training)",
             "C[Si](C)(C)CC(=O)NCC(=O)O", "rejected"),
            ("contains boron (element unseen in training)",
             "OB(O)c1ccccc1C(=O)NCC(=O)O", "rejected"),
            ("far below size range (aspirin)", "CC(=O)Oc1ccccc1C(=O)O", "flagged"),
            ("small molecule (caffeine)", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "flagged"),
    ]:
        case("out_of_domain", name, smi, why, p)

    print("\n--- 4. does it refuse to emit per-molecule uncertainty? (brief item 6)")
    pr = p.predict(real.iloc[0].canonical_smiles)
    names = {f.name for f in fields(Prediction)}
    banned = [n for n in names
              if any(k in n.lower() for k in
                     ("uncert", "std", "sigma", "ci", "interval", "confidence",
                      "error_bar", "variance"))]
    print(f"  fields on Prediction: {sorted(names)}")
    print(f"  fields that could be read as uncertainty: {banned if banned else 'none'}")
    assert not banned, f"an uncertainty field is exposed: {banned}"
    rows.append({"group": "uncertainty", "case": "Prediction exposes no uncertainty field",
                 "smiles": "", "expected": "must be absent", "ok": True,
                 "value": None, "units": "", "nn_similarity": None,
                 "refusals": "", "flags": "", "exception": "",
                 "ms": 0.0})

    print("\n--- 5. Streamlit app start-up")
    port = 8599
    proc = subprocess.Popen(
        [str(ROOT / ".venv/bin/python"), "-m", "streamlit", "run",
         str(ROOT / "app/app.py"), "--server.port", str(port),
         "--server.headless", "true", "--browser.gatherUsageStats", "false"],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    ok_app, detail = False, ""
    try:
        import urllib.request
        for _ in range(40):
            time.sleep(1.5)
            if proc.poll() is not None:
                detail = "the process died: " + (proc.stdout.read()[-400:] if proc.stdout else "")
                break
            try:
                with urllib.request.urlopen(
                        f"http://127.0.0.1:{port}/_stcore/health", timeout=3) as r:
                    body = r.read().decode().strip()
                if r.status == 200:
                    ok_app, detail = True, f"health={body} (HTTP 200)"
                    break
            except Exception:                                   # noqa: BLE001
                continue
        else:
            detail = "no health response within 60 s"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    print(f"  [{'OK' if ok_app else 'FAILED'}] streamlit health: {detail}")
    rows.append({"group": "app", "case": "streamlit starts and answers /health",
                 "smiles": "", "expected": "HTTP 200", "ok": ok_app,
                 "value": None, "units": "", "nn_similarity": None,
                 "refusals": "", "flags": "", "exception": "" if ok_app else detail,
                 "ms": 0.0})

    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "deployment_test.csv", index=False)
    n_ref = int(((df.group.isin(["invalid"])) & (df.ok == False)).sum())  # noqa: E712
    print(f"\nvalid {int((df.group=='normal').sum())} - malformed rejected {n_ref}/4 - "
          f"out of domain {int((df.group=='out_of_domain').sum())} - "
          f"app {'OK' if ok_app else 'FAILED'}")
    print(f"-> {(OUT / 'deployment_test.csv').relative_to(ROOT)}")
    return 0 if ok_app else 1


if __name__ == "__main__":
    raise SystemExit(main())
