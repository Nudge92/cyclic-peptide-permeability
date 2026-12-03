"""Streamlit front end for the exported PAMPA permeability model.

    streamlit run app/app.py

Three rules this page follows, from ARCHITECTURE.md and from what the evaluation
actually supports:

* it names the model, the split it was fitted on, and the units of the number;
* it refuses rather than guesses when an input is outside what the model can
  represent, and says which gate refused;
* it shows the error the model *measured* on held-out molecules. It does not
  produce a per-molecule confidence interval, and that is a measured decision:
  conformal intervals were calibrated and checked (scripts/17_uncertainty.py), and
  while they cover at their nominal rate on splits that have a validation fold,
  a borrowed interval covered as little as 3.2 % of one held-out publication at
  90 % nominal, and 1.9 % at 80 %.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from cycpep.predict import Predictor  # noqa: E402

EXAMPLES = {
    "Cyclosporine A":
        "CC[C@H]1NC(=O)[C@H]([C@H](O)[C@H](C)C/C=C/C)N(C)C(=O)[C@H](C(C)C)N(C)C(=O)"
        "[C@H](CC(C)C)N(C)C(=O)[C@H](CC(C)C)N(C)C(=O)[C@@H](C)NC(=O)[C@H](C)NC(=O)"
        "[C@H](CC(C)C)N(C)C(=O)[C@@H](NC(=O)[C@H](CC(C)C)N(C)C(=O)CN(C)C1=O)C(C)C",
    "a small test peptide": "C1CNC(=O)CNC(=O)CNC(=O)CNC(=O)C1",
    "caffeine (not a peptide -- expect flags)": "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
}


@st.cache_resource
def load(directory: str) -> Predictor:
    return Predictor(directory)


st.set_page_config(page_title="Cyclic peptide PAMPA permeability", layout="wide")
st.title("Cyclic peptide PAMPA permeability")

artifacts = Predictor.available()
if not artifacts:
    st.error("No exported model found. Run `python scripts/12_export_model.py` first.")
    st.stop()

choice = st.sidebar.selectbox("Model artifact", artifacts,
                              format_func=lambda p: p.name)
pred = load(str(choice))
card, err = pred.card, pred.measured_error()

st.sidebar.markdown("### This model")
st.sidebar.write(f"**Arm** `{card['arm']}`")
st.sidebar.write(f"**Target** {pred.schema['output']['name']}")
st.sidebar.write(f"**Units** `{pred.schema['output']['units']}`")
st.sidebar.write(f"**Fitted on** {card['trained_on']['n_fit_rows']} molecules, "
                 f"split `{err['split']}`")
st.sidebar.write(f"**Held-out MAE** {err['test_mae']:.3f} "
                 f"(95% CI {err['test_mae_ci95'][0]:.3f}-{err['test_mae_ci95'][1]:.3f}) "
                 f"on n={err['test_n']}")
st.sidebar.write(f"**No-skill baseline** {err['baseline_mae']:.3f}")
if pred.environment_warning:
    st.sidebar.error(pred.environment_warning)

st.info(
    f"The number this page returns is **{pred.schema['output']['units']}** — the "
    "target is already a logarithm and is never transformed again. "
    f"Typical error on held-out molecules of similar chemistry is "
    f"**{err['test_mae']:.2f} log**; the replicate noise floor measured in the "
    "source data is **0.44 log**, so differences below that are not meaningful."
)

tab_one, tab_batch, tab_limits = st.tabs(["One molecule", "A list", "Limitations"])

with tab_one:
    example = st.selectbox("Start from an example, or clear it and paste your own",
                           ["(empty)"] + list(EXAMPLES))
    default = EXAMPLES.get(example, "")
    smiles = st.text_area("Isomeric SMILES", value=default, height=100,
                          help="Stereochemistry is used by the model; "
                               "an unspecified centre changes the prediction.")
    if st.button("Predict", type="primary") and smiles.strip():
        out = pred.predict(smiles.strip())
        if not out.ok:
            st.error("No prediction given.")
            for r in out.refusals:
                st.write(f"- {r}")
        else:
            c1, c2 = st.columns([1, 2])
            c1.metric(pred.schema["output"]["name"], f"{out.value:.2f}",
                      help=pred.schema["output"]["units"])
            c1.caption(f"= Papp {10 ** out.value:.2e} cm/s")
            c2.write(f"**Nearest training molecule**: Tanimoto "
                     f"{out.nn_similarity:.2f}")
            if out.nn_similarity >= 0.9:
                c2.caption("A near-twin of this molecule is in the training set, so "
                           "this is close to a lookup, not a generalisation.")
            for f in out.flags:
                st.warning(f)
            for n in out.notes:
                st.caption(n)
            st.caption("No per-molecule uncertainty is shown. Conformal "
                       "intervals were measured, not skipped: they hold where "
                       "they can be calibrated and fall to 3.2 % coverage on a "
                       "held-out publication, which is the case you would want "
                       "one for. See RESULTS.md section 7.")

with tab_batch:
    text = st.text_area("One SMILES per line", height=180)
    if st.button("Predict all") and text.strip():
        rows = []
        for line in [t.strip() for t in text.splitlines() if t.strip()]:
            o = pred.predict(line)
            rows.append({
                "smiles": line,
                "log10_Papp": None if o.value is None else round(o.value, 3),
                "nn_similarity": None if o.nn_similarity is None
                else round(o.nn_similarity, 3),
                "refused": "; ".join(o.refusals) or "",
                "flags": "; ".join(o.flags) or "",
            })
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True)
        st.download_button("Download CSV", df.to_csv(index=False),
                           "predictions.csv", "text/csv")

with tab_limits:
    st.subheader("What this model does not do")
    for lim in card["limits"]:
        st.write(f"- {lim}")
    st.subheader("Inputs it cannot handle")
    st.write(
        f"- elements outside `{sorted(pred.elements)}` are refused, because the "
        "fingerprint has no way to represent them\n"
        f"- fewer than {pred.heavy_min} or more than {pred.heavy_max} heavy atoms "
        "is flagged as outside the training range\n"
        "- a molecule whose nearest training neighbour is below 0.50 Tanimoto is "
        "flagged as outside the fitted chemistry\n"
        "- non-peptides parse and predict, but nothing about that number is "
        "supported by this evaluation"
    )
    st.subheader("Provenance")
    st.json({"source": card["trained_on"]["source"],
             "split": card["trained_on"]["split"],
             "n_trees": card["trained_on"]["n_trees"],
             "target_range": card["trained_on"]["target_range"],
             "environment": card["environment"]["packages"]})
