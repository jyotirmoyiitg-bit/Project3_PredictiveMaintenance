"""Engine predictive-maintenance app (Streamlit).

Loads the model that the GitHub Actions pipeline commits to models/, collects
the six sensor readings, stores them in a pandas DataFrame and returns the
maintenance decision.

Two ways to score engines:
  * Single engine: type the readings in a form
  * Fleet batch:   upload a CSV with one row per engine and download the result

Run locally from the repository root:
    streamlit run app/app.py

Dependencies for deployment are in app/requirements.txt.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
REPO_URL = "https://github.com/jyotirmoyiitg-bit/Project3_PredictiveMaintenance"

# Input widgets: label, unit, allowed range, default (dataset median) and step.
# The allowed range covers the range seen in the training data.
INPUTS = {
    "engine_rpm":       {"label": "Engine speed", "unit": "rpm", "min": 0.0, "max": 2500.0, "default": 746.0, "step": 10.0,
                         "help": "Revolutions per minute. Typical range in the data: 440 to 1,320."},
    "lub_oil_pressure": {"label": "Lubricating oil pressure", "unit": "bar", "min": 0.0, "max": 10.0, "default": 3.16, "step": 0.05,
                         "help": "Typical range in the data: 1.9 to 5.1 bar."},
    "fuel_pressure":    {"label": "Fuel pressure", "unit": "bar", "min": 0.0, "max": 25.0, "default": 6.20, "step": 0.1,
                         "help": "Typical range in the data: 3.1 to 12.2 bar."},
    "coolant_pressure": {"label": "Coolant pressure", "unit": "bar", "min": 0.0, "max": 10.0, "default": 2.17, "step": 0.05,
                         "help": "Typical range in the data: 1.1 to 4.4 bar."},
    "lub_oil_temp":     {"label": "Lubricating oil temperature", "unit": "°C", "min": 60.0, "max": 100.0, "default": 76.8, "step": 0.1,
                         "help": "Typical range in the data: 74 to 85 °C."},
    "coolant_temp":     {"label": "Coolant temperature", "unit": "°C", "min": 50.0, "max": 120.0, "default": 78.3, "step": 0.1,
                         "help": "Typical range in the data: 68 to 89 °C. Readings above 120 °C are treated as sensor faults."},
}

# Column names accepted in an uploaded CSV: the model's names and the original dataset headers.
ALIASES = {
    "engine rpm": "engine_rpm",
    "lub oil pressure": "lub_oil_pressure",
    "fuel pressure": "fuel_pressure",
    "coolant pressure": "coolant_pressure",
    "lub oil temp": "lub_oil_temp",
    "coolant temp": "coolant_temp",
}


def model_path(meta: dict) -> Path:
    """The model file to load: XGBoost's portable format when the pipeline wrote one, else the pickle."""
    return MODELS_DIR / (meta.get("portable_model_file") or meta.get("model_file", "best_model.joblib"))


@st.cache_resource(show_spinner="Loading model...")
def load_model(path: str, modified: float):
    """Load the fitted estimator. `modified` makes the cache refresh when the pipeline commits a new model."""
    if path.endswith(".ubj"):
        from xgboost import XGBClassifier
        model = XGBClassifier()
        model.load_model(path)
        return model
    return joblib.load(path)


@st.cache_data
def load_metadata(metadata_path: str, modified: float) -> dict:
    return json.loads(Path(metadata_path).read_text(encoding="utf-8"))


def inputs_to_frame(values: dict, features: list[str]) -> pd.DataFrame:
    """One-row DataFrame with the columns in the order the model was trained on."""
    return pd.DataFrame([{f: float(values[f]) for f in features}], columns=features)


def normalise_columns(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Accept original dataset headers or snake_case names; return the feature columns in model order."""
    renamed = df.rename(columns=lambda c: ALIASES.get(str(c).strip().lower(), str(c).strip().lower().replace(" ", "_")))
    missing = [f for f in features if f not in renamed.columns]
    if missing:
        raise ValueError(f"missing column(s): {', '.join(missing)}")
    out = renamed[features].apply(pd.to_numeric, errors="coerce")
    bad = int(out.isna().any(axis=1).sum())
    if bad:
        raise ValueError(f"{bad} row(s) have missing or non-numeric sensor values")
    return out


def score(model, frame: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Add the fault probability and the decision to a frame of sensor readings."""
    proba = model.predict_proba(frame)[:, 1]
    out = frame.copy()
    out["fault_probability"] = proba.round(4)
    out["prediction"] = (proba >= threshold).astype(int)
    out["decision"] = out["prediction"].map({1: "Maintenance required", 0: "Operating normally"})
    return out


def range_warnings(row: pd.Series) -> list[str]:
    """Readings outside the range the model saw in training (prediction is then an extrapolation)."""
    notes = []
    if row["engine_rpm"] > 2239 or row["engine_rpm"] < 61:
        notes.append("Engine speed is outside the range in the training data (61 to 2,239 rpm).")
    if row["coolant_temp"] > 120:
        notes.append("Coolant temperature above 120 °C was treated as a sensor fault in training. Check the sensor.")
    for col in ("lub_oil_pressure", "fuel_pressure", "coolant_pressure"):
        if row[col] < 0.1:
            notes.append(f"{INPUTS[col]['label']} is close to zero, which often indicates a sensor dropout.")
    return notes


def single_engine(model, meta: dict) -> None:
    features, threshold = meta["features"], float(meta["threshold"])
    st.subheader("Sensor readings")
    with st.form("engine_form"):
        cols = st.columns(3)
        values = {}
        for i, f in enumerate(features):
            spec = INPUTS[f]
            values[f] = cols[i % 3].number_input(
                f"{spec['label']} ({spec['unit']})", min_value=spec["min"], max_value=spec["max"],
                value=spec["default"], step=spec["step"], help=spec["help"], key=f)
        submitted = st.form_submit_button("Predict engine condition", type="primary")

    if not submitted:
        st.info("Enter the six sensor readings and select **Predict engine condition**.")
        return

    frame = inputs_to_frame(values, features)
    st.subheader("Input data")
    st.caption("The readings are stored in a DataFrame with the column order used in training.")
    st.dataframe(frame, hide_index=True, width="stretch")

    result = score(model, frame, threshold).iloc[0]
    proba = float(result["fault_probability"])

    st.subheader("Prediction")
    left, right = st.columns([2, 1])
    with left:
        if result["prediction"] == 1:
            st.error(f"**Maintenance required.** The estimated fault probability is {proba:.1%}, "
                     f"which is at or above the alert threshold of {threshold:.1%}.")
            st.markdown("**Suggested action:** schedule an inspection before the next duty cycle. "
                        "Start with engine speed under load and fuel pressure, the two readings the model weights most.")
        else:
            st.success(f"**Operating normally.** The estimated fault probability is {proba:.1%}, "
                       f"which is below the alert threshold of {threshold:.1%}.")
            st.markdown("**Suggested action:** no inspection needed now. Keep the engine on the routine schedule.")
    with right:
        st.metric("Fault probability", f"{proba:.1%}", delta=f"{(proba - threshold) * 100:+.1f} points vs threshold", delta_color="inverse")
        st.progress(min(max(proba, 0.0), 1.0))

    for note in range_warnings(frame.iloc[0]):
        st.warning(note)


def fleet_batch(model, meta: dict) -> None:
    features, threshold = meta["features"], float(meta["threshold"])
    st.subheader("Score a file of engines")
    st.caption("Upload a CSV with one row per engine. Columns can use the original dataset headers "
               "(for example `Engine rpm`, `Lub oil pressure`) or the model's names (`engine_rpm`, `lub_oil_pressure`). "
               "Extra columns are ignored.")
    template = pd.DataFrame([{f: INPUTS[f]["default"] for f in features}], columns=features)
    st.download_button("Download a CSV template", template.to_csv(index=False), "engine_template.csv", "text/csv")

    upload = st.file_uploader("Engine readings (CSV)", type="csv")
    if upload is None:
        return
    try:
        frame = normalise_columns(pd.read_csv(upload), features)
    except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        st.error(f"Could not use this file: {exc}")
        return

    scored = score(model, frame, threshold)
    flagged = int(scored["prediction"].sum())
    a, b, c = st.columns(3)
    a.metric("Engines scored", f"{len(scored):,}")
    b.metric("Maintenance required", f"{flagged:,}")
    c.metric("Share flagged", f"{flagged / len(scored):.1%}")
    st.dataframe(scored.sort_values("fault_probability", ascending=False), hide_index=True, width="stretch")
    st.download_button("Download predictions (CSV)", scored.to_csv(index=False), "engine_predictions.csv", "text/csv",
                       type="primary")


def sidebar(meta: dict) -> None:
    t = meta["test_at_threshold"]
    with st.sidebar:
        st.header("About the model")
        st.markdown(
            f"- **Algorithm:** {meta['estimator']}\n"
            f"- **Alert threshold:** {float(meta['threshold']):.3f}\n"
            f"- **Test ROC-AUC:** {t['roc_auc']:.3f}\n"
            f"- **Recall (faults caught):** {t['recall']:.1%}\n"
            f"- **Precision (alerts that are real):** {t['precision']:.1%}\n"
            f"- **Trained on:** {meta['n_train']:,} engines\n"
            f"- **Tested on:** {meta['n_test']:,} engines"
        )
        st.caption(f"Model version: commit `{str(meta.get('git_commit', 'unknown'))[:7]}`, "
                   f"scikit-learn {meta['versions']['scikit-learn']}, xgboost {meta['versions']['xgboost']}.")
        st.markdown("**How to read the result**")
        st.caption(f"The threshold is set so the model catches about {meta['target_recall']:.0%} of faulty engines. "
                   "A missed fault costs far more than an extra inspection, so the model leans towards raising an alert. "
                   "Use it to prioritise inspections, not to replace them.")
        st.markdown(f"[Source code and pipeline on GitHub]({REPO_URL})")


def main() -> None:
    st.set_page_config(page_title="Engine Predictive Maintenance", page_icon="🔧", layout="wide")
    st.title("Engine Predictive Maintenance")
    st.write("Predict from six sensor readings whether an engine needs maintenance or is operating normally.")

    if not METADATA_PATH.is_file():
        st.error("The model files are missing from `models/`. Run the pipeline (or `python src/train_model.py`) first.")
        st.stop()
    meta = load_metadata(str(METADATA_PATH), METADATA_PATH.stat().st_mtime)
    path = model_path(meta)
    if not path.is_file():
        st.error(f"`models/{path.name}` is missing. Run the pipeline (or `python src/train_model.py`) first.")
        st.stop()
    model = load_model(str(path), path.stat().st_mtime)
    sidebar(meta)

    tab_single, tab_batch = st.tabs(["Single engine", "Fleet batch (CSV)"])
    with tab_single:
        single_engine(model, meta)
    with tab_batch:
        fleet_batch(model, meta)


main()
