"""Smoke tests for the Streamlit app, run headless with streamlit.testing.

They use the model in models/ (in CI: the model the train job just produced),
so a model that the app cannot load or score is caught before it is committed.

Run from the repository root:
    python -m pytest tests -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tests"))
from model_loader import load_saved_model  # noqa: E402

APP = str(REPO_ROOT / "app" / "app.py")
META = json.loads((REPO_ROOT / "models" / "model_metadata.json").read_text(encoding="utf-8"))
FEATURES = META["features"]

# rpm, lub oil pressure, fuel pressure, coolant pressure, lub oil temp, coolant temp
LOW_RPM_ENGINE = [300.0, 3.2, 15.0, 2.2, 76.0, 78.0]    # low speed, high fuel pressure: high risk in the EDA
HIGH_RPM_ENGINE = [1600.0, 3.0, 4.0, 2.2, 84.0, 82.0]   # high speed, low fuel pressure: low risk in the EDA


def run_app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def predict(values: list[float]) -> AppTest:
    at = run_app()
    for feature, value in zip(FEATURES, values):
        at.number_input(key=feature).set_value(value)
    at.button[0].click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def expected(values: list[float]) -> tuple[float, int]:
    model = load_saved_model(REPO_ROOT / "models", META)
    proba = float(model.predict_proba(pd.DataFrame([values], columns=FEATURES))[0, 1])
    return proba, int(proba >= META["threshold"])


def test_app_starts_with_one_input_per_feature():
    at = run_app()
    assert sorted(w.key for w in at.number_input) == sorted(FEATURES)  # widgets are listed column by column
    assert at.title[0].value == "Engine Predictive Maintenance"
    assert len(at.error) == 0


def test_inputs_are_stored_in_a_dataframe_in_training_order():
    at = predict(LOW_RPM_ENGINE)
    frame = at.dataframe[0].value
    assert list(frame.columns) == FEATURES
    assert frame.iloc[0].tolist() == LOW_RPM_ENGINE


def test_high_risk_engine_is_flagged_and_matches_the_model():
    at = predict(LOW_RPM_ENGINE)
    proba, label = expected(LOW_RPM_ENGINE)
    assert label == 1
    assert len(at.error) == 1 and "Maintenance required" in at.error[0].value
    assert at.metric[0].value == f"{proba:.1%}"


def test_low_risk_engine_is_not_flagged_and_matches_the_model():
    at = predict(HIGH_RPM_ENGINE)
    proba, label = expected(HIGH_RPM_ENGINE)
    assert label == 0
    assert len(at.success) == 1 and "Operating normally" in at.success[0].value
    assert at.metric[0].value == f"{proba:.1%}"


def test_metadata_matches_the_saved_model():
    model = load_saved_model(REPO_ROOT / "models", META)
    assert type(model).__name__ == META["estimator"]
    assert 0 < META["threshold"] < 1
    assert list(getattr(model, "feature_names_in_", FEATURES)) == FEATURES
