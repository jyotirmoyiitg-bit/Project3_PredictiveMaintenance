"""Load the saved model the same way the app does, using only the app's dependencies."""

from __future__ import annotations

from pathlib import Path

import joblib


def load_saved_model(models_dir: Path, metadata: dict):
    portable = metadata.get("portable_model_file")
    if portable:
        from xgboost import XGBClassifier
        model = XGBClassifier()
        model.load_model(models_dir / portable)
        return model
    return joblib.load(models_dir / metadata.get("model_file", "best_model.joblib"))
