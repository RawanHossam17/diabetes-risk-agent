"""Inference wrapper for the six-feature diabetes risk model."""
from functools import lru_cache
from pathlib import Path
from typing import Any
import math

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "artifacts" / "diabetes_model.joblib"
FEATURES = (
    "age",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level",
    "hypertension",
    "heart_disease",
)
FEATURE_ALIASES = {
    "age": "age",
    "bmi": "bmi",
    "hba1c": "HbA1c_level",
    "hba1c_level": "HbA1c_level",
    "hb_a1c": "HbA1c_level",
    "blood_glucose": "blood_glucose_level",
    "glucose": "blood_glucose_level",
    "blood_glucose_level": "blood_glucose_level",
    "hypertension": "hypertension",
    "high_blood_pressure": "hypertension",
    "heart_disease": "heart_disease",
    "heart disease": "heart_disease",
}
DISCLAIMER = "Educational risk estimate only; not a medical diagnosis."


@lru_cache(maxsize=1)
def _load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model artifact not found at {MODEL_PATH}. Run `python -m tools.train_ml` first."
        )
    return joblib.load(MODEL_PATH)


def _error(message: str) -> dict[str, Any]:
    return {
        "status": "error",
        "tool": "predict_diabetes_risk",
        "data": None,
        "error": message,
    }


def predict_diabetes_risk(features: dict) -> dict[str, Any]:
    """Predict risk from age, BMI, HbA1c, glucose, hypertension, and heart disease.

    Accepts the dataset column names plus common aliases such as ``hba1c`` and
    ``glucose``. Binary risk flags must be provided as 0/1 or true/false.
    """
    if not isinstance(features, dict):
        return _error("Input must be an object containing all six model features.")

    normalized = {}
    for key, value in features.items():
        alias = str(key).strip().lower()
        canonical = FEATURE_ALIASES.get(alias)
        if canonical is None:
            return _error(f"Unsupported model feature: {key!r}.")
        if canonical in normalized:
            return _error(f"Feature {canonical} was provided more than once.")
        if canonical in ("hypertension", "heart_disease") and isinstance(value, bool):
            number = int(value)
        else:
            if isinstance(value, bool):
                return _error(f"Feature {canonical} must be numeric.")
            try:
                number = float(value)
            except (TypeError, ValueError):
                return _error(f"Feature {canonical} must be numeric.")
        if not math.isfinite(number):
            return _error(f"Feature {canonical} must be a finite number.")
        normalized[canonical] = number

    missing = [name for name in FEATURES if name not in normalized]
    if missing:
        return _error("Missing required model features: " + ", ".join(missing) + ".")

    # Bounds follow the walkthrough's input validation requirements.
    bounds = {
        "age": (1, 120),
        "bmi": (10, 70),
        "HbA1c_level": (3, 15),
        "blood_glucose_level": (50, 400),
    }
    for name, (low, high) in bounds.items():
        if not low <= normalized[name] <= high:
            return _error(f"{name} must be between {low} and {high}.")
    for name in ("hypertension", "heart_disease"):
        if normalized[name] not in (0, 1):
            return _error(f"{name} must be 0 or 1 (no/yes).")

    try:
        frame = pd.DataFrame([[normalized[name] for name in FEATURES],], columns=FEATURES)
        model = _load_model()
        probabilities = model.predict_proba(frame)[0]
        classes = list(model.named_steps["classifier"].classes_)
        probability = float(probabilities[classes.index(1)])
        category = "Low" if probability < 0.30 else "Moderate" if probability <= 0.65 else "High"
        return {
            "status": "success",
            "tool": "predict_diabetes_risk",
            "data": {
                "risk_category": category,
                "probability": round(probability, 4),
                "inputs_used": {name: normalized[name] for name in FEATURES},
            },
            "disclaimer": DISCLAIMER,
            "error": None,
        }
    except Exception as exc:
        return _error(f"Model prediction failed: {exc}")
