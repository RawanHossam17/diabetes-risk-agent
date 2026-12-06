"""Train the six-feature diabetes classifier and save the model artifact."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "diabetes_prediction_dataset.csv"
MODEL_PATH = ROOT / "artifacts" / "diabetes_model.joblib"
FEATURES = [
    "age",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level",
    "hypertension",
    "heart_disease",
]
TARGET = "diabetes"


def train_and_save_model():
    """Validate the source CSV, train an RF pipeline, and persist it."""
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Training data not found: {DATA_PATH}")

    dataset = pd.read_csv(DATA_PATH)
    missing = [column for column in FEATURES + [TARGET] if column not in dataset.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")
    dataset = dataset[FEATURES + [TARGET]].apply(pd.to_numeric, errors="coerce").dropna()
    if dataset.empty:
        raise ValueError("Dataset has no complete numeric training rows.")
    labels = set(dataset[TARGET].unique())
    if not labels.issubset({0, 1}) or len(labels) != 2:
        raise ValueError(f"{TARGET} must contain both binary labels 0 and 1.")
    for feature in ("hypertension", "heart_disease"):
        if not set(dataset[feature].unique()).issubset({0, 1}):
            raise ValueError(f"{feature} must contain only binary values 0 and 1.")

    x_train, x_test, y_train, y_test = train_test_split(
        dataset[FEATURES],
        dataset[TARGET].astype(int),
        test_size=0.2,
        random_state=42,
        stratify=dataset[TARGET].astype(int),
    )
    pipeline = Pipeline([
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            max_depth=18,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )),
    ])
    pipeline.fit(x_train, y_train)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Saved model: {MODEL_PATH}")
    print(f"Features: {', '.join(FEATURES)}")
    print(f"Training rows: {len(x_train)} | Validation rows: {len(x_test)}")
    print(f"Validation accuracy: {pipeline.score(x_test, y_test):.3f}")
    return pipeline


if __name__ == "__main__":
    train_and_save_model()
