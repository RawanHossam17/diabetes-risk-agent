"""Member 2: train and save the sklearn pipeline to artifacts/diabetes_model.joblib."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/raw/diabetes_prediction_dataset.csv"
MODEL_PATH = ROOT / "artifacts/diabetes_model.joblib"

def train_and_save_model():
    """TODO: load/validate data, preprocess, train, evaluate, and joblib.dump pipeline."""
    raise NotImplementedError("Implement ML training.")

if __name__ == "__main__":
    train_and_save_model()
