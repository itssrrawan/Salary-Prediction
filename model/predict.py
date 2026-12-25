"""Load the saved pipeline and predict."""
from functools import lru_cache
from pathlib import Path

import joblib

from model.preprocess import preprocess_input

MODEL_PATH = Path(__file__).resolve().parent.parent / "best_model.pkl"


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}. Run the notebook to create it."
        )
    return joblib.load(MODEL_PATH)


def predict_salary(data: dict) -> float:
    features = preprocess_input(data)
    return float(load_model().predict(features)[0])
