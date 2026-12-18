
from pathlib import Path

import joblib

from .preprocessing import validate_input


ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    ROOT_DIR
    / "models"
    / "fraud_detection_model.pkl"
)

THRESHOLD = 0.24


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def predict_transaction(data, model=None):
    validated_data = validate_input(data)

    if len(validated_data) != 1:
        raise ValueError(
            "Exactly one transaction must be provided."
        )

    if model is None:
        model = load_model()

    probability = model.predict_proba(
        validated_data
    )[:, 1][0]

    prediction = int(probability >= THRESHOLD)

    return {
        "fraud_probability": float(probability),
        "prediction": prediction,
        "decision": (
            "Fraud" if prediction == 1 else "Legitimate"
        )
    }
