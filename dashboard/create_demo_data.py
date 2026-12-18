
from pathlib import Path

import joblib
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent

SPLITS_PATH = ROOT_DIR / "data" / "data_splits.pkl"
MODEL_PATH = ROOT_DIR / "models" / "fraud_detection_model.pkl"
OUTPUT_PATH = ROOT_DIR / "dashboard" / "demo_transactions.json"

THRESHOLD = 0.24


def create_demo_data():

    splits = joblib.load(SPLITS_PATH)
    model = joblib.load(MODEL_PATH)

    X_val = splits["X_val"]
    y_val = splits["y_val"]

    probabilities = model.predict_proba(X_val)[:, 1]

    results = pd.DataFrame({
        "fraud_probability": probabilities,
        "actual_label": y_val.to_numpy()
    }, index=X_val.index)

    # Fraud transaction correctly detected by the model
    fraud_candidates = results[
        (results["actual_label"] == 1) &
        (results["fraud_probability"] >= THRESHOLD)
    ]

    # Legitimate transaction correctly classified
    legitimate_candidates = results[
        (results["actual_label"] == 0) &
        (results["fraud_probability"] < THRESHOLD)
    ]

    if fraud_candidates.empty or legitimate_candidates.empty:
        raise ValueError(
            "Could not find both correctly classified examples."
        )

    # Choose high-confidence examples
    fraud_index = fraud_candidates["fraud_probability"].idxmax()
    legitimate_index = legitimate_candidates["fraud_probability"].idxmin()

    demo_data = {
        "fraud": {
            "actual_label": 1,
            "features": X_val.loc[fraud_index].to_dict()
        },
        "legitimate": {
            "actual_label": 0,
            "features": X_val.loc[legitimate_index].to_dict()
        }
    }

    pd.Series(demo_data).to_json(OUTPUT_PATH, indent=4)

    print("Demo transactions created successfully.")
    print(f"Fraud example probability: {results.loc[fraud_index, 'fraud_probability']:.6f}")
    print(f"Legitimate example probability: {results.loc[legitimate_index, 'fraud_probability']:.6f}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    create_demo_data()
