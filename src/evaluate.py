
from pathlib import Path

import joblib
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)


ROOT_DIR = Path(__file__).resolve().parent.parent

SPLITS_PATH = ROOT_DIR / "data" / "data_splits.pkl"
MODEL_PATH = ROOT_DIR / "models" / "fraud_detection_model.pkl"


def evaluate_model():
    splits = joblib.load(SPLITS_PATH)

    X_val = splits["X_val"]
    y_val = splits["y_val"]

    model = joblib.load(MODEL_PATH)

    probabilities = model.predict_proba(X_val)[:, 1]
    predictions = (probabilities >= 0.24).astype(int)

    print("Confusion Matrix:")
    print(confusion_matrix(y_val, predictions))

    print("\nClassification Report:")
    print(classification_report(y_val, predictions))

    print(
        "Average Precision:",
        average_precision_score(y_val, probabilities)
    )

    print(
        "ROC-AUC:",
        roc_auc_score(y_val, probabilities)
    )


if __name__ == "__main__":
    evaluate_model()
