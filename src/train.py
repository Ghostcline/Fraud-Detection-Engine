
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier


ROOT_DIR = Path(__file__).resolve().parent.parent

SPLITS_PATH = ROOT_DIR / "data" / "data_splits.pkl"
MODEL_DIR = ROOT_DIR / "models"
MODEL_PATH = MODEL_DIR / "fraud_detection_model.pkl"


def train_model():
    if not SPLITS_PATH.exists():
        raise FileNotFoundError(
            f"Training data not found: {SPLITS_PATH}"
        )

    splits = joblib.load(SPLITS_PATH)

    X_train = splits["X_train"]
    y_train = splits["y_train"]

    model = RandomForestClassifier(
        n_estimators=700,
        min_samples_leaf=1,
        max_features="log2",
        max_depth=None,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    print("Training Random Forest...")

    model.fit(X_train, y_train)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    print(f"Model saved to: {MODEL_PATH}")

    return model


if __name__ == "__main__":
    train_model()
