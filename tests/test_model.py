
import numpy as np
import pandas as pd
import pytest

from src.preprocessing import EXPECTED_COLUMNS, validate_input
from src.predict import predict_transaction


def create_valid_transaction():
    return pd.DataFrame(
        [[0.0] * 30],
        columns=EXPECTED_COLUMNS
    )


class DummyModel:
    def predict_proba(self, data):
        return np.array([[0.10, 0.90]])


def test_validate_input_accepts_valid_data():
    data = create_valid_transaction()

    result = validate_input(data)

    assert result.shape == (1, 30)


def test_validate_input_rejects_missing_column():
    data = create_valid_transaction()
    data = data.drop(columns=["V14"])

    with pytest.raises(ValueError):
        validate_input(data)


def test_validate_input_rejects_missing_values():
    data = create_valid_transaction()
    data.loc[0, "Amount"] = np.nan

    with pytest.raises(ValueError):
        validate_input(data)


def test_validate_input_rejects_infinite_values():
    data = create_valid_transaction()
    data.loc[0, "Amount"] = np.inf

    with pytest.raises(ValueError):
        validate_input(data)


def test_predict_transaction_returns_fraud():
    data = create_valid_transaction()

    result = predict_transaction(
        data,
        model=DummyModel()
    )

    assert result["prediction"] == 1
    assert result["decision"] == "Fraud"
    assert result["fraud_probability"] == 0.90


def test_predict_transaction_rejects_multiple_rows():
    data = pd.concat(
        [create_valid_transaction()] * 2,
        ignore_index=True
    )

    with pytest.raises(ValueError):
        predict_transaction(
            data,
            model=DummyModel()
        )
