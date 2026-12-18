
import numpy as np
import pandas as pd


EXPECTED_COLUMNS = [
    "Time",
    *[f"V{i}" for i in range(1, 29)],
    "Amount"
]


def validate_input(data: pd.DataFrame) -> pd.DataFrame:
    """
    Validate incoming transaction data before prediction.
    """

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if list(data.columns) != EXPECTED_COLUMNS:
        raise ValueError(
            "Input must contain exactly the expected 30 features "
            "in the correct order."
        )

    if data.isnull().any().any():
        raise ValueError("Input contains missing values.")

    if not all(
        pd.api.types.is_numeric_dtype(data[col])
        for col in EXPECTED_COLUMNS
    ):
        raise ValueError("All input features must be numeric.")

    if not np.isfinite(data.to_numpy(dtype=float)).all():
        raise ValueError("Input contains infinite or invalid values.")

    return data
