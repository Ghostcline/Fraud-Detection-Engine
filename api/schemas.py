
import math
from typing import Annotated

from pydantic import BaseModel, BeforeValidator


def validate_finite_number(value):
    if isinstance(value, bool):
        raise ValueError("Boolean values are not allowed.")

    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise ValueError("Value must be finite.")

    return value


FiniteFloat = Annotated[
    float,
    BeforeValidator(validate_finite_number)
]


class TransactionInput(BaseModel):
    Time: FiniteFloat

    V1: FiniteFloat
    V2: FiniteFloat
    V3: FiniteFloat
    V4: FiniteFloat
    V5: FiniteFloat
    V6: FiniteFloat
    V7: FiniteFloat
    V8: FiniteFloat
    V9: FiniteFloat
    V10: FiniteFloat
    V11: FiniteFloat
    V12: FiniteFloat
    V13: FiniteFloat
    V14: FiniteFloat
    V15: FiniteFloat
    V16: FiniteFloat
    V17: FiniteFloat
    V18: FiniteFloat
    V19: FiniteFloat
    V20: FiniteFloat
    V21: FiniteFloat
    V22: FiniteFloat
    V23: FiniteFloat
    V24: FiniteFloat
    V25: FiniteFloat
    V26: FiniteFloat
    V27: FiniteFloat
    V28: FiniteFloat

    Amount: FiniteFloat
