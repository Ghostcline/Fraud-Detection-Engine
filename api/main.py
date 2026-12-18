
import pandas as pd

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .schemas import TransactionInput
from src.predict import predict_transaction, load_model


app = FastAPI(
    title="Fraud Detection Engine",
    description="Machine Learning API for credit card fraud detection",
    version="1.0.0"
)


# Load the trained model once when the API starts
model = load_model()


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError
):
    # Remove raw input values to prevent Infinity/NaN
    # from causing JSON serialization errors.
    errors = []

    for error in exc.errors():
        safe_error = {
            key: value
            for key, value in error.items()
            if key not in ("input", "ctx")
        }

        errors.append(safe_error)

    return JSONResponse(
        status_code=422,
        content={"detail": errors}
    )


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "message": "Fraud Detection API is running"
    }


@app.post("/predict")
def predict(data: TransactionInput):

    transaction = pd.DataFrame([data.model_dump()])

    result = predict_transaction(
        transaction,
        model=model
    )

    return result
