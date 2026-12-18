
import json

from fastapi.testclient import TestClient

from api.main import app


client = TestClient(app)


def test_health_check():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_predict_valid_transaction():
    transaction = {
        "Time": 0,
        **{f"V{i}": 0 for i in range(1, 29)},
        "Amount": 149.62
    }

    response = client.post("/predict", json=transaction)

    assert response.status_code == 200

    result = response.json()

    assert "fraud_probability" in result
    assert "prediction" in result
    assert "decision" in result

    assert 0 <= result["fraud_probability"] <= 1
    assert result["prediction"] in [0, 1]
    assert result["decision"] in ["Fraud", "Legitimate"]


def test_predict_missing_feature():
    transaction = {
        "Time": 0,
        **{f"V{i}": 0 for i in range(1, 29)},
        "Amount": 149.62
    }

    del transaction["V14"]

    response = client.post("/predict", json=transaction)

    assert response.status_code == 422


def test_predict_invalid_type():
    transaction = {
        "Time": 0,
        **{f"V{i}": 0 for i in range(1, 29)},
        "Amount": "hello"
    }

    response = client.post("/predict", json=transaction)

    assert response.status_code == 422


def test_predict_boolean_value():
    transaction = {
        "Time": 0,
        **{f"V{i}": 0 for i in range(1, 29)},
        "Amount": True
    }

    response = client.post("/predict", json=transaction)

    assert response.status_code == 422


def test_predict_infinite_value():
    transaction = {
        "Time": 0,
        **{f"V{i}": 0 for i in range(1, 29)},
        "Amount": 0
    }

    payload = json.dumps(transaction)

    payload = payload.replace(
        '"Amount": 0',
        '"Amount": 1e309'
    )

    response = client.post(
        "/predict",
        content=payload,
        headers={"Content-Type": "application/json"}
    )

    assert response.status_code == 422
