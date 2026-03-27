"""
Smoke tests for the Iris prediction API.

Before exercising the FastAPI app, these tests call
`pipeline.promote_if_better()` to ensure a production model artifact exists
so the `/predict` endpoint has a model to load.
"""
import pipeline

# Ensure a production model exists before creating the API client
pipeline.promote_if_better()

from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    """`/health` returns HTTP 200 and includes `status` and `model_loaded`."""
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert "status" in data
    assert "model_loaded" in data


def test_predict():
    """`/predict` accepts a valid payload and returns a probability [0, 1]."""
    payload = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert "species" in data and "probability" in data and "version" in data
    assert 0.0 <= data["probability"] <= 1.0
