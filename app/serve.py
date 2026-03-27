"""
FastAPI application exposing an Iris classifier with Prometheus metrics.

After loading a serialized scikit-learn pipeline from `MODEL_PATH` at startup,
reading model metadata such as the version from `metadata.json` when available,
and registering metrics exported to Prometheus for prediction volume, errors,
and model information, the app exposes:

  * `/health`: Readiness and liveness endpoint reporting model-loaded status
    and version.
  * `/metrics`: HTTP endpoint serving metrics in the Prometheus text format.
  * `/predict`: Single-row Iris prediction endpoint returning a class and
    probability.

Metrics exported to Prometheus include `predictions_total`, which counts
prediction requests, `prediction_errors_total` counting prediction errors,
and `model_info`, a gauge labeled with the loaded model version.
"""
from __future__ import annotations

import os

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field
from prometheus_client import Counter, Gauge, CollectorRegistry, \
    generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import PlainTextResponse

# Load the model bundle at startup
MODEL_PATH = os.getenv("MODEL_PATH", "model/model.joblib")
# Fail fast if the model is missing: better to fail in CI or during
# container startup than to run a "half-alive" service
_bundle = joblib.load(MODEL_PATH)
_pipe = _bundle["pipeline"]
_target_names = _bundle["target_names"]

# Prometheus monitoring setup
registry = CollectorRegistry()
# Total number of prediction attempts
PREDICTIONS = Counter("predictions_total", "Number of prediction requests",
                      registry=registry)
# Total number of prediction errors raised during inference
PREDICT_ERRORS = Counter("prediction_errors_total",
                         "Number of prediction errors", registry=registry)
# Gauge exposing static information about the loaded model, such as its version
MODEL_INFO = Gauge("model_info", "Static info about the loaded model",
                   ["version"], registry=registry)

# Set the version label from metadata.json if available
VERSION = "unknown"
try:
    import json

    meta_path = os.path.join(os.path.dirname(MODEL_PATH), "metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            metadata = json.load(f)
            VERSION = metadata.get("version", "unknown")
except Exception:
    # If metadata cannot be read, keep VERSION="unknown"
    pass

# Mark the loaded model version in the gauge (value 1)
MODEL_INFO.labels(version=VERSION).set(1)


# API Schemas
class Features(BaseModel):
    """
    Input feature vector for an Iris prediction.

    All measurements are required, non-negative, and expressed in centimeters.
    """
    sepal_length: float = Field(..., description="cm")
    sepal_width: float = Field(..., description="cm")
    petal_length: float = Field(..., description="cm")
    petal_width: float = Field(..., description="cm")


class Prediction(BaseModel):
    """
    Prediction output for a single Iris example.

    Includes the predicted class label and its probability in [0, 1].
    """
    predicted_class: str
    probability: float


app = FastAPI(title="MLOps Demo Model", version=VERSION)


@app.get("/health")
def health():
    """
    Health endpoint for orchestration probes.

    Indicates that the service is responsive and that a model was successfully
    loaded at startup. Suitable for readiness and liveness probes in
    orchestration systems.

    Returns:
        JSON object with keys:
            - "status": Always "ok" if this handler is reachable.
            - "model_loaded": True when the model bundle has been loaded.
            - "version": Version string derived from metadata.json,
              if available.
    """
    return {"status": "ok", "model_loaded": True, "version": VERSION}


@app.get("/metrics")
def metrics():
    """
    Expose metrics in the Prometheus text exposition format.

    This endpoint returns all metrics registered in the custom `registry`,
    including prediction counts, error counts, and model information.

    Returns:
        HTTP response in the Prometheus text exposition format with the
        CONTENT_TYPE_LATEST media type.
    """
    data = generate_latest(registry)
    return PlainTextResponse(content=data, media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=Prediction)
def predict(feat: Features):
    """
    Run a single Iris prediction and update Prometheus counters.

    The input features are validated as a `Features` payload. On success,
    the handler returns the predicted class label and its probability.
    Both successful calls and errors are recorded in Prometheus metrics.

    Args:
        feat:
            Iris measurements from the request body (sepal and petal lengths
            and widths).

    Returns:
        Prediction response with:
            - "predicted_class": The chosen class label.
            - "probability": Model-reported probability for that class.

    Raises:
        Exception:
            Re-raises any exception from the underlying model pipeline after
            incrementing `PREDICT_ERRORS`.
    """
    PREDICTIONS.inc()
    try:
        X = [[feat.sepal_length, feat.sepal_width, feat.petal_length,
              feat.petal_width]]
        proba = _pipe.predict_proba(X)[0]
        idx = int(proba.argmax())
        return {"predicted_class": _target_names[idx],
                "probability": float(proba[idx])}
    except Exception:
        PREDICT_ERRORS.inc()
        raise
