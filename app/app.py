"""
FastAPI application exposing an Iris classifier.

The app loads a scikit-learn model from disk on startup and provides:

  * `/healthz`: Reports service health and whether a model is loaded.
  * `/predict`: Single-row inference endpoint with minimal CSV logging.

Models are expected to be stored as `joblib` files on disk.
"""
import os, time, csv
from fastapi import FastAPI, HTTPException
from typing import Optional
import numpy as np
import joblib

from .schemas import PredictRequest, PredictResponse


def create_app(model_path: Optional[str] = None) -> FastAPI:
    """
    Create and configure the Iris classifier API.

    On startup, the app loads a scikit-learn model from `model_path` or
    the `MODEL_PATH` environment variable. If the file doesn't exist,
    the app still starts, but `/predict` will respond with HTTP 503 until
    a model is trained and promoted to that path.

    Args:
        model_path:
            Override for the model file path. If omitted, defaults to
            the `MODEL_PATH` environment variable or
            `"artifacts/production/model.joblib"`.

    Returns:
        A FastAPI application exposing `/healthz` and `/predict`.
    """
    app = FastAPI(title="Iris Classifier API", version="0.1.0")
    state = {
        "model": None,
        "model_path": (
                model_path
                or os.getenv("MODEL_PATH", "artifacts/production/model.joblib")
        )
    }

    @app.on_event("startup")
    def _load():
        """
        Load the trained model into memory at application startup,
        if present.

        If the model file is missing, the app still starts; `/predict`
        will return HTTP 503 until a model file exists at the configured path.
        """
        mp = state["model_path"]
        if os.path.exists(mp):
            state["model"] = joblib.load(mp)
        else:
            # Service starts. Predictions will fail until a model is promoted
            state["model"] = None

    @app.get("/healthz")
    def healthz():
        """
        Lightweight health check endpoint.

        Returns HTTP 200 with overall service status, whether a model has been
        loaded into memory, and the configured model path. Intended for health
        probes in containerized environments rather than deep diagnostics.

        Returns:
            JSON object with keys:
                - "status": Always "ok" if the handler is reachable.
                - "model_loaded": True if a model is currently in memory.
                - "model_path": Filesystem path used to load the model.
        """
        return {"status": "ok", "model_loaded": state["model"] is not None,
                "model_path": state["model_path"]}

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest):
        """
        Run a single prediction using the loaded Iris classifier.

        Expects a fixed-length feature vector (e.g., sepal length and width;
        petal length and width) and returns the predicted class index along
        with the measured end-to-end inference latency in milliseconds.

        For each call, appends a minimal CSV row to `logs/inference.csv`
        containing a Unix timestamp, raw features, predicted class, and
        latency in milliseconds. This is intended for lightweight offline
        analysis and debugging rather than full observability.

        Args:
            req:
                Request payload whose `features` field holds the numeric
                feature vector for a single Iris sample.

        Returns:
            Response body with keys:
                - "prediction": Integer class label.
                - "latency_ms": Inference latency in milliseconds.

        Raises:
            HTTPException:
                HTTP 503 if no model is currently loaded.
        """
        if state["model"] is None:
            raise HTTPException(status_code=503,
                                detail="Model not loaded. Train and promote a "
                                       "model first.")
        # Request features arrive as a flat list; reshape to (1, n_features)
        # for scikit-learn estimators
        x = np.array(req.features, dtype=float).reshape(1, -1)
        t0 = time.perf_counter()
        pred = int(state["model"].predict(x)[0])
        latency_ms = (time.perf_counter() - t0) * 1000.0

        # Append structured inference logs for offline analysis and debugging
        os.makedirs("logs", exist_ok=True)
        with open("logs/inference.csv", "a", newline="") as f:
            w = csv.writer(f)
            w.writerow([time.time(), *req.features, pred, f"{latency_ms:.3f}"])

        return {"prediction": pred, "latency_ms": latency_ms}

    return app


# Uvicorn application instance
app = create_app()
