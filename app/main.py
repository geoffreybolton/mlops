"""
FastAPI application exposing an Iris classifier with minimal observability.

The app loads a production `IrisModel` on startup and exposes:

  * `/health`: Readiness and liveness probe reporting model-loaded status.
  * `/predict`: Single-row inference endpoint that records Prometheus metrics.
  * `/metrics`: Prometheus scrape endpoint exporting request counters and
    latency histograms.

The Prometheus metrics include `requests_total` (labeled by endpoint, method,
and HTTP status) and `request_latency_seconds` (a histogram of request
durations).
"""
import time
import logging
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from prometheus_client import Counter, Histogram, generate_latest, \
    CONTENT_TYPE_LATEST
from .schemas import IrisInput, PredictionResponse
from .model import IrisModel

logger = logging.getLogger("mlops-demo")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")

# Metrics exported to Prometheus for request volume and latency
REQUEST_COUNT = Counter("requests_total", "Total HTTP requests",
                        ["endpoint", "method", "http_status"])
REQUEST_LATENCY = Histogram("request_latency_seconds",
                            "Latency of requests in seconds",
                            ["endpoint", "method"])

app = FastAPI(title="MLOps Demo: Iris Classifier", version="1.0.0")

# Eagerly load the production model at process startup so requests can be
# served immediately if loading succeeds
try:
    model = IrisModel.load_default()
    logger.info("Loaded production model version=%s", model.version)
except Exception as e:
    logger.exception("Failed to load model on startup: %s", e)
    model = None


@app.get("/health")
def health():
    """
    Lightweight health endpoint for orchestration probes.

    Returns a status object indicating whether the model has been successfully
    loaded. If the model failed to load, the service reports "degraded" but
    still responds, allowing callers or orchestrators to decide how to react.

    Returns:
        JSON object with keys:
            - "status": "ok" or "degraded".
            - "model_loaded": True if a model instance is available.
            - "model_version": Loaded model version string, if available.
    """
    if model is None:
        return {"status": "degraded", "model_loaded": False}
    return {"status": "ok", "model_loaded": True,
            "model_version": model.version}


@app.post("/predict", response_model=PredictionResponse)
def predict(inp: IrisInput):
    """
    Run a single Iris species prediction and record request metrics.

    The request body is validated as `IrisInput`. On success, the handler
    returns the predicted species, its probability, and the model version.
    Per-request latency and a request counter are exported as Prometheus
    metrics.

    Args:
        inp:
            Validated Iris measurements from the request body (sepal and petal
            lengths and widths).

    Returns:
        Response body with:
            - "species": Predicted class label.
            - "probability": Model-reported confidence or probability.
            - "version": Version identifier of the model in use.

    Raises:
        HTTPException:
            HTTP 503 if no model is currently loaded.
    """
    if model is None:
        REQUEST_COUNT.labels("/predict", "POST", 503).inc()
        raise HTTPException(status_code=503, detail="Model not loaded")
    start = time.perf_counter()
    try:
        species, proba = model.predict((inp.sepal_length, inp.sepal_width,
                                        inp.petal_length, inp.petal_width))
        return PredictionResponse(species=species, probability=proba,
                                  version=model.version)
    finally:
        duration = time.perf_counter() - start
        REQUEST_LATENCY.labels("/predict", "POST").observe(duration)
        REQUEST_COUNT.labels("/predict", "POST", 200).inc()


@app.get("/metrics")
def metrics():
    """
    Expose metrics in the Prometheus text exposition format.

    This endpoint is intended to be scraped by Prometheus or compatible
    systems. It returns all registered metrics, including request counters
    and latency histograms for the service.

    Returns:
        HTTP response in the Prometheus text exposition format with the
        `CONTENT_TYPE_LATEST` media type.
    """
    data = generate_latest()
    return PlainTextResponse(data.decode("utf-8"),
                             media_type=CONTENT_TYPE_LATEST)
