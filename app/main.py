"""ChurnOps prediction API.

Run locally:
    uvicorn app.main:app --port 8000

Endpoints:
    GET  /health   liveness/readiness: 200 when the model is loaded, 503 otherwise
    POST /predict  churn probability for one customer (Telco column names)
    GET  /metrics  Prometheus metrics

The model is loaded once at startup from the MODEL_PATH env var (default models/model.joblib).
"""

import hashlib
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)

from app.schemas import CustomerFeatures, HealthResponse, PredictionResponse

logger = logging.getLogger("churnops.api")

DEFAULT_MODEL_PATH = "models/model.joblib"
CHURN_THRESHOLD = 0.5
FEATURE_ORDER = list(CustomerFeatures.model_fields)
CLASS_LABELS = ("no_churn", "churn")
LATENCY_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)


def get_model_path() -> Path:
    """Model location from the MODEL_PATH env var, falling back to models/model.joblib."""
    return Path(os.environ.get("MODEL_PATH") or DEFAULT_MODEL_PATH)


def file_version(path: Path) -> str:
    """Short SHA-256 of the model file; changes whenever the model is retrained."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:12]


class Metrics:
    """Prometheus metrics, kept in a per-app registry so apps (and tests) don't share state."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "churnops_http_requests_total",
            "HTTP requests handled, by method, route and status code.",
            ["method", "path", "status"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "churnops_http_request_duration_seconds",
            "HTTP request latency in seconds, by method and route.",
            ["method", "path"],
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.predictions = Counter(
            "churnops_predictions_total",
            "Predictions served, by predicted class (churn / no_churn).",
            ["predicted_class"],
            registry=self.registry,
        )
        for label in CLASS_LABELS:  # export zeros from startup so rate() queries work
            self.predictions.labels(label)


def create_app() -> FastAPI:
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = None
        app.state.model_version = None
        path = get_model_path()
        try:
            app.state.model = joblib.load(path)
            app.state.model_version = file_version(path)
            logger.info("Loaded model %s (version %s)", path, app.state.model_version)
        except FileNotFoundError:
            logger.error("Model file not found at %s; /predict will return 503", path)
        except Exception:
            logger.exception("Failed to load model from %s; /predict will return 503", path)
        yield

    app = FastAPI(title="ChurnOps", version="0.1.0", lifespan=lifespan)

    @app.middleware("http")
    async def record_metrics(request: Request, call_next):
        start = time.perf_counter()
        status = 500  # what an unhandled exception turns into
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            # Use the route template (/predict), not the raw URL, to keep label cardinality bounded.
            route = request.scope.get("route")
            path = getattr(route, "path", "unmatched")
            metrics.requests.labels(request.method, path, str(status)).inc()
            metrics.latency.labels(request.method, path).observe(time.perf_counter() - start)

    @app.get("/health", response_model=HealthResponse)
    def health(response: Response) -> HealthResponse:
        loaded = app.state.model is not None
        if not loaded:
            response.status_code = 503
        return HealthResponse(
            status="ok" if loaded else "unavailable",
            model_loaded=loaded,
            model_version=app.state.model_version,
        )

    @app.post("/predict", response_model=PredictionResponse)
    def predict(features: CustomerFeatures) -> PredictionResponse:
        model = app.state.model
        if model is None:
            raise HTTPException(status_code=503, detail="Model is not loaded")

        frame = pd.DataFrame([features.model_dump()], columns=FEATURE_ORDER)
        frame["TotalCharges"] = frame["TotalCharges"].astype("float64")  # None -> NaN
        churn_col = list(model.classes_).index(1)
        probability = float(model.predict_proba(frame)[0, churn_col])
        churn = probability >= CHURN_THRESHOLD

        metrics.predictions.labels(CLASS_LABELS[int(churn)]).inc()
        return PredictionResponse(
            churn_probability=probability,
            churn=churn,
            model_version=app.state.model_version,
        )

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
