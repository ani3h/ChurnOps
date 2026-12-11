"""Load the Production model from the MLflow Model Registry.

Used by ``app.main`` at startup when ``MLFLOW_TRACKING_URI`` is set. Kept separate (and free of
``churn`` imports) so the API image needs only ``mlflow-skinny``, and so tests can replace
``load_production_model`` without a registry.

Environment:
    MLFLOW_TRACKING_URI   registry to load from; unset = registry disabled, use MODEL_PATH
    MLFLOW_MODEL_NAME     registered model name (default churn-model)
    MLFLOW_MODEL_STAGE    stage to serve (default Production)
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from typing import Any

DEFAULT_MODEL_NAME = "churn-model"
DEFAULT_STAGE = "Production"


@dataclass(frozen=True)
class RegistryConfig:
    tracking_uri: str
    model_name: str = DEFAULT_MODEL_NAME
    stage: str = DEFAULT_STAGE

    @classmethod
    def from_env(cls) -> RegistryConfig | None:
        uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
        if not uri:
            return None
        return cls(
            tracking_uri=uri,
            model_name=os.environ.get("MLFLOW_MODEL_NAME") or DEFAULT_MODEL_NAME,
            stage=os.environ.get("MLFLOW_MODEL_STAGE") or DEFAULT_STAGE,
        )


def load_production_model(config: RegistryConfig) -> tuple[Any, str]:
    """Return ``(sklearn pipeline, registry version)`` for ``config.stage``.

    Raises on any failure (registry unreachable, no version in that stage, bad artifact); the
    caller falls back to the local MODEL_PATH.
    """
    # Fail fast: by default the MLflow client retries for minutes, which would hold up startup
    # long enough for the liveness probe to kill the pod. setdefault keeps any explicit override.
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")

    import mlflow
    import mlflow.sklearn

    mlflow.set_tracking_uri(config.tracking_uri)
    client = mlflow.MlflowClient()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # stage APIs are deprecated, still work
        versions = client.get_latest_versions(config.model_name, stages=[config.stage])
    if not versions:
        raise LookupError(f"no '{config.stage}' version of '{config.model_name}'")
    version = str(versions[0].version)

    # Load by explicit version number, so the version we report is the one we loaded even if a
    # promotion happens in between.
    model = mlflow.sklearn.load_model(f"models:/{config.model_name}/{version}")
    if not hasattr(model, "predict_proba"):
        raise TypeError(f"{config.model_name} v{version} has no predict_proba")
    return model, version
