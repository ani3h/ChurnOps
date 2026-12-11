"""API model loading: MLflow registry first, MODEL_PATH fallback, version exported as metrics.

The registry is faked by monkeypatching ``app.registry.load_production_model``; no MLflow server
or mlflow import is involved.
"""

import joblib
import pytest
from fastapi.testclient import TestClient

from app import registry
from app.main import create_app
from tests.test_api import metric_value

TRACKING_URI = "http://mlflow.invalid:5000"


@pytest.fixture
def registry_env(monkeypatch, model_path):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", TRACKING_URI)
    monkeypatch.setenv("MODEL_PATH", str(model_path))


def fake_registry(monkeypatch, model_path, version="7"):
    calls = []

    def load(config):
        calls.append(config)
        return joblib.load(model_path), version

    monkeypatch.setattr(registry, "load_production_model", load)
    return calls


def failing_registry(monkeypatch):
    def load(config):
        raise ConnectionError("registry unreachable")

    monkeypatch.setattr(registry, "load_production_model", load)


def test_registry_disabled_without_tracking_uri(monkeypatch, model_path):
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setattr(
        registry, "load_production_model", lambda c: pytest.fail("registry must not be called")
    )

    with TestClient(create_app()) as client:
        assert client.get("/health").status_code == 200
        assert metric_value(client, "churnops_model_version") == 0
        assert metric_value(client, "churnops_model_info", source="local") == 1


def test_loads_production_model_from_registry(registry_env, monkeypatch, model_path, customer):
    calls = fake_registry(monkeypatch, model_path, version="7")

    with TestClient(create_app()) as client:
        health = client.get("/health").json()
        prediction = client.post("/predict", json=customer).json()
        version_gauge = metric_value(client, "churnops_model_version")
        info = metric_value(
            client, "churnops_model_info", source="mlflow", model_name="churn-model", version="7"
        )

    assert calls[0].tracking_uri == TRACKING_URI
    assert calls[0].model_name == "churn-model" and calls[0].stage == "Production"
    assert health["model_version"] == prediction["model_version"] == "churn-model-v7"
    assert version_gauge == 7
    assert info == 1


def test_model_name_and_stage_come_from_env(registry_env, monkeypatch, model_path):
    monkeypatch.setenv("MLFLOW_MODEL_NAME", "churn-model-exp")
    monkeypatch.setenv("MLFLOW_MODEL_STAGE", "Staging")
    calls = fake_registry(monkeypatch, model_path)

    with TestClient(create_app()):
        pass

    assert (calls[0].model_name, calls[0].stage) == ("churn-model-exp", "Staging")


def test_falls_back_to_model_path_when_registry_fails(registry_env, monkeypatch, caplog, customer):
    failing_registry(monkeypatch)

    with TestClient(create_app()) as client:
        health = client.get("/health")
        assert client.post("/predict", json=customer).status_code == 200
        assert metric_value(client, "churnops_model_version") == 0
        assert metric_value(client, "churnops_model_info", source="local") == 1

    assert health.status_code == 200
    assert not health.json()["model_version"].startswith("churn-model")  # file hash
    assert "falling back to MODEL_PATH" in caplog.text


def test_unavailable_when_registry_and_file_both_fail(monkeypatch, tmp_path):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", TRACKING_URI)
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    failing_registry(monkeypatch)

    with TestClient(create_app()) as client:
        assert client.get("/health").status_code == 503
        assert metric_value(client, "churnops_model_info", source="none") == 1


def test_registry_config_from_env(monkeypatch):
    assert registry.RegistryConfig.from_env() is None

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "  ")
    assert registry.RegistryConfig.from_env() is None

    monkeypatch.setenv("MLFLOW_TRACKING_URI", TRACKING_URI)
    assert registry.RegistryConfig.from_env() == registry.RegistryConfig(TRACKING_URI)


def test_model_gauges_are_exposed(client):
    text = client.get("/metrics").text

    assert "# TYPE churnops_model_version gauge" in text
    assert "# TYPE churnops_model_info gauge" in text
