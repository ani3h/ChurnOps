import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from app.main import DEFAULT_MODEL_PATH, create_app, get_model_path
from app.schemas import CustomerFeatures
from churn.features import FEATURE_COLUMNS


def metric_value(client: TestClient, sample_name: str, **labels: str) -> float:
    """Value of one Prometheus sample from /metrics (0.0 if the series doesn't exist yet)."""
    text = client.get("/metrics").text
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if sample.name == sample_name and labels.items() <= sample.labels.items():
                return sample.value
    return 0.0


# --- /health -------------------------------------------------------------------------------


def test_health_ok_when_model_loaded(client):
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"]


def test_health_unavailable_when_model_file_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    with TestClient(create_app()) as client:
        response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {
        "status": "unavailable",
        "model_loaded": False,
        "model_version": None,
    }


def test_health_unavailable_when_model_file_is_corrupt(tmp_path, monkeypatch):
    bad = tmp_path / "model.joblib"
    bad.write_bytes(b"this is not a pickle")
    monkeypatch.setenv("MODEL_PATH", str(bad))

    with TestClient(create_app()) as client:
        assert client.get("/health").status_code == 503


# --- /predict ------------------------------------------------------------------------------


def test_predict_returns_probability_flag_and_version(client, customer):
    response = client.post("/predict", json=customer)

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"churn_probability", "churn", "model_version"}
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert isinstance(body["churn"], bool)
    assert body["churn"] == (body["churn_probability"] >= 0.5)
    assert body["model_version"] == client.get("/health").json()["model_version"]


def test_predict_is_deterministic(client, customer):
    first = client.post("/predict", json=customer).json()
    second = client.post("/predict", json=customer).json()

    assert first == second


def test_predict_risk_ordering_is_sensible(client, customer):
    risky = {**customer, "Contract": "Month-to-month", "tenure": 1, "TotalCharges": 70.0}
    loyal = {**customer, "Contract": "Two year", "tenure": 70, "TotalCharges": 4900.0}
    loyal["PaymentMethod"] = "Credit card (automatic)"
    loyal["InternetService"] = "DSL"

    p_risky = client.post("/predict", json=risky).json()["churn_probability"]
    p_loyal = client.post("/predict", json=loyal).json()["churn_probability"]

    assert p_risky > p_loyal


@pytest.mark.parametrize("total_charges", ["omit", None])
def test_predict_accepts_missing_total_charges(client, customer, total_charges):
    body = {**customer, "tenure": 0}
    if total_charges == "omit":
        del body["TotalCharges"]
    else:
        body["TotalCharges"] = None

    response = client.post("/predict", json=body)

    assert response.status_code == 200
    assert 0.0 <= response.json()["churn_probability"] <= 1.0


def test_predict_ignores_customer_id_and_label_if_sent(client, customer):
    response = client.post(
        "/predict", json={**customer, "customerID": "7590-VHVEG", "Churn": "Yes"}
    )

    assert response.status_code == 200


@pytest.mark.parametrize(
    "override",
    [
        {"Contract": "Lifetime"},
        {"gender": "Unknown"},
        {"tenure": -1},
        {"tenure": "five"},
        {"MonthlyCharges": -5.0},
        {"SeniorCitizen": 2},
        {"InternetService": None},
    ],
)
def test_predict_rejects_invalid_values(client, customer, override):
    response = client.post("/predict", json={**customer, **override})

    assert response.status_code == 422


def test_predict_rejects_missing_required_field(client, customer):
    del customer["Contract"]

    response = client.post("/predict", json=customer)

    assert response.status_code == 422
    assert "Contract" in response.text


def test_predict_returns_503_when_model_not_loaded(tmp_path, monkeypatch, customer):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    with TestClient(create_app()) as client:
        response = client.post("/predict", json=customer)

    assert response.status_code == 503


# --- /metrics ------------------------------------------------------------------------------


def test_metrics_endpoint_exposes_prometheus_text(client):
    response = client.get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "# TYPE churnops_http_requests_total counter" in response.text
    assert "# TYPE churnops_http_request_duration_seconds histogram" in response.text
    assert "# TYPE churnops_predictions_total counter" in response.text


def test_request_counter_and_latency_histogram_track_requests(client, customer):
    labels = {"method": "POST", "path": "/predict", "status": "200"}
    before = metric_value(client, "churnops_http_requests_total", **labels)

    client.post("/predict", json=customer)
    client.post("/predict", json=customer)

    assert metric_value(client, "churnops_http_requests_total", **labels) == before + 2
    assert (
        metric_value(
            client, "churnops_http_request_duration_seconds_count", method="POST", path="/predict"
        )
        == 2
    )
    assert (
        metric_value(
            client,
            "churnops_http_request_duration_seconds_bucket",
            method="POST",
            path="/predict",
            le="+Inf",
        )
        == 2
    )


def test_failed_requests_are_counted_with_their_status(client, customer):
    del customer["tenure"]
    client.post("/predict", json=customer)

    assert (
        metric_value(
            client,
            "churnops_http_requests_total",
            method="POST",
            path="/predict",
            status="422",
        )
        == 1
    )


def test_unknown_paths_do_not_create_new_label_values(client):
    client.get("/definitely/not/a/route/123")

    assert metric_value(client, "churnops_http_requests_total", path="unmatched", status="404") == 1
    assert "/definitely" not in client.get("/metrics").text


def test_prediction_counter_increments_for_predicted_class(client, customer):
    def counts() -> dict[str, float]:
        return {
            label: metric_value(client, "churnops_predictions_total", predicted_class=label)
            for label in ("churn", "no_churn")
        }

    before = counts()
    churn = client.post("/predict", json=customer).json()["churn"]
    after = counts()

    predicted, other = ("churn", "no_churn") if churn else ("no_churn", "churn")
    assert after[predicted] == before[predicted] + 1
    assert after[other] == before[other]


def test_prediction_counter_exports_both_classes_from_startup(client):
    text = client.get("/metrics").text

    assert 'churnops_predictions_total{predicted_class="churn"} 0.0' in text
    assert 'churnops_predictions_total{predicted_class="no_churn"} 0.0' in text


# --- configuration & contract --------------------------------------------------------------


def test_model_path_defaults_when_env_var_unset(monkeypatch):
    monkeypatch.delenv("MODEL_PATH", raising=False)

    assert str(get_model_path()) == DEFAULT_MODEL_PATH == "models/model.joblib"


def test_model_path_env_var_overrides_default(monkeypatch):
    monkeypatch.setenv("MODEL_PATH", "/somewhere/else/m.joblib")

    assert str(get_model_path()) == "/somewhere/else/m.joblib"


def test_module_level_app_entrypoint_exists():
    from app.main import app

    assert {"/health", "/predict", "/metrics"} <= {route.path for route in app.routes}


def test_request_schema_matches_training_feature_columns():
    # Guards against the API schema and the trained feature set drifting apart.
    assert list(CustomerFeatures.model_fields) == FEATURE_COLUMNS
