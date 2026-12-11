"""Shared fixtures. Everything here uses a small *synthetic* Telco-shaped dataset, never the real
CSV, so the test suite runs anywhere (including CI) without data/telco_churn.csv."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

N_ROWS = 600


def make_telco_frame(n: int = N_ROWS, seed: int = 0) -> pd.DataFrame:
    """Synthetic frame shaped like the raw Telco CSV (as returned by ``pd.read_csv``).

    Mirrors the real data's quirks: a ``customerID`` column, string ``Yes``/``No`` churn labels,
    and ``TotalCharges`` stored as text with a blank (" ") for brand-new customers (tenure 0).
    Churn depends on contract, tenure, internet type and payment method so a model can learn it.
    """
    rng = np.random.default_rng(seed)

    def pick(options, p=None):
        return rng.choice(options, size=n, p=p)

    tenure = rng.integers(0, 73, size=n)
    tenure[:6] = 0  # guarantee some blank TotalCharges rows
    phone = pick(["Yes", "No"], p=[0.9, 0.1])
    internet = pick(["DSL", "Fiber optic", "No"], p=[0.35, 0.45, 0.2])
    contract = pick(["Month-to-month", "One year", "Two year"], p=[0.55, 0.25, 0.2])
    payment = pick(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    )

    def internet_addon():
        values = pick(["Yes", "No"])
        return np.where(internet == "No", "No internet service", values)

    monthly = np.round(
        20 + 35 * (internet == "DSL") + 55 * (internet == "Fiber optic") + rng.normal(0, 5, n), 2
    ).clip(18.25)
    total = np.round(tenure * monthly, 2).astype(str)
    total = np.where(tenure == 0, " ", total)

    logit = (
        -1.0
        + 1.6 * (contract == "Month-to-month")
        - 0.9 * (contract == "Two year")
        - 0.04 * tenure
        + 0.8 * (internet == "Fiber optic")
        + 0.6 * (payment == "Electronic check")
        + rng.normal(0, 0.5, n)
    )
    churn = rng.random(n) < 1 / (1 + np.exp(-logit))

    return pd.DataFrame(
        {
            "customerID": [f"{i:04d}-SYNTH" for i in range(n)],
            "gender": pick(["Male", "Female"]),
            "SeniorCitizen": rng.integers(0, 2, size=n),
            "Partner": pick(["Yes", "No"]),
            "Dependents": pick(["Yes", "No"]),
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": np.where(phone == "No", "No phone service", pick(["Yes", "No"])),
            "InternetService": internet,
            "OnlineSecurity": internet_addon(),
            "OnlineBackup": internet_addon(),
            "DeviceProtection": internet_addon(),
            "TechSupport": internet_addon(),
            "StreamingTV": internet_addon(),
            "StreamingMovies": internet_addon(),
            "Contract": contract,
            "PaperlessBilling": pick(["Yes", "No"]),
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
            "Churn": np.where(churn, "Yes", "No"),
        }
    )


@pytest.fixture(autouse=True)
def _no_mlflow_env(monkeypatch):
    """Keep a developer's MLFLOW_* settings from turning tests into registry calls."""
    for var in ("MLFLOW_TRACKING_URI", "MLFLOW_MODEL_NAME", "MLFLOW_MODEL_STAGE"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    return make_telco_frame()


@pytest.fixture(scope="session")
def csv_path(tmp_path_factory, raw_df):
    path = tmp_path_factory.mktemp("data") / "telco_churn.csv"
    raw_df.to_csv(path, index=False)
    return path


@pytest.fixture(scope="session")
def trained_dir(tmp_path_factory, csv_path):
    """Directory holding a model trained once on the synthetic data (shared by all tests)."""
    from churn.train import train  # imported lazily so tests/ can be committed before train.py

    out = tmp_path_factory.mktemp("models")
    train(csv_path, out)
    return out


@pytest.fixture
def model_path(trained_dir):
    return trained_dir / "model.joblib"


@pytest.fixture
def client(model_path, monkeypatch):
    """TestClient over a fresh app (own metrics registry) with the trained model loaded."""
    from app.main import create_app  # lazy: see trained_dir

    monkeypatch.setenv("MODEL_PATH", str(model_path))
    with TestClient(create_app()) as test_client:
        yield test_client


@pytest.fixture
def customer() -> dict:
    """A valid /predict request body."""
    return {
        "SeniorCitizen": 0,
        "tenure": 5,
        "MonthlyCharges": 70.35,
        "TotalCharges": 351.75,
        "gender": "Female",
        "Partner": "No",
        "Dependents": "No",
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
    }
