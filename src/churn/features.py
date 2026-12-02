"""Data loading, cleaning and feature preprocessing for the Telco Customer Churn dataset.

The preprocessing lives entirely inside a scikit-learn ``ColumnTransformer`` built from
sklearn built-ins only. That keeps the pickled model self-contained: the API can load
``models/model.joblib`` without importing this package, and training/serving behave
identically (e.g. a blank ``TotalCharges`` is imputed the same way in both places).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ID_COLUMN = "customerID"
TARGET = "Churn"

# Order matters: app/schemas.py mirrors this order and a test keeps them in sync.
NUMERIC_FEATURES: list[str] = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES: list[str] = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
FEATURE_COLUMNS: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# In the raw CSV, TotalCharges is blank (" ") only for customers with tenure == 0, i.e. brand-new
# customers who have not been billed yet. Zero is therefore the semantically right fill value.
ZERO_FILLED_FEATURES: list[str] = ["TotalCharges"]
MEDIAN_FILLED_FEATURES: list[str] = [c for c in NUMERIC_FEATURES if c not in ZERO_FILLED_FEATURES]

_LABEL_MAP = {"Yes": 1, "No": 0}


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean a raw Telco dataframe and return a new one.

    - strips whitespace from string columns
    - coerces ``TotalCharges`` to numeric (blank strings become NaN; the pipeline imputes them)
    - drops ``customerID``
    - encodes ``Churn`` as 1 (Yes) / 0 (No)

    Raises ``ValueError`` if required columns are missing or ``Churn`` has unexpected values.
    """
    missing = [c for c in [*FEATURE_COLUMNS, TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Input data is missing required columns: {missing}")

    out = df.copy()

    for col in out.columns:
        if not pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].astype("string").str.strip()

    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"].replace("", pd.NA), errors="coerce")

    encoded = out[TARGET].map(_LABEL_MAP)
    if encoded.isna().any():
        bad = sorted(out.loc[encoded.isna(), TARGET].dropna().unique().tolist())
        raise ValueError(f"Unexpected values in '{TARGET}' (expected Yes/No): {bad or 'null'}")
    out[TARGET] = encoded.astype("int64")

    return out.drop(columns=[ID_COLUMN], errors="ignore")


def load_data(path: str | Path) -> pd.DataFrame:
    """Read the Telco churn CSV from ``path`` and return the cleaned dataframe."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Place the Telco Customer Churn CSV there "
            "(e.g. data/telco_churn.csv)."
        )
    return clean_data(pd.read_csv(path))


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a cleaned dataframe into the feature matrix (training column order) and target."""
    return df[FEATURE_COLUMNS], df[TARGET]


def build_preprocessor() -> ColumnTransformer:
    """Build the (unfitted) preprocessing transformer for numeric and categorical columns.

    - numeric: median imputation + standard scaling (``TotalCharges``: zero fill + scaling)
    - categorical: most-frequent imputation + one-hot encoding (unseen categories ignored)
    """
    median_numeric = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    zero_numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value=0.0)),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", median_numeric, MEDIAN_FILLED_FEATURES),
            ("num_zero", zero_numeric, ZERO_FILLED_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
