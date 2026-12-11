"""Pydantic request/response schemas. Field names are the Telco CSV column names.

Field order mirrors ``churn.features.FEATURE_COLUMNS`` (a test keeps them in sync). This module
deliberately does not import ``churn`` so the API can run without the training package.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

YesNo = Literal["Yes", "No"]
YesNoNoPhone = Literal["Yes", "No", "No phone service"]
YesNoNoInternet = Literal["Yes", "No", "No internet service"]

_EXAMPLE = {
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


class CustomerFeatures(BaseModel):
    """One customer, using the Telco Customer Churn column names.

    ``customerID`` and ``Churn`` are not needed; if sent they are ignored.
    """

    model_config = ConfigDict(json_schema_extra={"examples": [_EXAMPLE]})

    SeniorCitizen: Literal[0, 1]
    tenure: int = Field(ge=0, description="Months as a customer")
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float | None = Field(
        default=None,
        ge=0,
        description="Null/omitted for brand-new customers (tenure 0); treated as 0.",
    )
    gender: Literal["Male", "Female"]
    Partner: YesNo
    Dependents: YesNo
    PhoneService: YesNo
    MultipleLines: YesNoNoPhone
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: YesNoNoInternet
    OnlineBackup: YesNoNoInternet
    DeviceProtection: YesNoNoInternet
    TechSupport: YesNoNoInternet
    StreamingTV: YesNoNoInternet
    StreamingMovies: YesNoNoInternet
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]


class PredictionResponse(BaseModel):
    churn_probability: float = Field(ge=0, le=1, description="P(customer churns)")
    churn: bool = Field(description="True if churn_probability >= 0.5")
    model_version: str = Field(
        description="'<name>-v<N>' for a registry model, else a short hash of the model file"
    )


class HealthResponse(BaseModel):
    status: Literal["ok", "unavailable"]
    model_loaded: bool
    model_version: str | None = None
