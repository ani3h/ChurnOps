#!/usr/bin/env python3
"""Generate a synthetic Telco-shaped CSV so the deployment can be smoke-tested
without the real Kaggle dataset.

    python3 scripts/make_sample_data.py --out data/telco_churn_sample.csv --rows 2000

THIS IS NOT A SUBSTITUTE FOR THE REAL DATASET. A model trained on this data is
only useful for proving the pipeline works end to end: build -> train -> image ->
cluster -> /predict returns 200. Its predictions are meaningless. Train the model
you actually ship from data/telco_churn.csv.

The frame mirrors the raw CSV's quirks so churn.features.clean_data accepts it
unchanged: a customerID column, Yes/No churn labels, and TotalCharges stored as
text with a blank (" ") for brand-new customers at tenure 0. Churn depends on
contract, tenure, internet type and payment method so a classifier can learn
something rather than fitting noise.

Standalone on purpose: no import of tests/ or churn/, because it runs inside the
container where .dockerignore has excluded tests/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make_telco_frame(n: int = 2000, seed: int = 0) -> pd.DataFrame:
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
        return np.where(internet == "No", "No internet service", pick(["Yes", "No"]))

    monthly = np.round(
        20 + 35 * (internet == "DSL") + 55 * (internet == "Fiber optic") + rng.normal(0, 5, n), 2
    ).clip(18.25)

    # Text, with a blank for tenure 0 - exactly how the raw Kaggle file stores it.
    total = np.where(tenure == 0, " ", np.round(tenure * monthly, 2).astype(str))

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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="data/telco_churn_sample.csv")
    parser.add_argument("--rows", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame = make_telco_frame(args.rows, args.seed)
    frame.to_csv(out, index=False)

    rate = (frame["Churn"] == "Yes").mean()
    print(f"Wrote {out} ({len(frame)} rows, churn rate {rate:.1%})")
    print("SYNTHETIC DATA - for pipeline smoke-testing only, not for a real model.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
