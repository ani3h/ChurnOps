#!/usr/bin/env python3
"""Send traffic to the ChurnOps API so the Grafana dashboard and alerts have something to show.

    python scripts/load_test.py                    # 127.0.0.1:8000, 5 req/s, 2 min
    python scripts/load_test.py --url http://127.0.0.1:30080 --rps 10 --duration 300
    python scripts/load_test.py --profile risky    # mostly high-risk customers: drives the
                                                   # ChurnOpsPredictionRateShift alert
    python scripts/load_test.py --invalid 0.2      # 20% malformed bodies -> 422s

Standard library only, so it runs anywhere Python does (no venv needed).
"""

from __future__ import annotations

import argparse
import json
import random
import time
import urllib.error
import urllib.request
from collections import Counter

LOYAL = {
    "SeniorCitizen": 0, "tenure": 60, "MonthlyCharges": 55.0, "TotalCharges": 3300.0,
    "gender": "Male", "Partner": "Yes", "Dependents": "Yes", "PhoneService": "Yes",
    "MultipleLines": "No", "InternetService": "DSL", "OnlineSecurity": "Yes",
    "OnlineBackup": "Yes", "DeviceProtection": "Yes", "TechSupport": "Yes", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Two year", "PaperlessBilling": "No",
    "PaymentMethod": "Credit card (automatic)",
}  # fmt: skip
RISKY = {
    **LOYAL, "tenure": 2, "MonthlyCharges": 95.0, "TotalCharges": 190.0, "Partner": "No",
    "Dependents": "No", "InternetService": "Fiber optic", "OnlineSecurity": "No",
    "TechSupport": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
}  # fmt: skip
PROFILES = {"mixed": 0.3, "risky": 0.9, "loyal": 0.05}  # share of risky customers


def customer(risky_share: float) -> dict:
    base = dict(RISKY if random.random() < risky_share else LOYAL)
    base["tenure"] = max(0, base["tenure"] + random.randint(-2, 6))
    base["MonthlyCharges"] = round(base["MonthlyCharges"] * random.uniform(0.85, 1.15), 2)
    base["TotalCharges"] = round(base["tenure"] * base["MonthlyCharges"], 2)
    return base


def post(url: str, body: dict) -> tuple[int, dict | None]:
    req = urllib.request.Request(
        f"{url}/predict",
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, None
    except OSError:
        return 0, None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000")  # not "localhost": avoids a
    # slow IPv6-first lookup on Windows
    parser.add_argument("--rps", type=float, default=5.0)
    parser.add_argument("--duration", type=float, default=120.0, help="seconds")
    parser.add_argument("--profile", choices=PROFILES, default="mixed")
    parser.add_argument("--invalid", type=float, default=0.02, help="share of malformed requests")
    args = parser.parse_args()

    statuses: Counter = Counter()
    classes: Counter = Counter()
    versions: Counter = Counter()
    deadline = time.monotonic() + args.duration
    interval = 1.0 / args.rps
    print(f"Sending ~{args.rps:g} req/s ({args.profile}) to {args.url} for {args.duration:g}s")
    while time.monotonic() < deadline:
        start = time.monotonic()
        body = customer(PROFILES[args.profile])
        if random.random() < args.invalid:
            body["Contract"] = "Lifetime"  # -> 422
        status, result = post(args.url, body)
        statuses[status] += 1
        if result:
            classes["churn" if result["churn"] else "no_churn"] += 1
            versions[result["model_version"]] += 1
        if sum(statuses.values()) % 50 == 0:
            print(f"  {dict(statuses)} {dict(classes)}")
        time.sleep(max(0.0, interval - (time.monotonic() - start)))

    print(f"status codes:  {dict(statuses)}")
    print(f"predictions:   {dict(classes)}")
    print(f"model_version: {dict(versions)}")
    return 0 if statuses.get(0, 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
