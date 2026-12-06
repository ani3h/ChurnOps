# ChurnOps

An Automated MLOps Pipeline for Customer Churn Prediction.

ChurnOps trains a churn model on the [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
dataset and serves it through a FastAPI service with Prometheus metrics. CI/CD, containerisation,
Kubernetes, retraining (MLflow) and monitoring build on top of the interface contract below.

## Repository layout

```
app/                FastAPI service (entrypoint: app.main:app)
  main.py           /health, /predict, /metrics
  schemas.py        Pydantic request/response models (Telco column names)
src/churn/          Training code
  features.py       load + clean the CSV, build the preprocessing ColumnTransformer
  train.py          train, evaluate, save model.joblib + metrics.json
tests/              pytest suite (synthetic data only, never the real CSV)
data/               (git-ignored) put telco_churn.csv here
models/             (git-ignored) training output; .gitkeep keeps the dir in VCS
helm/churnops/      Helm chart for Kubernetes deployment
scripts/            Cluster setup, containerised training, deploy automation
.github/workflows/  CI/CD pipeline (GitHub Actions)
```

## Local setup

Requires Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .          # makes `churn` importable for `python -m churn.train`
```

Place the dataset at `data/telco_churn.csv` (the Kaggle file `WA_Fn-UseC_-Telco-Customer-Churn.csv`,
renamed). It is not downloaded for you and is git-ignored.

## Train

```bash
python -m churn.train --data data/telco_churn.csv --out models/
```

This holds out 20% of the data (stratified), fits a single scikit-learn `Pipeline`
(preprocessing + classifier), prints the holdout metrics and writes:

- `models/model.joblib` - the fitted pipeline
- `models/metrics.json` - `{"accuracy": ..., "f1": ..., "roc_auc": ...}`

Options: `--model logreg|gbm` (default `logreg`; `gbm` is scikit-learn's histogram gradient
boosting), `--test-size 0.2`, `--seed 42`. Without installing the package you can run it as
`PYTHONPATH=src python -m churn.train ...`.

## Run the API

```bash
uvicorn app.main:app --port 8000
# or, with a model somewhere else:
MODEL_PATH=/path/to/model.joblib uvicorn app.main:app --port 8000
```

Interactive docs are at http://localhost:8000/docs. Inside a container, bind all interfaces with
`--host 0.0.0.0`.

```bash
curl localhost:8000/health

curl -X POST localhost:8000/predict -H 'content-type: application/json' -d '{
  "SeniorCitizen": 0, "tenure": 5, "MonthlyCharges": 70.35, "TotalCharges": 351.75,
  "gender": "Female", "Partner": "No", "Dependents": "No", "PhoneService": "Yes",
  "MultipleLines": "No", "InternetService": "Fiber optic", "OnlineSecurity": "No",
  "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
  "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check"
}'
# {"churn_probability": 0.87, "churn": true, "model_version": "d4b8f3c9894f"}

curl localhost:8000/metrics
```

## Test and lint

```bash
ruff check . && ruff format --check .
pytest
```

The tests build a small synthetic Telco-shaped dataset, so they run without `data/telco_churn.csv`
(and therefore in CI).

## Deploy

See [DEPLOY.md](DEPLOY.md) for the full deployment guide. Quickstart:

```bash
# Prerequisites: docker, kind, kubectl, helm

# 1. Create the local Kubernetes cluster
bash scripts/setup_cluster.sh

# 2. Train the model inside the container image (no local venv needed).
#    Add --sample to smoke-test without data/telco_churn.csv.
bash scripts/train.sh

# 3. Build the image with the model baked in and deploy
bash scripts/deploy.sh

# 4. Verify
curl http://localhost:30080/health
curl -X POST http://localhost:30080/predict -H 'content-type: application/json' -d '{
  "SeniorCitizen": 0, "tenure": 5, "MonthlyCharges": 70.35, "TotalCharges": 351.75,
  "gender": "Female", "Partner": "No", "Dependents": "No", "PhoneService": "Yes",
  "MultipleLines": "No", "InternetService": "Fiber optic", "OnlineSecurity": "No",
  "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
  "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check"
}'
```

### Docker only (no K8s)

```bash
docker build -t churnops .
docker run -p 8000:8000 -v "$(pwd)/models:/app/models" churnops
```

## Interface contract

Other components depend on these; please don't change them without telling the team.

| Item | Value |
| --- | --- |
| Model artifact | `models/model.joblib` (one sklearn `Pipeline`: preprocessing + classifier) |
| Metrics file | `models/metrics.json` with exactly the keys `accuracy`, `f1`, `roc_auc` |
| App entrypoint | `app.main:app`, port 8000 |
| Env var | `MODEL_PATH` (default `models/model.joblib`) |
| Endpoints | `GET /health`, `POST /predict`, `GET /metrics` |

### Endpoint behaviour

- `GET /health` - `200 {"status": "ok", "model_loaded": true, "model_version": "..."}` once the model
  is loaded; `503 {"status": "unavailable", "model_loaded": false, ...}` if the model file is missing
  or unreadable. The process still starts without a model, so the cause is visible in the logs and
  probes keep failing until a model is supplied.
- `POST /predict` - body is one customer using the Telco column names (see `app/schemas.py`;
  `customerID` and `Churn` are not needed). Returns `churn_probability` (0-1), `churn`
  (`probability >= 0.5`) and `model_version`. Invalid input returns `422`; no model returns `503`.
  `TotalCharges` may be `null`/omitted for brand-new customers (tenure 0) and is treated as 0.
- `GET /metrics` - Prometheus text format:

  | Metric | Type | Labels |
  | --- | --- | --- |
  | `churnops_http_requests_total` | counter | `method`, `path`, `status` |
  | `churnops_http_request_duration_seconds` | histogram | `method`, `path` |
  | `churnops_predictions_total` | counter | `predicted_class` (`churn` / `no_churn`) |

  `path` is the route template; unknown URLs are grouped as `unmatched`.

### Notes for downstream work

- **`model_version`** is the first 12 hex chars of the SHA-256 of the model file, so it changes
  whenever the model is retrained. There is no extra env var for it.
- **The pickled model is tied to library versions.** Train and serve with the pinned
  `requirements.txt` versions (Python 3.12), otherwise `joblib.load` may fail or warn.
- **The API doesn't import `churn`.** The pipeline only uses scikit-learn classes, so an API image needs
  `app/`, the pinned dependencies and the model file - not `src/`.
- **Class weights are balanced** during training because churn is ~27% of rows. That improves
  recall/F1, but it means `churn_probability` is skewed upward rather than a calibrated probability.
- Retraining (MLflow) can call `churn.train.train(data_path, out_dir)`, which returns the metrics dict.
