# ChurnOps

An Automated MLOps Pipeline for Customer Churn Prediction.

ChurnOps trains a churn model on the [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
dataset and serves it through a FastAPI service with Prometheus metrics. CI/CD, containerisation,
Kubernetes, retraining (MLflow) and monitoring build on top of the interface contract below.

- **Service, training, metrics**: this README
- **Containers, CI/CD, Kubernetes**: [DEPLOY.md](DEPLOY.md)
- **MLflow tracking, promotion gate, scheduled retraining, monitoring**: [MLOPS.md](MLOPS.md)

## Architecture

```mermaid
flowchart LR
    dev([Developer]) -- git push --> repo[(GitHub repo)]
    data[(Training data<br/>URL / release asset / runner path)]

    subgraph gha [GitHub Actions]
        ci["ci.yml<br/>lint, test, build"]
        retrain["retrain.yml<br/>cron + manual"]
    end
    repo --> ci -- push image --> ghcr[(GHCR)]
    repo --> retrain

    subgraph host [Laptop / Ubuntu VM]
        runner[self-hosted runner]
        subgraph compose [docker compose]
            mlflow["MLflow server<br/>tracking + model registry"]
        end
        subgraph kind [kind cluster]
            api["churnops pods<br/>FastAPI /predict /metrics"]
            prom[Prometheus] --> am[Alertmanager]
            graf[Grafana] --> prom
        end
    end

    retrain -. runs on .-> runner
    data --> runner
    runner -- "train, log, register<br/>gate: promote / archive" --> mlflow
    runner -- "deploy.sh: build image,<br/>kind load, helm upgrade" --> api
    api -- "load Production model<br/>(fallback: MODEL_PATH)" --> mlflow
    prom -- "scrape /metrics<br/>(ServiceMonitor)" --> api
    client([Client]) -- "POST /predict :30080" --> api
```

## Pipeline flow

**Code change: push -> CI -> image -> deploy** (DEPLOY.md)

```mermaid
flowchart LR
    push[push / PR to main] --> lint[ruff] & test[pytest]
    lint & test --> build[docker build]
    build -- main only --> ghcr[push to GHCR<br/>sha + latest tags]
    ghcr --> deploy["scripts/deploy.sh IMAGE<br/>helm upgrade on kind"]
```

**Model refresh: schedule -> retrain -> gate -> redeploy** (MLOPS.md)

```mermaid
flowchart LR
    cron["cron Mon 02:00 UTC<br/>or workflow_dispatch"] --> fetch[fetch latest data]
    fetch --> train["train + log run<br/>register churn-model vN"]
    train --> gate{"gate: AUC(vN) - AUC(Production)<br/>above margin?"}
    gate -- "yes (exit 0)" --> promote[vN -> Production<br/>old -> Archived]
    gate -- "no (exit 2)" --> archive[vN -> Archived<br/>service untouched]
    promote --> export[export Production model]
    export --> redeploy["deploy.sh: rebuild image,<br/>helm upgrade -> rollout"]
    redeploy --> serve["pods load Production<br/>model_version gauge = N"]

## Repository layout

```
app/                FastAPI service (entrypoint: app.main:app)
  main.py           /health, /predict, /metrics
  schemas.py        Pydantic request/response models (Telco column names)
  registry.py       load the Production model from the MLflow registry
src/churn/          Training code
  features.py       load + clean the CSV, build the preprocessing ColumnTransformer
  train.py          train, evaluate, save model.joblib + metrics.json (+ MLflow logging)
  promote.py        promotion gate: candidate vs Production ROC-AUC
  export_model.py   write the Production model to models/model.joblib
tests/              pytest suite (synthetic data only, never the real CSV)
data/               (git-ignored) put telco_churn.csv here
models/             (git-ignored) training output; .gitkeep keeps the dir in VCS
helm/churnops/      Helm chart for Kubernetes deployment
monitoring/         Prometheus rules + config, Grafana dashboard, ServiceMonitor, stack values
scripts/            Cluster setup, training, deploy, MLflow, monitoring, data fetch, load test
docker-compose.yml  MLflow server (+ optional local Prometheus/Grafana)
.github/workflows/  ci.yml (CI/CD), retrain.yml (scheduled retraining)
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

With `MLFLOW_TRACKING_URI` set, the same command also logs the run to MLflow, registers the model
as a new version of `churn-model` and writes `models/candidate.json` for the promotion gate:

```bash
bash scripts/mlflow_up.sh                      # MLflow on http://localhost:5000
export MLFLOW_TRACKING_URI=http://localhost:5000
python -m churn.train --data data/telco_churn.csv --out models/
python -m churn.promote                        # exit 0 promoted, 2 rejected, 1 error
```

See [MLOPS.md](MLOPS.md) for what is logged and how the gate decides.

## Run the API

```bash
uvicorn app.main:app --port 8000
# or, with a model somewhere else:
MODEL_PATH=/path/to/model.joblib uvicorn app.main:app --port 8000
```

Interactive docs are at http://localhost:8000/docs. Inside a container, bind all interfaces with
`--host 0.0.0.0`.

To serve the registry's Production model instead (falls back to `MODEL_PATH` if MLflow is
unreachable):

```bash
MLFLOW_TRACKING_URI=http://localhost:5000 uvicorn app.main:app --port 8000
```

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
| Optional env vars | `MLFLOW_TRACKING_URI` (unset = registry off), `MLFLOW_MODEL_NAME` (default `churn-model`), `MLFLOW_MODEL_STAGE` (default `Production`) |
| Registered model | `churn-model` in the MLflow Model Registry; served version = stage `Production` (alias `production`) |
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
  | `churnops_model_version` | gauge | none; registry version number, `0` for a local file |
  | `churnops_model_info` | gauge (always 1) | `source` (`mlflow` / `local` / `none`), `model_name`, `version` |

  `path` is the route template; unknown URLs are grouped as `unmatched`.

### Notes for downstream work

- **`model_version`** is the first 12 hex chars of the SHA-256 of the model file, so it changes
  whenever the model is retrained. When the model comes from the MLflow registry it is
  `<name>-v<N>` instead (e.g. `churn-model-v4`), and `churnops_model_version` carries `N`.
- **The pickled model is tied to library versions.** Train and serve with the pinned
  `requirements.txt` versions (Python 3.12), otherwise `joblib.load` may fail or warn.
- **The API doesn't import `churn`.** The pipeline only uses scikit-learn classes, so an API image needs
  `app/`, the pinned dependencies and the model file - not `src/`.
- **Class weights are balanced** during training because churn is ~27% of rows. That improves
  recall/F1, but it means `churn_probability` is skewed upward rather than a calibrated probability.
- Retraining (MLflow) can call `churn.train.train(data_path, out_dir)`, which returns the metrics dict.
  `train(..., track=True)` additionally logs to MLflow and registers the model.

## Demo script (viva)

About 15 minutes. Run steps 1-3 before the viva starts (the monitoring install takes a few
minutes). Commands assume a bash shell in the repo root with the venv active (`pip install -r
requirements.txt && pip install -e .`), and Docker, kind, kubectl and helm installed.

**0. Setup (before the viva)**

```bash
bash scripts/setup_cluster.sh            # kind cluster, NodePort 30080 -> localhost:30080
bash scripts/mlflow_up.sh                # MLflow on :5000, joined to the kind network
bash scripts/setup_monitoring.sh         # kube-prometheus-stack + ServiceMonitor + rules + dashboard
kubectl -n monitoring port-forward svc/kube-prometheus-stack-grafana 3000:80 &
kubectl -n monitoring port-forward svc/kube-prometheus-stack-prometheus 9090:9090 &
export MLFLOW_TRACKING_URI=http://localhost:5000
```

The scripted demo uses synthetic data so the gate outcomes are predictable; with the real CSV use
`--data data/telco_churn.csv` and compare `--model logreg` against `--model gbm` instead.

```bash
python scripts/make_sample_data.py --out data/drop1.csv --rows 3000 --seed 0   # "January" data
python scripts/make_sample_data.py --out data/drop2.csv --rows 6000 --seed 3   # "February" data
```

**1. Experiment tracking.** Train the first model and show the run in MLflow (params incl.
`data_sha256`, metrics, model artifact, registry version 1).

```bash
python -m churn.train --data data/drop1.csv --out models/
```

**2. Promotion gate, bootstrap.** No Production model exists yet, so v1 is promoted.

```bash
python -m churn.promote; echo "exit=$?"          # DECISION: PROMOTE ... exit=0
```

**3. Serve the Production model on Kubernetes.** Pods load v1 from the registry.

```bash
python -m churn.export_model --out models/model.joblib     # baked-in fallback
HELM_EXTRA_ARGS="--set env.MLFLOW_TRACKING_URI=http://churnops-mlflow:5000"   bash scripts/deploy.sh churnops:model-v1
curl -s localhost:30080/health                   # "model_version":"churn-model-v1"
curl -s localhost:30080/metrics | grep churnops_model
```

**4. Monitoring.** Start traffic and open Grafana (http://localhost:3000, dashboard "ChurnOps -
Service & Model"): request rate, p95 latency, error rate (the ~2% malformed requests show as 4xx),
predictions by class, model version 1.

```bash
python scripts/load_test.py --url http://127.0.0.1:30080 --duration 900 &
```

**5. Gate rejects.** Retrain on the same data: no improvement, so the candidate is archived and
the service is untouched.

```bash
python -m churn.train --data data/drop1.csv --out models/
python -m churn.promote; echo "exit=$?"          # DECISION: REJECT ... v2 -> Archived, exit=2
```

**6. Gate promotes, then redeploy.** New data produces a better model: v3 replaces v1, which is
archived. Redeploy and watch "Model version over time" step from 1 to 3 in Grafana.

```bash
python -m churn.train --data data/drop2.csv --out models/
python -m churn.promote; echo "exit=$?"          # DECISION: PROMOTE ... v3 -> Production, v1 -> Archived
python -m churn.export_model --out models/model.joblib
HELM_EXTRA_ARGS="--set env.MLFLOW_TRACKING_URI=http://churnops-mlflow:5000"   bash scripts/deploy.sh churnops:model-v3
curl -s localhost:30080/health                   # "model_version":"churn-model-v3"
```

**7. The same thing, automated.** Show `.github/workflows/retrain.yml` (cron + manual trigger),
then trigger it (needs the self-hosted runner from MLOPS.md) and walk through the run page: gate
decision in the job summary, deploy job skipped or run accordingly.

```bash
gh workflow run retrain.yml -f use_sample=true      # or: Actions tab -> Retrain -> Run workflow
```

**8. Alerts.** Open http://localhost:9090/alerts. Scale the service to zero and `ChurnOpsDown`
goes pending, then firing after a minute; scale back up. For drift, send mostly high-risk
customers and watch `ChurnOpsPredictionRateShift` go pending, then firing.

```bash
kubectl scale deploy/churnops-churnops --replicas=0   # wait ~1-2 min, then --replicas=1
python scripts/load_test.py --url http://127.0.0.1:30080 --profile risky --duration 600
```
