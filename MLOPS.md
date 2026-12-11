# ChurnOps MLOps: tracking, retraining, promotion, monitoring

This guide covers experiment tracking with MLflow, the promotion gate, scheduled retraining and
monitoring. It builds on the service ([README.md](README.md)) and the container/Kubernetes setup
([DEPLOY.md](DEPLOY.md)) and reuses both: the same `churn.train`, the same image, the same
`scripts/deploy.sh` and Helm chart.

| Piece | Where |
| --- | --- |
| MLflow tracking server + model registry | `docker-compose.yml`, `scripts/mlflow_up.sh` |
| Training with tracking + registration | `src/churn/train.py` |
| Promotion gate | `src/churn/promote.py`, `tests/test_promote.py` |
| Export the Production model to a file | `src/churn/export_model.py` |
| Serving the Production model | `app/registry.py`, `app/main.py` |
| Scheduled retraining | `.github/workflows/retrain.yml`, `scripts/fetch_data.sh` |
| Monitoring | `monitoring/`, `scripts/setup_monitoring.sh`, `scripts/load_test.py` |

## 1. MLflow tracking server

```bash
bash scripts/mlflow_up.sh          # = docker compose up -d mlflow, plus kind networking (below)
# UI: http://localhost:5000
```

The server (`ghcr.io/mlflow/mlflow:v3.18.1`) keeps runs and the registry in SQLite and model files
on the `mlflow-data` volume, and proxies artifact up/downloads itself (`--serve-artifacts`). So any
client, including a pod in kind, needs nothing but HTTP access to port 5000: no shared disk, no S3.
`docker compose down` keeps the data; `docker compose down -v` wipes it.

The client side is `mlflow-skinny` (pinned in `requirements.txt` to the server's version). It is
much smaller than full `mlflow` and has everything training, the gate and the API need.

## 2. Training with tracking

Tracking turns on when `MLFLOW_TRACKING_URI` is set (or `--tracking-uri` is passed). Without it,
`churn.train` behaves exactly as before, so the CLI, `scripts/train.sh`, the tests and CI are
unchanged.

```bash
export MLFLOW_TRACKING_URI=http://localhost:5000
python -m churn.train --data data/telco_churn.csv --out models/              # logreg
python -m churn.train --data data/telco_churn.csv --out models/ --model gbm
```

Each run, in experiment `churnops`:

| Logged | What |
| --- | --- |
| params | `model`, `test_size`, `seed`, `n_rows`, `n_train`, `n_test`, `churn_rate`, `data_file`, `data_sha256` (which data built the model), and every classifier hyperparameter as `clf__*` |
| metrics | `accuracy`, `f1`, `roc_auc` on the holdout split (same as `metrics.json`) |
| artifacts | the sklearn pipeline as an MLflow model (with signature + input example), `metrics.json` |
| tags | `git_sha`, `trigger` (push / schedule / workflow_dispatch / manual), `data_source` |

The model is then **registered as a new version of `churn-model`** with its metrics as version
tags, and `models/candidate.json` records `{model_name, version, run_id, roc_auc, ...}` for the gate.
New versions start with no stage: nothing is served until the gate promotes it.

Flags: `--experiment NAME`, `--register-as NAME` (`''` to skip registration), `--no-mlflow`.

> The model is stored with cloudpickle, not MLflow 3's default `skops` format: the pipeline is
> plain scikit-learn, so this needs no extra dependency. As with any pickle, load only models from
> your own registry.

## 3. Promotion gate

```bash
python -m churn.promote                                   # reads models/candidate.json
python -m churn.promote --version 7 --margin 0.01
python -m churn.promote --dry-run                         # decide, change nothing
```

Rule (on holdout ROC-AUC, the metric logged by training):

| Situation | Decision | Registry change | Exit |
| --- | --- | --- | --- |
| No Production version yet | PROMOTE (bootstrap) | candidate -> Production | 0 |
| `candidate - production > margin` | PROMOTE | candidate -> Production, old Production -> Archived | 0 |
| otherwise (incl. ties) | REJECT | candidate -> Archived | 2 |
| candidate already Production | REJECT | none | 2 |
| missing metric / unknown version / registry down / bad input | ERROR | none | 1 |

The margin is `--margin`, else `$PROMOTION_MARGIN`, else `0.005`. Requiring a margin stops the
service flapping between models whose scores differ only by noise.

The log states the decision on one line, for example:

```
INFO churnops.promote: candidate churn-model v4 roc_auc=0.8173 | production v1 roc_auc=0.7733 | margin=0.0050
INFO churnops.promote: DECISION: PROMOTE (roc_auc improved by +0.0440 (> margin 0.0050)); v4 -> Production, v1 -> Archived
```

Every evaluated version also gets tags in the registry (`promotion_decision`, `promotion_reason`,
`promotion_margin`, `compared_with_version`), so the decision is visible in the MLflow UI. In
GitHub Actions it also writes `promoted`/`decision`/`version` to `$GITHUB_OUTPUT` and a table to
the job summary.

**Stages vs aliases.** MLflow has deprecated stages in favour of aliases but still supports them.
The gate uses the `Production` stage (what this project's API and docs use) and mirrors it to the
`production` alias, so `models:/churn-model/Production` and `models:/churn-model@production`
point to the same version. Moving fully to aliases later only touches `promote.py` and
`app/registry.py`.

Tests: `tests/test_promote.py` covers the decision rule and the gate against a mocked
`MlflowClient` (promote, reject, bootstrap, dry run, env margin, missing metric, registry
failure, GitHub outputs). No server needed.

## 4. Serving the Production model

At startup the API loads, in order:

1. if `MLFLOW_TRACKING_URI` is set: the `MLFLOW_MODEL_STAGE` (default `Production`) version of
   `MLFLOW_MODEL_NAME` (default `churn-model`) from the registry;
2. otherwise, or if that fails for any reason (registry down, no Production version, bad
   artifact): the file at `MODEL_PATH`, exactly as before.

The registry client is set to fail fast (1 retry, 10 s timeout) so an unreachable MLflow delays
startup by seconds, not minutes, and never trips the liveness probe. The model is loaded once at
startup, so a new Production version is picked up on the next rollout (which the retrain
workflow triggers).

| Exposed | Registry model | Local file |
| --- | --- | --- |
| `model_version` in `/health` and `/predict` | `churn-model-v4` | 12-char file hash (unchanged) |
| `churnops_model_version` gauge | `4` | `0` |
| `churnops_model_info{source,model_name,version}` | `source="mlflow"` | `source="local"` (`"none"` when nothing loaded) |

### Reaching MLflow from the kind cluster

The kind node is a Docker container, so pods can reach any container on Docker's `kind` network
by name. `scripts/mlflow_up.sh` connects `churnops-mlflow` to that network (re-run it after
creating the cluster). Then deploy with:

```bash
HELM_EXTRA_ARGS="--set env.MLFLOW_TRACKING_URI=http://churnops-mlflow:5000" \
  bash scripts/deploy.sh
```

`HELM_EXTRA_ARGS` is a small hook added to `deploy.sh` (extra flags for `helm upgrade`); without
it the script behaves as before. You can also set `env.MLFLOW_TRACKING_URI` in
`helm/churnops/values.yaml`. This works the same on Docker Desktop and on Linux. MLflow 3 rejects
unknown `Host` headers, which is why `docker-compose.yml` lists `churnops-mlflow` in
`--allowed-hosts`; add any other name you use there.

## 5. Scheduled retraining (`.github/workflows/retrain.yml`)

Triggers: every Monday 02:00 UTC (`schedule`), and manually (`workflow_dispatch`) with inputs
`model`, `margin`, `data_url`, `use_sample`, `dry_run`, `force_deploy`.

```
retrain job:  checkout -> install -> check MLflow -> fetch data -> train + register -> gate
deploy job:   (only if promoted, or force_deploy)
              export Production -> scripts/deploy.sh (build image, kind load, helm upgrade) -> smoke test
```

The gate's exit code drives the flow: `0` sets `promoted=true` and the deploy job runs; `2` is a
normal outcome (notice: "candidate rejected; Production unchanged") and the deploy job is
skipped; anything else fails the run. `metrics.json` and `candidate.json` are uploaded as run
artifacts. A `concurrency` group stops two retrains racing on the Production stage.

### Where it runs

Both jobs need the MLflow server and the kind cluster, which live on your machine, so they run on
a **self-hosted runner** with labels `self-hosted, local-deploy` (the same runner DEPLOY.md
describes for `ci.yml`'s deploy job). Register one on the machine that runs Docker, kind and
MLflow (your laptop, or the Ubuntu VM):

1. GitHub repo -> Settings -> Actions -> Runners -> New self-hosted runner -> Linux; follow the
   commands, and add the label `local-deploy` when `config.sh` asks.
2. On that machine: `bash scripts/setup_cluster.sh`, `bash scripts/mlflow_up.sh`, and make sure
   `docker`, `kind`, `kubectl`, `helm` and `curl` work for the runner's user.
3. Start the runner (`./run.sh`, or `sudo ./svc.sh install && sudo ./svc.sh start`).

Scheduled workflows only run from the default branch, and a run waits in the queue until the
runner is online.

### Repository variables and secrets (Settings -> Secrets and variables -> Actions)

| Name | Kind | Default | Purpose |
| --- | --- | --- | --- |
| `MLFLOW_TRACKING_URI` | variable | `http://localhost:5000` | MLflow as seen from the runner |
| `MLFLOW_TRACKING_URI_IN_CLUSTER` | variable | unset | e.g. `http://churnops-mlflow:5000`; when set, pods load from the registry |
| `PROMOTION_MARGIN` | variable | `0.005` | default gate margin |
| `RETRAIN_MODEL` | variable | `logreg` | classifier for scheduled runs |
| `RETRAIN_RUNNER` | variable | `["self-hosted","local-deploy"]` | `runs-on` labels as JSON |
| `DATA_PATH` / `DATA_URL` / `DATA_RELEASE_TAG` / `DATA_SHA256` / `USE_SAMPLE_DATA` | variable | unset | training data, see below |
| `DATA_URL` / `DATA_TOKEN` | secret | unset | private URL / bearer token for the data |

### How the training data reaches the workflow

The dataset is git-ignored, so `scripts/fetch_data.sh` puts it at `data/telco_churn.csv`, taking
the first configured source:

1. **`DATA_PATH`**: a file already on the runner, for example a directory an upstream export job
   drops the latest data into (`/srv/churnops/data/telco_churn.csv`). Fits the self-hosted
   runner best: data never leaves your machine.
2. **`DATA_URL`**: an http(s) URL. Simplest options:
   - a **GitHub release asset**: create a release (e.g. `data-v1`) in this repo, attach the CSV
     renamed to `telco_churn.csv`, and set `DATA_URL` to
     `https://github.com/<owner>/<repo>/releases/download/data-v1/telco_churn.csv`
     (public repo; for a private repo use `DATA_RELEASE_TAG` instead);
   - a **public mirror** of the Telco CSV (IBM publishes one in its
     `telco-customer-churn-on-icp4d` GitHub repo; check the URL before relying on it);
   - a **presigned S3/GCS URL**, stored as the `DATA_URL` secret so it is masked in logs.
   For a new data drop, upload a new file and update the variable (or overwrite the asset).
   Set `DATA_SHA256` to fail fast if the file changes unexpectedly.
3. **`DATA_RELEASE_TAG`**: downloads `telco_churn.csv` from that release with `gh` and the
   workflow's own token (works for private repos; needs `gh` on the runner).
4. **`use_sample` input / `USE_SAMPLE_DATA=true`**: synthetic data from
   `scripts/make_sample_data.py`, seeded by day of year so each scheduled run sees a different
   dataset. For demonstrating the pipeline only.

The chosen source is recorded on the MLflow run (`data_source` tag), with the file's SHA-256 as a
param.

> The runner trains with `actions/setup-python` 3.12 and the pinned `requirements.txt`, the same
> versions as the serving image, so the pickled model loads in the container (see the README's
> note on version-tied pickles).

## 6. Monitoring

### On the kind cluster (kube-prometheus-stack)

```bash
bash scripts/setup_monitoring.sh
```

This installs `prometheus-community/kube-prometheus-stack` into namespace `monitoring` with
`monitoring/k8s/kube-prometheus-stack-values.yaml` (selectors opened up, kind's unreachable
control-plane targets disabled), then applies:

- `monitoring/k8s/servicemonitor.yaml`: scrape the `churnops` Service, port `http`, `/metrics`,
  every 15 s;
- a `PrometheusRule` built from `monitoring/prometheus/alerts.yml`;
- the dashboard as a ConfigMap labelled `grafana_dashboard=1` (the Grafana sidecar imports it).

The same steps by hand:

```bash
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm repo update
helm upgrade --install kube-prometheus-stack prometheus-community/kube-prometheus-stack \
  -n monitoring --create-namespace -f monitoring/k8s/kube-prometheus-stack-values.yaml --wait
kubectl apply -f monitoring/k8s/servicemonitor.yaml
kubectl -n monitoring create configmap churnops-dashboard \
  --from-file=monitoring/grafana/dashboards/churnops-dashboard.json
kubectl -n monitoring label configmap churnops-dashboard grafana_dashboard=1
```

Open the UIs with port-forwards (the script prints the Grafana password):

```bash
kubectl -n monitoring port-forward svc/kube-prometheus-stack-grafana 3000:80
kubectl -n monitoring port-forward svc/kube-prometheus-stack-prometheus 9090:9090
kubectl -n monitoring port-forward svc/kube-prometheus-stack-alertmanager 9093:9093
```

### Without Kubernetes (docker compose)

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000     # or: docker run -p 8000:8000 churnops
docker compose --profile monitoring up -d
# Prometheus http://localhost:9090, Grafana http://localhost:3000 (admin / admin)
```

Same alert rules and the same dashboard, provisioned automatically.

### Dashboard: "ChurnOps - Service & Model"

| Panel | Query (simplified) |
| --- | --- |
| Model version / model source | `churnops_model_version`, `churnops_model_info` |
| Request rate | `sum by (path,status) (rate(churnops_http_requests_total[1m]))` |
| p50/p95/p99 latency of `/predict` | `histogram_quantile(0.95, sum by (le) (rate(..._bucket{path="/predict"}[5m])))` |
| Error rate | 5xx and 4xx share of all requests |
| Predictions by class | `sum by (predicted_class) (rate(churnops_predictions_total[5m]))` |
| Churn-prediction rate vs 6h baseline | churn share over 10 m and over 6 h |
| Model version over time | steps up on each promotion + rollout |

### Alerts (`monitoring/prometheus/alerts.yml`)

| Alert | Fires when | Severity |
| --- | --- | --- |
| `ChurnOpsDown` | no successfully scraped ChurnOps target for 1 m (also when scaled to 0) | critical |
| `ChurnOpsModelNotLoaded` | the service runs without any model for 2 m | critical |
| `ChurnOpsHighLatencyP95` | `/predict` p95 > 500 ms for 5 m | warning |
| `ChurnOpsHighErrorRate` | > 5% of requests are 5xx for 5 m | critical |
| `ChurnOpsPredictionRateShift` | churn share over 10 m differs from the 6 h baseline by > 20 points for 5 m (with > 30 predictions) | warning |

`monitoring/prometheus/alerts_test.yml` unit-tests the rules with promtool:

```bash
docker run --rm --entrypoint promtool -v "$PWD/monitoring/prometheus:/p" -w /p \
  prom/prometheus:v3.5.0 test rules alerts_test.yml
```

To see alerts live: `kubectl scale deploy/churnops-churnops --replicas=0` (ChurnOpsDown after
~1 m), or `python scripts/load_test.py --url http://127.0.0.1:30080 --profile risky --duration 900`
after some mixed traffic (ChurnOpsPredictionRateShift goes pending, then firing).

## 7. Troubleshooting

**`train` hangs, then fails with "Max retries exceeded"**: `MLFLOW_TRACKING_URI` points at a
server that is not running. `bash scripts/mlflow_up.sh`, or unset the variable / pass
`--no-mlflow` to train without tracking.

**Gate exits 1 with "has no 'roc_auc' metric"**: the version was registered by something other
than `churn.train`. Promote it by hand in the MLflow UI, or retrain.

**Pods log "Could not load churn-model/Production from MLflow ... falling back to MODEL_PATH"**:
the registry was unreachable from the pod, which then served the baked-in file
(`churnops_model_info{source="local"}`). Check that `scripts/mlflow_up.sh` was re-run after the
cluster was created (`docker network inspect kind` should list `churnops-mlflow`) and the URI is
`http://churnops-mlflow:5000`. A `403` means the host name is missing from `--allowed-hosts`.

**`UnicodeEncodeError` printing "View run ..." on Windows**: MLflow prints emoji; set
`PYTHONUTF8=1` (PowerShell: `$env:PYTHONUTF8=1`). Linux runners are unaffected.

**Retrain run stays "Queued"**: no online runner with labels `self-hosted, local-deploy`.
