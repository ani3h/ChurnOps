# ChurnOps Deployment

Containerisation, CI/CD and Kubernetes for the ChurnOps prediction service.

## Prerequisites

| Tool | Version | Install (Ubuntu/Debian) |
| --- | --- | --- |
| Python | 3.12 | `sudo apt install python3 python3-venv` — note the binary is `python3`, not `python` |
| Docker | 20.10+ | `sudo apt install docker.io` then `sudo usermod -aG docker "$USER"` (log out/in) |
| kind | 0.20+ | `curl -Lo ./kind https://kind.sigs.k8s.io/dl/v0.23.0/kind-linux-amd64 && chmod +x ./kind && sudo mv ./kind /usr/local/bin/kind` |
| kubectl | 1.27+ | `curl -LO "https://dl.k8s.io/release/$(curl -Ls https://dl.k8s.io/release/stable.txt)/bin/linux/amd64/kubectl" && chmod +x kubectl && sudo mv kubectl /usr/local/bin/` |
| Helm | 3.12+ | `curl -fsSL https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3 \| bash` |

`scripts/setup_cluster.sh` checks for all four and prints these commands if any are missing.

## Quickstart

```bash
# 1. Create the kind cluster (maps NodePort 30080 -> localhost:30080)
bash scripts/setup_cluster.sh

# 2. Train a model. The service cannot become Ready without one.
#    Needs data/telco_churn.csv; use --sample to smoke-test without it.
bash scripts/train.sh

# 3. Build the image with the model baked in, load it into kind, install the chart
bash scripts/deploy.sh

# 4. Verify
curl http://localhost:30080/health
```

```bash
curl -X POST http://localhost:30080/predict \
  -H 'content-type: application/json' \
  -d '{
    "SeniorCitizen": 0, "tenure": 5, "MonthlyCharges": 70.35,
    "TotalCharges": 351.75, "gender": "Female", "Partner": "No",
    "Dependents": "No", "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No",
    "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "No", "StreamingMovies": "No",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check"
  }'
# {"churn_probability":0.87,"churn":true,"model_version":"d4b8f3c9894f"}

curl http://localhost:30080/metrics
```

## Training the model

The service returns 503 and never becomes Ready without a model, so this is step one of any deploy.

```bash
bash scripts/train.sh                  # from data/telco_churn.csv
bash scripts/train.sh --sample          # synthetic data, pipeline smoke-test only
bash scripts/train.sh --model gbm       # extra flags pass through to churn.train
```

`scripts/train.sh` runs the training inside the ChurnOps image rather than on the host, for two reasons:

- **No host Python setup.** The image already has the pinned dependencies and the `churn` package installed, so there is no venv to create and no `ModuleNotFoundError: No module named 'churn'`.
- **Version safety.** A joblib pickle is tied to the library versions that produced it. A model trained against whatever scikit-learn is on the host can fail to load in the container at serve time — the hazard called out in the README's interface contract. Training in the image that serves makes a mismatch impossible.

It runs as `--user "$(id -u):$(id -g)"` so `models/model.joblib` and `models/metrics.json` land on the host owned by you, not by the container's system account. Output goes to `./models`, which the next `deploy.sh` bakes into the serving image.

The build order is deliberate: the image builds fine with an empty `models/`, so it is **build empty → train in it → rebuild with the model baked in**.

### Getting the real dataset

Not downloaded for you, and git-ignored. Grab the [Telco Customer Churn CSV](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) from Kaggle (needs a login), rename `WA_Fn-UseC_-Telco-Customer-Churn.csv`, and save it as `data/telco_churn.csv`.

### Smoke-testing without it

`scripts/make_sample_data.py` generates a Telco-shaped synthetic CSV (same column names, same `TotalCharges` blank-at-tenure-0 quirk, ~28% churn rate) so the full path — build, train, image, cluster, `/predict` — can be proven before the real data arrives.

**A model trained on it is meaningless.** Its only purpose is showing the pipeline is wired correctly. Train what you ship from `data/telco_churn.csv`.

## The model artifact

The image expects a pipeline at `$MODEL_PATH` (default `/app/models/model.joblib`). Two supported routes, both live at once:

**Baked in at build time (default).** The build-context directory named by the `MODEL_DIR` build arg (default `models`) is copied to `/app/models`. This is what makes `kind load docker-image` work with no host mounts — the container is self-contained.

```bash
docker build -t churnops .                              # uses ./models
docker build --build-arg MODEL_DIR=artifacts -t churnops .   # uses ./artifacts
```

`MODEL_DIR` must exist in the build context even when empty, because Docker has no conditional `COPY`. The repo commits `models/.gitkeep` so a fresh clone always has it, and both `scripts/deploy.sh` and the CI workflow `mkdir -p models` defensively.

An image built with an empty `models/` still starts, but `/health` returns 503 and the readiness probe never passes. That is deliberate: a missing model fails loudly instead of serving nothing silently.

**Mounted at run time (overrides the baked-in copy).**

```bash
docker run -p 8000:8000 -v "$(pwd)/models:/app/models" churnops
```

In Kubernetes, mount a PVC, ConfigMap or initContainer output at `/app/models`, or point `MODEL_PATH` elsewhere through the chart's `env` values. This is the hook for Person 3's MLflow retraining: write the new model to the mounted volume and restart the Deployment, or re-tag and roll out a new image.

## Docker without Kubernetes

```bash
docker build -t churnops .
docker run -p 8000:8000 churnops
curl http://localhost:8000/health
```

## CI/CD pipeline

`.github/workflows/ci.yml`, on every push and pull request to `main`:

| Job | Does |
| --- | --- |
| `lint` | `ruff check .` and `ruff format --check .`, pip cache |
| `test` | `pytest` against synthetic data (no CSV needed), pip cache |
| `build` | multi-stage Docker build with GitHub Actions layer cache (`type=gha`) |

On push to `main` only, `build` also logs in to GitHub Container Registry and pushes `ghcr.io/<owner>/<repo>` tagged with the short commit SHA and `latest`. Pull requests build but never push, so a fork PR cannot publish an image.

## Continuous deployment

**Implemented: push-based, run manually from the laptop.** After CI publishes an image, deploy it to the local cluster with one command:

```bash
bash scripts/deploy.sh ghcr.io/OWNER/ChurnOps:abc1234
```

`.github/workflows/ci.yml` carries a commented-out `deploy` job that does exactly this. Uncomment it once a self-hosted runner is registered on the machine holding the kind cluster, and merges to `main` deploy automatically.

**Trade-off against a pull-based approach (Argo CD / Flux):**

| | Self-hosted runner (implemented) | Argo CD / Flux (noted) |
| --- | --- | --- |
| Setup | Register one runner; reuses the existing workflow | Install controllers in-cluster, define Application/Kustomization CRs, give Git read access |
| Works on a laptop | Yes — the runner and the cluster are the same machine | Poorly — the controllers need the cluster to be up to reconcile; a kind cluster that comes and goes with the laptop defeats the model |
| Cluster reachability | None needed; the runner is already inside the network | None needed either; the cluster pulls |
| Credentials | GitHub needs a runner with local cluster access, so CI effectively holds cluster admin | Cluster holds read-only Git credentials; CI never touches the cluster. Better blast radius |
| Drift detection | None — state is whatever the last run applied | Continuous reconciliation; manual `kubectl edit` is reverted |
| Audit / rollback | Workflow run logs | Git history is the source of truth; `argocd app rollback` |
| Right for | Laptop demos, coursework, a single ephemeral cluster | Long-lived shared clusters, multiple environments, teams |

For a graded capstone on a laptop the runner approach is the honest choice: it is a dozen lines and it works. For anything long-lived, GitOps wins on credential hygiene and drift detection, and that is the direction to take this if the project outlives the course.

## Helm chart

```bash
helm lint helm/churnops
helm template churnops helm/churnops          # render without deploying
helm uninstall churnops
```

Everything is driven from `values.yaml`:

| Key | Default | Notes |
| --- | --- | --- |
| `replicaCount` | `1` | Ignored when `autoscaling.enabled` |
| `image.repository` / `image.tag` | `churnops` / `latest` | Set by `deploy.sh` |
| `image.pullPolicy` | `IfNotPresent` | `deploy.sh` forces `Never` for kind-loaded images |
| `service.type` / `service.port` / `service.nodePort` | `NodePort` / `8000` / `30080` | `nodePort` must match `kind-config.yaml` |
| `env` | `MODEL_PATH` | Map; every key becomes a container env var |
| `podAnnotations` | `{}` | Map merged into the pod template. `deploy.sh` sets `imageId` here to force a rollout when the image content changes under an unchanged tag |
| `resources` | 100m/256Mi requests, 500m/512Mi limits | |
| `probes.liveness` / `probes.readiness` | both on `/health` | Paths and timings configurable |
| `autoscaling.*` | disabled | CPU-target HPA; needs metrics-server in-cluster |
| `metrics.*` | enabled, `:8000/metrics` | Drives the Prometheus annotations and labels |

Override at deploy time:

```bash
helm upgrade --install churnops helm/churnops \
  --set replicaCount=3 \
  --set autoscaling.enabled=true \
  --set env.MODEL_PATH=/mnt/models/model.joblib
```

### Adding env vars for Person 3

`env` is rendered as a map, so new variables need no template changes:

```yaml
env:
  MODEL_PATH: /app/models/model.joblib
  MLFLOW_TRACKING_URI: http://mlflow:5000
  RETRAIN_SCHEDULE: "0 2 * * *"
```

## Prometheus metrics (Person 3)

Pods and the Service both carry `prometheus.io/scrape`, `prometheus.io/port` and `prometheus.io/path` annotations, and everything is labelled `app.kubernetes.io/name: churnops`. So:

- Annotation-based scraping works with no further changes.
- For the Prometheus Operator, create a ServiceMonitor selecting `app.kubernetes.io/name: churnops` on port name `http`, path `/metrics`. The Service names its port `http` specifically so a ServiceMonitor can reference it by name rather than number.

Exposed metrics are `churnops_http_requests_total`, `churnops_http_request_duration_seconds` and `churnops_predictions_total` (see the interface contract in the README).

## Troubleshooting

**`ERROR: failed to compute cache key: "/models": not found`**
The build context has no `models/` directory. `scripts/deploy.sh` now creates it, but for a bare `docker build`: `mkdir -p models`.

**`Command 'python' not found`**
Ubuntu ships only `python3`. Use `python3`, or activate the venv (`source .venv/bin/activate`, where `python` exists), or `sudo apt install python-is-python3`. `scripts/train.sh` sidesteps this entirely by running in the container.

**`ModuleNotFoundError: No module named 'churn'`**
The training package is not importable: it lives in `src/` and needs either an editable install or an explicit path. Three ways out, easiest first:

```bash
bash scripts/train.sh                     # runs in the container; nothing to install
PYTHONPATH=src python3 -m churn.train ...  # one-off, no install
python3 -m venv .venv && source .venv/bin/activate \
  && pip install -r requirements.txt && pip install -e .   # full local setup
```

**`ERROR: 'kind' is not installed`**
See Prerequisites above. `scripts/deploy.sh` also refuses to run without it rather than half-deploying.

**`curl: (7) Failed to connect to localhost port 30080`**
Nothing is listening. In order: does the cluster exist (`kind get clusters`), is the pod Running (`kubectl get pods -l app.kubernetes.io/name=churnops`), is the Service a NodePort on 30080 (`kubectl get svc`), and does `kind-config.yaml`'s `hostPort` match `values.yaml`'s `service.nodePort`.

**Pod is `Running` but never `Ready`**
The readiness probe is failing, almost always a missing or unloadable model. Check `kubectl logs -l app.kubernetes.io/name=churnops` — the app logs the path it tried. The model is also version-sensitive: it must be trained with the pinned `requirements.txt` versions or `joblib.load` fails.

**`ImagePullBackOff` after `kind load`**
`pullPolicy` must be `Never` for an image side-loaded into kind, otherwise the node tries a registry that has no such image. `deploy.sh` sets this automatically for local builds.

**`Error: UPGRADE FAILED: context deadline exceeded`**
`helm --wait` gave up waiting for pods to become Ready. `deploy.sh` now dumps pod status, container state, recent events and container logs on this failure — read those first. Two usual causes:

- *The new image never rolled out.* Kubernetes rolls pods only when the pod template changes. Rebuilding under an unchanged tag (`churnops:latest`) leaves the template byte-identical, so `helm upgrade` is a no-op and the old pod keeps its old image — including a stale or missing model. `deploy.sh` fixes this by stamping the image's content ID into the `imageId` pod annotation, so a content change always forces a rollout. Force one by hand with:
  `kubectl rollout restart deployment/churnops-churnops --context kind-churnops`
- *The model genuinely will not load.* The readiness probe on `/health` fails forever. Check the logs for the path it tried.

Allow more time with `HELM_TIMEOUT=600s bash scripts/deploy.sh`.

**`another operation (install/upgrade/rollback) is in progress`**
A previous run was interrupted, leaving the release in `pending-upgrade` or `pending-install`. `deploy.sh` detects this and rolls back or uninstalls before retrying. By hand: `helm rollback churnops --kube-context kind-churnops`, or `helm uninstall churnops --kube-context kind-churnops` to start clean.

**Mounted model is unreadable: `Permission denied` on `/app/models`**
Only affects the runtime-mount route, not the baked-in default. The container runs as the system user `churnops`, so a host `models/` directory with `700` permissions owned by your user cannot be read inside it. Either loosen the directory (`chmod 755 models`) or run with a matching uid (`docker run --user "$(id -u):$(id -g)" ...`, which is what `scripts/train.sh` does).

## Cleanup

```bash
helm uninstall churnops              # remove the release, keep the cluster
kind delete cluster --name churnops  # remove the cluster entirely
```
