#!/usr/bin/env bash
# Train the churn model INSIDE the ChurnOps container image.
#
#   bash scripts/train.sh                     # trains from data/telco_churn.csv
#   bash scripts/train.sh --sample            # generates synthetic data, then trains on it
#   bash scripts/train.sh --model gbm         # extra args pass through to churn.train
#   bash scripts/train.sh --data data/x.csv --seed 7
#
# Why in the container rather than on the host:
#
#   * No local Python environment needed - no venv, no `pip install`, and no
#     "ModuleNotFoundError: No module named 'churn'", because the image already
#     has the package installed.
#   * It removes a real failure mode. A joblib pickle is tied to the library
#     versions that produced it, so a model trained against whatever scikit-learn
#     happens to be on the host can fail to load in the container at serve time.
#     Training in the same image that serves guarantees the versions match.
#
# Output lands in ./models on the host (bind-mounted), so the next
# `bash scripts/deploy.sh` bakes it into the serving image.
set -euo pipefail

IMAGE="churnops:latest"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

die() { echo "ERROR: $*" >&2; exit 1; }

command -v docker &>/dev/null || die "'docker' is not installed."
docker info &>/dev/null || die "cannot talk to the Docker daemon (is it running, and is your user in the 'docker' group?)."

USE_SAMPLE=0
PASSTHROUGH=()
for arg in "$@"; do
  if [ "$arg" = "--sample" ]; then USE_SAMPLE=1; else PASSTHROUGH+=("$arg"); fi
done

mkdir -p data models

# The image must exist to train in it. It builds fine with an empty models/
# (models/.gitkeep guarantees the directory is there), so the order is:
# build empty -> train -> rebuild with the model baked in via deploy.sh.
if ! docker image inspect "$IMAGE" &>/dev/null; then
  echo "==> $IMAGE not found; building it first"
  docker build -t "$IMAGE" .
fi

# Run as the host user so files written into the bind-mounted ./models and
# ./data are owned by you and not by the container's system account. The image
# layers are world-readable, so dropping the baked-in user is safe here.
DOCKER_RUN=(
  docker run --rm
  --user "$(id -u):$(id -g)"
  -v "$REPO_ROOT/data:/app/data"
  -v "$REPO_ROOT/models:/app/models"
)

if [ "$USE_SAMPLE" -eq 1 ]; then
  echo "==> Generating synthetic dataset (smoke-test only, NOT a real model)"
  "${DOCKER_RUN[@]}" \
    -v "$REPO_ROOT/scripts:/app/scripts:ro" \
    --entrypoint python "$IMAGE" \
    /app/scripts/make_sample_data.py --out /app/data/telco_churn_sample.csv --rows 2000
  DATA_ARG=(--data /app/data/telco_churn_sample.csv)
else
  # Only default the path when the caller did not pass --data themselves.
  if printf '%s\n' "${PASSTHROUGH[@]+"${PASSTHROUGH[@]}"}" | grep -qx -- "--data"; then
    DATA_ARG=()
  else
    [ -f data/telco_churn.csv ] || die "data/telco_churn.csv not found.
       Download the Telco Customer Churn CSV from Kaggle and save it there:
         https://www.kaggle.com/datasets/blastchar/telco-customer-churn
       (the file is WA_Fn-UseC_-Telco-Customer-Churn.csv; rename it)
       Or smoke-test the pipeline with synthetic data:  bash scripts/train.sh --sample"
    DATA_ARG=(--data /app/data/telco_churn.csv)
  fi
fi

echo "==> Training in $IMAGE"
"${DOCKER_RUN[@]}" --entrypoint python "$IMAGE" \
  -m churn.train "${DATA_ARG[@]}" --out /app/models/ "${PASSTHROUGH[@]+"${PASSTHROUGH[@]}"}"

echo ""
[ -f models/model.joblib ] || die "training finished but models/model.joblib is missing."
ls -la models/
echo ""
echo "==> Model ready. Bake it into the serving image and roll it out:"
echo "    bash scripts/deploy.sh"
