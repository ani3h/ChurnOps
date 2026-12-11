#!/usr/bin/env bash
# Start the local MLflow tracking server (docker-compose.yml) and, if the kind cluster exists,
# connect it to kind's Docker network so pods can reach it as http://churnops-mlflow:5000.
#
#   bash scripts/mlflow_up.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

docker compose up -d mlflow

echo "==> Waiting for MLflow on http://localhost:5000"
for _ in $(seq 1 60); do
  curl -sf http://localhost:5000/health >/dev/null && break
  sleep 2
done
curl -sf http://localhost:5000/health >/dev/null || { echo "ERROR: MLflow did not become healthy"; exit 1; }

if docker network inspect kind &>/dev/null; then
  if docker inspect -f '{{json .NetworkSettings.Networks}}' churnops-mlflow | grep -q '"kind"'; then
    echo "==> churnops-mlflow is already on the kind network"
  else
    docker network connect kind churnops-mlflow
    echo "==> Connected churnops-mlflow to the kind network"
  fi
  echo "    In-cluster tracking URI: http://churnops-mlflow:5000"
else
  echo "    (no kind network yet; re-run after scripts/setup_cluster.sh to expose MLflow to pods)"
fi

echo ""
echo "MLflow UI:  http://localhost:5000"
echo "Train with: MLFLOW_TRACKING_URI=http://localhost:5000 python -m churn.train --data data/telco_churn.csv"
