#!/usr/bin/env bash
# Create (or recreate) the local kind cluster used by ChurnOps.
#
# Usage: bash scripts/setup_cluster.sh
#
# The cluster maps container port 30080 to host port 30080 (see kind-config.yaml),
# which is the NodePort the Helm chart publishes, so the service is reachable at
# http://localhost:30080 from the host.
set -euo pipefail

CLUSTER_NAME="churnops"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
KIND_CONFIG_PATH="$REPO_ROOT/kind-config.yaml"

missing=()
for tool in docker kind kubectl helm; do
  command -v "$tool" &>/dev/null || missing+=("$tool")
done

if [ ${#missing[@]} -ne 0 ]; then
  echo "ERROR: missing required tool(s): ${missing[*]}"
  echo ""
  echo "Install on Ubuntu/Debian:"
  echo ""
  echo "  # kind"
  echo "  curl -Lo ./kind https://kind.sigs.k8s.io/dl/v0.23.0/kind-linux-amd64"
  echo "  chmod +x ./kind && sudo mv ./kind /usr/local/bin/kind"
  echo ""
  echo "  # kubectl"
  echo "  curl -LO \"https://dl.k8s.io/release/\$(curl -Ls https://dl.k8s.io/release/stable.txt)/bin/linux/amd64/kubectl\""
  echo "  chmod +x kubectl && sudo mv kubectl /usr/local/bin/kubectl"
  echo ""
  echo "  # helm"
  echo "  curl -fsSL https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3 | bash"
  echo ""
  echo "  # docker (if missing)"
  echo "  sudo apt-get install -y docker.io && sudo usermod -aG docker \"\$USER\"   # then log out/in"
  echo ""
  echo "Verify each URL before piping anything to a shell."
  exit 1
fi

[ -f "$KIND_CONFIG_PATH" ] || { echo "ERROR: $KIND_CONFIG_PATH not found."; exit 1; }

docker info &>/dev/null || {
  echo "ERROR: cannot talk to the Docker daemon."
  echo "       Start it (sudo systemctl start docker) and make sure your user is in the 'docker' group."
  exit 1
}

if kind get clusters 2>/dev/null | grep -qx "$CLUSTER_NAME"; then
  echo "==> Deleting existing kind cluster '$CLUSTER_NAME'"
  kind delete cluster --name "$CLUSTER_NAME"
fi

echo "==> Creating kind cluster '$CLUSTER_NAME'"
kind create cluster --name "$CLUSTER_NAME" --config "$KIND_CONFIG_PATH"

echo "==> Waiting for the node to become Ready"
kubectl --context "kind-${CLUSTER_NAME}" wait --for=condition=Ready nodes --all --timeout=120s

echo ""
echo "Cluster '$CLUSTER_NAME' is ready (kubectl context: kind-${CLUSTER_NAME})."
echo "Next: bash scripts/deploy.sh"
