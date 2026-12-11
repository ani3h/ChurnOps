#!/usr/bin/env bash
# Build the ChurnOps image, load it into the local kind cluster and
# helm upgrade --install the chart.
#
# Usage:
#   bash scripts/deploy.sh                          # build locally, tag churnops:latest
#   bash scripts/deploy.sh churnops:v2              # build locally with a custom tag
#   bash scripts/deploy.sh ghcr.io/OWNER/churnops:abc1234
#                                                   # pull an already-published image
#
# An image reference containing a "/" is treated as a registry image: it is NOT
# built or loaded locally, it is pulled by the cluster.
#
# Env overrides:  HELM_TIMEOUT (default 300s)
#                 HELM_EXTRA_ARGS  extra flags appended to `helm upgrade`, e.g. to make the pods
#                 load the Production model from MLflow (see MLOPS.md):
#                   HELM_EXTRA_ARGS="--set env.MLFLOW_TRACKING_URI=http://churnops-mlflow:5000"
set -euo pipefail

CLUSTER_NAME="churnops"
RELEASE_NAME="churnops"
CHART_PATH="helm/churnops"
NODE_PORT=30080
HELM_TIMEOUT="${HELM_TIMEOUT:-300s}"
SELECTOR="app.kubernetes.io/name=churnops"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

die() { echo "ERROR: $*" >&2; exit 1; }

# ---------------------------------------------------------------- preflight
for tool in docker kind kubectl helm; do
  command -v "$tool" &>/dev/null || die "'$tool' is not installed. Run scripts/setup_cluster.sh for install hints."
done

kind get clusters 2>/dev/null | grep -qx "$CLUSTER_NAME" \
  || die "kind cluster '$CLUSTER_NAME' does not exist. Run: bash scripts/setup_cluster.sh"

# Point kubectl/helm at the kind cluster explicitly rather than trusting
# whatever the current context happens to be.
KUBE_CONTEXT="kind-${CLUSTER_NAME}"
kubectl config get-contexts -o name | grep -qx "$KUBE_CONTEXT" \
  || die "kubectl context '$KUBE_CONTEXT' not found."

KUBECTL=(kubectl --context "$KUBE_CONTEXT")

IMAGE_REF="${1:-churnops:latest}"

# Split repo:tag only when the colon appears after the last "/", so a registry
# host:port (localhost:5000/churnops) is not mistaken for a tag.
if [[ "${IMAGE_REF##*/}" == *:* ]]; then
  IMAGE_REPO="${IMAGE_REF%:*}"
  IMAGE_TAG="${IMAGE_REF##*:}"
else
  IMAGE_REPO="$IMAGE_REF"
  IMAGE_TAG="latest"
fi

# The Dockerfile does `COPY ${MODEL_DIR}/ ./models/`, which fails outright if the
# directory is absent. models/.gitkeep is committed so a fresh clone has it, but
# create it anyway so a stale checkout or a cleaned tree cannot break the build.
mkdir -p models

MODEL_PRESENT=1
if [ ! -f models/model.joblib ]; then
  MODEL_PRESENT=0
  echo "WARNING: models/model.joblib not found."
  echo "         The image will build and the pod will start, but /health will"
  echo "         return 503 and the readiness probe will never pass."
  echo "         Train one first:  bash scripts/train.sh          (or --sample)"
  echo ""
fi

# ---------------------------------------------------------------- build
if [[ "$IMAGE_REPO" != *"/"* ]]; then
  echo "==> Building $IMAGE_REF"
  docker build -t "$IMAGE_REF" .

  echo "==> Loading $IMAGE_REF into kind cluster '$CLUSTER_NAME'"
  kind load docker-image "$IMAGE_REF" --name "$CLUSTER_NAME"
  PULL_POLICY="Never"     # image is already on the node; never reach out to a registry

  # Kubernetes only rolls pods when the pod template changes. Rebuilding under
  # an unchanged tag leaves the template byte-identical, so `helm upgrade` would
  # be a no-op and the running pod would keep its old image - including an old
  # or missing model. Stamping the image's content ID into a pod annotation
  # makes the template change whenever the image content does.
  IMAGE_ID="$(docker image inspect --format '{{.Id}}' "$IMAGE_REF" 2>/dev/null || true)"
  [ -n "$IMAGE_ID" ] || IMAGE_ID="build-$(date +%s)"
else
  echo "==> Using registry image $IMAGE_REF (not built locally)"
  PULL_POLICY="IfNotPresent"
  # CI tags by commit SHA, so the tag itself is the unique identifier.
  IMAGE_ID="$IMAGE_REF"
fi

# ---------------------------------------------------------------- release state
# A run interrupted mid-upgrade leaves the release in pending-*, which blocks
# every later upgrade with "another operation is in progress". Clear it rather
# than making the user decode that message. A plain "failed" status is fine to
# upgrade over and is left alone.
RELEASE_STATUS="$(helm status "$RELEASE_NAME" --kube-context "$KUBE_CONTEXT" \
  -o json 2>/dev/null | sed -n 's/.*"status":"\([a-z-]*\)".*/\1/p' | head -1 || true)"

case "$RELEASE_STATUS" in
  pending-install)
    echo "==> Release is wedged in pending-install; uninstalling before retry"
    helm uninstall "$RELEASE_NAME" --kube-context "$KUBE_CONTEXT" --wait || true
    ;;
  pending-upgrade|pending-rollback)
    echo "==> Release is wedged in $RELEASE_STATUS; rolling back before retry"
    helm rollback "$RELEASE_NAME" --kube-context "$KUBE_CONTEXT" --wait --timeout 120s || true
    ;;
esac

# ---------------------------------------------------------------- deploy
echo "==> helm upgrade --install $RELEASE_NAME"
HELM_ARGS=(
  upgrade --install "$RELEASE_NAME" "$CHART_PATH"
  --kube-context "$KUBE_CONTEXT"
  --set image.repository="$IMAGE_REPO"
  --set image.tag="$IMAGE_TAG"
  --set image.pullPolicy="$PULL_POLICY"
  --set service.nodePort="$NODE_PORT"
  --set-string podAnnotations.imageId="$IMAGE_ID"
)
# Word-split on purpose: HELM_EXTRA_ARGS holds several flags.
# shellcheck disable=SC2206
if [ -n "${HELM_EXTRA_ARGS:-}" ]; then HELM_ARGS+=(${HELM_EXTRA_ARGS}); fi

# --wait blocks until pods are Ready. With no model the readiness probe can
# never pass, so waiting would just burn the timeout and exit non-zero.
HELM_WAITED=0
if [ "$MODEL_PRESENT" -eq 1 ]; then
  HELM_ARGS+=(--wait --timeout "$HELM_TIMEOUT")
  HELM_WAITED=1
else
  echo "    (skipping --wait: no model, readiness cannot pass)"
fi

# ---------------------------------------------------------------- diagnostics
# If --wait times out, the useful information is in the pod's status, its
# events and its logs. Print all three instead of leaving the user with
# "context deadline exceeded" and nothing to go on.
diagnose() {
  echo ""
  echo "---------------- deploy failed: diagnostics ----------------"
  echo ""
  echo "== Pods =="
  "${KUBECTL[@]}" get pods -l "$SELECTOR" -o wide || true
  echo ""
  echo "== Rollout status =="
  "${KUBECTL[@]}" rollout status "deployment/${RELEASE_NAME}-churnops" --timeout=5s || true
  echo ""
  echo "== Container state / probe failures =="
  "${KUBECTL[@]}" get pods -l "$SELECTOR" \
    -o jsonpath='{range .items[*]}{.metadata.name}{"\n"}  phase: {.status.phase}{"\n"}  ready: {.status.containerStatuses[0].ready}{"\n"}  restarts: {.status.containerStatuses[0].restartCount}{"\n"}  state: {.status.containerStatuses[0].state}{"\n\n"}{end}' 2>/dev/null || true
  echo ""
  echo "== Recent events =="
  "${KUBECTL[@]}" get events --sort-by=.lastTimestamp 2>/dev/null | tail -20 || true
  echo ""
  echo "== Container logs =="
  "${KUBECTL[@]}" logs -l "$SELECTOR" --tail=40 --all-containers 2>/dev/null || true
  echo ""
  echo "------------------------------------------------------------"
  echo "Most common causes:"
  echo "  * Model missing or unloadable  -> check the logs above for the path it tried."
  echo "    The pickle is version-sensitive: train with scripts/train.sh so the"
  echo "    training and serving library versions match."
  echo "  * ImagePullBackOff            -> a local image needs pullPolicy=Never (set automatically)."
  echo "  * Pod Running but never Ready -> the readiness probe on /health is failing."
  echo ""
  echo "Re-run with a longer wait:  HELM_TIMEOUT=600s bash scripts/deploy.sh"
  exit 1
}

if ! helm "${HELM_ARGS[@]}"; then
  [ "$HELM_WAITED" -eq 1 ] && diagnose
  die "helm upgrade --install failed."
fi

# ---------------------------------------------------------------- verify
echo ""
"${KUBECTL[@]}" get pods -l "$SELECTOR"
echo ""
"${KUBECTL[@]}" get svc -l "$SELECTOR"
echo ""

if [ "$MODEL_PRESENT" -eq 1 ]; then
  echo "==> Deployed and Ready. Verify with:"
  echo "    curl http://localhost:${NODE_PORT}/health"
else
  echo "==> Deployed, but NOT serving: no model baked into the image."
  echo "    Run: bash scripts/train.sh   then re-run this script."
  echo "    Inspect with: kubectl --context $KUBE_CONTEXT logs -l $SELECTOR"
fi
