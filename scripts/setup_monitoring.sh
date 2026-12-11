#!/usr/bin/env bash
# Install kube-prometheus-stack on the kind cluster and wire up ChurnOps monitoring:
# ServiceMonitor, alert rules (PrometheusRule) and the Grafana dashboard.
#
#   bash scripts/setup_monitoring.sh
#
# Then:
#   kubectl --context kind-churnops -n monitoring port-forward svc/kube-prometheus-stack-grafana 3000:80
#   kubectl --context kind-churnops -n monitoring port-forward svc/kube-prometheus-stack-prometheus 9090:9090
#   kubectl --context kind-churnops -n monitoring port-forward svc/kube-prometheus-stack-alertmanager 9093:9093
set -euo pipefail

CLUSTER_NAME="churnops"
KUBE_CONTEXT="kind-${CLUSTER_NAME}"
NAMESPACE="monitoring"
RELEASE="kube-prometheus-stack"
CHART_VERSION="${KPS_CHART_VERSION:-}"   # pin with KPS_CHART_VERSION=<version> if you need to

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

die() { echo "ERROR: $*" >&2; exit 1; }
for tool in kubectl helm; do
  command -v "$tool" &>/dev/null || die "'$tool' is not installed (see DEPLOY.md prerequisites)."
done
kubectl config get-contexts -o name | grep -qx "$KUBE_CONTEXT" \
  || die "kubectl context '$KUBE_CONTEXT' not found. Run: bash scripts/setup_cluster.sh"
KUBECTL=(kubectl --context "$KUBE_CONTEXT")

echo "==> Installing $RELEASE into namespace $NAMESPACE (takes a few minutes the first time)"
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts >/dev/null 2>&1 || true
helm repo update prometheus-community >/dev/null
helm upgrade --install "$RELEASE" prometheus-community/kube-prometheus-stack \
  --kube-context "$KUBE_CONTEXT" -n "$NAMESPACE" --create-namespace \
  -f monitoring/k8s/kube-prometheus-stack-values.yaml \
  ${CHART_VERSION:+--version "$CHART_VERSION"} \
  --wait --timeout 10m

echo "==> ServiceMonitor"
"${KUBECTL[@]}" apply -f monitoring/k8s/servicemonitor.yaml

echo "==> Alert rules (PrometheusRule from monitoring/prometheus/alerts.yml)"
{
  cat <<'YAML'
apiVersion: monitoring.coreos.com/v1
kind: PrometheusRule
metadata:
  name: churnops-alerts
  namespace: default
  labels:
    app.kubernetes.io/name: churnops
    release: kube-prometheus-stack
spec:
YAML
  sed 's/^/  /' monitoring/prometheus/alerts.yml   # indent the rule groups under spec:
} | "${KUBECTL[@]}" apply -f -

echo "==> Grafana dashboard (ConfigMap picked up by the Grafana sidecar)"
"${KUBECTL[@]}" -n "$NAMESPACE" create configmap churnops-dashboard \
  --from-file=churnops-dashboard.json=monitoring/grafana/dashboards/churnops-dashboard.json \
  --dry-run=client -o yaml | "${KUBECTL[@]}" apply -f -
"${KUBECTL[@]}" -n "$NAMESPACE" label configmap churnops-dashboard grafana_dashboard=1 --overwrite

PASSWORD="$("${KUBECTL[@]}" -n "$NAMESPACE" get secret "$RELEASE-grafana" \
  -o jsonpath='{.data.admin-password}' | base64 -d)"

cat <<EOT

Monitoring is ready.
  Grafana:      kubectl --context $KUBE_CONTEXT -n $NAMESPACE port-forward svc/$RELEASE-grafana 3000:80
                http://localhost:3000  (admin / $PASSWORD)  -> dashboard "ChurnOps - Service & Model"
  Prometheus:   kubectl --context $KUBE_CONTEXT -n $NAMESPACE port-forward svc/$RELEASE-prometheus 9090:9090
                http://localhost:9090/targets  (look for serviceMonitor/default/churnops)
  Alertmanager: kubectl --context $KUBE_CONTEXT -n $NAMESPACE port-forward svc/$RELEASE-alertmanager 9093:9093
EOT
