#!/usr/bin/env bash
# Put the training CSV at data/telco_churn.csv for the retraining workflow (or by hand).
#
# The real dataset is not in the repo (it is git-ignored), so it has to come from somewhere.
# The first source that is configured wins:
#
#   1. DATA_PATH          a file already on the machine (self-hosted runner), e.g. a directory
#                         an upstream job drops the latest export into:
#                           DATA_PATH=/srv/churnops/data/telco_churn.csv
#   2. DATA_URL           an http(s) URL to the CSV: a GitHub release asset, a public mirror, a
#                         presigned S3/GCS URL. DATA_TOKEN, if set, is sent as a bearer token
#                         (for private release assets / internal endpoints).
#   3. DATA_RELEASE_TAG   a release of this repository with the CSV attached as telco_churn.csv,
#                         downloaded with the gh CLI (needs GH_TOKEN, e.g. secrets.GITHUB_TOKEN).
#   4. USE_SAMPLE=true    synthetic Telco-shaped data from scripts/make_sample_data.py.
#                         Pipeline demo only: the model is meaningless.
#
# DATA_SHA256, if set, must match the downloaded file (guards against a silently changed URL).
# Writes "data_source=<...>" to $GITHUB_OUTPUT when running in GitHub Actions.
#
#   DATA_URL=https://example.com/telco.csv bash scripts/fetch_data.sh
#   USE_SAMPLE=true bash scripts/fetch_data.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

OUT="${OUT:-data/telco_churn.csv}"
PYTHON="${PYTHON:-python3}"
command -v "$PYTHON" &>/dev/null || PYTHON=python
mkdir -p "$(dirname "$OUT")"

die() { echo "ERROR: $*" >&2; exit 1; }

if [ -n "${DATA_PATH:-}" ]; then
  [ -f "$DATA_PATH" ] || die "DATA_PATH=$DATA_PATH does not exist on this machine."
  cp "$DATA_PATH" "$OUT"
  SOURCE="path:$DATA_PATH"
elif [ -n "${DATA_URL:-}" ]; then
  AUTH=()
  [ -n "${DATA_TOKEN:-}" ] && AUTH=(-H "Authorization: Bearer ${DATA_TOKEN}")
  echo "==> Downloading training data from ${DATA_URL%%\?*}"   # never echo query-string secrets
  curl -fsSL --retry 3 "${AUTH[@]+"${AUTH[@]}"}" -o "$OUT" "$DATA_URL" \
    || die "download failed: ${DATA_URL%%\?*}"
  SOURCE="url:${DATA_URL%%\?*}"
elif [ -n "${DATA_RELEASE_TAG:-}" ]; then
  command -v gh &>/dev/null || die "DATA_RELEASE_TAG needs the gh CLI on this runner."
  gh release download "$DATA_RELEASE_TAG" --pattern "$(basename "$OUT")" \
    --output "$OUT" --clobber
  SOURCE="release:$DATA_RELEASE_TAG"
elif [ "${USE_SAMPLE:-false}" = "true" ]; then
  echo "==> No data source configured; generating SYNTHETIC data (demo only)"
  "$PYTHON" scripts/make_sample_data.py --out "$OUT" --rows "${SAMPLE_ROWS:-5000}" \
    --seed "${SAMPLE_SEED:-$(date +%j)}"   # day-of-year seed: each scheduled run sees new data
  SOURCE="synthetic"
else
  die "no training data source configured.
       Set one of DATA_PATH, DATA_URL, DATA_RELEASE_TAG (repository variables or secrets for
       the retrain workflow), or USE_SAMPLE=true for a synthetic demo. See MLOPS.md."
fi

[ -s "$OUT" ] || die "$OUT is empty."
head -1 "$OUT" | grep -q "Churn" || die "$OUT does not look like the Telco CSV (no Churn column)."

if [ -n "${DATA_SHA256:-}" ]; then
  ACTUAL="$(sha256sum "$OUT" | cut -d' ' -f1)"
  [ "$ACTUAL" = "$DATA_SHA256" ] || die "checksum mismatch: expected $DATA_SHA256, got $ACTUAL"
fi

ROWS=$(( $(wc -l < "$OUT") - 1 ))
echo "==> $OUT ready: $ROWS rows from $SOURCE"
[ -n "${GITHUB_OUTPUT:-}" ] && echo "data_source=$SOURCE" >> "$GITHUB_OUTPUT"
exit 0
