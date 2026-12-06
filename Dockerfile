# ---- ChurnOps multi-stage Dockerfile ----
#
# MODEL HANDLING (documented choice)
# ----------------------------------
# The image expects a trained pipeline at $MODEL_PATH (default /app/models/model.joblib).
# There are two supported ways to supply it; both are available at once.
#
#   1. Baked in at build time (default).
#      The build context directory named by the MODEL_DIR build arg is copied to
#      /app/models. MODEL_DIR defaults to "models", so a model sitting at
#      ./models/model.joblib is baked into the image and the container is
#      self-contained - which is what makes `kind load docker-image` work without
#      any host mounts. Override the source directory with:
#          docker build --build-arg MODEL_DIR=artifacts -t churnops .
#
#      IMPORTANT: MODEL_DIR must exist in the build context, even if empty.
#      The repo commits models/.gitkeep so it always does, and scripts/deploy.sh
#      and the CI workflow both `mkdir -p models` defensively. An image built
#      with an empty models/ still starts, but /health returns 503 and the
#      Kubernetes readiness probe never passes - by design, so a missing model
#      is loud rather than silent.
#
#   2. Mounted at run time (overrides whatever was baked in).
#          docker run -p 8000:8000 -v "$(pwd)/models:/app/models" churnops
#      In Kubernetes, mount a PVC / ConfigMap / initContainer output at /app/models,
#      or point MODEL_PATH elsewhere via the chart's `env` values. This is the hook
#      Person 3 should use for MLflow-driven retraining: write the new model to the
#      mounted volume and restart the Deployment, or re-tag and roll out a new image.

# ---------------------------------------------------------------------------
# Stage 1 - build the dependency venv
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS builder

# gcc is only needed if a pinned dependency has no manylinux wheel; it stays in
# this stage and never reaches the runtime image.
RUN apt-get update && apt-get install -y --no-install-recommends gcc && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /build

# Dependencies first: this layer is cached until requirements.txt changes.
COPY requirements.txt ./
RUN python -m venv /opt/venv && \
    /opt/venv/bin/pip install --no-cache-dir --upgrade pip && \
    /opt/venv/bin/pip install --no-cache-dir -r requirements.txt

# ---------------------------------------------------------------------------
# Stage 2 - lean runtime image
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS runtime

# Which build-context directory holds the model artifact (see header).
ARG MODEL_DIR=models

# Non-root user. Created before any COPY so ownership can be set in one pass.
RUN groupadd --system churnops && \
    useradd --system --gid churnops --home-dir /app --shell /sbin/nologin churnops

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH="/app/models/model.joblib"

# Packaging metadata + training package. The API itself does not import `churn`,
# but installing it keeps this single image usable for retraining jobs too
# (Person 3 can run `python -m churn.train` in the same image).
COPY pyproject.toml ./
COPY src/ ./src/
RUN pip install --no-cache-dir --no-deps -e .

# Application code. Copied after the package install so that editing app/ does
# not invalidate the dependency or install layers.
COPY app/ ./app/

# Model artifact directory (must exist in the build context - see header).
COPY ${MODEL_DIR}/ ./models/

RUN mkdir -p /app/models && chown -R churnops:churnops /app

USER churnops

EXPOSE 8000

# Probes the app's own /health endpoint. /health returns 503 while no model is
# loaded, so an image built without a model reports unhealthy instead of
# pretending to be ready.
HEALTHCHECK --interval=30s --timeout=3s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request,sys; sys.exit(0) if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else sys.exit(1)"]

ENTRYPOINT ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
