"""Export the current Production model from the MLflow registry to a local joblib file.

    python -m churn.export_model --out models/model.joblib

The retraining workflow runs this after a promotion so that the image it rebuilds has the
Production model baked in at MODEL_PATH. That keeps the image self-contained: the API prefers the
registry when MLFLOW_TRACKING_URI is set, and falls back to this file when the registry is not
reachable. The file has the same format as ``churn.train`` writes (one sklearn Pipeline), and a
``registry.json`` next to it records which registry version it came from.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path

import joblib

from churn.promote import DEFAULT_MODEL_NAME, PRODUCTION
from churn.train import _atomic_write


def export(model_name: str, stage: str, out: Path, tracking_uri: str | None = None) -> str:
    """Write the ``stage`` version of ``model_name`` to ``out``; return its version."""
    import mlflow
    import mlflow.sklearn

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.MlflowClient()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        versions = client.get_latest_versions(model_name, stages=[stage])
    if not versions:
        raise LookupError(f"No '{stage}' version of '{model_name}' in the registry")
    version = versions[0]

    pipeline = mlflow.sklearn.load_model(f"models:/{model_name}/{version.version}")
    out.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(out, lambda p: joblib.dump(pipeline, p))
    info = {"model_name": model_name, "version": str(version.version), "run_id": version.run_id}
    _atomic_write(
        out.parent / "registry.json",
        lambda p: Path(p).write_text(json.dumps(info, indent=2) + "\n"),
    )
    return str(version.version)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="models/model.joblib")
    parser.add_argument(
        "--model-name", default=os.environ.get("MLFLOW_MODEL_NAME", DEFAULT_MODEL_NAME)
    )
    parser.add_argument("--stage", default=PRODUCTION)
    parser.add_argument("--tracking-uri", default=None, help="default: $MLFLOW_TRACKING_URI")
    args = parser.parse_args(argv)

    try:
        version = export(args.model_name, args.stage, Path(args.out), args.tracking_uri)
    except Exception as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"Exported {args.model_name} v{version} ({args.stage}) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
