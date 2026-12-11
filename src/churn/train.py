"""Train the churn model and write the artifacts.

    python -m churn.train --data data/telco_churn.csv --out models/

Outputs (the interface contract other components rely on):
    <out>/model.joblib  - a single sklearn Pipeline (preprocessing + classifier)
    <out>/metrics.json  - {"accuracy": ..., "f1": ..., "roc_auc": ...} on the holdout split

MLflow tracking (optional). Enabled when ``MLFLOW_TRACKING_URI`` is set or ``--tracking-uri``
is passed, disabled with ``--no-mlflow``:

    MLFLOW_TRACKING_URI=http://localhost:5000 python -m churn.train --data data/telco_churn.csv

logs params, the three metrics and the model to an MLflow run, registers the model as a new
version of ``churn-model`` in the Model Registry, and additionally writes

    <out>/candidate.json - {"model_name", "version", "run_id", "roc_auc", ...}

which ``python -m churn.promote`` reads to decide whether the new version replaces Production.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from churn.features import build_preprocessor, load_data, split_features_target

MODEL_FILENAME = "model.joblib"
METRICS_FILENAME = "metrics.json"
CANDIDATE_FILENAME = "candidate.json"
MODEL_CHOICES = ("logreg", "gbm")
DEFAULT_REGISTERED_MODEL = "churn-model"
DEFAULT_EXPERIMENT = "churnops"


def build_classifier(name: str, seed: int) -> ClassifierMixin:
    """Return the classifier for ``name``. Class weights are balanced since churn is ~27%."""
    if name == "logreg":
        return LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
    if name == "gbm":
        return HistGradientBoostingClassifier(class_weight="balanced", random_state=seed)
    raise ValueError(f"Unknown model '{name}'. Choose one of: {', '.join(MODEL_CHOICES)}")


def build_pipeline(model: str = "logreg", seed: int = 42) -> Pipeline:
    """Single Pipeline: preprocessing + classifier."""
    return Pipeline(
        [("preprocess", build_preprocessor()), ("classifier", build_classifier(model, seed))]
    )


def evaluate(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    """Accuracy, F1 and ROC-AUC of ``pipeline`` on ``(X, y)``."""
    pred = pipeline.predict(X)
    proba = pipeline.predict_proba(X)[:, 1]
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, proba)),
    }


def _atomic_write(path: Path, writer) -> None:
    """Write via a temp file in the same directory, then rename, so readers never see a partial."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    os.close(fd)
    try:
        writer(tmp)
        # mkstemp creates 0600 files; a container running the API as a different user must be
        # able to read artifacts that were baked in or mounted.
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file, logged to MLflow so every model version records which data built it."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train(
    data_path: str | Path,
    out_dir: str | Path,
    model: str = "logreg",
    test_size: float = 0.2,
    seed: int = 42,
    *,
    track: bool = False,
    experiment: str = DEFAULT_EXPERIMENT,
    registered_model_name: str | None = DEFAULT_REGISTERED_MODEL,
) -> dict[str, float]:
    """Train on ``data_path``, save the pipeline and metrics under ``out_dir``, return metrics.

    With ``track=True`` the run is also logged to MLflow (tracking URI taken from the environment
    / ``mlflow.set_tracking_uri``), the model is registered under ``registered_model_name`` and
    ``<out_dir>/candidate.json`` describes the new model version.
    """
    df = load_data(data_path)
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    pipeline = build_pipeline(model, seed)
    pipeline.fit(X_train, y_train)
    metrics = evaluate(pipeline, X_test, y_test)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _atomic_write(out / MODEL_FILENAME, lambda p: joblib.dump(pipeline, p))
    _atomic_write(
        out / METRICS_FILENAME,
        lambda p: Path(p).write_text(json.dumps(metrics, indent=2) + "\n"),
    )

    if track:
        params = {
            "model": model,
            "test_size": test_size,
            "seed": seed,
            "n_rows": len(df),
            "n_train": len(X_train),
            "n_test": len(X_test),
            "churn_rate": round(float(y.mean()), 4),
            "data_file": Path(data_path).name,
            "data_sha256": file_sha256(data_path),
        }
        classifier = pipeline.named_steps["classifier"]
        params.update({f"clf__{k}": v for k, v in classifier.get_params().items()})
        candidate = log_to_mlflow(
            pipeline,
            metrics,
            params,
            input_example=X_test.head(5),
            artifact_dir=out,
            experiment=experiment,
            registered_model_name=registered_model_name,
        )
        _atomic_write(
            out / CANDIDATE_FILENAME,
            lambda p: Path(p).write_text(json.dumps(candidate, indent=2) + "\n"),
        )
    return metrics


def log_to_mlflow(
    pipeline: Pipeline,
    metrics: dict[str, float],
    params: dict,
    *,
    input_example: pd.DataFrame,
    artifact_dir: Path,
    experiment: str = DEFAULT_EXPERIMENT,
    registered_model_name: str | None = DEFAULT_REGISTERED_MODEL,
) -> dict:
    """Log one training run to MLflow and (optionally) register the model.

    Returns the candidate description written to ``candidate.json``.
    """
    import mlflow  # imported lazily: plain training must not need an MLflow server
    import mlflow.sklearn
    from mlflow.models import infer_signature

    mlflow.set_experiment(experiment)
    # Provenance tags. In GitHub Actions these say which commit / trigger produced the model.
    tags = {
        "git_sha": os.environ.get("GITHUB_SHA", "local"),
        "trigger": os.environ.get("GITHUB_EVENT_NAME", "manual"),
        "data_source": os.environ.get("CHURNOPS_DATA_SOURCE", "local"),
    }
    with mlflow.start_run(tags=tags) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(artifact_dir / METRICS_FILENAME))
        signature = infer_signature(input_example, pipeline.predict_proba(input_example)[:, 1])
        # cloudpickle, not MLflow 3's skops default: the pipeline is plain scikit-learn, so this
        # needs no extra dependency and loads anywhere the pinned requirements are installed.
        model_info = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            signature=signature,
            input_example=input_example,
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )

        candidate: dict = {
            "run_id": run.info.run_id,
            "experiment": experiment,
            "model_uri": model_info.model_uri,
            "model_name": None,
            "version": None,
            **metrics,
        }
        if registered_model_name:
            mv = mlflow.register_model(model_info.model_uri, registered_model_name)
            client = mlflow.MlflowClient()
            client.update_model_version(
                registered_model_name,
                mv.version,
                description=(
                    f"{params.get('model')} trained on {params.get('data_file')} "
                    f"(roc_auc={metrics['roc_auc']:.4f}, run {run.info.run_id})"
                ),
            )
            for key, value in metrics.items():
                client.set_model_version_tag(registered_model_name, mv.version, key, f"{value:.6f}")
            candidate["model_name"] = registered_model_name
            candidate["version"] = str(mv.version)
    return candidate


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the ChurnOps churn model.")
    parser.add_argument("--data", default="data/telco_churn.csv", help="path to the Telco CSV")
    parser.add_argument("--out", default="models/", help="output directory for model + metrics")
    parser.add_argument("--model", choices=MODEL_CHOICES, default="logreg")
    parser.add_argument("--test-size", type=float, default=0.2, help="holdout fraction")
    parser.add_argument("--seed", type=int, default=42)
    mlflow_group = parser.add_argument_group(
        "MLflow", "Tracking is on when MLFLOW_TRACKING_URI is set or --tracking-uri is given."
    )
    mlflow_group.add_argument(
        "--tracking-uri", default=None, help="MLflow tracking URI (default: $MLFLOW_TRACKING_URI)"
    )
    mlflow_group.add_argument("--no-mlflow", action="store_true", help="disable MLflow tracking")
    mlflow_group.add_argument(
        "--experiment",
        default=os.environ.get("MLFLOW_EXPERIMENT_NAME", DEFAULT_EXPERIMENT),
        help="MLflow experiment name (default: churnops)",
    )
    mlflow_group.add_argument(
        "--register-as",
        default=os.environ.get("MLFLOW_MODEL_NAME", DEFAULT_REGISTERED_MODEL),
        help="registered model name (default: churn-model); pass '' to skip registration",
    )
    args = parser.parse_args(argv)

    tracking_uri = args.tracking_uri or os.environ.get("MLFLOW_TRACKING_URI")
    track = bool(tracking_uri) and not args.no_mlflow
    if track and args.tracking_uri:
        import mlflow

        mlflow.set_tracking_uri(args.tracking_uri)

    try:
        metrics = train(
            args.data,
            args.out,
            args.model,
            args.test_size,
            args.seed,
            track=track,
            experiment=args.experiment,
            registered_model_name=args.register_as or None,
        )
    except FileNotFoundError as exc:
        parser.exit(1, f"error: {exc}\n")

    print(f"Saved {Path(args.out) / MODEL_FILENAME} and {Path(args.out) / METRICS_FILENAME}")
    print(json.dumps(metrics, indent=2))
    if track:
        candidate = json.loads((Path(args.out) / CANDIDATE_FILENAME).read_text())
        print(f"MLflow run {candidate['run_id']} logged to {tracking_uri}")
        if candidate["version"]:
            print(f"Registered {candidate['model_name']} version {candidate['version']}")
    else:
        print("MLflow tracking disabled (set MLFLOW_TRACKING_URI to enable)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
