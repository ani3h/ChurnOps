"""Train the churn model and write the artifacts.

    python -m churn.train --data data/telco_churn.csv --out models/

Outputs (the interface contract other components rely on):
    <out>/model.joblib  - a single sklearn Pipeline (preprocessing + classifier)
    <out>/metrics.json  - {"accuracy": ..., "f1": ..., "roc_auc": ...} on the holdout split
"""

from __future__ import annotations

import argparse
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
MODEL_CHOICES = ("logreg", "gbm")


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


def train(
    data_path: str | Path,
    out_dir: str | Path,
    model: str = "logreg",
    test_size: float = 0.2,
    seed: int = 42,
) -> dict[str, float]:
    """Train on ``data_path``, save the pipeline and metrics under ``out_dir``, return metrics."""
    X, y = split_features_target(load_data(data_path))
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
    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the ChurnOps churn model.")
    parser.add_argument("--data", default="data/telco_churn.csv", help="path to the Telco CSV")
    parser.add_argument("--out", default="models/", help="output directory for model + metrics")
    parser.add_argument("--model", choices=MODEL_CHOICES, default="logreg")
    parser.add_argument("--test-size", type=float, default=0.2, help="holdout fraction")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    try:
        metrics = train(args.data, args.out, args.model, args.test_size, args.seed)
    except FileNotFoundError as exc:
        parser.exit(1, f"error: {exc}\n")

    print(f"Saved {Path(args.out) / MODEL_FILENAME} and {Path(args.out) / METRICS_FILENAME}")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
