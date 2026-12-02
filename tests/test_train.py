import json

import joblib
import pytest
from sklearn.pipeline import Pipeline

from churn.features import FEATURE_COLUMNS, clean_data, split_features_target
from churn.train import (
    METRICS_FILENAME,
    MODEL_FILENAME,
    build_classifier,
    main,
    train,
)

METRIC_KEYS = {"accuracy", "f1", "roc_auc"}


def test_train_writes_contract_artifacts(trained_dir):
    assert (trained_dir / MODEL_FILENAME).is_file()
    metrics = json.loads((trained_dir / METRICS_FILENAME).read_text())

    assert set(metrics) == METRIC_KEYS  # exact contract keys, nothing extra
    assert all(0.0 <= v <= 1.0 for v in metrics.values())


def test_artifacts_are_world_readable(trained_dir):
    # The API may run as a different user than the trainer (containers, mounted volumes).
    for name in (MODEL_FILENAME, METRICS_FILENAME):
        assert (trained_dir / name).stat().st_mode & 0o044 == 0o044


def test_no_temp_files_left_behind(trained_dir):
    assert sorted(p.name for p in trained_dir.iterdir()) == [METRICS_FILENAME, MODEL_FILENAME]


def test_model_learns_signal_from_synthetic_data(trained_dir):
    metrics = json.loads((trained_dir / METRICS_FILENAME).read_text())

    assert metrics["roc_auc"] > 0.7  # synthetic churn is driven by contract/tenure/etc.


def test_saved_artifact_is_a_single_pipeline_that_predicts_raw_features(trained_dir, raw_df):
    pipeline = joblib.load(trained_dir / MODEL_FILENAME)
    X, _ = split_features_target(clean_data(raw_df))

    assert isinstance(pipeline, Pipeline)
    assert [name for name, _ in pipeline.steps] == ["preprocess", "classifier"]

    proba = pipeline.predict_proba(X.head(5))
    assert proba.shape == (5, 2)
    assert ((proba >= 0) & (proba <= 1)).all()
    assert list(pipeline.classes_) == [0, 1]
    assert list(pipeline.feature_names_in_) == FEATURE_COLUMNS


def test_artifact_does_not_depend_on_the_churn_package(trained_dir):
    # The API loads the pickle without the training package installed, so it must only
    # reference third-party classes.
    assert b"churn.features" not in (trained_dir / MODEL_FILENAME).read_bytes()


def test_training_is_deterministic(csv_path, tmp_path):
    first = train(csv_path, tmp_path / "a", seed=7)
    second = train(csv_path, tmp_path / "b", seed=7)

    assert first == second


def test_gradient_boosting_option_trains(csv_path, tmp_path):
    metrics = train(csv_path, tmp_path, model="gbm")

    assert set(metrics) == METRIC_KEYS
    assert isinstance(joblib.load(tmp_path / MODEL_FILENAME), Pipeline)


def test_unknown_model_name_is_rejected():
    with pytest.raises(ValueError, match="Unknown model"):
        build_classifier("svm", seed=0)


def test_train_creates_missing_output_directory(csv_path, tmp_path):
    out = tmp_path / "nested" / "models"

    train(csv_path, out)

    assert (out / MODEL_FILENAME).is_file()
    assert (out / METRICS_FILENAME).is_file()


def test_cli_trains_and_prints_metrics(csv_path, tmp_path, capsys):
    exit_code = main(["--data", str(csv_path), "--out", str(tmp_path)])

    assert exit_code == 0
    assert (tmp_path / MODEL_FILENAME).is_file()
    assert "roc_auc" in capsys.readouterr().out


def test_cli_missing_data_file_exits_with_error(tmp_path, capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--data", str(tmp_path / "nope.csv"), "--out", str(tmp_path)])

    assert excinfo.value.code == 1
    assert "Dataset not found" in capsys.readouterr().err
