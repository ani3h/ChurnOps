"""Promotion gate tests. The MLflow registry is a MagicMock: no server, no mlflow import."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest

from churn.promote import (
    ARCHIVED,
    EXIT_ERROR,
    EXIT_PROMOTED,
    EXIT_REJECTED,
    PRODUCTION,
    PRODUCTION_ALIAS,
    PromotionError,
    decide,
    main,
)

MODEL = "churn-model"


def make_registry(candidate_auc, production=None, candidate_version="5"):
    """Mock MlflowClient holding a candidate version and optionally a Production version.

    ``production`` is ``(version, auc)`` or None. An auc of None means the run lacks the metric.
    """
    runs = {"run-cand": candidate_auc}
    versions = {candidate_version: SimpleNamespace(version=candidate_version, run_id="run-cand")}
    prod_versions = []
    if production is not None:
        prod_version, prod_auc = production
        runs["run-prod"] = prod_auc
        mv = SimpleNamespace(version=prod_version, run_id="run-prod")
        versions[prod_version] = mv
        prod_versions = [mv]

    client = MagicMock(name="MlflowClient")

    def get_model_version(name, version):
        assert name == MODEL
        if version not in versions:
            raise RuntimeError(f"RESOURCE_DOES_NOT_EXIST: version {version}")
        return versions[version]

    def get_run(run_id):
        auc = runs[run_id]
        return SimpleNamespace(
            data=SimpleNamespace(metrics={} if auc is None else {"roc_auc": auc})
        )

    client.get_model_version.side_effect = get_model_version
    client.get_run.side_effect = get_run
    client.get_latest_versions.return_value = prod_versions
    return client


def run_gate(client, *args):
    return main(["--version", "5", "--model-name", MODEL, *args], client=client)


@pytest.fixture(autouse=True)
def _no_github_env(monkeypatch):
    for var in ("GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY", "PROMOTION_MARGIN"):
        monkeypatch.delenv(var, raising=False)


# --- pure decision rule ----------------------------------------------------------------------


def test_decide_bootstraps_when_no_production():
    d = decide("1", 0.70, None, None, margin=0.01)
    assert d.promote and "bootstrap" in d.reason and d.delta is None


@pytest.mark.parametrize(
    ("candidate", "production", "margin", "promote"),
    [
        (0.85, 0.80, 0.01, True),  # clear improvement
        (0.805, 0.80, 0.01, False),  # better, but not by the margin
        (0.81, 0.80, 0.01, False),  # exactly the margin is not enough (strictly greater)
        (0.80, 0.80, 0.0, False),  # a tie never replaces Production
        (0.75, 0.80, 0.0, False),  # worse
        (0.8001, 0.80, 0.0, True),  # zero margin: any improvement wins
    ],
)
def test_decide_margin_rule(candidate, production, margin, promote):
    d = decide("2", candidate, "1", production, margin=margin)
    assert d.promote is promote
    assert d.delta == pytest.approx(candidate - production)


def test_decide_rejects_candidate_that_is_already_production():
    d = decide("3", 0.9, "3", 0.9, margin=0.0)
    assert not d.promote and "already" in d.reason


def test_decide_refuses_when_production_has_no_metric():
    with pytest.raises(PromotionError, match="no 'roc_auc'"):
        decide("2", 0.9, "1", None, margin=0.0)


# --- gate against a mocked registry ----------------------------------------------------------


def test_promotes_better_candidate_and_archives_old_production(caplog):
    client = make_registry(0.86, production=("4", 0.80))

    code = run_gate(client, "--margin", "0.01")

    assert code == EXIT_PROMOTED
    client.transition_model_version_stage.assert_called_once_with(
        MODEL, "5", PRODUCTION, archive_existing_versions=True
    )
    client.set_registered_model_alias.assert_called_once_with(MODEL, PRODUCTION_ALIAS, "5")
    assert "DECISION: PROMOTE" in caplog.text
    assert "v4 -> Archived" in caplog.text


def test_archives_candidate_that_does_not_beat_margin(caplog):
    client = make_registry(0.805, production=("4", 0.80))

    code = run_gate(client, "--margin", "0.01")

    assert code == EXIT_REJECTED
    client.transition_model_version_stage.assert_called_once_with(MODEL, "5", ARCHIVED)
    client.set_registered_model_alias.assert_not_called()
    assert "DECISION: REJECT" in caplog.text


def test_first_model_is_promoted_without_comparison():
    client = make_registry(0.70, production=None)

    assert run_gate(client) == EXIT_PROMOTED
    client.transition_model_version_stage.assert_called_once_with(
        MODEL, "5", PRODUCTION, archive_existing_versions=True
    )


def test_decision_is_tagged_on_the_candidate_version():
    client = make_registry(0.70, production=("4", 0.80))

    run_gate(client, "--margin", "0")

    client.set_model_version_tag.assert_has_calls(
        [
            call(MODEL, "5", "promotion_decision", "reject"),
            call(MODEL, "5", "compared_with_version", "4"),
        ],
        any_order=True,
    )


def test_dry_run_decides_but_changes_nothing(caplog):
    client = make_registry(0.95, production=("4", 0.80))

    code = run_gate(client, "--dry-run")

    assert code == EXIT_PROMOTED
    client.transition_model_version_stage.assert_not_called()
    client.set_registered_model_alias.assert_not_called()
    client.set_model_version_tag.assert_not_called()
    assert "[dry-run]" in caplog.text


def test_margin_defaults_from_environment(monkeypatch):
    monkeypatch.setenv("PROMOTION_MARGIN", "0.1")
    client = make_registry(0.85, production=("4", 0.80))  # +0.05 < 0.1

    assert run_gate(client) == EXIT_REJECTED


def test_negative_margin_is_an_error():
    client = make_registry(0.85, production=("4", 0.80))

    assert run_gate(client, "--margin", "-0.1") == EXIT_ERROR
    client.transition_model_version_stage.assert_not_called()


def test_candidate_without_metric_is_an_error(caplog):
    client = make_registry(None, production=("4", 0.80))

    assert run_gate(client) == EXIT_ERROR
    assert "has no 'roc_auc' metric" in caplog.text
    client.transition_model_version_stage.assert_not_called()


def test_registry_failure_is_an_error_not_a_rejection(caplog):
    client = make_registry(0.9)
    client.get_latest_versions.side_effect = ConnectionError("registry unreachable")

    assert run_gate(client) == EXIT_ERROR
    assert "registry unreachable" in caplog.text


def test_unknown_candidate_version_is_an_error():
    client = make_registry(0.9)

    assert main(["--version", "999", "--model-name", MODEL], client=client) == EXIT_ERROR


# --- candidate file & GitHub Actions integration ---------------------------------------------


def test_reads_candidate_from_file_written_by_train(tmp_path):
    path = tmp_path / "candidate.json"
    path.write_text(json.dumps({"model_name": MODEL, "version": "5", "roc_auc": 0.9}))
    client = make_registry(0.9, production=("4", 0.80))

    assert main(["--candidate-file", str(path)], client=client) == EXIT_PROMOTED


def test_missing_candidate_file_is_an_error(tmp_path, caplog):
    code = main(["--candidate-file", str(tmp_path / "nope.json")], client=MagicMock())

    assert code == EXIT_ERROR
    assert "not found" in caplog.text


def test_writes_github_outputs_and_summary(tmp_path, monkeypatch):
    out, summary = tmp_path / "out", tmp_path / "summary"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    client = make_registry(0.86, production=("4", 0.80))

    run_gate(client)

    outputs = dict(line.split("=", 1) for line in out.read_text().splitlines())
    assert outputs == {"promoted": "true", "decision": "promote", "version": "5"}
    assert "PROMOTE" in summary.read_text()


def test_dry_run_never_reports_promoted_to_github(tmp_path, monkeypatch):
    out = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))

    run_gate(make_registry(0.95, production=("4", 0.80)), "--dry-run")

    assert "promoted=false" in out.read_text()
