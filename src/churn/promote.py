"""Promotion gate: decide whether a newly registered model version replaces Production.

    python -m churn.promote --candidate-file models/candidate.json
    python -m churn.promote --version 7 --margin 0.01
    python -m churn.promote --version 7 --dry-run        # decide, change nothing

The candidate's holdout ROC-AUC (logged by ``churn.train``) is compared with the ROC-AUC of the
version currently in the ``Production`` stage of the ``churn-model`` registry entry:

* no Production version yet           -> PROMOTE (bootstrap)
* candidate_auc - production_auc > margin -> PROMOTE: candidate moves to Production, the old
                                         Production version is archived
* otherwise                           -> REJECT: candidate moves to Archived

Exit codes (the retraining workflow branches on them):

    0  promoted
    2  rejected (candidate archived) - an expected outcome, not a failure
    1  error (bad input, registry unreachable, metric missing)

The margin defaults to $PROMOTION_MARGIN, else 0.005. The decision is also written to
$GITHUB_OUTPUT (``promoted``, ``version``, ``decision``) and $GITHUB_STEP_SUMMARY when those are
set, so GitHub Actions can branch on it and show it on the run page.

MLflow deprecated stages in favour of aliases. The gate uses the ``Production`` stage (what the
API and this project's docs refer to) and mirrors it to the ``production`` alias, so either
``models:/churn-model/Production`` or ``models:/churn-model@production`` resolves to the same
version.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger("churnops.promote")

DEFAULT_MODEL_NAME = "churn-model"
DEFAULT_METRIC = "roc_auc"
DEFAULT_MARGIN = 0.005
PRODUCTION = "Production"
ARCHIVED = "Archived"
PRODUCTION_ALIAS = "production"

# Scores are floats: treat differences below this as zero so "exactly the margin" behaves.
EPSILON = 1e-9

EXIT_PROMOTED = 0
EXIT_ERROR = 1
EXIT_REJECTED = 2


class PromotionError(RuntimeError):
    """The gate could not reach a decision (missing version, metric, registry error...)."""


@dataclass(frozen=True)
class Decision:
    promote: bool
    reason: str
    candidate_version: str
    candidate_score: float
    production_version: str | None
    production_score: float | None
    margin: float
    metric: str = DEFAULT_METRIC

    @property
    def delta(self) -> float | None:
        if self.production_score is None:
            return None
        return self.candidate_score - self.production_score

    @property
    def label(self) -> str:
        return "PROMOTE" if self.promote else "REJECT"


def decide(
    candidate_version: str,
    candidate_score: float,
    production_version: str | None,
    production_score: float | None,
    margin: float,
    metric: str = DEFAULT_METRIC,
) -> Decision:
    """Pure decision rule (no registry access), so it can be tested exhaustively."""
    common = dict(
        candidate_version=str(candidate_version),
        candidate_score=candidate_score,
        production_version=None if production_version is None else str(production_version),
        production_score=production_score,
        margin=margin,
        metric=metric,
    )
    if production_version is None:
        return Decision(promote=True, reason="no Production model yet (bootstrap)", **common)
    if str(production_version) == str(candidate_version):
        return Decision(promote=False, reason="candidate is already in Production", **common)
    if production_score is None:
        # Production exists but its run has no score: refuse rather than guess.
        raise PromotionError(f"Production version {production_version} has no '{metric}' metric")

    delta = candidate_score - production_score
    if delta - margin > EPSILON:
        reason = f"{metric} improved by {delta:+.4f} (> margin {margin:.4f})"
        return Decision(promote=True, reason=reason, **common)
    reason = f"{metric} changed by {delta:+.4f} (needs > {margin:+.4f})"
    return Decision(promote=False, reason=reason, **common)


# ---------------------------------------------------------------------------- registry access


def get_client(tracking_uri: str | None = None):
    import mlflow  # lazy: unit tests pass a mocked client and never import mlflow

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    return mlflow.MlflowClient()


def run_metric(client, run_id: str, metric: str) -> float | None:
    value = client.get_run(run_id).data.metrics.get(metric)
    return None if value is None else float(value)


def production_version(client, model_name: str):
    """The ModelVersion currently in the Production stage, or None."""
    versions = client.get_latest_versions(model_name, stages=[PRODUCTION])
    return versions[0] if versions else None


def evaluate_candidate(
    client,
    model_name: str,
    candidate_version: str,
    margin: float,
    metric: str = DEFAULT_METRIC,
) -> Decision:
    """Fetch the candidate and Production scores from the registry and decide."""
    candidate = client.get_model_version(model_name, str(candidate_version))
    candidate_score = run_metric(client, candidate.run_id, metric)
    if candidate_score is None:
        raise PromotionError(
            f"Candidate {model_name} v{candidate_version} (run {candidate.run_id}) "
            f"has no '{metric}' metric"
        )

    current = production_version(client, model_name)
    current_version = current.version if current else None
    current_score = run_metric(client, current.run_id, metric) if current else None
    return decide(
        candidate_version, candidate_score, current_version, current_score, margin, metric
    )


def apply_decision(client, model_name: str, decision: Decision) -> None:
    """Move the candidate to Production (archiving the old one) or to Archived, and tag it."""
    version = decision.candidate_version
    tags = {
        "promotion_decision": decision.label.lower(),
        "promotion_reason": decision.reason,
        "promotion_margin": f"{decision.margin}",
        "compared_with_version": decision.production_version or "none",
    }
    for key, value in tags.items():
        client.set_model_version_tag(model_name, version, key, value)

    if decision.promote:
        client.transition_model_version_stage(
            model_name, version, PRODUCTION, archive_existing_versions=True
        )
        client.set_registered_model_alias(model_name, PRODUCTION_ALIAS, version)
    elif decision.production_version != version:
        client.transition_model_version_stage(model_name, version, ARCHIVED)


# ---------------------------------------------------------------------------- reporting


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def report(decision: Decision, model_name: str, dry_run: bool) -> None:
    prefix = "[dry-run] " if dry_run else ""
    logger.info(
        "%scandidate %s v%s %s=%s | production %s %s=%s | margin=%.4f",
        prefix,
        model_name,
        decision.candidate_version,
        decision.metric,
        _fmt(decision.candidate_score),
        f"v{decision.production_version}" if decision.production_version else "(none)",
        decision.metric,
        _fmt(decision.production_score),
        decision.margin,
    )
    if decision.promote:
        action = f"v{decision.candidate_version} -> {PRODUCTION}"
        if decision.production_version:
            action += f", v{decision.production_version} -> {ARCHIVED}"
    else:
        action = f"v{decision.candidate_version} -> {ARCHIVED}"
    logger.info("%sDECISION: %s (%s); %s", prefix, decision.label, decision.reason, action)

    if path := os.environ.get("GITHUB_OUTPUT"):
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(f"promoted={'true' if decision.promote and not dry_run else 'false'}\n")
            fh.write(f"decision={decision.label.lower()}\n")
            fh.write(f"version={decision.candidate_version}\n")
    if path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(
                f"### Promotion gate: **{decision.label}**{' (dry run)' if dry_run else ''}\n\n"
                f"| | version | {decision.metric} |\n| --- | --- | --- |\n"
                f"| candidate | v{decision.candidate_version} "
                f"| {_fmt(decision.candidate_score)} |\n"
                f"| production | {decision.production_version or '-'} "
                f"| {_fmt(decision.production_score)} |\n\n"
                f"Margin {decision.margin:.4f}. {decision.reason}.\n"
            )


# ---------------------------------------------------------------------------- CLI


def _candidate_from_args(args: argparse.Namespace) -> tuple[str, str]:
    """(model_name, version) from --version or --candidate-file."""
    if args.version:
        return args.model_name, str(args.version)
    path = Path(args.candidate_file)
    if not path.is_file():
        raise PromotionError(
            f"Candidate file '{path}' not found. Train with MLflow enabled first "
            "(MLFLOW_TRACKING_URI=... python -m churn.train), or pass --version."
        )
    candidate = json.loads(path.read_text())
    if not candidate.get("version"):
        raise PromotionError(f"'{path}' has no registered model version")
    return candidate.get("model_name") or args.model_name, str(candidate["version"])


def _default_margin() -> float:
    raw = os.environ.get("PROMOTION_MARGIN", "")
    return float(raw) if raw.strip() else DEFAULT_MARGIN


def main(argv: Sequence[str] | None = None, client=None) -> int:
    parser = argparse.ArgumentParser(description="ChurnOps model promotion gate.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--version", help="registered model version to evaluate")
    source.add_argument(
        "--candidate-file",
        default="models/candidate.json",
        help="candidate.json written by churn.train (default: models/candidate.json)",
    )
    parser.add_argument(
        "--model-name", default=os.environ.get("MLFLOW_MODEL_NAME", DEFAULT_MODEL_NAME)
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=None,
        help=f"required {DEFAULT_METRIC} gain (default: $PROMOTION_MARGIN or {DEFAULT_MARGIN})",
    )
    parser.add_argument("--metric", default=DEFAULT_METRIC)
    parser.add_argument("--tracking-uri", default=None, help="default: $MLFLOW_TRACKING_URI")
    parser.add_argument("--dry-run", action="store_true", help="decide but change nothing")
    args = parser.parse_args(argv)

    logging.basicConfig(format="%(levelname)s %(name)s: %(message)s")
    logger.setLevel(logging.INFO)

    try:
        margin = args.margin if args.margin is not None else _default_margin()
        if margin < 0:
            raise PromotionError(f"margin must be >= 0, got {margin}")
        model_name, version = _candidate_from_args(args)
        with warnings.catch_warnings():
            # Stage APIs are deprecated in MLflow but still the documented contract here.
            warnings.simplefilter("ignore", FutureWarning)
            if client is None:
                client = get_client(args.tracking_uri)
            decision = evaluate_candidate(client, model_name, version, margin, args.metric)
            report(decision, model_name, args.dry_run)
            if not args.dry_run:
                apply_decision(client, model_name, decision)
    except PromotionError as exc:
        logger.error("ERROR: %s", exc)
        return EXIT_ERROR
    except Exception as exc:  # registry unreachable, unknown version, ...
        logger.error("ERROR: promotion gate failed: %s: %s", type(exc).__name__, exc)
        return EXIT_ERROR

    return EXIT_PROMOTED if decision.promote else EXIT_REJECTED


if __name__ == "__main__":
    sys.exit(main())
