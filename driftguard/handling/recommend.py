"""Turn a DriftReport into a prioritised list of remediation steps."""

from __future__ import annotations

from dataclasses import dataclass, field

from driftguard.detector import DriftReport
from driftguard.types import Severity

_PRIORITY = {"high": 0, "medium": 1, "low": 2}


@dataclass
class Recommendation:
    action: str
    priority: str
    reason: str
    features: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        scope = f" [{', '.join(self.features)}]" if self.features else ""
        return f"({self.priority}) {self.action}{scope}: {self.reason}"


def recommend_actions(
    report: DriftReport,
    missing_rate_tolerance: float = 0.05,
    min_unseen_share: float = 0.01,
) -> list[Recommendation]:
    """Suggest how to respond to the drift in ``report``.

    Data-quality problems come first: a broken upstream join or a new
    unmapped category often looks like drift but is fixed in the pipeline,
    not the model.
    """
    recs: list[Recommendation] = []

    missing_jump = [
        f.name for f in report.features.values()
        if f.stats.get("missing_rate_current", 0) - f.stats.get("missing_rate_reference", 0) > missing_rate_tolerance
    ]
    if missing_jump:
        recs.append(Recommendation(
            "check_data_pipeline", "high",
            "Missing-value rate rose sharply; look for a broken upstream source or join before touching the model.",
            missing_jump,
        ))

    unseen = [f.name for f in report.features.values() if f.stats.get("unseen_share", 0) >= min_unseen_share]
    if unseen:
        recs.append(Recommendation(
            "update_encoders", "high",
            "Categories absent from training data appeared; make sure encoders handle unknowns and "
            "consider retraining once enough examples are labelled.",
            unseen,
        ))

    severe = [n for n in report.drifted_features if report.features[n].severity == Severity.HIGH]
    if report.dataset_drift:
        recs.append(Recommendation(
            "retrain", "high",
            "A large share of the inputs shifted; retrain on recent labelled data, and validate on the newest slice.",
            report.drifted_features,
        ))
        recs.append(Recommendation(
            "reweight", "medium",
            "If fresh labels are delayed, fit ImportanceWeighter(reference, current) and retrain with "
            "sample_weight to correct covariate shift in the meantime.",
        ))
    elif report.drifted_features:
        recs.append(Recommendation(
            "investigate_features", "high" if severe else "medium",
            "A few features drifted; check whether they changed upstream, and measure their impact on "
            "model performance (e.g. via feature importance) before retraining.",
            report.drifted_features,
        ))

    if any(t.drift for t in report.multivariate) and not report.drifted_features:
        top = next((t.details.get("top_features") for t in report.multivariate if t.details.get("top_features")), None)
        recs.append(Recommendation(
            "investigate_interactions", "medium",
            "Joint distribution shifted while every marginal looks stable; feature relationships "
            "(correlations, segments) changed.",
            list(top)[:5] if top else [],
        ))

    if report.dataset_drift or report.drifted_features:
        recs.append(Recommendation(
            "monitor_performance", "medium",
            "Track labelled error with DDM/ADWIN (or AdaptiveModel) to tell harmless covariate drift from "
            "concept drift that actually hurts predictions.",
        ))
    if not recs:
        recs.append(Recommendation("no_action", "low", "No meaningful drift detected; keep monitoring."))

    return sorted(recs, key=lambda r: _PRIORITY[r.priority])
