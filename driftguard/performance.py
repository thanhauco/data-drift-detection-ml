"""Estimate classifier performance on unlabelled data (confidence-based, "CBPE").

Labels often arrive weeks late. If the model's probabilities are
calibrated, a prediction made with probability p is correct with
probability p, so the *expected* confusion matrix of an unlabelled batch
can be computed from the probabilities alone:

    E[TP] = sum(p_i  for predicted positives)    E[FP] = sum(1 - p_i for predicted positives)
    E[FN] = sum(p_i  for predicted negatives)    E[TN] = sum(1 - p_i for predicted negatives)

Calibration learned on reference data stays valid under covariate shift
(P(y | x) unchanged), so this tracks how much a shift hurts. Accuracy
decreases as inputs move further from the reference: the calibration map
averages over the reference input region. On the bundled tests a 0.5-sigma
shift stays within ~2.5 points and a 1-sigma shift within ~5. It does NOT
hold under concept drift: there the model is confidently wrong, and only
real labels reveal it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.isotonic import IsotonicRegression

METRICS = ("accuracy", "precision", "recall", "f1")


def expected_metrics(proba, threshold: float = 0.5, decisions=None) -> dict[str, float]:
    """Expected binary metrics from calibrated positive-class probabilities.

    ``decisions`` (bool array) overrides ``proba >= threshold`` when the
    model's own decision rule differs from thresholding the calibrated value.
    """
    p = np.asarray(proba, dtype=float)
    pos = p >= threshold if decisions is None else np.asarray(decisions, dtype=bool)
    tp, fp = p[pos].sum(), (1 - p[pos]).sum()
    fn, tn = p[~pos].sum(), (1 - p[~pos]).sum()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": float((tp + tn) / len(p)) if len(p) else float("nan"),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "positive_rate": float(pos.mean()) if len(p) else float("nan"),
    }


def realized_metrics(y_true, y_pred) -> dict[str, float]:
    y_true, y_pred = np.asarray(y_true).astype(bool), np.asarray(y_pred).astype(bool)
    tp = np.sum(y_true & y_pred)
    precision = tp / y_pred.sum() if y_pred.sum() else 0.0
    recall = tp / y_true.sum() if y_true.sum() else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": float(np.mean(y_true == y_pred)), "precision": float(precision),
            "recall": float(recall), "f1": float(f1), "positive_rate": float(y_pred.mean())}


class PerformanceEstimator:
    """Estimate a binary classifier's metrics on batches without labels.

    ``fit`` calibrates the model's scores with isotonic regression on
    labelled held-out reference data and stores the realised reference
    metrics as the baseline. ``estimate`` then predicts metrics for any
    unlabelled batch; ``degradation`` is the estimated drop versus baseline.
    """

    def __init__(self, model: ClassifierMixin, threshold: float = 0.5) -> None:
        self.model, self.threshold = model, threshold

    def _scores(self, X) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def fit(self, X_ref, y_ref) -> "PerformanceEstimator":
        self.calibrator_ = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
        self.calibrator_.fit(self._scores(X_ref), np.asarray(y_ref))
        self.baseline_ = realized_metrics(y_ref, self._scores(X_ref) >= self.threshold)
        return self

    def calibrated_proba(self, X) -> np.ndarray:
        return self.calibrator_.predict(self._scores(X))

    def estimate(self, X) -> dict[str, float]:
        """Expected metrics for an unlabelled batch.

        The decision rule stays the model's own (raw score >= threshold);
        the calibrated probability only says how likely each decision is right.
        """
        raw = self._scores(X)
        return expected_metrics(self.calibrator_.predict(raw), decisions=raw >= self.threshold)

    def degradation(self, X) -> dict[str, float]:
        est = self.estimate(X)
        return {m: est[m] - self.baseline_[m] for m in METRICS}

    def estimate_batches(self, batches) -> pd.DataFrame:
        """Estimate metrics for an iterable of (name, X) batches."""
        return pd.DataFrame([{"batch": name, **self.estimate(X)} for name, X in batches]).set_index("batch")
