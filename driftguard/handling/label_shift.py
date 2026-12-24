"""Label (prior) shift: estimate new class frequencies without labels, then correct.

Under label shift P(y) changes while P(X | y) stays fixed, e.g. the fraud
rate doubles but fraud still looks the same. Black Box Shift Estimation
(Lipton et al., 2018) recovers the new priors from any fixed classifier:

    mu_target = C @ w

where ``C[i, j] = P(pred = i, y = j)`` is the confusion matrix measured on
labelled held-out source data, ``mu_target[i]`` is the share of target rows
predicted as class i, and ``w[j] = q(y=j) / p(y=j)`` are the class weights.
Re-scaling predicted probabilities by ``w`` (and renormalising) gives the
Bayes-optimal posterior under the new priors, with no retraining.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import ClassifierMixin


class LabelShiftEstimator:
    """Estimate target class priors with BBSE and adjust predicted probabilities.

    ``fit`` needs labelled held-out *source* data (not the training set,
    whose confusion matrix is optimistically biased). ``estimate`` needs
    only unlabelled target features.
    """

    def __init__(self, model: ClassifierMixin, min_weight: float = 0.0) -> None:
        self.model, self.min_weight = model, min_weight

    def fit(self, X_val, y_val) -> "LabelShiftEstimator":
        self.classes_ = np.asarray(self.model.classes_)
        y_val = np.asarray(y_val)
        pred = self.model.predict(X_val)
        k = len(self.classes_)
        index = {c: i for i, c in enumerate(self.classes_)}
        joint = np.zeros((k, k))
        for p, t in zip(pred, y_val):
            joint[index[p], index[t]] += 1
        self.confusion_ = joint / len(y_val)
        self.source_priors_ = self.confusion_.sum(axis=0)
        # A large condition number means classes are confused too often for
        # the prior estimate to be stable.
        self.condition_number_ = float(np.linalg.cond(self.confusion_))
        return self

    def estimate(self, X_target) -> np.ndarray:
        """Return class weights w = q(y) / p(y); also sets ``target_priors_``."""
        pred = self.model.predict(X_target)
        mu = np.array([np.mean(pred == c) for c in self.classes_])
        w, *_ = np.linalg.lstsq(self.confusion_, mu, rcond=None)
        w = np.clip(w, self.min_weight, None)
        priors = w * self.source_priors_
        priors = priors / priors.sum()
        self.target_priors_ = priors
        self.weights_ = priors / np.where(self.source_priors_ > 0, self.source_priors_, 1)
        return self.weights_

    def adjust_proba(self, proba: np.ndarray) -> np.ndarray:
        """Re-weight source-calibrated probabilities to the estimated target priors."""
        if not hasattr(self, "weights_"):
            raise RuntimeError("call estimate() before adjust_proba()")
        adjusted = np.asarray(proba) * self.weights_
        return adjusted / adjusted.sum(axis=1, keepdims=True)

    def predict_proba(self, X_target) -> np.ndarray:
        return self.adjust_proba(self.model.predict_proba(X_target))

    def predict(self, X_target) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X_target), axis=1)]
