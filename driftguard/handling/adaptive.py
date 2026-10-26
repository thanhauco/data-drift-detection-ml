"""Self-healing model wrapper for concept drift.

``AdaptiveModel`` runs prequential (test-then-train) evaluation: each
labelled batch is first predicted with the current model and the per-row
errors go to a drift detector. When the detector fires, the wrapper
collects data from the detector's first warning (or from the drift point)
until it has ``min_retrain_size`` rows of the new concept, then retrains
on exactly that data, so stale old-concept rows are not mixed in.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone

from driftguard.concept import DDM
from driftguard.streaming import StreamingDetector


@dataclass
class RetrainEvent:
    index: int
    n_train: int
    error_rate_before: float
    trained_from: int


def _misclassified(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return (np.asarray(y_true) != np.asarray(y_pred)).astype(float)


class AdaptiveModel:
    """Wrap an sklearn estimator so it retrains itself when its error drifts.

    Parameters
    ----------
    estimator:
        Any sklearn-compatible estimator. It is cloned on every retrain.
    detector:
        Streaming detector fed with per-row errors. Defaults to ``DDM`` for
        0/1 classification errors; use ``ADWIN`` or ``PageHinkley`` for
        continuous losses.
    error_fn:
        ``(y_true, y_pred) -> per-row error``. Defaults to misclassification.
    window_size:
        Number of recent labelled rows kept for retraining.
    min_retrain_size:
        Rows of post-drift data to collect before retraining.
    """

    def __init__(
        self,
        estimator: BaseEstimator,
        detector: StreamingDetector | None = None,
        error_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] = _misclassified,
        window_size: int = 2000,
        min_retrain_size: int = 200,
    ) -> None:
        self.estimator = estimator
        self.detector = detector if detector is not None else DDM()
        self.error_fn = error_fn
        self.window_size, self.min_retrain_size = window_size, min_retrain_size
        self.events: list[RetrainEvent] = []
        self.errors: list[float] = []
        self.n_seen = 0

    def fit(self, X, y) -> "AdaptiveModel":
        self.estimator_ = clone(self.estimator).fit(X, y)
        self._x_buf = pd.DataFrame(X).reset_index(drop=True).tail(self.window_size)
        self._y_buf = np.asarray(y)[-self.window_size:]
        self._warning_start: int | None = None
        self._pending_from: int | None = None
        self._drift_index: int | None = None
        return self

    @property
    def retrain_pending(self) -> bool:
        """True while drift has fired and post-drift data is still being collected."""
        return self._pending_from is not None

    def predict(self, X) -> np.ndarray:
        return self.estimator_.predict(X)

    def update(self, X, y) -> list[RetrainEvent]:
        """Score a labelled batch, feed the detector and retrain on drift."""
        X = pd.DataFrame(X).reset_index(drop=True)
        y = np.asarray(y)
        start = self.n_seen
        self._x_buf = pd.concat([self._x_buf, X], ignore_index=True).tail(self.window_size)
        self._y_buf = np.concatenate([self._y_buf, y])[-self.window_size:]
        self.n_seen += len(X)
        buf_start = self.n_seen - len(self._x_buf)

        new_events = []
        errors = self.error_fn(y, self.predict(X))
        for i in range(len(X)):
            g = start + i
            self.errors.append(float(errors[i]))

            if self._pending_from is None:
                drift = self.detector.update(float(errors[i]))
                warning = getattr(self.detector, "warning_detected", False)
                if warning and self._warning_start is None:
                    self._warning_start = g
                elif not warning and not drift:
                    self._warning_start = None
                if drift:
                    self._drift_index = g
                    self._pending_from = g if self._warning_start is None else self._warning_start
                    self._warning_start = None

            if self._pending_from is None or g - self._pending_from + 1 < self.min_retrain_size:
                continue

            lo = max(self._pending_from, buf_start) - buf_start
            hi = g - buf_start + 1
            self.estimator_ = clone(self.estimator).fit(self._x_buf.iloc[lo:hi], self._y_buf[lo:hi])
            event = RetrainEvent(
                index=self._drift_index,
                n_train=hi - lo,
                error_rate_before=float(np.mean(self.errors[-(hi - lo):])),
                trained_from=lo + buf_start,
            )
            self.events.append(event)
            new_events.append(event)
            self._pending_from = self._drift_index = None
            self.detector.reset()
            if i + 1 < len(X):
                errors[i + 1:] = self.error_fn(y[i + 1:], self.predict(X.iloc[i + 1:]))
        return new_events
