"""Concept-drift detectors driven by a model's prediction errors.

Data drift asks "did P(X) change?"; concept drift asks "did P(y | X)
change?". The latter only shows up once labels arrive, as a rising error
rate. These detectors take a binary stream (1 = wrong prediction, 0 =
correct) and raise a *warning* first, then a *drift* signal. Buffering
data from the warning onward gives a clean set to retrain on.
"""

from __future__ import annotations

import math

from driftguard.streaming import StreamingDetector


class DDM(StreamingDetector):
    """Drift Detection Method (Gama et al., 2004).

    Models the error count as binomial and tracks the lowest observed
    ``p + s`` (error rate plus its standard deviation). The detector warns
    when ``p + s`` rises ``warning_level`` sigmas above that minimum and
    signals drift at ``drift_level`` sigmas.
    """

    def __init__(self, warning_level: float = 2.0, drift_level: float = 3.0, min_instances: int = 100) -> None:
        super().__init__()
        self.warning_level, self.drift_level, self.min_instances = warning_level, drift_level, min_instances
        self.warning_detected = False
        self._restart()

    def _params(self) -> dict:
        return dict(warning_level=self.warning_level, drift_level=self.drift_level,
                    min_instances=self.min_instances)

    def _restart(self) -> None:
        self._n = 0
        self._p = 1.0
        self._s = 0.0
        self._p_min = self._s_min = math.inf

    @property
    def error_rate(self) -> float:
        return self._p if self._n else 0.0

    def update(self, value: float) -> bool:
        self.n_seen += 1
        self._n += 1
        self._p += (float(value) - self._p) / self._n
        self._s = math.sqrt(self._p * (1 - self._p) / self._n)
        self.warning_detected = False
        if self._n < self.min_instances:
            return self._flag(False)

        if self._p + self._s <= self._p_min + self._s_min:
            self._p_min, self._s_min = self._p, self._s
        level = self._p + self._s
        if level > self._p_min + self.drift_level * self._s_min:
            self._restart()
            return self._flag(True)
        self.warning_detected = level > self._p_min + self.warning_level * self._s_min
        return self._flag(False)


class EDDM(StreamingDetector):
    """Early Drift Detection Method (Baena-Garcia et al., 2006).

    Tracks the *distance* (in samples) between consecutive errors instead of
    the error rate, which reacts faster to gradual drift. When errors start
    arriving closer together, ``(mean + 2 * std)`` of the distance falls
    relative to its historical maximum.
    """

    def __init__(self, warning_ratio: float = 0.95, drift_ratio: float = 0.9, min_errors: int = 50) -> None:
        super().__init__()
        self.warning_ratio, self.drift_ratio, self.min_errors = warning_ratio, drift_ratio, min_errors
        self.warning_detected = False
        self._restart()

    def _params(self) -> dict:
        return dict(warning_ratio=self.warning_ratio, drift_ratio=self.drift_ratio,
                    min_errors=self.min_errors)

    def _restart(self) -> None:
        self._t = 0
        self._last_error = 0
        self._n_errors = 0
        self._mean = self._m2 = 0.0
        self._max = 0.0

    def update(self, value: float) -> bool:
        self.n_seen += 1
        self._t += 1
        self.warning_detected = False
        if not value:
            return self._flag(False)

        distance = self._t - self._last_error
        self._last_error = self._t
        self._n_errors += 1
        delta = distance - self._mean
        self._mean += delta / self._n_errors
        self._m2 += delta * (distance - self._mean)
        std = math.sqrt(self._m2 / self._n_errors)
        level = self._mean + 2 * std
        if self._n_errors < self.min_errors:
            return self._flag(False)

        # Only start tracking the maximum once the estimate has settled, so a
        # lucky early gap between errors cannot inflate it.
        self._max = max(self._max, level)
        ratio = level / self._max
        if ratio < self.drift_ratio:
            self._restart()
            return self._flag(True)
        self.warning_detected = ratio < self.warning_ratio
        return self._flag(False)
