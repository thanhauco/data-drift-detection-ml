"""Online change detectors for monitoring a stream of values.

Feed them a per-sample signal, such as a feature value, a model score or
a per-prediction loss. ``update`` returns True on the step where a change
is detected.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np


class StreamingDetector:
    """Common interface for online detectors."""

    def __init__(self) -> None:
        self.n_seen = 0
        self.drift_detected = False
        self.detections: list[int] = []

    def update(self, value: float) -> bool:  # pragma: no cover - interface
        raise NotImplementedError

    def update_many(self, values) -> list[int]:
        """Feed a batch; return the stream indices where drift fired."""
        return [self.n_seen - 1 for v in values if self.update(float(v))]

    def reset(self) -> None:
        self.__init__(**self._params())

    def _params(self) -> dict:  # pragma: no cover - interface
        return {}

    def _flag(self, drift: bool) -> bool:
        self.drift_detected = drift
        if drift:
            self.detections.append(self.n_seen - 1)
        return drift


class PageHinkley(StreamingDetector):
    """Page-Hinkley test for a sustained shift in the mean of a stream.

    Accumulates deviations from the running mean (minus a tolerance
    ``delta``) and signals when the cumulative sum rises more than
    ``threshold`` above its historical minimum.
    """

    def __init__(
        self,
        delta: float = 0.05,
        threshold: float = 50.0,
        min_instances: int = 30,
        direction: str = "both",
    ) -> None:
        if direction not in {"up", "down", "both"}:
            raise ValueError("direction must be 'up', 'down' or 'both'")
        super().__init__()
        self.delta, self.threshold = delta, threshold
        self.min_instances, self.direction = min_instances, direction
        self._restart()

    def _params(self) -> dict:
        return dict(delta=self.delta, threshold=self.threshold,
                    min_instances=self.min_instances, direction=self.direction)

    def update(self, value: float) -> bool:
        self.n_seen += 1
        self._count += 1
        self._mean += (value - self._mean) / self._count
        self._sum_up += value - self._mean - self.delta
        self._min_up = min(self._min_up, self._sum_up)
        self._sum_down += value - self._mean + self.delta
        self._max_down = max(self._max_down, self._sum_down)
        if self._count < self.min_instances:
            return self._flag(False)

        up = self._sum_up - self._min_up > self.threshold
        down = self._max_down - self._sum_down > self.threshold
        drift = {"up": up, "down": down, "both": up or down}[self.direction]
        if drift:
            self._restart()
        return self._flag(drift)

    def _restart(self) -> None:
        """Forget the old concept so the next change is measured from here."""
        self._count = 0
        self._mean = 0.0
        self._sum_up = self._min_up = self._sum_down = self._max_down = 0.0


class ADWIN(StreamingDetector):
    """ADaptive WINdowing (Bifet & Gavalda, 2007).

    Keeps a variable-length window of recent values and drops its oldest
    part whenever two sub-windows have means that differ by more than a
    variance-aware Hoeffding-style bound. The window then always reflects
    the current concept, and its length shows how long the data has been
    stationary.
    """

    def __init__(
        self,
        delta: float = 0.002,
        max_window: int = 5000,
        min_sub_window: int = 10,
        check_every: int = 16,
    ) -> None:
        super().__init__()
        self.delta, self.max_window = delta, max_window
        self.min_sub_window, self.check_every = min_sub_window, check_every
        self.window: deque[float] = deque(maxlen=max_window)

    def _params(self) -> dict:
        return dict(delta=self.delta, max_window=self.max_window,
                    min_sub_window=self.min_sub_window, check_every=self.check_every)

    @property
    def mean(self) -> float:
        return float(np.mean(self.window)) if self.window else 0.0

    @property
    def width(self) -> int:
        return len(self.window)

    def update(self, value: float) -> bool:
        self.n_seen += 1
        self.window.append(value)
        if self.n_seen % self.check_every or len(self.window) < 2 * self.min_sub_window:
            return self._flag(False)

        drift = False
        while self._cut():
            drift = True
        return self._flag(drift)

    def _cut(self) -> bool:
        """Drop the oldest values if any split shows a significant mean change."""
        values = np.asarray(self.window)
        n = len(values)
        if n < 2 * self.min_sub_window:
            return False
        variance = values.var()
        prefix = np.cumsum(values)
        total = prefix[-1]
        log_term = math.log(2.0 * math.log(n) / self.delta) if n > 1 else 0.0

        for split in range(self.min_sub_window, n - self.min_sub_window + 1, self.min_sub_window):
            n0, n1 = split, n - split
            mu0 = prefix[split - 1] / n0
            mu1 = (total - prefix[split - 1]) / n1
            m = 1.0 / (1.0 / n0 + 1.0 / n1)
            eps = math.sqrt(2.0 * variance * log_term / m) + 2.0 * log_term / (3.0 * m)
            if abs(mu0 - mu1) > eps:
                for _ in range(split):
                    self.window.popleft()
                return True
        return False
