"""Time-windowed drift monitoring over timestamped production data.

A single comparison says *whether* data drifted; a monitor says *when* it
started, *how fast* it grows and whether it is a blip or a trend. Data is
split into calendar windows (``freq``: "D", "W", "MS", ...), each window
is compared against the reference, and alerts fire only after drift has
persisted for ``persistence`` consecutive windows, which keeps one noisy
day from paging anyone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from driftguard.detector import DriftDetector, DriftReport


@dataclass
class Alert:
    window_start: pd.Timestamp
    window_end: pd.Timestamp
    features: list[str]
    drift_share: float
    consecutive: int

    @property
    def message(self) -> str:
        names = ", ".join(self.features) or "joint distribution"
        return (f"Drift for {self.consecutive} consecutive window(s) ending {self.window_end:%Y-%m-%d}: "
                f"{names} (share={self.drift_share:.0%})")


@dataclass
class MonitorResult:
    windows: list[tuple[pd.Timestamp, pd.Timestamp, DriftReport]]
    alerts: list[Alert] = field(default_factory=list)
    skipped: list[tuple[pd.Timestamp, int]] = field(default_factory=list)

    def history(self) -> pd.DataFrame:
        """One row per window: size, dataset verdict, drift share and drifted features."""
        rows = [{
            "window_start": start,
            "window_end": end,
            "n": report.n_current,
            "dataset_drift": report.dataset_drift,
            "drift_share": report.drift_share,
            "drifted_features": ", ".join(report.drifted_features),
        } for start, end, report in self.windows]
        return pd.DataFrame(rows)

    def psi_table(self) -> pd.DataFrame:
        """PSI per feature (columns) per window (rows): the drift trajectory."""
        return pd.DataFrame(
            {start: {n: f.psi for n, f in report.features.items()} for start, _, report in self.windows}
        ).T.rename_axis("window_start")

    def first_drift(self) -> pd.Timestamp | None:
        return next((start for start, _, r in self.windows if r.dataset_drift), None)


class DriftMonitor:
    """Run a DriftDetector over consecutive time windows.

    Parameters
    ----------
    reference:
        Reference data. ``time_column`` is dropped from it if present.
    time_column:
        Timestamp column in the monitored data.
    freq:
        pandas offset alias for the window size, e.g. "D", "W", "MS".
    min_window_size:
        Windows with fewer rows are skipped; their tests would be noise.
    persistence:
        Consecutive drifting windows required before an alert.
    on_alert:
        Optional callback invoked with each Alert, e.g. to post to chat.
    **detector_kwargs:
        Passed to DriftDetector (``exclude``, ``multivariate``, ``min_psi``, ...).
    """

    def __init__(
        self,
        reference: pd.DataFrame,
        time_column: str,
        freq: str = "W",
        min_window_size: int = 100,
        persistence: int = 2,
        on_alert: Callable[[Alert], None] | None = None,
        **detector_kwargs,
    ) -> None:
        if persistence < 1:
            raise ValueError("persistence must be >= 1")
        self.time_column, self.freq = time_column, freq
        self.min_window_size, self.persistence, self.on_alert = min_window_size, persistence, on_alert
        exclude = set(detector_kwargs.pop("exclude", ())) | {time_column}
        self.detector = DriftDetector(reference.drop(columns=[time_column], errors="ignore"),
                                      exclude=exclude, **detector_kwargs)

    def run(self, data: pd.DataFrame) -> MonitorResult:
        if self.time_column not in data.columns:
            raise ValueError(f"time column {self.time_column!r} not found")
        data = data.assign(**{self.time_column: pd.to_datetime(data[self.time_column])})
        result = MonitorResult(windows=[])
        streak = 0
        for start, window in data.groupby(pd.Grouper(key=self.time_column, freq=self.freq)):
            if len(window) < self.min_window_size:
                result.skipped.append((start, len(window)))
                continue
            report = self.detector.detect(window.drop(columns=[self.time_column]))
            end = window[self.time_column].max()
            result.windows.append((start, end, report))

            streak = streak + 1 if report.dataset_drift else 0
            if streak >= self.persistence:
                alert = Alert(start, end, report.drifted_features, report.drift_share, streak)
                result.alerts.append(alert)
                if self.on_alert is not None:
                    self.on_alert(alert)
        return result
