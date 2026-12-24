import numpy as np
import pandas as pd
import pytest

from driftguard.monitor import DriftMonitor


def _daily(seed: int = 0, days: int = 28, per_day: int = 300, drift_from: int = 14) -> pd.DataFrame:
    """Daily data whose `amount` mean starts climbing on day `drift_from`."""
    rng = np.random.default_rng(seed)
    frames = []
    for d in range(days):
        shift = max(0, d - drift_from + 1) * 0.25
        frames.append(pd.DataFrame({
            "ts": pd.Timestamp("2026-01-01") + pd.Timedelta(days=d) + pd.to_timedelta(rng.uniform(0, 86_399, per_day), "s"),
            "amount": rng.normal(shift, 1, per_day),
            "channel": rng.choice(["web", "app"], per_day),
        }))
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def reference():
    rng = np.random.default_rng(99)
    return pd.DataFrame({"amount": rng.normal(0, 1, 3000), "channel": rng.choice(["web", "app"], 3000)})


def test_monitor_finds_onset_and_alerts_after_persistence(reference):
    seen = []
    monitor = DriftMonitor(reference, time_column="ts", freq="D", persistence=2, on_alert=seen.append)
    result = monitor.run(_daily())

    history = result.history()
    assert len(history) == 28
    assert not history.loc[:12, "dataset_drift"].any()
    onset = result.first_drift()
    assert pd.Timestamp("2026-01-14") <= onset <= pd.Timestamp("2026-01-17")
    assert result.alerts and result.alerts[0].window_start > onset
    assert result.alerts[0].consecutive == 2 and "amount" in result.alerts[0].message
    assert seen == result.alerts


def test_psi_trajectory_grows(reference):
    table = DriftMonitor(reference, time_column="ts", freq="W").run(_daily()).psi_table()
    assert list(table.columns) == ["amount", "channel"]
    assert table["amount"].is_monotonic_increasing
    assert table["channel"].max() < 0.1


def test_small_windows_skipped(reference):
    data = _daily(days=3)
    data = pd.concat([data, data.iloc[:10].assign(ts=pd.Timestamp("2026-02-01"))])
    result = DriftMonitor(reference, time_column="ts", freq="D", min_window_size=50).run(data)
    assert [n for _, n in result.skipped if n] == [10]


def test_validation(reference):
    with pytest.raises(ValueError):
        DriftMonitor(reference, time_column="ts", persistence=0)
    with pytest.raises(ValueError, match="time column"):
        DriftMonitor(reference, time_column="ts").run(reference)
