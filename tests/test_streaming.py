import numpy as np
import pytest

from driftguard.concept import DDM, EDDM
from driftguard.streaming import ADWIN, PageHinkley

CHANGE = 2000


def _mean_shift(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.normal(0, 1, CHANGE), rng.normal(1.5, 1, CHANGE)])


def _error_stream(seed: int = 1, before: float = 0.1, after: float = 0.4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.random(3000) < before, rng.random(3000) < after]).astype(int)


@pytest.mark.parametrize("detector", [ADWIN(), PageHinkley()])
def test_detects_mean_shift_quickly(detector):
    hits = detector.update_many(_mean_shift())
    assert hits, "no drift detected"
    assert CHANGE <= hits[0] < CHANGE + 100


@pytest.mark.parametrize("cls", [ADWIN, PageHinkley])
def test_quiet_on_stationary_stream(cls):
    stream = np.random.default_rng(5).normal(0, 1, 5000)
    assert cls().update_many(stream) == []


def test_adwin_window_shrinks_to_new_concept():
    adwin = ADWIN()
    adwin.update_many(_mean_shift())
    assert adwin.width < CHANGE + 100
    assert adwin.mean == pytest.approx(1.5, abs=0.15)


def test_page_hinkley_direction():
    falling = -_mean_shift()
    assert PageHinkley(direction="up").update_many(falling) == []
    assert PageHinkley(direction="down").update_many(falling)
    with pytest.raises(ValueError):
        PageHinkley(direction="sideways")


@pytest.mark.parametrize("cls", [DDM, EDDM])
def test_concept_detectors_fire_after_error_rate_rises(cls):
    hits = cls().update_many(_error_stream())
    assert any(3000 <= h < 3300 for h in hits)


def test_ddm_warns_before_drift():
    ddm = DDM()
    warned_at = None
    for i, err in enumerate(_error_stream()):
        drift = ddm.update(err)
        if ddm.warning_detected and warned_at is None and i >= 3000:
            warned_at = i
        if drift and i >= 3000:
            break
    assert warned_at is not None and warned_at < i
    assert ddm.error_rate < 0.5


def test_reset_clears_state():
    ddm = DDM()
    ddm.update_many(_error_stream())
    ddm.reset()
    assert ddm.n_seen == 0 and ddm.detections == []
