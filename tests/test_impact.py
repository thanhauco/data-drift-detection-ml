import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from driftguard import DriftDetector
from driftguard.impact import drift_impact, model_importances


def _frame(seed, used=0.0, unused=0.0, n=3000):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"used": rng.normal(used, 1, n), "unused": rng.normal(unused, 1, n)})


def test_small_shift_in_used_feature_outranks_large_shift_in_unused():
    ref, cur = _frame(0), _frame(1, used=0.5, unused=2.0)
    y = (ref["used"] > 0).astype(int)
    importances = model_importances(LogisticRegression().fit(ref, y), ref, y)
    report = DriftDetector(ref).detect(cur)
    assert report.drifted_features[0] == "unused"
    table = drift_impact(report, importances)
    assert table.iloc[0]["feature"] == "used"
    assert table["importance"].sum() == pytest.approx(1)


def test_missing_or_negative_importances_count_as_unused():
    report = DriftDetector(_frame(0)).detect(_frame(1, used=1))
    assert (drift_impact(report, {"unused": -0.2})["impact"] == 0).all()
