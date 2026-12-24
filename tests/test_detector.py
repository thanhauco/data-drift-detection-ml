import json

import numpy as np
import pandas as pd
import pytest

from driftguard import DriftDetector, FeatureKind, Severity
from driftguard.stats.correction import benjamini_hochberg, bonferroni


def _frame(seed: int, n: int = 2000, age_mean: float = 40.0, plan_p=(0.6, 0.3, 0.1)) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "age": rng.normal(age_mean, 10, n),
        "income": rng.lognormal(10, 0.5, n),
        "plan": rng.choice(["basic", "pro", "team"], n, p=plan_p),
        "score": rng.uniform(0, 1, n),
    })


@pytest.fixture
def reference() -> pd.DataFrame:
    return _frame(0)


def test_no_drift_on_fresh_sample(reference):
    report = DriftDetector(reference).detect(_frame(1))
    assert not report.dataset_drift
    assert report.drifted_features == []


def test_flags_only_drifted_features(reference):
    current = _frame(2, age_mean=48, plan_p=(0.3, 0.3, 0.4))
    report = DriftDetector(reference).detect(current)
    assert set(report.drifted_features) == {"age", "plan"}
    assert report.dataset_drift and report.drift_share == 0.5
    assert report.features["plan"].kind == FeatureKind.CATEGORICAL
    assert report.features["age"].severity in {Severity.MEDIUM, Severity.HIGH}


def test_effect_size_gate_suppresses_tiny_but_significant_shift():
    big_ref, big_cur = _frame(0, n=200_000), _frame(1, n=200_000, age_mean=40.3)
    report = DriftDetector(big_ref[["age"]]).detect(big_cur[["age"]])
    age = report.features["age"]
    assert age.adjusted_p_value < 0.05
    assert not age.drift and age.severity == Severity.NONE
    assert DriftDetector(big_ref[["age"]], min_psi=0.0).detect(big_cur[["age"]]).features["age"].drift


def test_feature_selection_and_overrides(reference):
    detector = DriftDetector(reference, exclude=["income"], categorical=["score"], numeric=[])
    assert "income" not in detector.features
    assert detector.kinds["score"] == FeatureKind.CATEGORICAL


def test_multivariate_tests_included(reference):
    report = DriftDetector(reference, multivariate=["mmd", "classifier"]).detect(_frame(3, age_mean=50))
    assert [t.test for t in report.multivariate] == ["mmd", "domain_classifier"]
    assert all(t.drift for t in report.multivariate)


def test_report_serialises(reference):
    report = DriftDetector(reference).detect(_frame(2, age_mean=48))
    payload = json.loads(report.to_json())
    assert payload["drifted_features"] == report.drifted_features
    assert set(payload["features"]) == {"age", "income", "plan", "score"}
    frame = report.to_frame()
    assert frame.iloc[0]["feature"] == "age"
    assert "Dataset drift" in report.summary()


def test_missing_and_unseen_stats(reference):
    current = _frame(1)
    current.loc[:199, "income"] = np.nan
    current.loc[:99, "plan"] = "enterprise"
    report = DriftDetector(reference).detect(current)
    assert report.features["income"].stats["missing_rate_current"] == pytest.approx(0.1)
    assert report.features["plan"].stats["unseen_categories"] == ["enterprise"]


def test_validation_errors(reference):
    with pytest.raises(ValueError, match="missing columns"):
        DriftDetector(reference).detect(reference.drop(columns=["age"]))
    with pytest.raises(ValueError, match="unknown tests"):
        DriftDetector(reference, numeric_tests=["nope"])
    with pytest.raises(ValueError, match="correction"):
        DriftDetector(reference, correction="magic")


def test_corrections():
    p = [0.01, 0.04, 0.03, 0.5]
    assert bonferroni(p).tolist() == pytest.approx([0.04, 0.16, 0.12, 1.0])
    assert benjamini_hochberg(p).tolist() == pytest.approx([0.04, 0.0533333, 0.0533333, 0.5], rel=1e-4)


def test_calibrated_thresholds_absorb_small_batch_noise():
    rng = np.random.default_rng(0)
    cities = [f"city_{i}" for i in range(60)]
    ref = pd.DataFrame({"city": rng.choice(cities, 5000), "x": rng.normal(size=5000)})
    detector = DriftDetector(ref).calibrate(sample_size=200)
    assert detector.psi_thresholds["city"] > 0.2
    assert detector.psi_thresholds["x"] < detector.psi_thresholds["city"]

    fresh = pd.DataFrame({"city": rng.choice(cities, 200), "x": rng.normal(size=200)})
    assert not detector.detect(fresh).dataset_drift
    moved = pd.DataFrame({"city": rng.choice(cities[:15], 200), "x": rng.normal(1.5, 1, 200)})
    assert set(detector.detect(moved).drifted_features) == {"city", "x"}


def test_calibrate_validates_sample_size(reference):
    with pytest.raises(ValueError):
        DriftDetector(reference).calibrate(sample_size=len(reference))
