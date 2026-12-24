import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from driftguard.performance import PerformanceEstimator, expected_metrics, realized_metrics


def _data(rng, n, mean=0.0, flip=False):
    X = rng.normal(mean, 1, size=(n, 3))
    logit = 1.5 * X[:, 0] - 1.0 * X[:, 1] + 0.5 * X[:, 0] ** 2 - 1
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return X, (1 - y if flip else y)


@pytest.fixture
def fitted():
    rng = np.random.default_rng(0)
    X_tr, y_tr = _data(rng, 4000)
    X_val, y_val = _data(rng, 4000)
    model = RandomForestClassifier(n_estimators=200, min_samples_leaf=20, random_state=0).fit(X_tr, y_tr)
    return PerformanceEstimator(model).fit(X_val, y_val), model, rng


def test_expected_metrics_on_perfectly_confident_scores():
    m = expected_metrics([1.0, 1.0, 0.0, 0.0])
    assert m == {"accuracy": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0, "positive_rate": 0.5}
    assert expected_metrics([0.5, 0.5])["accuracy"] == pytest.approx(0.5)


@pytest.mark.parametrize("mean", [0.0, 0.5, -0.5])
def test_estimate_tracks_realised_metrics_under_covariate_shift(fitted, mean):
    estimator, model, rng = fitted
    X, y = _data(rng, 5000, mean=mean)
    est, real = estimator.estimate(X), realized_metrics(y, model.predict(X))
    for metric in ("accuracy", "precision", "recall", "f1"):
        assert est[metric] == pytest.approx(real[metric], abs=0.03), metric


def test_large_shift_is_looser_but_still_informative(fitted):
    estimator, model, rng = fitted
    X, y = _data(rng, 5000, mean=-1.0)
    est, real = estimator.estimate(X), realized_metrics(y, model.predict(X))
    assert est["f1"] == pytest.approx(real["f1"], abs=0.06)
    assert est["f1"] < estimator.baseline_["f1"] - 0.1


def test_degradation_and_batches(fitted):
    estimator, _, rng = fitted
    shifted, _ = _data(rng, 3000, mean=-1.0)
    assert estimator.degradation(shifted)["accuracy"] != 0
    table = estimator.estimate_batches([("week1", _data(rng, 500)[0]), ("week2", shifted)])
    assert list(table.index) == ["week1", "week2"]
    assert {"accuracy", "f1"} <= set(table.columns)


def test_concept_drift_is_invisible_to_estimation(fitted):
    """Documented limitation: the model stays confident while labels flip."""
    estimator, model, rng = fitted
    X, y = _data(rng, 4000, flip=True)
    assert estimator.estimate(X)["accuracy"] - realized_metrics(y, model.predict(X))["accuracy"] > 0.3
