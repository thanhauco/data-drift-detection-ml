import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss

from driftguard.handling import LabelShiftEstimator


def _sample(rng, n, priors):
    """Three Gaussian classes; P(X | y) fixed, class frequencies set by `priors`."""
    y = rng.choice(3, n, p=priors)
    centers = np.array([[0, 0], [1.5, 0], [0, 1.5]])
    return centers[y] + rng.normal(size=(n, 2)), y


@pytest.fixture
def setup():
    rng = np.random.default_rng(0)
    source = [1 / 3, 1 / 3, 1 / 3]
    X_tr, y_tr = _sample(rng, 4000, source)
    X_val, y_val = _sample(rng, 4000, source)
    model = LogisticRegression(max_iter=1000).fit(X_tr, y_tr)
    target_priors = np.array([0.7, 0.2, 0.1])
    X_t, y_t = _sample(rng, 6000, target_priors)
    return LabelShiftEstimator(model).fit(X_val, y_val), model, X_t, y_t, target_priors


def test_bbse_recovers_target_priors(setup):
    estimator, _, X_t, _, truth = setup
    estimator.estimate(X_t)
    assert estimator.target_priors_ == pytest.approx(truth, abs=0.03)
    assert estimator.source_priors_ == pytest.approx([1 / 3] * 3, abs=0.03)
    assert estimator.weights_[0] > 1.8 and estimator.weights_[2] < 0.5


def test_adjusted_probabilities_beat_unadjusted(setup):
    estimator, model, X_t, y_t, _ = setup
    estimator.estimate(X_t)
    raw, adjusted = model.predict_proba(X_t), estimator.predict_proba(X_t)
    assert np.allclose(adjusted.sum(axis=1), 1)
    assert log_loss(y_t, adjusted) < log_loss(y_t, raw) - 0.05
    assert accuracy_score(y_t, estimator.predict(X_t)) > accuracy_score(y_t, model.predict(X_t))


def test_no_shift_gives_unit_weights():
    rng = np.random.default_rng(1)
    X, y = _sample(rng, 6000, [0.5, 0.3, 0.2])
    model = LogisticRegression(max_iter=1000).fit(X[:2000], y[:2000])
    est = LabelShiftEstimator(model).fit(X[2000:4000], y[2000:4000])
    assert est.estimate(X[4000:]) == pytest.approx([1, 1, 1], abs=0.15)


def test_adjust_requires_estimate(setup):
    estimator, model, X_t, _, _ = setup
    fresh = LabelShiftEstimator(model).fit(X_t[:100], np.zeros(100, dtype=int))
    with pytest.raises(RuntimeError):
        fresh.adjust_proba(model.predict_proba(X_t))
