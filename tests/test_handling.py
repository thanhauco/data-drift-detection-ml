import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error

from driftguard import ADWIN, DriftDetector
from driftguard.handling import AdaptiveModel, ImportanceWeighter, recommend_actions


def _truth(x: np.ndarray) -> np.ndarray:
    return np.sin(x) + 0.1 * x ** 2


def test_reweighting_reduces_error_under_covariate_shift():
    rng = np.random.default_rng(0)
    x_ref, x_cur = rng.normal(0, 1.2, 3000), rng.normal(1.8, 0.4, 1500)
    y_ref = _truth(x_ref) + rng.normal(0, 0.1, 3000)
    weighter = ImportanceWeighter().fit(pd.DataFrame({"x": x_ref}), pd.DataFrame({"x": x_cur}))

    assert weighter.weights_.mean() == pytest.approx(1.0)
    assert weighter.domain_auc_ > 0.85 and weighter.overlap < 0.5

    def target_mse(weights):
        model = LinearRegression().fit(x_ref[:, None], y_ref, sample_weight=weights)
        return mean_squared_error(_truth(x_cur), model.predict(x_cur[:, None]))

    assert target_mse(weighter.weights_) < 0.5 * target_mse(None)


def test_reweighting_is_neutral_without_shift():
    rng = np.random.default_rng(1)
    ref, cur = pd.DataFrame({"x": rng.normal(size=2000)}), pd.DataFrame({"x": rng.normal(size=2000)})
    weighter = ImportanceWeighter().fit(ref, cur)
    assert weighter.overlap > 0.95
    assert weighter.domain_auc_ < 0.55


def _concept_batch(rng, n, flipped):
    X = rng.normal(size=(n, 2))
    y = ((X[:, 0] + X[:, 1]) > 0).astype(int)
    if flipped:
        y = 1 - y
    noise = rng.random(n) < 0.1
    y[noise] = 1 - y[noise]
    return pd.DataFrame(X, columns=["a", "b"]), y


def test_adaptive_model_recovers_from_concept_flip():
    rng = np.random.default_rng(0)
    X0, y0 = _concept_batch(rng, 1000, False)
    adaptive = AdaptiveModel(LogisticRegression()).fit(X0, y0)
    static = LogisticRegression().fit(X0, y0)

    for b in range(8):
        adaptive.update(*_concept_batch(rng, 250, False))
    flip_at = adaptive.n_seen
    for b in range(4):
        adaptive.update(*_concept_batch(rng, 250, True))

    assert any(flip_at <= e.index < flip_at + 150 for e in adaptive.events)
    retrain = next(e for e in adaptive.events if e.index >= flip_at)
    assert retrain.trained_from >= flip_at - 50
    X, y = _concept_batch(rng, 2000, True)
    assert (adaptive.predict(X) == y).mean() > 0.8
    assert (static.predict(X) == y).mean() < 0.2


def test_adaptive_model_with_adwin_on_regression_loss():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(3000, 1))
    y = np.concatenate([2 * x[:1500, 0], -2 * x[1500:, 0]]) + rng.normal(0, 0.1, 3000)
    model = AdaptiveModel(
        LinearRegression(), detector=ADWIN(),
        error_fn=lambda t, p: np.abs(t - p), min_retrain_size=100,
    ).fit(x[:500], y[:500])
    for start in range(500, 3000, 100):
        model.update(x[start:start + 100], y[start:start + 100])
    # Stream indices count rows passed to update(), so the flip is at 1500 - 500.
    assert model.events and 1000 <= model.events[0].index < 1100
    assert model.estimator_.coef_[0] == pytest.approx(-2, abs=0.2)


def test_recommendations_prioritise_data_quality():
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"x": rng.normal(size=2000), "c": rng.choice(["a", "b"], 2000)})
    cur = pd.DataFrame({"x": rng.normal(1, 1, 2000), "c": rng.choice(["a", "b", "new"], 2000)})
    cur.loc[:400, "x"] = np.nan
    recs = recommend_actions(DriftDetector(ref).detect(cur))
    actions = [r.action for r in recs]
    assert actions[:2] == ["check_data_pipeline", "update_encoders"]
    assert "retrain" in actions and "reweight" in actions
    assert all(r.priority in {"high", "medium", "low"} for r in recs)
    assert "x" in str(recs[0])


def test_recommendations_when_stable():
    rng = np.random.default_rng(0)
    ref, cur = pd.DataFrame({"x": rng.normal(size=1000)}), pd.DataFrame({"x": rng.normal(size=1000)})
    assert [r.action for r in recommend_actions(DriftDetector(ref).detect(cur))] == ["no_action"]
