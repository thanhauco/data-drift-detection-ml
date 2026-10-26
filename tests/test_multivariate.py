import numpy as np
import pandas as pd

from driftguard.preprocessing import to_matrix
from driftguard.stats import classifier_drift_test, ks_test, mmd_test


def _correlated(rho: float, n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).multivariate_normal([0, 0], [[1, rho], [rho, 1]], n)


def test_mmd_catches_correlation_flip_that_marginals_miss():
    ref, cur = _correlated(0.9, 800, 1), _correlated(-0.9, 800, 2)
    assert not ks_test(ref[:, 0], cur[:, 0]).drift
    assert not ks_test(ref[:, 1], cur[:, 1]).drift
    assert mmd_test(ref, cur).drift


def test_mmd_no_drift_on_same_distribution():
    assert not mmd_test(_correlated(0.9, 800, 1), _correlated(0.9, 800, 4)).drift


def test_mmd_accepts_mixed_dataframes():
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"x": rng.normal(size=500), "c": rng.choice(["a", "b"], 500)})
    cur = pd.DataFrame({"x": rng.normal(size=500), "c": rng.choice(["a", "b"], 500, p=[0.05, 0.95])})
    assert mmd_test(ref, cur).drift


def test_domain_classifier_ranks_drifted_feature_first():
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"a": rng.normal(size=2000), "b": rng.normal(size=2000)})
    cur = pd.DataFrame({"a": rng.normal(size=2000), "b": rng.normal(1.0, 1, 2000)})
    result = classifier_drift_test(ref, cur)
    assert result.drift and result.statistic > 0.7
    assert next(iter(result.details["top_features"])) == "b"


def test_domain_classifier_near_chance_without_drift():
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"a": rng.normal(size=1500)})
    cur = pd.DataFrame({"a": rng.normal(size=1500)})
    result = classifier_drift_test(ref, cur)
    assert not result.drift and result.statistic < 0.56


def test_to_matrix_aligns_unseen_categories_and_imputes():
    ref = pd.DataFrame({"x": [1.0, np.nan, 3.0], "c": ["a", "b", "a"]})
    cur = pd.DataFrame({"x": [2.0, 2.0], "c": ["a", "z"]})
    x_ref, x_cur, names = to_matrix(ref, cur)
    assert names == ["x", "c_a", "c_b", "c_z"]
    assert x_ref.shape == (3, 4) and x_cur.shape == (2, 4)
    assert not np.isnan(x_ref).any()
    assert x_cur[1, names.index("c_z")] == 1.0
