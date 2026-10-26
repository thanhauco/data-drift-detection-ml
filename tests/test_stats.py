import numpy as np
import pandas as pd
import pytest

from driftguard.stats import (
    chi2_test,
    cramer_von_mises_test,
    js_divergence,
    ks_test,
    psi,
    wasserstein_test,
)
from driftguard.types import FeatureKind, Severity, infer_kind

rng = np.random.default_rng(0)
REF = np.random.default_rng(100).normal(0, 1, 3000)
SAME = np.random.default_rng(3).normal(0, 1, 3000)
SHIFTED = np.random.default_rng(4).normal(0.8, 1, 3000)


@pytest.mark.parametrize("test", [ks_test, cramer_von_mises_test])
def test_pvalue_tests_detect_mean_shift(test):
    assert not test(REF, SAME).drift
    result = test(REF, SHIFTED)
    assert result.drift and result.p_value < 1e-6


def test_wasserstein_is_scale_free():
    small = wasserstein_test(REF, SHIFTED).statistic
    large = wasserstein_test(REF * 1000, SHIFTED * 1000).statistic
    assert small == pytest.approx(large, rel=1e-6)
    assert small == pytest.approx(0.8, abs=0.1)


def test_psi_bands():
    assert psi(REF, SAME).statistic < 0.1
    shifted = psi(REF, SHIFTED)
    assert shifted.drift and Severity.from_psi(shifted.statistic) == Severity.HIGH


def test_js_bounded():
    assert js_divergence(REF, SAME).statistic < 0.05
    disjoint = js_divergence(["a"] * 100, ["b"] * 100, kind=FeatureKind.CATEGORICAL)
    assert 0.99 < disjoint.statistic <= 1.0


def test_chi2_and_unseen_categories():
    ref = rng.choice(["a", "b", "c"], 2000, p=[0.5, 0.3, 0.2])
    cur = rng.choice(["a", "b", "c", "d"], 2000, p=[0.2, 0.3, 0.2, 0.3])
    assert not chi2_test(ref, rng.choice(["a", "b", "c"], 2000, p=[0.5, 0.3, 0.2])).drift
    result = chi2_test(ref, cur)
    assert result.drift
    assert result.details["unseen_categories"] == ["d"]
    assert psi(ref, cur, kind=FeatureKind.CATEGORICAL).drift


def test_nan_values_are_ignored():
    ref = np.concatenate([REF, [np.nan] * 50])
    assert not ks_test(ref, SAME).drift


def test_infer_kind():
    assert infer_kind(pd.Series(["x", "y"])) == FeatureKind.CATEGORICAL
    assert infer_kind(pd.Series([0, 1, 1, 0])) == FeatureKind.CATEGORICAL
    assert infer_kind(pd.Series(REF)) == FeatureKind.NUMERIC
