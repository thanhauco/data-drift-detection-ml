"""Two-sample tests for a single numeric feature."""

from __future__ import annotations

import numpy as np
from scipy import stats

from driftguard.types import TestResult


def _clean(values) -> np.ndarray:
    arr = np.asarray(values, dtype=float).ravel()
    return arr[~np.isnan(arr)]


def ks_test(reference, current, alpha: float = 0.05) -> TestResult:
    """Kolmogorov-Smirnov test: max distance between the two empirical CDFs.

    Sensitive to any change in shape, but with large samples it flags even
    tiny shifts, so pair it with an effect-size metric such as PSI.
    """
    ref, cur = _clean(reference), _clean(current)
    res = stats.ks_2samp(ref, cur)
    return TestResult(
        test="ks",
        statistic=float(res.statistic),
        p_value=float(res.pvalue),
        threshold=alpha,
        drift=bool(res.pvalue < alpha),
    )


def cramer_von_mises_test(reference, current, alpha: float = 0.05) -> TestResult:
    """Cramer-von Mises test: integrated squared CDF difference.

    More sensitive than KS to differences in the tails and spread.
    """
    ref, cur = _clean(reference), _clean(current)
    res = stats.cramervonmises_2samp(ref, cur)
    return TestResult(
        test="cvm",
        statistic=float(res.statistic),
        p_value=float(res.pvalue),
        threshold=alpha,
        drift=bool(res.pvalue < alpha),
    )


def wasserstein_test(reference, current, threshold: float = 0.1) -> TestResult:
    """Earth mover's distance normalised by the reference standard deviation.

    Reads as "how many reference standard deviations the mass moved", which
    makes a single threshold usable across features with different scales.
    """
    ref, cur = _clean(reference), _clean(current)
    scale = ref.std() or 1.0
    distance = stats.wasserstein_distance(ref, cur) / scale
    return TestResult(
        test="wasserstein",
        statistic=float(distance),
        threshold=threshold,
        drift=bool(distance > threshold),
        details={"scale": float(scale)},
    )
