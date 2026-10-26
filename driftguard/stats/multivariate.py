"""Multivariate drift tests that look at the joint distribution of features.

Univariate tests miss drift that only shows up in feature *interactions*,
e.g. when the correlation between two features flips but each marginal
stays identical. These tests compare the full joint distribution.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from driftguard.preprocessing import to_matrix
from driftguard.types import TestResult


def _subsample(x: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    if len(x) <= n:
        return x
    return x[rng.choice(len(x), n, replace=False)]


def mmd_test(
    reference: pd.DataFrame | np.ndarray,
    current: pd.DataFrame | np.ndarray,
    alpha: float = 0.05,
    n_permutations: int = 200,
    max_samples: int = 1000,
    random_state: int | None = 0,
) -> TestResult:
    """Maximum Mean Discrepancy test with an RBF kernel and permutation p-value.

    The kernel bandwidth uses the median heuristic on the pooled sample.
    Inputs larger than ``max_samples`` rows are subsampled to keep the
    O(n^2) kernel matrix tractable.
    """
    rng = np.random.default_rng(random_state)
    if isinstance(reference, pd.DataFrame):
        x, y, _ = to_matrix(reference, current)
    else:
        x, y = np.asarray(reference, dtype=float), np.asarray(current, dtype=float)
        if x.ndim == 1:
            x, y = x[:, None], y[:, None]
    x, y = _subsample(x, max_samples, rng), _subsample(y, max_samples, rng)

    z = np.vstack([x, y])
    sq = cdist(z, z, "sqeuclidean")
    bandwidth = np.median(sq[np.triu_indices_from(sq, k=1)]) or 1.0
    kernel = np.exp(-sq / bandwidth)

    n, m = len(x), len(y)
    weights = np.concatenate([np.full(n, 1.0 / n), np.full(m, -1.0 / m)])
    observed = float(weights @ kernel @ weights)

    exceed = 0
    for _ in range(n_permutations):
        w = rng.permutation(weights)
        exceed += (w @ kernel @ w) >= observed
    p_value = (exceed + 1) / (n_permutations + 1)

    return TestResult(
        test="mmd",
        statistic=observed,
        p_value=float(p_value),
        threshold=alpha,
        drift=bool(p_value < alpha),
        details={"bandwidth": float(bandwidth), "n_reference": n, "n_current": m},
    )
