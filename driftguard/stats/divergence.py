"""Histogram-based divergences that work for numeric and categorical features."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon

from driftguard.types import FeatureKind, TestResult

_EPS = 1e-6


def binned_distributions(
    reference, current, kind: FeatureKind, bins: int = 10
) -> tuple[np.ndarray, np.ndarray, list]:
    """Return aligned (ref_counts, cur_counts, labels) for two samples.

    Numeric features use quantile bins fitted on the reference, so each bin
    holds roughly the same share of reference data. Categorical features use
    the union of observed categories, so unseen categories show up as bins
    that are empty in the reference.
    """
    ref = pd.Series(reference).dropna()
    cur = pd.Series(current).dropna()

    if kind == FeatureKind.NUMERIC:
        edges = np.unique(np.quantile(ref.astype(float), np.linspace(0, 1, bins + 1)))
        if len(edges) < 2:
            edges = np.array([edges[0] - 0.5, edges[0] + 0.5])
        edges[0], edges[-1] = -np.inf, np.inf
        ref_counts = np.histogram(ref.astype(float), bins=edges)[0]
        cur_counts = np.histogram(cur.astype(float), bins=edges)[0]
        labels = [f"({lo:.4g}, {hi:.4g}]" for lo, hi in zip(edges[:-1], edges[1:])]
        return ref_counts.astype(float), cur_counts.astype(float), labels

    labels = sorted(set(ref.astype(str)) | set(cur.astype(str)))
    ref_counts = ref.astype(str).value_counts().reindex(labels, fill_value=0).to_numpy()
    cur_counts = cur.astype(str).value_counts().reindex(labels, fill_value=0).to_numpy()
    return ref_counts.astype(float), cur_counts.astype(float), labels


def _proportions(counts: np.ndarray) -> np.ndarray:
    p = counts / max(counts.sum(), 1.0)
    p = np.clip(p, _EPS, None)
    return p / p.sum()


def psi(
    reference,
    current,
    kind: FeatureKind = FeatureKind.NUMERIC,
    bins: int = 10,
    threshold: float = 0.2,
) -> TestResult:
    """Population Stability Index: symmetric KL divergence over bins.

    Rule of thumb: < 0.1 stable, 0.1-0.2 slight shift, > 0.2 significant shift.
    """
    ref_c, cur_c, labels = binned_distributions(reference, current, kind, bins)
    p, q = _proportions(ref_c), _proportions(cur_c)
    contributions = (q - p) * np.log(q / p)
    value = float(contributions.sum())
    top = np.argsort(contributions)[::-1][:5]
    return TestResult(
        test="psi",
        statistic=value,
        threshold=threshold,
        drift=bool(value > threshold),
        details={"top_bins": {labels[i]: float(contributions[i]) for i in top}},
    )


def js_divergence(
    reference,
    current,
    kind: FeatureKind = FeatureKind.NUMERIC,
    bins: int = 10,
    threshold: float = 0.1,
) -> TestResult:
    """Jensen-Shannon distance (base 2), bounded in [0, 1]."""
    ref_c, cur_c, _ = binned_distributions(reference, current, kind, bins)
    value = float(jensenshannon(_proportions(ref_c), _proportions(cur_c), base=2))
    return TestResult(test="js", statistic=value, threshold=threshold, drift=bool(value > threshold))


def chi2_test(reference, current, alpha: float = 0.05) -> TestResult:
    """Chi-squared test of homogeneity on a categorical feature's frequencies."""
    ref_c, cur_c, labels = binned_distributions(reference, current, FeatureKind.CATEGORICAL)
    table = np.vstack([ref_c, cur_c])
    table = table[:, table.sum(axis=0) > 0]
    if table.shape[1] < 2:
        return TestResult(test="chi2", statistic=0.0, p_value=1.0, threshold=alpha, drift=False)
    statistic, p_value, dof, _ = stats.chi2_contingency(table)
    unseen = [lab for lab, r, c in zip(labels, ref_c, cur_c) if r == 0 and c > 0]
    return TestResult(
        test="chi2",
        statistic=float(statistic),
        p_value=float(p_value),
        threshold=alpha,
        drift=bool(p_value < alpha),
        details={"dof": int(dof), "unseen_categories": unseen},
    )
