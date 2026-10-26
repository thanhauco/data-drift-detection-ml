"""Multiple-testing corrections.

Testing 50 features at alpha=0.05 flags ~2.5 of them by chance alone, so
per-feature p-values must be adjusted before deciding what drifted.
"""

from __future__ import annotations

import numpy as np


def bonferroni(p_values) -> np.ndarray:
    """Controls the family-wise error rate; conservative."""
    p = np.asarray(p_values, dtype=float)
    return np.minimum(p * len(p), 1.0)


def benjamini_hochberg(p_values) -> np.ndarray:
    """Controls the false discovery rate; the usual choice for drift monitoring."""
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    scaled = p[order] * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(scaled[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(adjusted, 1.0)
    return out


CORRECTIONS = {
    "none": lambda p: np.asarray(p, dtype=float),
    "bonferroni": bonferroni,
    "bh": benjamini_hochberg,
}
