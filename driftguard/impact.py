"""Rank drifted features by how much the model relies on them.

PSI alone treats every feature equally. A large shift in a feature the
model ignores is harmless; a small shift in its top feature is not.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from driftguard.detector import DriftReport


def model_importances(model, X: pd.DataFrame, y, scoring=None, n_repeats: int = 5,
                      random_state: int | None = 0) -> dict[str, float]:
    """Permutation importance per raw input column; works with any fitted estimator or pipeline."""
    result = permutation_importance(model, X, y, scoring=scoring, n_repeats=n_repeats, random_state=random_state)
    return dict(zip(X.columns, result.importances_mean.astype(float)))


def drift_impact(report: DriftReport, importances: Mapping[str, float]) -> pd.DataFrame:
    """Combine drift size and model reliance; highest ``impact`` first.

    Importances are clipped at zero and normalised to sum to 1. ``impact``
    is ``psi * importance``. Features without an importance count as unused.
    """
    raw = np.array([max(float(importances.get(n, 0.0)), 0.0) for n in report.features])
    share = raw / raw.sum() if raw.sum() > 0 else raw
    frame = pd.DataFrame({
        "feature": list(report.features),
        "drift": [f.drift for f in report.features.values()],
        "psi": [f.psi for f in report.features.values()],
        "importance": share,
    })
    frame["impact"] = frame["psi"] * frame["importance"]
    return frame.sort_values("impact", ascending=False).reset_index(drop=True)
