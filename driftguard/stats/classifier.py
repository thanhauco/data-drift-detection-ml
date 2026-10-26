"""Domain-classifier ("adversarial validation") drift test.

Train a model to tell reference rows from current rows. If it cannot do
better than chance (ROC AUC ~ 0.5) the two samples are indistinguishable;
the further the AUC climbs above 0.5, the stronger the drift. The model's
feature importances point at the features responsible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from driftguard.preprocessing import to_matrix
from driftguard.types import TestResult


def classifier_drift_test(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    threshold: float = 0.6,
    model: ClassifierMixin | None = None,
    cv: int = 5,
    max_samples: int = 5000,
    random_state: int | None = 0,
) -> TestResult:
    """Flag drift when the out-of-fold ROC AUC of a domain classifier exceeds ``threshold``."""
    rng = np.random.default_rng(random_state)
    x_ref, x_cur, names = to_matrix(reference, current, standardize=False)
    if len(x_ref) > max_samples:
        x_ref = x_ref[rng.choice(len(x_ref), max_samples, replace=False)]
    if len(x_cur) > max_samples:
        x_cur = x_cur[rng.choice(len(x_cur), max_samples, replace=False)]

    x = np.vstack([x_ref, x_cur])
    y = np.concatenate([np.zeros(len(x_ref)), np.ones(len(x_cur))])
    model = model if model is not None else RandomForestClassifier(
        n_estimators=100, max_depth=6, min_samples_leaf=20, n_jobs=-1, random_state=random_state
    )

    folds = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    proba = cross_val_predict(clone(model), x, y, cv=folds, method="predict_proba")[:, 1]
    auc = float(roc_auc_score(y, proba))

    details: dict = {"n_reference": len(x_ref), "n_current": len(x_cur)}
    fitted = clone(model).fit(x, y)
    importances = getattr(fitted, "feature_importances_", None)
    if importances is None and hasattr(fitted, "coef_"):
        importances = np.abs(fitted.coef_).ravel()
    if importances is not None:
        order = np.argsort(importances)[::-1][:10]
        details["top_features"] = {names[i]: float(importances[i]) for i in order}

    return TestResult(
        test="domain_classifier",
        statistic=auc,
        threshold=threshold,
        drift=bool(auc > threshold),
        details=details,
    )
