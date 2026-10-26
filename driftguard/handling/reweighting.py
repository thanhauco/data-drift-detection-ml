"""Covariate-shift correction by importance weighting.

When P(X) shifts but P(y | X) stays fixed, the old labelled data is still
valid, just weighted wrongly. Re-weighting each training row by the
density ratio w(x) = p_current(x) / p_reference(x) makes the training loss
an unbiased estimate of the loss on the current distribution, so you can
adapt a model before any new labels arrive.

The ratio comes from a probabilistic domain classifier:
    w(x) = P(current | x) / P(reference | x) * n_reference / n_current
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from driftguard.preprocessing import to_matrix


class ImportanceWeighter:
    """Estimate per-row importance weights for the reference (training) data.

    Weights come from out-of-fold domain-classifier probabilities, so a row
    never gets a weight from a model that memorised it. They are clipped to
    ``clip`` and rescaled to mean 1. Check ``effective_sample_size_``: if
    it falls far below the reference size, the domains barely overlap and
    reweighting will be unstable, so collect new labels instead.
    """

    def __init__(
        self,
        model: ClassifierMixin | None = None,
        clip: tuple[float, float] = (0.01, 50.0),
        cv: int = 5,
        random_state: int | None = 0,
    ) -> None:
        self.model = model
        self.clip, self.cv, self.random_state = clip, cv, random_state

    def fit(self, reference: pd.DataFrame, current: pd.DataFrame) -> "ImportanceWeighter":
        x_ref, x_cur, self.feature_names_ = to_matrix(reference, current, standardize=False)
        x = np.vstack([x_ref, x_cur])
        y = np.concatenate([np.zeros(len(x_ref)), np.ones(len(x_cur))])
        model = self.model if self.model is not None else make_pipeline(
            StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)
        )

        folds = StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
        proba = cross_val_predict(clone(model), x, y, cv=folds, method="predict_proba")[:, 1]
        self.domain_auc_ = float(roc_auc_score(y, proba))

        p = np.clip(proba[: len(x_ref)], 1e-6, 1 - 1e-6)
        ratio = p / (1 - p) * (len(x_ref) / len(x_cur))
        ratio = np.clip(ratio, *self.clip)
        self.weights_ = ratio / ratio.mean()
        self.effective_sample_size_ = float(self.weights_.sum() ** 2 / (self.weights_ ** 2).sum())
        self.model_ = clone(model).fit(x, y)
        return self

    def fit_weights(self, reference: pd.DataFrame, current: pd.DataFrame) -> np.ndarray:
        return self.fit(reference, current).weights_

    @property
    def overlap(self) -> float:
        """Effective sample size as a fraction of the reference size (1.0 = no shift)."""
        return self.effective_sample_size_ / len(self.weights_)
