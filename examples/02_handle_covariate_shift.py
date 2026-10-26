"""Correct covariate shift with importance weights before new labels arrive.

    python examples/02_handle_covariate_shift.py
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import make_column_transformer

from driftguard import DriftDetector
from driftguard.handling import ImportanceWeighter, recommend_actions
from driftguard.simulate import make_scenario

reference, current = make_scenario("covariate", n=8000, seed=3)
features = [c for c in reference.columns if c != "churn"]

report = DriftDetector(reference[features]).detect(current[features])
print(report.summary())
for rec in recommend_actions(report):
    print(" ", rec)

# The production model: deliberately simple, so it is misspecified and
# where the training mass sits matters.
def make_model():
    return make_pipeline(
        make_column_transformer(
            (OneHotEncoder(handle_unknown="ignore"), ["plan", "region"]),
            remainder=StandardScaler(),
        ),
        LogisticRegression(max_iter=2000),
    )

weighter = ImportanceWeighter().fit(reference[features], current[features])
print(f"\nDomain classifier AUC: {weighter.domain_auc_:.3f}")
print(f"Effective sample size: {weighter.effective_sample_size_:.0f} / {len(reference)} "
      f"({weighter.overlap:.0%} overlap)")

X_ref, y_ref = reference[features], reference["churn"]
X_cur, y_cur = current[features], current["churn"]  # labels used for evaluation only

for name, weights in [("unweighted", None), ("importance-weighted", weighter.weights_)]:
    model = make_model().fit(X_ref, y_ref, logisticregression__sample_weight=weights)
    proba = model.predict_proba(X_cur)[:, 1]
    print(f"{name:>20}: log-loss={log_loss(y_cur, proba):.4f}  AUC={roc_auc_score(y_cur, proba):.4f}  "
          f"predicted churn={proba.mean():.1%} (actual {y_cur.mean():.1%})")
