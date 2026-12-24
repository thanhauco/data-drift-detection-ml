"""Weekly monitoring, label-free performance, drift impact and label-shift correction.

    python examples/04_monitor_and_label_free.py
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from driftguard.handling import LabelShiftEstimator
from driftguard.impact import drift_impact, model_importances
from driftguard.monitor import DriftMonitor
from driftguard.performance import PerformanceEstimator, realized_metrics

rng = np.random.default_rng(0)


def batch(n, shift=0.0):
    X = pd.DataFrame({
        "spend": rng.normal(shift, 1, n),
        "visits": rng.normal(0, 1, n),
        "theme_color": rng.normal(3 * shift, 1, n),  # moves a lot, but the outcome ignores it
    })
    logit = 1.5 * X["spend"] - X["visits"]
    return X, (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)


X_train, y_train = batch(4000)
X_val, y_val = batch(4000)
model = LogisticRegression().fit(X_train, y_train)

# 1. When did drift start? Inputs begin to move in week 5.
weeks = []
for week in range(8):
    X, y = batch(1000, shift=0.25 * max(0, week - 3))
    weeks.append(X.assign(ts=pd.Timestamp("2026-01-05") + pd.Timedelta(weeks=week), label=y))
production = pd.concat(weeks, ignore_index=True)
monitor = DriftMonitor(X_train, time_column="ts", freq="W", on_alert=lambda a: print("ALERT", a.message))
result = monitor.run(production.drop(columns="label"))
print("\nPSI per week\n", result.psi_table().round(3), "\n")

# 2. Which drift matters to the model?
last = result.windows[-1][2]
print(drift_impact(last, model_importances(model, X_val, y_val)).round(3), "\n")

# 3. Is the model still accurate? Estimated without labels, then checked against them.
features = list(X_train.columns)
estimator = PerformanceEstimator(model).fit(X_val, y_val)
for ts, group in production.groupby("ts"):
    estimated = estimator.estimate(group[features])["accuracy"]
    actual = realized_metrics(group["label"], model.predict(group[features]))["accuracy"]
    print(f"{ts:%Y-%m-%d}  estimated accuracy={estimated:.3f}  actual={actual:.3f}")

# 4. Class balance changed? Recover the new priors without labels and correct for them.
X_pool, y_pool = batch(20_000)
keep = np.concatenate([np.flatnonzero(y_pool == 1)[:900], np.flatnonzero(y_pool == 0)[:5100]])
X_shift, y_shift = X_pool.iloc[keep], y_pool[keep]
shift = LabelShiftEstimator(model).fit(X_val, y_val)
shift.estimate(X_shift)
print(f"\npositive rate: training={y_train.mean():.3f}  estimated now={shift.target_priors_[1]:.3f}  "
      f"actual now={y_shift.mean():.3f}")
print(f"accuracy: original={accuracy_score(y_shift, model.predict(X_shift)):.3f}  "
      f"corrected={accuracy_score(y_shift, shift.predict(X_shift)):.3f}")
