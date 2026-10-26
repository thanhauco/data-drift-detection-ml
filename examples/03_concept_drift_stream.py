"""Compare a static model with a self-retraining AdaptiveModel on drifting streams.

    python examples/03_concept_drift_stream.py
"""

import numpy as np
from sklearn.linear_model import LogisticRegression

from driftguard.handling import AdaptiveModel
from driftguard.simulate import make_stream

BATCH = 500

for kind in ("abrupt", "gradual", "incremental"):
    X, y = make_stream(n=12_000, drift_at=5000, kind=kind, width=2000, seed=7)
    X0, y0 = X.iloc[:1000], y[:1000]
    static = LogisticRegression().fit(X0, y0)
    adaptive = AdaptiveModel(LogisticRegression(), min_retrain_size=300).fit(X0, y0)

    static_acc, adaptive_acc = [], []
    for start in range(1000, len(X), BATCH):
        xb, yb = X.iloc[start:start + BATCH], y[start:start + BATCH]
        static_acc.append((static.predict(xb) == yb).mean())
        adaptive_acc.append((adaptive.predict(xb) == yb).mean())
        adaptive.update(xb, yb)

    print(f"=== {kind} drift at row 5000 ===")
    print("batch accuracy, static:  ", " ".join(f"{a:.2f}" for a in static_acc))
    print("batch accuracy, adaptive:", " ".join(f"{a:.2f}" for a in adaptive_acc))
    print(f"mean after drift: static={np.mean(static_acc[8:]):.3f} adaptive={np.mean(adaptive_acc[8:]):.3f}")
    for event in adaptive.events:
        print(f"  retrained: drift at stream row {event.index + 1000}, "
              f"{event.n_train} rows from row {event.trained_from + 1000}")
    print()
