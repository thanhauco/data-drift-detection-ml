"""Detect each kind of drift on a synthetic churn dataset and write HTML reports.

    python examples/01_batch_drift_report.py
"""

from pathlib import Path

from driftguard import DriftDetector
from driftguard.report import save_html
from driftguard.simulate import SCENARIOS, make_scenario

OUT = Path("reports")

for kind in SCENARIOS:
    reference, current = make_scenario(kind, seed=1)
    # Leave the label out of the feature checks and look at it separately:
    # a shift in P(y) alone is prior (label) drift.
    detector = DriftDetector(reference, exclude=["churn"], multivariate=["mmd"])
    report = detector.detect(current)
    label = DriftDetector(reference[["churn"]], categorical=["churn"]).detect(current[["churn"]])

    print(f"=== {kind} ===")
    print(report.summary())
    print(f"Label drift: {'YES' if label.dataset_drift else 'no'} "
          f"(churn rate {reference.churn.mean():.1%} -> {current.churn.mean():.1%})")
    print(f"HTML: {save_html(report, OUT / f'{kind}.html', title=f'Drift report: {kind}')}\n")

print("Note: 'concept' drift is invisible here. P(X) and P(y) are unchanged; only\n"
      "P(y | X) moved. Catch it by monitoring labelled error (see example 03).")
