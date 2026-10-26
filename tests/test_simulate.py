import numpy as np
import pytest

from driftguard import DriftDetector
from driftguard.simulate import SCENARIOS, make_scenario, make_stream


@pytest.mark.parametrize("kind", SCENARIOS)
def test_scenarios_have_matching_schema(kind):
    ref, cur = make_scenario(kind, n=500, seed=0)
    assert list(ref.columns) == list(cur.columns)
    assert len(cur) == 500 and set(cur["churn"].unique()) <= {0, 1}


def test_covariate_scenario_drifts_expected_features():
    ref, cur = make_scenario("covariate", n=3000)
    report = DriftDetector(ref, exclude=["churn"]).detect(cur)
    assert set(report.drifted_features) == {"age", "plan"}


def test_prior_scenario_shifts_label_rate():
    ref, cur = make_scenario("prior", n=3000)
    assert cur["churn"].mean() == pytest.approx(0.7, abs=0.01)
    assert ref["churn"].mean() < 0.55


@pytest.mark.parametrize("kind", ["abrupt", "gradual", "incremental"])
def test_stream_boundary_rotates(kind):
    X, y = make_stream(n=6000, drift_at=2000, kind=kind, width=1000, noise=0.0)
    before = ((X["x1"] > 0).astype(int) == y)[:2000].mean()
    after = ((X["x2"] > 0).astype(int) == y)[4000:].mean()
    assert before == 1.0 and after == 1.0


def test_invalid_arguments():
    with pytest.raises(ValueError):
        make_scenario("bogus")
    with pytest.raises(ValueError):
        make_stream(kind="sideways")
