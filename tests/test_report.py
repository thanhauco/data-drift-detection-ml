import numpy as np
import pandas as pd

from driftguard import DriftDetector
from driftguard.report import render_html, save_html


def _report():
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"age": rng.normal(40, 10, 1000), "plan": rng.choice(["a", "b"], 1000)})
    cur = pd.DataFrame({"age": rng.normal(50, 10, 1000), "plan": rng.choice(["a", "b", "<new>"], 1000)})
    return DriftDetector(ref, multivariate=["mmd"]).detect(cur)


def test_render_html_contains_key_sections():
    page = render_html(_report(), title="Weekly check")
    assert page.startswith("<!doctype html>")
    assert "<title>Weekly check</title>" in page
    assert "DRIFT" in page and "Recommended actions" in page and "Multivariate tests" in page
    assert page.count("<svg") == 2


def test_render_html_escapes_values():
    page = render_html(_report())
    assert "&lt;new&gt;" in page and "<new>" not in page


def test_histogram_stats_are_normalised():
    hist = _report().features["age"].stats["histogram"]
    assert abs(sum(hist["reference"]) - 1) < 1e-9
    assert len(hist["labels"]) == len(hist["current"])


def test_save_html(tmp_path):
    out = save_html(_report(), tmp_path / "nested" / "report.html")
    assert out.exists() and "<table>" in out.read_text()
