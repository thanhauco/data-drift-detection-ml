import json

import numpy as np
import pandas as pd
import pytest

from driftguard.cli import main


@pytest.fixture
def csvs(tmp_path):
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"id": range(1000), "x": rng.normal(size=1000), "c": rng.choice(["a", "b"], 1000)})
    same = pd.DataFrame({"id": range(1000), "x": rng.normal(size=1000), "c": rng.choice(["a", "b"], 1000)})
    drift = pd.DataFrame({"id": range(1000), "x": rng.normal(2, 1, 1000), "c": rng.choice(["a", "b"], 1000, p=[0.9, 0.1])})
    paths = {}
    for name, frame in {"ref": ref, "same": same, "drift": drift}.items():
        paths[name] = tmp_path / f"{name}.csv"
        frame.to_csv(paths[name], index=False)
    return paths


def test_compare_writes_reports_and_exit_code(csvs, tmp_path, capsys):
    out_json, out_html = tmp_path / "r.json", tmp_path / "r.html"
    code = main(["compare", str(csvs["ref"]), str(csvs["drift"]), "--exclude", "id",
                 "--json", str(out_json), "--html", str(out_html), "--fail-on-drift"])
    assert code == 1
    assert "Dataset drift: YES" in capsys.readouterr().out
    payload = json.loads(out_json.read_text())
    assert set(payload["drifted_features"]) == {"x", "c"}
    assert out_html.read_text().startswith("<!doctype html>")


def test_compare_no_drift_exit_zero(csvs):
    assert main(["compare", str(csvs["ref"]), str(csvs["same"]), "--exclude", "id", "--fail-on-drift"]) == 0


def test_stream_command(tmp_path, capsys):
    rng = np.random.default_rng(0)
    path = tmp_path / "s.csv"
    pd.DataFrame({"loss": np.concatenate([rng.normal(0, 1, 1000), rng.normal(2, 1, 1000)])}).to_csv(path, index=False)
    assert main(["stream", str(path), "--column", "loss", "--fail-on-drift"]) == 1
    assert "drift point" in capsys.readouterr().out
    assert main(["stream", str(path), "--column", "missing"]) == 2


def test_compare_with_calibration(csvs):
    args = ["compare", str(csvs["ref"]), "--exclude", "id", "--calibrate", "--fail-on-drift"]
    assert main(args[:2] + [str(csvs["same"])] + args[2:]) == 0
    assert main(args[:2] + [str(csvs["drift"])] + args[2:]) == 1


def test_monitor_command(csvs, tmp_path, capsys):
    rng = np.random.default_rng(0)
    mean = np.repeat([0, 0, 2, 2], 200)
    data = pd.DataFrame({
        "ts": np.repeat(pd.date_range("2026-01-01", periods=4), 200),
        "id": range(800), "x": rng.normal(mean, 1), "c": rng.choice(["a", "b"], 800),
    })
    path, out = tmp_path / "events.csv", tmp_path / "history.csv"
    data.to_csv(path, index=False)
    args = ["monitor", str(path), "--reference", str(csvs["ref"]), "--time-column", "ts",
            "--freq", "D", "--exclude", "id", "--csv", str(out), "--fail-on-drift"]
    assert main(args) == 1
    assert capsys.readouterr().out.count("ALERT") == 1
    assert pd.read_csv(out)["dataset_drift"].tolist() == [False, False, True, True]
    assert main(["monitor", str(path), "--reference", str(csvs["ref"]), "--time-column", "nope"]) == 2
