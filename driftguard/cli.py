"""Command-line interface.

    driftguard compare reference.csv current.csv --html report.html --fail-on-drift
    driftguard monitor events.csv --reference train.csv --time-column ts --freq W
    driftguard stream predictions.csv --column error --detector ddm
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from driftguard.concept import DDM, EDDM
from driftguard.detector import DriftDetector
from driftguard.handling.recommend import recommend_actions
from driftguard.monitor import DriftMonitor
from driftguard.report import save_html
from driftguard.streaming import ADWIN, PageHinkley

STREAM_DETECTORS = {"adwin": ADWIN, "page-hinkley": PageHinkley, "ddm": DDM, "eddm": EDDM}


def _read(path: str) -> pd.DataFrame:
    suffix = Path(path).suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in {".json", ".jsonl"}:
        return pd.read_json(path, lines=suffix == ".jsonl")
    return pd.read_csv(path)


def _compare(args: argparse.Namespace) -> int:
    reference, current = _read(args.reference), _read(args.current)
    detector = DriftDetector(
        reference,
        features=args.features,
        exclude=args.exclude or (),
        categorical=args.categorical or (),
        numeric=args.numeric or (),
        multivariate=args.multivariate or (),
        alpha=args.alpha,
        correction=args.correction,
        min_psi=args.min_psi,
        drift_share=args.drift_share,
        bins=args.bins,
    )
    if args.calibrate:
        # Hold out at most half the reference so the remainder stays representative.
        detector.calibrate(sample_size=max(1, min(len(current), len(reference) // 2)))
    report = detector.detect(current)
    print(report.summary())
    print("\nRecommended actions:")
    for rec in recommend_actions(report):
        print(f"  {rec}")

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(report.to_json(), encoding="utf-8")
        print(f"\nJSON report: {args.json}")
    if args.html:
        print(f"HTML report: {save_html(report, args.html, title=args.title)}")
    return 1 if args.fail_on_drift and report.dataset_drift else 0


def _monitor(args: argparse.Namespace) -> int:
    data = _read(args.file)
    if args.time_column not in data.columns:
        print(f"error: column {args.time_column!r} not found", file=sys.stderr)
        return 2
    monitor = DriftMonitor(
        _read(args.reference),
        time_column=args.time_column,
        freq=args.freq,
        min_window_size=args.min_window_size,
        persistence=args.persistence,
        exclude=args.exclude or (),
        min_psi=args.min_psi,
        drift_share=args.drift_share,
    )
    result = monitor.run(data)
    if not result.windows:
        print(f"No window has at least {args.min_window_size} rows")
        return 0
    history = result.history()
    print(history.to_string(index=False))
    for alert in result.alerts:
        print(f"ALERT {alert.message}")
    if args.csv:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        history.to_csv(args.csv, index=False)
    return 1 if args.fail_on_drift and result.alerts else 0


def _stream(args: argparse.Namespace) -> int:
    data = _read(args.file)
    if args.column not in data.columns:
        print(f"error: column {args.column!r} not found", file=sys.stderr)
        return 2
    detector = STREAM_DETECTORS[args.detector]()
    hits = detector.update_many(data[args.column].dropna())
    if hits:
        print(f"{len(hits)} drift point(s) in {args.column!r}: {', '.join(map(str, hits))}")
    else:
        print(f"No drift detected in {args.column!r} ({detector.n_seen} values)")
    return 1 if args.fail_on_drift and hits else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="driftguard", description="Detect and diagnose data drift.")
    sub = parser.add_subparsers(dest="command", required=True)

    cmp_ = sub.add_parser("compare", help="compare a current batch against reference data")
    cmp_.add_argument("reference", help="reference (training) data: csv, parquet, json or jsonl")
    cmp_.add_argument("current", help="current (production) data")
    cmp_.add_argument("--features", nargs="+", help="only check these columns")
    cmp_.add_argument("--exclude", nargs="+", help="columns to skip, e.g. ids, timestamps, the target")
    cmp_.add_argument("--categorical", nargs="+", help="force these columns to categorical")
    cmp_.add_argument("--numeric", nargs="+", help="force these columns to numeric")
    cmp_.add_argument("--multivariate", nargs="+", choices=["mmd", "classifier"], help="joint-distribution tests")
    cmp_.add_argument("--alpha", type=float, default=0.05)
    cmp_.add_argument("--correction", choices=["bh", "bonferroni", "none"], default="bh")
    cmp_.add_argument("--min-psi", type=float, default=0.1, help="minimum PSI for a feature to count as drifted")
    cmp_.add_argument("--drift-share", type=float, default=0.3, help="share of drifted features for dataset drift")
    cmp_.add_argument("--bins", type=int, default=10)
    cmp_.add_argument("--calibrate", action="store_true",
                      help="learn per-feature PSI thresholds from the reference (good for small batches)")
    cmp_.add_argument("--json", help="write the full report as JSON")
    cmp_.add_argument("--html", help="write a self-contained HTML report")
    cmp_.add_argument("--title", default="Data drift report")
    cmp_.add_argument("--fail-on-drift", action="store_true", help="exit with status 1 on dataset drift")
    cmp_.set_defaults(func=_compare)

    mon = sub.add_parser("monitor", help="track drift over time windows of timestamped data")
    mon.add_argument("file")
    mon.add_argument("--reference", required=True, help="reference (training) data")
    mon.add_argument("--time-column", required=True)
    mon.add_argument("--freq", default="W", help="window size as a pandas offset: D, W, MS, ...")
    mon.add_argument("--min-window-size", type=int, default=100)
    mon.add_argument("--persistence", type=int, default=2, help="consecutive drifting windows before an alert")
    mon.add_argument("--exclude", nargs="+")
    mon.add_argument("--min-psi", type=float, default=0.1)
    mon.add_argument("--drift-share", type=float, default=0.3)
    mon.add_argument("--csv", help="write the per-window history as CSV")
    mon.add_argument("--fail-on-drift", action="store_true", help="exit with status 1 if any alert fires")
    mon.set_defaults(func=_monitor)

    stream = sub.add_parser("stream", help="run an online detector over one column")
    stream.add_argument("file")
    stream.add_argument("--column", required=True, help="signal to monitor, e.g. a feature, score or 0/1 error")
    stream.add_argument("--detector", choices=sorted(STREAM_DETECTORS), default="adwin")
    stream.add_argument("--fail-on-drift", action="store_true")
    stream.set_defaults(func=_stream)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
