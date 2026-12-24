"""Dataset-level drift detection: per-feature tests plus multivariate checks."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd

from driftguard import stats
from driftguard.stats.correction import CORRECTIONS
from driftguard.types import FeatureKind, Severity, TestResult, _jsonable, infer_kind

NUMERIC_TESTS: dict[str, Callable[..., TestResult]] = {
    "ks": stats.ks_test,
    "cvm": stats.cramer_von_mises_test,
    "wasserstein": stats.wasserstein_test,
    "psi": stats.psi,
    "js": stats.js_divergence,
}
CATEGORICAL_TESTS: dict[str, Callable[..., TestResult]] = {
    "chi2": stats.chi2_test,
    "psi": stats.psi,
    "js": stats.js_divergence,
}
MULTIVARIATE_TESTS: dict[str, Callable[..., TestResult]] = {
    "mmd": stats.mmd_test,
    "classifier": stats.classifier_drift_test,
}
_BINNED = {"psi", "js"}


@dataclass
class FeatureDrift:
    """Drift verdict and evidence for one feature."""

    name: str
    kind: FeatureKind
    drift: bool
    severity: Severity
    p_value: float
    adjusted_p_value: float
    psi: float
    tests: list[TestResult]
    stats: dict[str, Any] = field(default_factory=dict)

    def test(self, name: str) -> TestResult | None:
        return next((t for t in self.tests if t.test == name), None)

    def to_dict(self) -> dict[str, Any]:
        return _jsonable({
            "name": self.name,
            "kind": self.kind,
            "drift": self.drift,
            "severity": self.severity,
            "p_value": self.p_value,
            "adjusted_p_value": self.adjusted_p_value,
            "psi": self.psi,
            "tests": [t.to_dict() for t in self.tests],
            "stats": self.stats,
        })


@dataclass
class DriftReport:
    """Result of comparing a current batch against the reference."""

    features: dict[str, FeatureDrift]
    dataset_drift: bool
    drift_share: float
    multivariate: list[TestResult]
    n_reference: int
    n_current: int
    config: dict[str, Any] = field(default_factory=dict)

    @property
    def drifted_features(self) -> list[str]:
        """Drifted feature names, most severe (highest PSI) first."""
        drifted = [f for f in self.features.values() if f.drift]
        return [f.name for f in sorted(drifted, key=lambda f: f.psi, reverse=True)]

    def to_frame(self) -> pd.DataFrame:
        rows = [{
            "feature": f.name,
            "kind": f.kind.value,
            "drift": f.drift,
            "severity": f.severity.value,
            "psi": f.psi,
            "p_value": f.p_value,
            "adjusted_p_value": f.adjusted_p_value,
            **{t.test: t.statistic for t in f.tests},
        } for f in self.features.values()]
        return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)

    def to_dict(self) -> dict[str, Any]:
        return _jsonable({
            "dataset_drift": self.dataset_drift,
            "drift_share": self.drift_share,
            "n_reference": self.n_reference,
            "n_current": self.n_current,
            "drifted_features": self.drifted_features,
            "features": {k: v.to_dict() for k, v in self.features.items()},
            "multivariate": [t.to_dict() for t in self.multivariate],
            "config": self.config,
        })

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def summary(self) -> str:
        n = len(self.features)
        lines = [
            f"Dataset drift: {'YES' if self.dataset_drift else 'no'} "
            f"({len(self.drifted_features)}/{n} features drifted, share={self.drift_share:.0%})",
            f"Reference rows: {self.n_reference}  Current rows: {self.n_current}",
        ]
        for name in self.drifted_features:
            f = self.features[name]
            lines.append(f"  - {name} [{f.kind.value}] severity={f.severity.value} "
                         f"psi={f.psi:.3f} adj_p={f.adjusted_p_value:.2e}")
        for t in self.multivariate:
            lines.append(f"Multivariate {t.test}: statistic={t.statistic:.4f} "
                         f"drift={'YES' if t.drift else 'no'}")
        return "\n".join(lines)


class DriftDetector:
    """Compare new data batches against a fixed reference dataset.

    A feature is flagged only when its primary test (KS for numeric,
    chi-squared for categorical) is significant *after* multiple-testing
    correction **and** its PSI reaches ``min_psi``. Requiring an effect size
    stops large production batches from flagging shifts too small to matter.
    The dataset drifts when at least ``drift_share`` of features drift, or
    when any multivariate test fires.
    """

    def __init__(
        self,
        reference: pd.DataFrame,
        features: Iterable[str] | None = None,
        exclude: Iterable[str] = (),
        categorical: Iterable[str] = (),
        numeric: Iterable[str] = (),
        numeric_tests: Iterable[str] = ("ks", "wasserstein", "psi"),
        categorical_tests: Iterable[str] = ("chi2", "psi", "js"),
        multivariate: Iterable[str] = (),
        alpha: float = 0.05,
        correction: str = "bh",
        min_psi: float = 0.1,
        drift_share: float = 0.3,
        bins: int = 10,
        max_categories: int = 20,
        random_state: int | None = 0,
    ) -> None:
        if correction not in CORRECTIONS:
            raise ValueError(f"correction must be one of {sorted(CORRECTIONS)}")
        unknown = (set(numeric_tests) - NUMERIC_TESTS.keys()) | (set(categorical_tests) - CATEGORICAL_TESTS.keys()) \
            | (set(multivariate) - MULTIVARIATE_TESTS.keys())
        if unknown:
            raise ValueError(f"unknown tests: {sorted(unknown)}")

        self.reference = pd.DataFrame(reference)
        excluded = set(exclude)
        self.features = [c for c in (features or self.reference.columns) if c not in excluded]
        self.kinds = {}
        for col in self.features:
            if col in set(categorical):
                self.kinds[col] = FeatureKind.CATEGORICAL
            elif col in set(numeric):
                self.kinds[col] = FeatureKind.NUMERIC
            else:
                self.kinds[col] = infer_kind(self.reference[col], max_categories)

        self.numeric_tests = list(dict.fromkeys(["ks", "psi", *numeric_tests]))
        self.categorical_tests = list(dict.fromkeys(["chi2", "psi", *categorical_tests]))
        self.multivariate = list(multivariate)
        self.alpha, self.correction, self.min_psi = alpha, correction, min_psi
        self.drift_share, self.bins, self.random_state = drift_share, bins, random_state
        self.psi_thresholds = {name: min_psi for name in self.features}

    def calibrate(self, sample_size: int, n_bootstrap: int = 50, quantile: float = 0.99) -> "DriftDetector":
        """Raise per-feature PSI thresholds to match the reference's own sampling noise.

        PSI is biased upwards for small batches and high-cardinality features,
        so a fixed 0.1 can fire on pure noise. This repeatedly holds out
        ``sample_size`` reference rows (use your typical batch size), measures
        their PSI against the remainder, and takes the given quantile as the
        threshold. ``min_psi`` stays the floor.
        """
        n = len(self.reference)
        if not 0 < sample_size < n:
            raise ValueError("sample_size must be between 1 and the number of reference rows - 1")
        rng = np.random.default_rng(self.random_state)
        null: dict[str, list[float]] = {name: [] for name in self.features}
        for _ in range(n_bootstrap):
            held_out = np.zeros(n, dtype=bool)
            held_out[rng.choice(n, sample_size, replace=False)] = True
            for name in self.features:
                column = self.reference[name]
                ref, cur = column[~held_out], column[held_out]
                if ref.dropna().empty or cur.dropna().empty:
                    continue
                null[name].append(stats.psi(ref, cur, kind=self.kinds[name], bins=self.bins).statistic)
        self.psi_thresholds = {
            name: max(self.min_psi, float(np.quantile(values, quantile))) if values else self.min_psi
            for name, values in null.items()
        }
        return self

    def _run_feature_tests(self, name: str, ref: pd.Series, cur: pd.Series) -> list[TestResult]:
        kind = self.kinds[name]
        registry, selected = (NUMERIC_TESTS, self.numeric_tests) if kind == FeatureKind.NUMERIC \
            else (CATEGORICAL_TESTS, self.categorical_tests)
        results = []
        for test in selected:
            fn = registry[test]
            if test in _BINNED:
                results.append(fn(ref, cur, kind=kind, bins=self.bins))
            elif test in {"ks", "cvm", "chi2"}:
                results.append(fn(ref, cur, alpha=self.alpha))
            else:
                results.append(fn(ref, cur))
        return results

    def _feature_stats(self, name: str, ref: pd.Series, cur: pd.Series, tests: list[TestResult]) -> dict:
        out: dict[str, Any] = {
            "missing_rate_reference": float(ref.isna().mean()),
            "missing_rate_current": float(cur.isna().mean()),
        }
        if self.kinds[name] == FeatureKind.NUMERIC:
            for label, s in (("reference", ref), ("current", cur)):
                s = s.astype(float)
                out[label] = {"mean": s.mean(), "std": s.std(), "min": s.min(),
                              "p50": s.median(), "max": s.max()}
        else:
            for label, s in (("reference", ref), ("current", cur)):
                out[label] = s.astype(str).value_counts(normalize=True).head(10).to_dict()
            chi2 = next(t for t in tests if t.test == "chi2")
            out["unseen_categories"] = chi2.details.get("unseen_categories", [])
            out["unseen_share"] = float(cur.dropna().astype(str).isin(out["unseen_categories"]).mean())
        ref_c, cur_c, labels = stats.binned_distributions(ref, cur, self.kinds[name], self.bins)
        out["histogram"] = {
            "labels": labels[:30],
            "reference": (ref_c / max(ref_c.sum(), 1)).tolist()[:30],
            "current": (cur_c / max(cur_c.sum(), 1)).tolist()[:30],
        }
        return out

    def detect(self, current: pd.DataFrame) -> DriftReport:
        current = pd.DataFrame(current)
        missing = [c for c in self.features if c not in current.columns]
        if missing:
            raise ValueError(f"current data is missing columns: {missing}")

        per_feature = {}
        for name in self.features:
            ref, cur = self.reference[name], current[name]
            if cur.dropna().empty or ref.dropna().empty:
                continue
            per_feature[name] = (ref, cur, self._run_feature_tests(name, ref, cur))

        primary = {FeatureKind.NUMERIC: "ks", FeatureKind.CATEGORICAL: "chi2"}
        names = list(per_feature)
        raw_p = [next(t for t in per_feature[n][2] if t.test == primary[self.kinds[n]]).p_value for n in names]
        adjusted = CORRECTIONS[self.correction](raw_p)

        features = {}
        for name, p, adj in zip(names, raw_p, adjusted):
            ref, cur, tests = per_feature[name]
            psi_value = next(t for t in tests if t.test == "psi").statistic
            drift = bool(adj < self.alpha and psi_value >= self.psi_thresholds[name])
            features[name] = FeatureDrift(
                name=name,
                kind=self.kinds[name],
                drift=drift,
                severity=Severity.from_psi(psi_value) if drift else Severity.NONE,
                p_value=float(p),
                adjusted_p_value=float(adj),
                psi=float(psi_value),
                tests=tests,
                stats=self._feature_stats(name, ref, cur, tests),
            )

        multivariate = [
            MULTIVARIATE_TESTS[t](self.reference[names], current[names], random_state=self.random_state)
            for t in self.multivariate
        ] if names else []

        share = float(np.mean([f.drift for f in features.values()])) if features else 0.0
        dataset_drift = share >= self.drift_share or any(t.drift for t in multivariate)
        return DriftReport(
            features=features,
            dataset_drift=bool(dataset_drift),
            drift_share=share,
            multivariate=multivariate,
            n_reference=len(self.reference),
            n_current=len(current),
            config={
                "alpha": self.alpha,
                "correction": self.correction,
                "min_psi": self.min_psi,
                "psi_thresholds": self.psi_thresholds,
                "drift_share": self.drift_share,
                "numeric_tests": self.numeric_tests,
                "categorical_tests": self.categorical_tests,
                "multivariate": self.multivariate,
            },
        )
