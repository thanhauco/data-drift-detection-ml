"""Core result types shared across detectors."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd


class FeatureKind(str, Enum):
    NUMERIC = "numeric"
    CATEGORICAL = "categorical"


class Severity(str, Enum):
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

    @classmethod
    def from_psi(cls, psi: float) -> "Severity":
        """Map a Population Stability Index to the conventional severity bands."""
        if psi < 0.1:
            return cls.NONE
        if psi < 0.2:
            return cls.LOW
        if psi < 0.3:
            return cls.MEDIUM
        return cls.HIGH


@dataclass
class TestResult:
    """Outcome of a single two-sample drift test."""

    test: str
    statistic: float
    threshold: float
    drift: bool
    p_value: float | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


def infer_kind(values: pd.Series | np.ndarray, max_categories: int = 20) -> FeatureKind:
    """Guess whether a column is numeric or categorical.

    Non-numeric dtypes are categorical. Numeric columns with few distinct
    integer values (e.g. flags, ratings) are also treated as categorical.
    """
    s = pd.Series(values)
    if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return FeatureKind.CATEGORICAL
    s = s.dropna()
    if s.nunique() <= max_categories and np.allclose(s, np.round(s)):
        return FeatureKind.CATEGORICAL
    return FeatureKind.NUMERIC


def _jsonable(obj: Any) -> Any:
    """Recursively convert numpy / enum values into JSON-friendly types."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, float) and np.isnan(obj):
        return None
    return obj
