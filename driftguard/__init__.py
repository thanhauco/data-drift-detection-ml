"""driftguard: detect, diagnose and handle data drift in ML systems."""

from driftguard.concept import DDM, EDDM
from driftguard.detector import DriftDetector, DriftReport, FeatureDrift
from driftguard.streaming import ADWIN, PageHinkley
from driftguard.types import FeatureKind, Severity, TestResult

__version__ = "0.1.0"

__all__ = [
    "DriftDetector",
    "DriftReport",
    "FeatureDrift",
    "ADWIN",
    "PageHinkley",
    "DDM",
    "EDDM",
    "FeatureKind",
    "Severity",
    "TestResult",
]
