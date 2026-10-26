"""Statistical two-sample tests for drift detection."""

from driftguard.stats.univariate import cramer_von_mises_test, ks_test, wasserstein_test

__all__ = ["ks_test", "cramer_von_mises_test", "wasserstein_test"]
