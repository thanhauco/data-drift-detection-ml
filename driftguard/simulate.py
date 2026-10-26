"""Synthetic data with controlled drift, for demos, tests and tuning thresholds.

Scenarios (``make_scenario``):

- ``none``        same process, fresh sample
- ``covariate``   P(X) shifts (older users, more premium plans); P(y | X) fixed
- ``prior``       P(y) shifts (churners over-represented); P(X | y) fixed
- ``concept``     P(y | X) changes (price sensitivity flips); P(X) fixed
- ``interaction`` correlation between two features flips; every marginal fixed
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SCENARIOS = ("none", "covariate", "prior", "concept", "interaction")


def _customers(rng: np.random.Generator, n: int, age_mean: float = 40.0,
               plan_p=(0.6, 0.3, 0.1), rho: float = 0.6) -> pd.DataFrame:
    z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], n)
    return pd.DataFrame({
        "age": np.clip(age_mean + 12 * rng.standard_normal(n), 18, 90),
        "tenure_months": np.clip(24 + 15 * z[:, 0], 0, None),
        "monthly_spend": np.clip(60 + 25 * z[:, 1], 5, None),
        "support_tickets": rng.poisson(1.5, n),
        "plan": rng.choice(["basic", "pro", "enterprise"], n, p=plan_p),
        "region": rng.choice(["na", "eu", "apac"], n, p=[0.5, 0.3, 0.2]),
    })


def _churn(df: pd.DataFrame, rng: np.random.Generator, spend_coef: float = 0.03) -> np.ndarray:
    # The quadratic age term makes a linear model misspecified, so the
    # weighting of training data matters once the age distribution shifts.
    logit = (
        -1.4
        - 0.04 * (df["tenure_months"] - 24)
        + spend_coef * (df["monthly_spend"] - 60)
        + 0.5 * df["support_tickets"]
        - 0.6 * (df["plan"] == "enterprise")
        + 0.004 * (df["age"] - 40) ** 2
    )
    return (rng.random(len(df)) < 1 / (1 + np.exp(-logit))).astype(int)


def make_scenario(kind: str = "covariate", n: int = 5000, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(reference, current)`` frames with a ``churn`` label column."""
    if kind not in SCENARIOS:
        raise ValueError(f"kind must be one of {SCENARIOS}")
    rng = np.random.default_rng(seed)
    reference = _customers(rng, n)
    reference["churn"] = _churn(reference, rng)

    if kind == "covariate":
        current = _customers(rng, n, age_mean=52, plan_p=(0.3, 0.4, 0.3))
        current["churn"] = _churn(current, rng)
    elif kind == "prior":
        pool = _customers(rng, 4 * n)
        pool["churn"] = _churn(pool, rng)
        pos, neg = pool[pool.churn == 1], pool[pool.churn == 0]
        k = min(len(pos), int(0.7 * n))
        current = pd.concat([pos.sample(k, random_state=seed), neg.sample(n - k, random_state=seed)])
        current = current.sample(frac=1, random_state=seed).reset_index(drop=True)
    elif kind == "concept":
        current = _customers(rng, n)
        current["churn"] = _churn(current, rng, spend_coef=-0.05)
    elif kind == "interaction":
        current = _customers(rng, n, rho=-0.6)
        current["churn"] = _churn(current, rng)
    else:
        current = _customers(rng, n)
        current["churn"] = _churn(current, rng)
    return reference, current


def make_stream(
    n: int = 10_000,
    drift_at: int = 5000,
    kind: str = "abrupt",
    width: int = 2000,
    noise: float = 0.05,
    seed: int = 0,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Binary classification stream whose decision boundary rotates at ``drift_at``.

    ``abrupt`` switches instantly; ``gradual`` mixes old and new concepts
    with a rising probability over ``width`` rows; ``incremental`` rotates
    the boundary smoothly over ``width`` rows.
    """
    if kind not in {"abrupt", "gradual", "incremental"}:
        raise ValueError("kind must be 'abrupt', 'gradual' or 'incremental'")
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    t = np.arange(n)
    progress = np.clip((t - drift_at) / max(width, 1), 0, 1)
    if kind == "abrupt":
        angle = np.where(t >= drift_at, np.pi / 2, 0.0)
    elif kind == "gradual":
        angle = np.where(rng.random(n) < progress, np.pi / 2, 0.0)
    else:
        angle = progress * np.pi / 2
    y = (np.cos(angle) * X[:, 0] + np.sin(angle) * X[:, 1] > 0).astype(int)
    flip = rng.random(n) < noise
    y[flip] = 1 - y[flip]
    return pd.DataFrame(X, columns=["x1", "x2"]), y
