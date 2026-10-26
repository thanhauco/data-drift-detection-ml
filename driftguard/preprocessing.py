"""Turn mixed-type reference/current frames into aligned numeric matrices."""

from __future__ import annotations

import numpy as np
import pandas as pd


def to_matrix(
    reference: pd.DataFrame, current: pd.DataFrame, standardize: bool = True
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Encode both frames with the same columns.

    Categorical columns are one-hot encoded over the union of categories,
    missing numeric values are imputed with the reference median, and
    numeric columns are optionally standardised with reference statistics.
    """
    ref = pd.DataFrame(reference).reset_index(drop=True)
    cur = pd.DataFrame(current).reset_index(drop=True)
    columns = [c for c in ref.columns if c in cur.columns]
    combined = pd.concat([ref[columns], cur[columns]], keys=["ref", "cur"])

    numeric = [c for c in columns if pd.api.types.is_numeric_dtype(combined[c])
               and not pd.api.types.is_bool_dtype(combined[c])]
    categorical = [c for c in columns if c not in numeric]

    num = combined[numeric].astype(float)
    num = num.fillna(num.loc["ref"].median())
    if standardize and numeric:
        std = num.loc["ref"].std().replace(0, 1).fillna(1)
        num = (num - num.loc["ref"].mean()) / std

    cat = pd.get_dummies(combined[categorical].astype(str), dtype=float) if categorical else None
    encoded = pd.concat([num, cat], axis=1) if cat is not None else num
    encoded = encoded.fillna(0.0)
    return (
        encoded.loc["ref"].to_numpy(),
        encoded.loc["cur"].to_numpy(),
        [str(c) for c in encoded.columns],
    )
