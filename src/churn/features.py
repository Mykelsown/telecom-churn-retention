"""Feature engineering and the train/test split."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import EXCLUDED_COLUMNS, ID_COL, SEED, TARGET

ENGINEERED = ["usage_trend_3v6", "rev_trend_3v6", "fail_rate", "rev_per_min", "eqp_years"]


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) with five trend/ratio features added and sensitive columns removed."""
    df = df.copy()
    y = df.pop(TARGET).astype(int)
    X = df.drop(columns=[ID_COL])

    X["usage_trend_3v6"] = X["avg3mou"] / (X["avg6mou"] + 1)   # recent vs longer-run minutes
    X["rev_trend_3v6"] = X["avg3rev"] / (X["avg6rev"] + 1)     # recent vs longer-run revenue
    X["fail_rate"] = X["drop_blk_Mean"] / (X["attempt_Mean"] + 1)  # dropped or blocked share of calls
    X["rev_per_min"] = X["rev_Mean"] / (X["mou_Mean"] + 1)
    X["eqp_years"] = X["eqpdays"] / 365.0

    X = X.drop(columns=[c for c in EXCLUDED_COLUMNS if c in X.columns])
    return X, y


def column_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    cat_cols = [c for c in X.columns if X[c].dtype == object or pd.api.types.is_string_dtype(X[c])]
    num_cols = [c for c in X.columns if c not in cat_cols]
    return cat_cols, num_cols


def split(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2):
    """Stratified hold-out split; the test part is never used for fitting or tuning."""
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=SEED)


def as_lgbm_categoricals(frames: list[pd.DataFrame], reference: pd.DataFrame, cat_cols: list[str]) -> list[pd.DataFrame]:
    """Cast categoricals with the category levels of ``reference`` so every frame agrees."""
    out = []
    for f in frames:
        f = f.copy()
        for c in cat_cols:
            f[c] = pd.Categorical(f[c], categories=pd.Categorical(reference[c]).categories)
        out.append(f)
    return out
