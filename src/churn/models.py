"""The two models: a logistic-regression baseline and LightGBM."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import SEED

LGBM_PARAMS = dict(
    objective="binary",
    learning_rate=0.03,
    n_estimators=4000,
    num_leaves=31,
    min_child_samples=60,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.6,
    reg_lambda=5.0,
    random_state=SEED,
    n_jobs=-1,
    verbose=-1,
)


# ---------------------------------------------------------------- baseline


def clip_tails(frame: pd.DataFrame, ref: pd.DataFrame, num_cols: list[str]) -> pd.DataFrame:
    """Clip numeric columns to the 0.5th/99.5th percentiles of ``ref`` (the training set)."""
    out = frame.copy()
    for c in num_cols:
        lo, hi = ref[c].quantile([0.005, 0.995])
        out[c] = out[c].clip(lo, hi)
    return out


def make_logit(num_cols: list[str], cat_cols: list[str]) -> Pipeline:
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=50))]), cat_cols),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(C=0.1, max_iter=2000, random_state=SEED))])


def fit_logit(X_tr, y_tr, X_te, num_cols, cat_cols) -> tuple[Pipeline, np.ndarray]:
    """Fit the baseline on clipped training data and return (model, test probabilities)."""
    model = make_logit(num_cols, cat_cols)
    model.fit(clip_tails(X_tr, X_tr, num_cols), y_tr)
    return model, model.predict_proba(clip_tails(X_te, X_tr, num_cols))[:, 1]


# ---------------------------------------------------------------- LightGBM


def choose_n_trees(X_tr: pd.DataFrame, y_tr: pd.Series, params: dict = LGBM_PARAMS, early_stopping: int = 150) -> int:
    """Pick the number of trees on a 15% slice of the *training* data, so the test set stays untouched."""
    Xa, Xv, ya, yv = train_test_split(X_tr, y_tr, test_size=0.15, stratify=y_tr, random_state=SEED)
    probe = lgb.LGBMClassifier(**params)
    probe.fit(Xa, ya, eval_set=[(Xv, yv)], eval_metric="auc",
              callbacks=[lgb.early_stopping(early_stopping, verbose=False)])
    return int(probe.best_iteration_ or params["n_estimators"])


def fit_lgbm(X_tr, y_tr, X_te, params: dict = LGBM_PARAMS) -> tuple[lgb.LGBMClassifier, np.ndarray, dict]:
    """Choose the tree count, refit on all training data and return (model, test probabilities, params used)."""
    params = {**params, "n_estimators": choose_n_trees(X_tr, y_tr, params)}
    model = lgb.LGBMClassifier(**params).fit(X_tr, y_tr)
    return model, model.predict_proba(X_te)[:, 1], params
