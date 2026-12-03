"""Model evaluation: ROC comparison, decile lift, stability across folds and feature importance."""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

from .config import GREY, ORANGE, SEED, TEAL
from .features import as_lgbm_categoricals


def compare_models(y_te, p_lr, p_gb, fig_dir: Path) -> dict:
    auc_lr, auc_gb = roc_auc_score(y_te, p_lr), roc_auc_score(y_te, p_gb)
    fig, ax = plt.subplots(figsize=(6, 5))
    for p, lab, col in [(p_gb, f"LightGBM (AUC {auc_gb:.3f})", ORANGE),
                        (p_lr, f"Logistic regression (AUC {auc_lr:.3f})", TEAL)]:
        f, t, _ = roc_curve(y_te, p)
        ax.plot(f, t, color=col, lw=2.5, label=lab)
    ax.plot([0, 1], [0, 1], color=GREY, ls="--", label="Random guess (AUC 0.500)")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Model comparison on unseen customers", loc="left")
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(fig_dir / "model_roc.png")
    plt.close(fig)
    return {
        "auc_logit": float(auc_lr),
        "auc_lgbm": float(auc_gb),
        "ap_logit": float(average_precision_score(y_te, p_lr)),
        "ap_lgbm": float(average_precision_score(y_te, p_gb)),
    }


def decile_analysis(y_te, p, fig_dir: Path) -> dict:
    """Rank test customers by risk, split into ten equal groups and measure real churn in each."""
    yt = np.asarray(y_te)[np.argsort(-p)]
    n = len(yt)
    dec_rate = [float(d.mean()) for d in np.array_split(yt, 10)]
    base = float(np.mean(y_te))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(1, 11), [r * 100 for r in dec_rate], color=[ORANGE if i < 2 else TEAL for i in range(10)])
    ax.axhline(base * 100, color=GREY, ls="--", lw=1.3)
    ax.text(10.4, base * 100 + 1, "average", color=GREY, ha="right", fontsize=10)
    for i, v in enumerate(dec_rate):
        ax.text(i + 1, v * 100 + 1, f"{v*100:.0f}%", ha="center", fontsize=9)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Customers ranked by model risk score (1 = highest risk 10%)")
    ax.set_ylabel("Actual churn rate (%)")
    ax.set_title("The model sorts customers by real risk", loc="left")
    fig.savefig(fig_dir / "model_deciles.png")
    plt.close(fig)
    return {
        "decile_churn_rate": dec_rate,
        "top_decile_rate": dec_rate[0],
        "top_decile_lift": dec_rate[0] / base,
        "top10_capture": float(yt[: int(0.1 * n)].sum() / yt.sum()),
        "top20_capture": float(yt[: int(0.2 * n)].sum() / yt.sum()),
        "test_base_rate": base,
    }


def cv_stability(X: pd.DataFrame, y: pd.Series, cat_cols: list[str], params: dict, n_splits: int = 5) -> dict:
    """Retrain on 5 different splits of all the data to check the AUC does not move much."""
    scores = []
    for tr, va in StratifiedKFold(n_splits, shuffle=True, random_state=SEED).split(X, y):
        Xt, Xv = as_lgbm_categoricals([X.iloc[tr], X.iloc[va]], X, cat_cols)
        m = lgb.LGBMClassifier(**params).fit(Xt, y.iloc[tr])
        scores.append(roc_auc_score(y.iloc[va], m.predict_proba(Xv)[:, 1]))
    return {"cv_auc_lgbm_mean": float(np.mean(scores)), "cv_auc_lgbm_std": float(np.std(scores)),
            "cv_auc_lgbm_folds": [float(s) for s in scores]}


def feature_importance(model: lgb.LGBMClassifier, columns, fig_dir: Path, top: int = 10) -> dict:
    imp = pd.Series(model.booster_.feature_importance("gain"), index=columns)
    imp = (imp / imp.sum()).sort_values(ascending=False)
    head = imp.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(head.index, head.values * 100, color=TEAL)
    ax.set_xlabel("Share of model's predictive signal (%)")
    ax.set_title("What drives churn predictions", loc="left")
    fig.savefig(fig_dir / "model_importance.png")
    plt.close(fig)
    return {k: float(v) for k, v in imp.head(top).items()}
