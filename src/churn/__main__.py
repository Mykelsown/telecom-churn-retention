"""Run the full analysis: EDA, models, evaluation and business case.

    python -m churn --data-dir data --out-dir output
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np

from .config import BUSINESS_INPUTS, SEED, apply_chart_style


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Telecom churn model and retention business case")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("output"))
    parser.add_argument("--any-size", action="store_true", help="skip the 100,000-row check (synthetic data)")
    args = parser.parse_args(argv)

    warnings.filterwarnings("ignore")
    np.random.seed(SEED)
    apply_chart_style()

    # imported after the chart backend is set
    from .business import Campaign, business_case, customer_value
    from .data import load
    from .eda import run_eda
    from .evaluate import compare_models, cv_stability, decile_analysis, feature_importance
    from .features import as_lgbm_categoricals, build_features, column_types, split
    from .models import fit_lgbm, fit_logit

    fig_dir = args.out_dir / "fig"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = load(args.data_dir, expected_rows=None if args.any_size else 100_000)
    res: dict = {"n_rows": int(len(df)), "n_cols": int(df.shape[1]), "churn_rate": float(df["churn"].mean())}
    print(f"{len(df):,} customers, churn rate {res['churn_rate']:.3f}")

    res.update(run_eda(df, fig_dir))

    X, y = build_features(df)
    cat_cols, num_cols = column_types(X)
    res.update(n_features=int(X.shape[1]), n_cat=len(cat_cols), n_num=len(num_cols))
    X_tr, X_te, y_tr, y_te = split(X, y)

    _, p_lr = fit_logit(X_tr, y_tr, X_te, num_cols, cat_cols)
    Xtr_gb, Xte_gb = as_lgbm_categoricals([X_tr, X_te], X, cat_cols)
    gbm, p_gb, params = fit_lgbm(Xtr_gb, y_tr, Xte_gb)
    res["best_n_trees"] = params["n_estimators"]

    res.update(compare_models(y_te, p_lr, p_gb, fig_dir))
    res.update(cv_stability(X, y, cat_cols, params))
    print(f"AUC logit {res['auc_logit']:.4f} | LightGBM {res['auc_lgbm']:.4f} | "
          f"5-fold CV {res['cv_auc_lgbm_mean']:.4f} ± {res['cv_auc_lgbm_std']:.4f}")

    res.update(decile_analysis(y_te, p_gb, fig_dir))
    res["top_features"] = feature_importance(gbm, Xtr_gb.columns, fig_dir)

    revenue = X_te["rev_Mean"].fillna(X_tr["rev_Mean"].median()).to_numpy()

    campaign = Campaign(
        y=y_te.to_numpy(),
        risk=p_gb,
        value=customer_value(revenue, BUSINESS_INPUTS["margin"], BUSINESS_INPUTS["months_counted"]),
        customers=BUSINESS_INPUTS["customers"],
    )
    res["business"] = business_case(campaign, BUSINESS_INPUTS, fig_dir)
    b = res["business"]
    print(f"riskiest 10%: break-even ${b['by_share']['0.1']['model']['breakeven']:.2f} per contact "
          f"vs ${b['random_breakeven_10']:.2f} random ({b['lift_in_breakeven']:.2f}x)")

    (args.out_dir / "results.json").write_text(json.dumps(res, indent=2))
    print(f"wrote {args.out_dir / 'results.json'} and charts in {fig_dir}/")
    return res


if __name__ == "__main__":
    main()
