import pandas as pd

from churn.features import ENGINEERED, as_lgbm_categoricals, build_features, column_types, split


def test_engineered_features_and_exclusions(joined):
    X, y = build_features(joined)
    assert set(ENGINEERED) <= set(X.columns)
    assert "ethnic" not in X.columns          # sensitive attribute excluded
    assert "churn" not in X.columns and "Customer_ID" not in X.columns
    assert y.isin([0, 1]).all() and len(y) == len(joined)


def test_feature_formulas():
    row = {"avg3mou": 99.0, "avg6mou": 199.0, "avg3rev": 49.0, "avg6rev": 99.0, "drop_blk_Mean": 3.0,
           "attempt_Mean": 99.0, "rev_Mean": 60.0, "mou_Mean": 299.0, "eqpdays": 730, "ethnic": "N",
           "Customer_ID": 1, "churn": 1}
    X, _ = build_features(pd.DataFrame([row]))
    r = X.iloc[0]
    assert r["usage_trend_3v6"] == 0.495
    assert r["rev_trend_3v6"] == 0.49
    assert r["fail_rate"] == 0.03
    assert r["rev_per_min"] == 0.2
    assert r["eqp_years"] == 2.0


def test_build_features_does_not_mutate(joined):
    before = joined.copy()
    build_features(joined)
    pd.testing.assert_frame_equal(joined, before)


def test_split_is_stratified_and_disjoint(joined):
    X, y = build_features(joined)
    X_tr, X_te, y_tr, y_te = split(X, y)
    assert len(X_te) == round(0.2 * len(X))
    assert set(X_tr.index).isdisjoint(X_te.index)
    assert abs(y_tr.mean() - y_te.mean()) < 0.01


def test_categoricals_share_levels(joined):
    X, y = build_features(joined)
    cat_cols, num_cols = column_types(X)
    assert cat_cols and num_cols and not set(cat_cols) & set(num_cols)
    a, b = as_lgbm_categoricals([X.iloc[:10], X.iloc[10:]], X, cat_cols)
    for c in cat_cols:
        assert a[c].cat.categories.equals(b[c].cat.categories)
