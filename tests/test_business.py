import numpy as np
import pytest

from churn.business import Campaign, customer_value, reweight


def test_reweight_hits_target_rate():
    y = np.array([1] * 50 + [0] * 50)
    w = reweight(y, 0.01)
    assert np.isclose((w * y).sum() / w.sum(), 0.01)


def test_customer_value_ignores_negative_revenue():
    v = customer_value(np.array([-5.0, 100.0]), margin=0.5, months=12)
    assert list(v) == [0.0, 600.0]


def make_campaign(perfect: bool):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    risk = y + rng.normal(0, 0.01, len(y)) if perfect else rng.random(len(y))
    return Campaign(y=y, risk=risk, value=np.full(len(y), 100.0), customers=100_000)


def test_risk_mask_covers_requested_share():
    c = make_campaign(perfect=True)
    w = reweight(c.y, 0.01)
    m = c.risk_mask(0.10, w)
    assert w[m].sum() / w.sum() == pytest.approx(0.10, abs=0.01)


def test_good_model_beats_random_targeting():
    c = make_campaign(perfect=True)
    model, rand = c.targeted(0.10, 0.01, 0.26), c.random(0.10, 0.01, 0.26)
    assert model["contacted"] == pytest.approx(rand["contacted"], rel=0.02)
    assert model["breakeven"] > rand["breakeven"] * 2


def test_breakeven_grid_scales_with_save_rate():
    c = make_campaign(perfect=False)
    g = c.breakeven_grid(save_grid=[0.1, 0.2])
    assert g.shape == (3, 2)
    assert np.allclose(g[:, 1], 2 * g[:, 0])
