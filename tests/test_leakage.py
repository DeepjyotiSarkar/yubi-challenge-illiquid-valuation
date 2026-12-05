"""No-look-ahead invariant: a valuation of bond i on day d is a function only of
other bonds' prints on days <= d and bond i's prints on days < d."""

import copy

import numpy as np

from illiquid.features import FeatureBuilder


def _target(market):
    t = market.trades
    counts = t.groupby("bidx").size()
    busy = counts[counts >= 6].index
    rows = t[t["bidx"].isin(busy) & (t["day"] > 60) & (t["day"] < market.n_days - 30)]
    r = rows.iloc[len(rows) // 2]
    return int(r["bidx"]), int(r["day"])


def _features(market, i, d):
    return FeatureBuilder(market).build(np.array([i]), np.array([d])).to_numpy()[0]


def test_future_and_own_same_day_prints_do_not_change_features(market):
    i, d = _target(market)
    base = _features(market, i, d)
    m2 = copy.deepcopy(market)
    t = m2.trades
    rng = np.random.default_rng(0)
    own_today = (t["bidx"] == i) & (t["day"] == d)
    future = t["day"] > d
    assert own_today.sum() == 1 and future.sum() > 0
    t.loc[own_today, "spread_bps"] += 500.0  # the target itself
    t.loc[future, "spread_bps"] = rng.normal(2000, 800, future.sum())  # the whole future
    np.testing.assert_allclose(_features(m2, i, d), base, rtol=0, atol=1e-8, equal_nan=True)


def test_deleting_future_does_not_change_features(market):
    i, d = _target(market)
    base = _features(market, i, d)
    m2 = copy.deepcopy(market)
    m2.trades = m2.trades[m2.trades["day"] <= d].reset_index(drop=True)
    np.testing.assert_allclose(_features(m2, i, d), base, rtol=0, atol=1e-8, equal_nan=True)


def test_test_is_sensitive_to_legitimate_information(market):
    """Sanity: the leakage tests above would fail if information did flow."""
    i, d = _target(market)
    base = _features(market, i, d)
    m2 = copy.deepcopy(market)
    t = m2.trades
    own_past = (t["bidx"] == i) & (t["day"] < d)
    t.loc[own_past, "spread_bps"] += 100.0
    assert not np.allclose(_features(m2, i, d), base, equal_nan=True)
