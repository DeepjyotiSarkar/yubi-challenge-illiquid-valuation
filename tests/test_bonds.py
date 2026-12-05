"""Bond math invariants: monotonicity, exact inversion, closed forms, input validation."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from illiquid.bonds import (
    TermSheet,
    accrued_interest,
    clean_price,
    dirty_price,
    spread_from_clean_price,
)
from illiquid.curve import fit_ns, zero_rate

BETAS = np.array([0.068, -0.008, 0.010])

bond = st.tuples(
    st.floats(0.0, 15.0),  # coupon %
    st.sampled_from([1, 2, 4]),
    st.floats(0.01, 30.0),  # ttm years
    st.floats(-200.0, 3000.0),  # spread bps
)


@settings(max_examples=300, deadline=None)
@given(bond)
def test_price_spread_roundtrip_is_exact(b):
    c, f, ttm, s = b
    p = clean_price(BETAS, c, f, ttm, s)
    s_back = spread_from_clean_price(BETAS, c, f, ttm, p)
    assert np.isfinite(s_back[0])
    assert abs(s_back[0] - s) < 1e-6  # bisection to ~1e-15 bps; price rounding dominates


@settings(max_examples=300, deadline=None)
@given(bond, st.floats(0.01, 500.0))
def test_price_strictly_decreasing_in_spread(b, ds):
    c, f, ttm, s = b
    assert clean_price(BETAS, c, f, ttm, s + ds)[0] < clean_price(BETAS, c, f, ttm, s)[0]


def test_zero_coupon_closed_form():
    ttm, s = 3.7, 150.0
    z = zero_rate(BETAS, np.array([ttm]))[0]
    expected = 100 * np.exp(-(z + s / 1e4) * ttm)
    assert clean_price(BETAS, 0.0, 1, ttm, s)[0] == pytest.approx(expected, rel=1e-12)


def test_accrued_zero_on_coupon_date_and_bounded():
    # exactly 4 periods to maturity on a semi-annual bond -> coupon date today
    assert accrued_interest(8.0, 2, 2.0)[0] == pytest.approx(0.0, abs=1e-9)
    ttm = np.linspace(0.01, 10, 997)
    ai = accrued_interest(8.0, 2, ttm)
    assert np.all(ai >= 0) and np.all(ai < 4.0)


def test_dirty_equals_clean_plus_accrued():
    args = (BETAS, 7.25, 4, 5.33, 210.0)
    assert dirty_price(*args)[0] == pytest.approx(clean_price(*args)[0] + accrued_interest(7.25, 4, 5.33)[0], abs=1e-12)


def test_unattainable_price_returns_nan():
    s = spread_from_clean_price(BETAS, [7.0, 7.0, 7.0], [2, 2, 2], [5.0, 5.0, 5.0], [1e6, -1.0, np.nan])
    assert np.all(np.isnan(s))


def test_nonpositive_ttm_rejected():
    with pytest.raises(ValueError):
        clean_price(BETAS, 7.0, 2, 0.0, 100.0)


@pytest.mark.parametrize(
    "kw",
    [
        dict(rating="CCC"),
        dict(freq=3),
        dict(coupon=-1.0),
        dict(coupon=float("nan")),
        dict(issue_size_cr=0.0),
        dict(maturity_years=0.5),  # matured before day 200
        dict(sector=""),
    ],
)
def test_termsheet_validation(kw):
    base = dict(bond_id="X", sector="NBFC", rating="AA", coupon=8.0, freq=2, maturity_years=5.0, issue_size_cr=100)
    base.update(kw)
    with pytest.raises(ValueError):
        TermSheet(**base).validate(day=200)


def test_ns_fit_recovers_noise_free_curve_and_needs_three_tenors():
    tenors = np.array([0.25, 1, 2, 5, 10, 15])
    assert np.allclose(fit_ns(tenors, zero_rate(BETAS, tenors)), BETAS, atol=1e-12)
    with pytest.raises(ValueError):
        fit_ns(np.array([1.0, 2.0]), np.array([0.07, 0.071]))
