"""Statistical guarantees and structural invariants of the calibration layer."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from illiquid.conformal import AdaptiveCQR, MondrianCQR, conformal_quantile, finalize_intervals
from illiquid.model import LEVELS, MEDIAN_COL, QUANTILES


def fake_quantiles(x, scale):
    """Deliberately *miscalibrated* quantile predictions: half the true spread."""
    z = np.array([-1.96, -1.645, -1.2816, -0.6745, 0.0, 0.6745, 1.2816, 1.645, 1.96])
    return x[:, None] + 0.5 * scale[:, None] * z[None, :]


def sample(rng, n, noise_mult=1.0, buckets=3):
    x = rng.normal(0, 50, n)
    b = rng.integers(0, buckets, n)
    scale = (5.0 + 15.0 * b) * noise_mult  # bucket-dependent heteroscedasticity
    y = x + rng.standard_t(5, n) * scale
    return fake_quantiles(x, (5.0 + 15.0 * b)), y, b


def test_conformal_quantile_rank_rule():
    s = np.arange(1, 10, dtype=float)  # n = 9
    assert conformal_quantile(s, 0.1) == 9.0  # k = ceil(10 * 0.9) = 9
    assert conformal_quantile(s, 0.5) == 5.0  # k = ceil(10 * 0.5) = 5
    assert conformal_quantile(s[:8], 0.1) == np.inf  # k = 9 > n = 8 -> no finite guarantee
    assert conformal_quantile([], 0.2) == np.inf
    for bad in [0.0, 1.0, -0.1]:
        with pytest.raises(ValueError):
            conformal_quantile(s, bad)


def test_marginal_coverage_guarantee_holds_over_repetitions(rng):
    """E[coverage] in [1-a, 1-a + 1/(n+1)] under exchangeability, despite a bad base model."""
    n_cal, n_test, reps = 500, 500, 120
    covs = {lv: [] for lv in LEVELS}
    for _ in range(reps):
        Qc, yc, bc = sample(rng, n_cal)
        Qt, yt, bt = sample(rng, n_test)
        bc[:] = 0
        bt[:] = 0  # pooled
        lo, hi = MondrianCQR().fit(Qc, yc, bc).predict(Qt, bt)
        for j, lv in enumerate(LEVELS):
            covs[lv].append(np.mean((yt >= lo[:, j]) & (yt <= hi[:, j])))
    for lv in LEVELS:
        m = np.mean(covs[lv])
        assert m >= lv - 0.008, (lv, m)
        assert m <= lv + 1 / (n_cal + 1) + 0.008, (lv, m)


def test_mondrian_gives_per_bucket_coverage_where_pooled_fails(rng):
    Qc, yc, bc = sample(rng, 6000)
    Qt, yt, bt = sample(rng, 6000)
    lo, hi = MondrianCQR().fit(Qc, yc, bc).predict(Qt, bt)
    plo, phi = MondrianCQR().fit(Qc, yc, np.zeros_like(bc)).predict(Qt, np.zeros_like(bt))
    j = LEVELS.index(0.9)
    for b in range(3):
        m = bt == b
        assert np.mean((yt[m] >= lo[m, j]) & (yt[m] <= hi[m, j])) >= 0.88
    # pooled calibration over-covers the quiet bucket and under-covers the noisy one
    noisy = bt == 2
    assert np.mean((yt[noisy] >= plo[noisy, j]) & (yt[noisy] <= phi[noisy, j])) < 0.86


def test_small_bucket_falls_back_to_pooled(rng):
    Qc, yc, bc = sample(rng, 1000)
    bc[:5] = 7  # a bucket with only 5 calibration points
    cqr = MondrianCQR(min_bucket_n=40).fit(Qc, yc, bc)
    assert 7 not in cqr.qhat_bucket
    np.testing.assert_array_equal(cqr.qhat_for(np.array([7]))[0], cqr.qhat_pooled)
    assert np.all(np.isfinite(cqr.qhat_pooled))


@settings(max_examples=200, deadline=None)
@given(
    arrays(np.float64, (6, len(QUANTILES)), elements=st.floats(-500, 500)),
    arrays(np.float64, (6, len(LEVELS)), elements=st.floats(-300, 300)),
)
def test_intervals_nested_and_contain_point(Q, qhat):
    Q = np.sort(Q, axis=1)
    lo, hi = finalize_intervals(Q, qhat)
    point = Q[:, MEDIAN_COL]
    assert np.all(lo <= point[:, None] + 1e-12) and np.all(hi >= point[:, None] - 1e-12)
    order = np.argsort(LEVELS)
    assert np.all(np.diff(lo[:, order], axis=1) <= 1e-12)  # wider level -> lower lower-bound
    assert np.all(np.diff(hi[:, order], axis=1) >= -1e-12)


def test_nesting_does_not_inflate_narrow_intervals():
    """Regression test for an AI-generated bug: accumulating in the wrong direction made
    every interval as wide as the 95% one."""
    Q = np.array([[-40, -30, -20, -10, 0, 10, 20, 30, 40]], dtype=float)
    lo, hi = finalize_intervals(Q, np.zeros((1, len(LEVELS))))
    np.testing.assert_array_equal(lo[0], [-10, -20, -30, -40])
    np.testing.assert_array_equal(hi[0], [10, 20, 30, 40])


def test_aci_recovers_coverage_after_regime_shift(rng):
    Qc, yc, bc = sample(rng, 1500)
    static = MondrianCQR().fit(Qc, yc, bc)
    aci = AdaptiveCQR(gamma=0.01, window=300).fit(Qc, yc, bc)
    j = LEVELS.index(0.9)
    hit_s, hit_a = [], []
    for day in range(120):
        Qt, yt, bt = sample(rng, 40, noise_mult=1.0 if day < 20 else 2.0)  # noise doubles
        ls, hs = static.predict(Qt, bt)
        la, ha = aci.predict(Qt, bt)
        aci.update(Qt, yt, bt, la, ha)
        if day >= 20:
            hit_s.append(np.mean((yt >= ls[:, j]) & (yt <= hs[:, j])))
            hit_a.append(np.mean((yt >= la[:, j]) & (yt <= ha[:, j])))
    assert np.mean(hit_s) < 0.80
    assert np.mean(hit_a) > 0.87
    for b, a in aci.alpha_t.items():
        assert np.all(a >= 0.1 * aci.alpha_nominal - 1e-15)
        assert np.all(a <= np.minimum(0.99, 2.0 * aci.alpha_nominal) + 1e-15)
