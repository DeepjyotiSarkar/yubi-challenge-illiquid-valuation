"""Bond term sheets, cash flows, and the spread <-> price mapping.

Conventions (documented, deliberately simple and consistent):
  * Time is measured in years = business_day / DAYS_PER_YEAR from the dataset origin.
  * Bullet bonds, fixed coupon `coupon` (% p.a. of face 100), paid `freq` times a year,
    coupon dates stepping back from maturity in 1/freq increments (no stubs needed).
  * Discounting: DF(tau) = exp(-(z(tau) + s) * tau), z = Nelson-Siegel zero rate,
    s = credit spread (continuously compounded, quoted in bps).
  * Accrued interest = coupon/freq * fraction of the current period elapsed.
  * Quoted price = clean price per 100 face.

Key property used everywhere: clean price is strictly decreasing in spread, so any
spread interval maps to a price interval with the endpoints swapped and coverage is
preserved exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .curve import zero_rate

DAYS_PER_YEAR = 252.0
RATINGS: tuple[str, ...] = ("AAA", "AA+", "AA", "AA-", "A+", "A", "BBB")
RATING_TO_IDX = {r: i for i, r in enumerate(RATINGS)}
VALID_FREQS = (1, 2, 4)
SPREAD_FLOOR_BPS = -500.0
SPREAD_CAP_BPS = 10_000.0
_EPS = 1e-9


@dataclass(frozen=True)
class TermSheet:
    bond_id: str
    sector: str
    rating: str
    coupon: float  # % p.a.
    freq: int  # coupons per year
    maturity_years: float  # years from dataset origin (day 0)
    issue_size_cr: float  # INR crore

    def validate(self, day: int | None = None) -> None:
        errors = []
        if self.rating not in RATING_TO_IDX:
            errors.append(f"unknown rating {self.rating!r}; expected one of {RATINGS}")
        if not (np.isfinite(self.coupon) and 0.0 <= self.coupon <= 30.0):
            errors.append(f"coupon {self.coupon} outside [0, 30]%")
        if self.freq not in VALID_FREQS:
            errors.append(f"freq {self.freq} not in {VALID_FREQS}")
        if not (np.isfinite(self.issue_size_cr) and self.issue_size_cr > 0):
            errors.append("issue_size_cr must be positive")
        if not np.isfinite(self.maturity_years) or self.maturity_years <= 0:
            errors.append("maturity_years must be positive")
        if day is not None and self.maturity_years - day / DAYS_PER_YEAR <= _EPS:
            errors.append(f"bond matures on/before valuation day {day}")
        if not self.sector or not isinstance(self.sector, str):
            errors.append("sector must be a non-empty string")
        if errors:
            raise ValueError(f"Invalid term sheet {self.bond_id}: " + "; ".join(errors))


def _as_arrays(*xs):
    arrs = [np.atleast_1d(np.asarray(x, dtype=float)) for x in xs]
    return np.broadcast_arrays(*arrs)


def cashflow_grid(coupon, freq, ttm):
    """Remaining cash flows for N bonds.

    Returns tau (N,K) times-to-cash-flow in years, cf (N,K) amounts, mask (N,K) valid.
    k = 0 is the maturity payment; k-th earlier coupon at ttm - k/freq.
    """
    coupon, freq, ttm = _as_arrays(coupon, freq, ttm)
    if np.any(ttm <= _EPS):
        raise ValueError("time to maturity must be positive")
    k_max = int(np.ceil(np.max(ttm * freq) + 1e-9)) + 1
    k = np.arange(k_max)[None, :]
    tau = ttm[:, None] - k / freq[:, None]
    mask = tau > _EPS
    cf = np.where(k == 0, 100.0, 0.0) + (coupon / freq)[:, None]
    cf = np.where(mask, cf, 0.0)
    tau = np.where(mask, tau, 1.0)  # dummy positive value, zero cash flow
    return tau, cf, mask


def accrued_interest(coupon, freq, ttm):
    coupon, freq, ttm = _as_arrays(coupon, freq, ttm)
    n_after_next = np.floor(ttm * freq - 1e-9)  # whole periods after the next coupon
    tau_next = ttm - n_after_next / freq  # in (0, 1/freq]
    frac = np.clip(1.0 - tau_next * freq, 0.0, 1.0)
    return coupon / freq * frac


def dirty_price(betas, coupon, freq, ttm, spread_bps):
    betas = np.atleast_2d(np.asarray(betas, dtype=float))
    tau, cf, _ = cashflow_grid(coupon, freq, ttm)
    n = tau.shape[0]
    if betas.shape[0] == 1 and n > 1:
        betas = np.repeat(betas, n, axis=0)
    s = np.broadcast_to(np.atleast_1d(np.asarray(spread_bps, dtype=float)), (n,)) / 1e4
    z = zero_rate(betas, tau)
    return np.sum(cf * np.exp(-(z + s[:, None]) * tau), axis=1)


def clean_price(betas, coupon, freq, ttm, spread_bps):
    return dirty_price(betas, coupon, freq, ttm, spread_bps) - accrued_interest(coupon, freq, ttm)


def spread_duration(betas, coupon, freq, ttm, spread_bps):
    """-(1/P_dirty) dP/ds  (years). Analytic for continuous compounding."""
    betas = np.atleast_2d(np.asarray(betas, dtype=float))
    tau, cf, _ = cashflow_grid(coupon, freq, ttm)
    n = tau.shape[0]
    if betas.shape[0] == 1 and n > 1:
        betas = np.repeat(betas, n, axis=0)
    s = np.broadcast_to(np.atleast_1d(np.asarray(spread_bps, dtype=float)), (n,)) / 1e4
    pv = cf * np.exp(-(zero_rate(betas, tau) + s[:, None]) * tau)
    return np.sum(pv * tau, axis=1) / np.sum(pv, axis=1)


def spread_from_clean_price(betas, coupon, freq, ttm, price, n_iter: int = 64):
    """Invert clean price -> spread (bps) by vectorised bisection.

    Bisection is chosen over Newton: price is monotone in spread so it is guaranteed to
    converge, it is branch-free/vectorised, and it is bit-for-bit deterministic.
    Prices outside the attainable range [P(cap), P(floor)] return NaN.
    """
    coupon, freq, ttm, price = _as_arrays(coupon, freq, ttm, price)
    n = price.shape[0]
    lo = np.full(n, SPREAD_FLOOR_BPS)
    hi = np.full(n, SPREAD_CAP_BPS)
    p_lo = clean_price(betas, coupon, freq, ttm, lo)  # highest attainable price
    p_hi = clean_price(betas, coupon, freq, ttm, hi)  # lowest attainable price
    bad = ~np.isfinite(price) | (price > p_lo) | (price < p_hi)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        p_mid = clean_price(betas, coupon, freq, ttm, mid)
        too_cheap = p_mid > price  # model price too high -> need wider spread
        lo = np.where(too_cheap, mid, lo)
        hi = np.where(too_cheap, hi, mid)
    out = 0.5 * (lo + hi)
    out[bad] = np.nan
    return out
