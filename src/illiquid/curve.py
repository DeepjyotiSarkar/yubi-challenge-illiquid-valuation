"""Nelson-Siegel risk-free zero curve (continuously compounded).

z(tau) = b0 + b1 * f1(tau) + b2 * f2(tau),
f1 = (1 - e^{-x}) / x,  f2 = f1 - e^{-x},  x = tau / lambda.

With lambda fixed the model is linear in (b0, b1, b2), so a daily fit is a
closed-form least-squares solve: deterministic, no optimiser, no local minima.
"""

from __future__ import annotations

import numpy as np

NS_LAMBDA = 1.8  # years; hump location of the curvature factor


def ns_basis(tau: np.ndarray, lam: float = NS_LAMBDA) -> np.ndarray:
    """Return the (..., 3) Nelson-Siegel basis evaluated at tau (years)."""
    tau = np.maximum(np.asarray(tau, dtype=float), 1e-8)
    x = tau / lam
    ex = np.exp(-x)
    f1 = -np.expm1(-x) / x
    f2 = f1 - ex
    return np.stack([np.ones_like(tau), f1, f2], axis=-1)


def zero_rate(betas: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Zero rates for per-row betas.

    betas: (N, 3) or (3,); tau: (N, K) or broadcastable. Returns rates shaped like tau.
    """
    betas = np.asarray(betas, dtype=float)
    basis = ns_basis(tau)
    if betas.ndim == 1:
        return basis @ betas
    # betas (N,3), basis (N,K,3)
    return np.einsum("nkj,nj->nk", basis, betas)


def fit_ns(tenors: np.ndarray, rates: np.ndarray) -> np.ndarray:
    """Least-squares Nelson-Siegel fit with fixed lambda. Needs >= 3 distinct tenors."""
    tenors = np.asarray(tenors, dtype=float)
    rates = np.asarray(rates, dtype=float)
    ok = np.isfinite(tenors) & np.isfinite(rates) & (tenors > 0)
    if np.unique(tenors[ok]).size < 3:
        raise ValueError("Nelson-Siegel fit needs at least 3 distinct positive tenors")
    basis = ns_basis(tenors[ok])
    betas, *_ = np.linalg.lstsq(basis, rates[ok], rcond=None)
    return betas


def fit_daily_curves(curve_obs, n_days: int) -> np.ndarray:
    """Fit one curve per day from a long table (day, tenor, zero_rate).

    Days with no / insufficient observations carry the previous day's curve forward
    (a stale curve is safer than an extrapolated one). Day 0 must be fittable.
    """
    betas = np.full((n_days, 3), np.nan)
    grouped = {d: g for d, g in curve_obs.groupby("day")}
    for d in range(n_days):
        g = grouped.get(d)
        fitted = None
        if g is not None:
            try:
                fitted = fit_ns(g["tenor"].to_numpy(), g["zero_rate"].to_numpy())
            except ValueError:
                fitted = None
        if fitted is None:
            if d == 0:
                raise ValueError("No usable government curve on day 0")
            fitted = betas[d - 1]
        betas[d] = fitted
    return betas
