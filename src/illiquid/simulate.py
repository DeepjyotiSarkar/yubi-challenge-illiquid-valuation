"""Synthetic Indian corporate-bond market with known ground truth.

Why simulate: real OTC bond prints are not public at this granularity, and only a
simulator gives the latent fair value needed to audit an uncertainty model. The
generator is deliberately *not* the model's functional form (multiplicative rating
factor, AR(1) sector and idiosyncratic components, regime switch, heteroscedastic
microstructure noise), so the learner cannot simply recover hard-coded parameters.

Fair spread_{i,d} = R_{rating,d} + S_{sector,d} + slope_rating * (ttm - 5) + e_{i,d}
  R: rating level, base_r * exp(beta_r * X_d), X = common credit factor (AR(1)).
  S: sector AR(1) factor, plus a sector-specific shock in the stress regime.
  e: persistent bond-specific premium (AR(1), phi ~ 0.99).
Trades arrive Bernoulli(p_i) per day; p_i depends on issue size and rating and falls in
stress. A print = fair spread +/- half bid-ask (wider for illiquid, small and stressed
trades) + noise, converted to a clean price on the *true* curve.
The government curve is observed with noise and must be re-fitted by the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .bonds import DAYS_PER_YEAR, RATINGS, clean_price
from .curve import zero_rate

SECTORS = ("PSU", "NBFC", "Infra", "Manufacturing", "RealEstate", "Utilities", "Telecom")
STRESS_SENS = {"NBFC": 1.0, "RealEstate": 1.3, "Infra": 0.5, "Telecom": 0.4}
BASE_SPREAD = np.array([55.0, 85.0, 110.0, 145.0, 190.0, 240.0, 380.0])  # bps by rating
CURVE_TENORS = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15], dtype=float)


@dataclass(frozen=True)
class SimConfig:
    seed: int = 7
    n_bonds: int = 800
    n_days: int = 260
    stress_start: int = 215  # regime switch inside the test window (out-of-regime check)
    stress_ramp: int = 8
    liquidity_shift: float = 0.0  # log-intensity shift; negative = more illiquid market


def simulate(cfg: SimConfig = SimConfig()):
    """Return (bonds, trades, govt_curve) raw tables in the public CSV schema."""
    rng = np.random.default_rng(cfg.seed)
    n, T = cfg.n_bonds, cfg.n_days

    # ---- static bond universe -------------------------------------------------------
    rating_idx = rng.choice(len(RATINGS), size=n, p=[0.22, 0.15, 0.17, 0.13, 0.12, 0.11, 0.10])
    sector = rng.choice(len(SECTORS), size=n)
    maturity = rng.uniform(1.6, 15.0, size=n)
    freq = rng.choice([1, 2, 4], size=n, p=[0.5, 0.4, 0.1])
    size = np.clip(np.exp(rng.normal(np.log(500), 0.9, size=n)), 25, 10_000)
    coupon = np.clip(np.round((7.0 + BASE_SPREAD[rating_idx] / 100 + rng.normal(0, 0.4, n)) * 20) / 20, 4, 14)
    log_lam = (
        -3.0 + cfg.liquidity_shift + 0.55 * (np.log(size) - np.log(500)) - 0.15 * rating_idx + rng.normal(0, 0.9, n)
    )
    lam = np.clip(np.exp(log_lam), 0.003, 1.2)
    p_trade = 1 - np.exp(-lam)
    liq_score = (np.argsort(np.argsort(lam)) + 0.5) / n  # percentile rank in (0,1)
    sens = np.array([STRESS_SENS.get(s, 0.15) for s in SECTORS])[sector]
    idio_sigma = (10 + 4 * rating_idx) * np.exp(rng.normal(0, 0.25, n))
    slope = 2.5 + 2.0 * rating_idx  # bps per year of tenor
    rating_beta = 0.8 + 0.15 * np.arange(len(RATINGS))

    # ---- dynamic state ----------------------------------------------------------------
    betas = np.array([0.068, -0.008, 0.010])
    x_credit = 0.0
    s_sector = rng.normal(0, 12, len(SECTORS))
    e_idio = rng.normal(0, 1, n) * idio_sigma
    phi_e = 0.99

    bonds = pd.DataFrame(
        {
            "bond_id": [f"INE{i:05d}" for i in range(n)],
            "sector": np.array(SECTORS)[sector],
            "rating": np.array(RATINGS)[rating_idx],
            "coupon": coupon,
            "freq": freq,
            "maturity_years": np.round(maturity, 6),
            "issue_size_cr": np.round(size, 2),
        }
    )

    trade_rows, curve_rows = [], []
    for d in range(T):
        stress = d >= cfg.stress_start
        ramp = min(1.0, (d - cfg.stress_start + 1) / cfg.stress_ramp) if stress else 0.0
        vol_mult = 2.5 if stress else 1.0

        # risk-free curve: slowly mean-reverting random walk on NS factors
        betas = betas + 0.02 * (np.array([0.068, -0.008, 0.010]) - betas)
        betas = betas + rng.normal(0, [0.0004, 0.0005, 0.0008]) * (1.5 if stress else 1.0)
        obs = zero_rate(betas, CURVE_TENORS) + rng.normal(0, 0.0002, CURVE_TENORS.size)
        curve_rows.append(np.column_stack([np.full(CURVE_TENORS.size, d), CURVE_TENORS, obs]))

        x_target = 0.45 * ramp
        x_credit = x_target + 0.97 * (x_credit - x_target) + rng.normal(0, 0.02 * vol_mult)
        s_sector = 0.97 * s_sector + rng.normal(0, 3.0 * vol_mult, len(SECTORS))
        e_idio = phi_e * e_idio + rng.normal(0, 1, n) * idio_sigma * np.sqrt(1 - phi_e**2) * (1.8 if stress else 1.0)

        ttm = maturity - d / DAYS_PER_YEAR
        rating_level = BASE_SPREAD[rating_idx] * np.exp(rating_beta[rating_idx] * x_credit)
        fair = rating_level + s_sector[sector] + 70 * ramp * sens + slope * (ttm - 5) + e_idio
        fair = np.maximum(fair, 5.0)

        alive = ttm > 0.02
        traded = alive & (rng.random(n) < p_trade * (0.6 if stress else 1.0))
        idx = np.flatnonzero(traded)
        if idx.size == 0:
            continue
        tsize = np.exp(rng.normal(np.log(5), 1.0, idx.size))
        half_spread = (3 + 30 * (1 - liq_score[idx])) * (1.8 if stress else 1.0) * np.where(tsize < 1, 1.4, 1.0)
        side = rng.choice([-1.0, 1.0], size=idx.size)
        obs_spread = fair[idx] + side * half_spread * rng.uniform(0.2, 1.0, idx.size) + rng.normal(0, 0.35 * half_spread)
        px = clean_price(betas, coupon[idx], freq[idx], ttm[idx], obs_spread)
        fair_px = clean_price(betas, coupon[idx], freq[idx], ttm[idx], fair[idx])
        trade_rows.append(
            pd.DataFrame(
                {
                    "day": d,
                    "bond_id": bonds["bond_id"].to_numpy()[idx],
                    "price": np.round(px, 4),
                    "size_cr": np.round(tsize, 3),
                    "fair_price": fair_px,
                    "fair_spread_bps": fair[idx],
                }
            )
        )

    trades = pd.concat(trade_rows, ignore_index=True)
    curve = pd.DataFrame(np.vstack(curve_rows), columns=["day", "tenor", "zero_rate"])
    curve["day"] = curve["day"].astype(int)
    return bonds, trades, curve


def write_sample(out_dir: str | Path, cfg: SimConfig = SimConfig()) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    bonds, trades, curve = simulate(cfg)
    bonds.to_csv(out / "bonds.csv", index=False)
    trades.to_csv(out / "trades.csv", index=False)
    curve.to_csv(out / "govt_curve.csv", index=False)
    return out
