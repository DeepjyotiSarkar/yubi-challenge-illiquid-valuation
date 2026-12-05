"""Production valuation API: (bond, day) -> point price + calibrated price intervals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .bonds import DAYS_PER_YEAR, SPREAD_CAP_BPS, SPREAD_FLOOR_BPS, TermSheet, clean_price, spread_duration
from .conformal import AdaptiveCQR, MondrianCQR
from .data import Market
from .features import LIQ_BUCKETS, FeatureBuilder, liquidity_bucket
from .model import LEVELS, MEDIAN_COL, QuantileEnsemble


def _pct(level: float) -> str:
    return f"{int(round(level * 100))}"


def spreads_to_prices(betas, coupon, freq, ttm, point, lo, hi) -> dict[str, np.ndarray]:
    """Map spread estimates to clean prices. Price is decreasing in spread, so the upper
    spread bound gives the lower price bound. Spreads are clipped to the domain on which
    observed prices are defined, which cannot reduce coverage of observable prints."""
    clip = lambda s: np.clip(s, SPREAD_FLOOR_BPS, SPREAD_CAP_BPS)  # noqa: E731
    out = {"point_price": clean_price(betas, coupon, freq, ttm, clip(point))}
    for j, lv in enumerate(LEVELS):
        p = _pct(lv)
        out[f"price_lo_{p}"] = np.maximum(clean_price(betas, coupon, freq, ttm, clip(hi[:, j])), 0.0)
        out[f"price_hi_{p}"] = clean_price(betas, coupon, freq, ttm, clip(lo[:, j]))
    out["spread_duration"] = spread_duration(betas, coupon, freq, ttm, clip(point))
    return out


@dataclass
class Valuer:
    market: Market
    features: FeatureBuilder
    model: QuantileEnsemble
    conformal: MondrianCQR | AdaptiveCQR

    def _assemble(self, X, bidx_or_none, day, betas, coupon, freq, ttm, ids) -> pd.DataFrame:
        Q = self.model.predict(X)
        bucket = liquidity_bucket(X["own_count60"].to_numpy())
        lo, hi = self.conformal.predict(Q, bucket)
        point = Q[:, MEDIAN_COL]
        res = pd.DataFrame({"bond_id": ids, "day": day, "liquidity": np.array(LIQ_BUCKETS)[bucket]})
        res["point_spread_bps"] = point
        for j, lv in enumerate(LEVELS):
            res[f"spread_lo_{_pct(lv)}"] = lo[:, j]
            res[f"spread_hi_{_pct(lv)}"] = hi[:, j]
        for k, v in spreads_to_prices(betas, coupon, freq, ttm, point, lo, hi).items():
            res[k] = v
        res["no_own_history"] = X["own_last_spread"].isna().to_numpy()
        res["unseen_sector"] = X["sector_code"].isna().to_numpy()
        return res

    def value(self, bond_ids, day) -> pd.DataFrame:
        """Value existing bonds as of end of `day` (scalar or array)."""
        b = self.market.bonds
        id_to_idx = dict(zip(b["bond_id"], b["bidx"]))
        bond_ids = np.atleast_1d(np.asarray(bond_ids, dtype=str))
        unknown = [i for i in bond_ids if i not in id_to_idx]
        if unknown:
            raise KeyError(f"unknown bond_id(s): {unknown[:5]}")
        bidx = np.array([id_to_idx[i] for i in bond_ids], dtype=int)
        day = np.broadcast_to(np.atleast_1d(np.asarray(day, dtype=int)), bidx.shape).copy()
        X = self.features.build(bidx, day)
        rows = b.iloc[bidx]
        ttm = rows["maturity_years"].to_numpy() - day / DAYS_PER_YEAR
        return self._assemble(
            X, bidx, day, self.market.curve_betas[day], rows["coupon"].to_numpy(), rows["freq"].to_numpy(), ttm, bond_ids
        )

    def value_termsheet(self, ts: TermSheet, day: int) -> pd.DataFrame:
        """Value a bond that has never traded (new issue)."""
        X = self.features.build_termsheet(ts, day)
        ttm = np.array([ts.maturity_years - day / DAYS_PER_YEAR])
        return self._assemble(
            X, None, np.array([day]), self.market.curve_betas[[day]], [ts.coupon], [ts.freq], ttm, [ts.bond_id]
        )
