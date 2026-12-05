"""Point-in-time feature construction.

Information set for a valuation of bond i at the end of day d (the no-look-ahead
invariant, enforced here and tested in tests/test_leakage.py):
  * other bonds' prints on days <= d            (end-of-day marking)
  * bond i's own prints on days <  d            (its own day-d print is the target)
  * nothing from days > d
Same-day aggregates are computed on the full day and then the target bond's own print
is subtracted out (leave-one-out), which is exact because the market stores at most one
row per (bond, day).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .bonds import DAYS_PER_YEAR, RATINGS
from .data import Market

LIQ_WINDOW = 60  # days used to count recent own prints
LIQ_BUCKETS = ("illiquid", "medium", "liquid")
_LIQ_EDGES = (2, 8)  # prints in window: [0,2) illiquid, [2,8) medium, >=8 liquid

FEATURES = [
    "rating_idx",
    "sector_code",
    "ttm",
    "coupon",
    "freq",
    "log_size",
    "own_last_spread",
    "own_days_since",
    "own_mean3",
    "own_count60",
    "own_carry",
    "cell_today_loo",
    "cell_today_n",
    "rating_today_loo",
    "rating_today_n",
    "mkt_today_loo",
    "cell_prev_level",
    "rating_prev_level",
    "rating_today_move",
]
CATEGORICAL = ["sector_code"]


def liquidity_bucket(count60: np.ndarray) -> np.ndarray:
    c = np.asarray(count60)
    return np.where(c < _LIQ_EDGES[0], 0, np.where(c < _LIQ_EDGES[1], 1, 2))


class FeatureBuilder:
    """Precomputes daily aggregates once; then featurises arbitrary (bond, day) queries."""

    def __init__(self, market: Market, sector_vocab: list[str] | None = None, level_gain: float = 3.0):
        self.m = market
        b = market.bonds
        self.sector_vocab = sector_vocab or sorted(b["sector"].unique())
        sec_map = {s: i for i, s in enumerate(self.sector_vocab)}
        self.sector_code = b["sector"].map(sec_map).to_numpy(dtype=float)  # unseen -> NaN
        self.rating_idx = b["rating_idx"].to_numpy()
        self.n_sec = len(self.sector_vocab)
        n_r = len(RATINGS)
        self.n_cell = n_r * (self.n_sec + 1)  # +1 column for unseen sectors
        sec_for_cell = np.where(np.isnan(self.sector_code), self.n_sec, self.sector_code).astype(int)
        self.cell = self.rating_idx * (self.n_sec + 1) + sec_for_cell

        t = market.trades
        T = market.n_days
        self.T = T
        bidx = t["bidx"].to_numpy()
        day = t["day"].to_numpy()
        y = t["spread_bps"].to_numpy()
        self.cell_sum = np.zeros((T, self.n_cell))
        self.cell_cnt = np.zeros((T, self.n_cell))
        self.rat_sum = np.zeros((T, n_r))
        self.rat_cnt = np.zeros((T, n_r))
        np.add.at(self.cell_sum, (day, self.cell[bidx]), y)
        np.add.at(self.cell_cnt, (day, self.cell[bidx]), 1)
        np.add.at(self.rat_sum, (day, self.rating_idx[bidx]), y)
        np.add.at(self.rat_cnt, (day, self.rating_idx[bidx]), 1)
        self.mkt_sum = self.cell_sum.sum(1)
        self.mkt_cnt = self.cell_cnt.sum(1)
        # Levels strictly before day d (count-weighted exponential smoothing).
        self.cell_prev = self._prev_levels(self.cell_sum, self.cell_cnt, level_gain)
        self.rat_prev = self._prev_levels(self.rat_sum, self.rat_cnt, level_gain)

        # Own trade history, per bond, sorted by day (market is sorted by day).
        order = np.lexsort((day, bidx))
        self._own_b = bidx[order]
        self._own_d = day[order]
        self._own_y = y[order]
        n_b = len(b)
        self._start = np.searchsorted(self._own_b, np.arange(n_b), "left")
        self._end = np.searchsorted(self._own_b, np.arange(n_b), "right")
        self._own_today = {(int(i), int(d)): float(v) for i, d, v in zip(bidx, day, y)}

    @staticmethod
    def _prev_levels(s: np.ndarray, c: np.ndarray, gain: float) -> np.ndarray:
        T, k = s.shape
        prev = np.full((T, k), np.nan)
        level = np.full(k, np.nan)
        for d in range(T):
            prev[d] = level
            has = c[d] > 0
            mean = np.divide(s[d], c[d], out=np.zeros(k), where=has)
            w = c[d] / (c[d] + gain)
            first = has & np.isnan(level)
            level = np.where(first, mean, level)
            upd = has & ~first
            level = np.where(upd, level + w * (mean - level), level)
        return prev

    def build(self, bond_idx: np.ndarray, day: np.ndarray) -> pd.DataFrame:
        bond_idx = np.asarray(bond_idx, dtype=int)
        day = np.asarray(day, dtype=int)
        if np.any(day < 0) or np.any(day >= self.T):
            raise ValueError("query day outside market data range")
        b = self.m.bonds
        n = bond_idx.size
        r = self.rating_idx[bond_idx]
        c = self.cell[bond_idx]

        own_today = np.array([self._own_today.get((int(i), int(d)), np.nan) for i, d in zip(bond_idx, day)])
        has_own = np.isfinite(own_today)
        own_y0 = np.where(has_own, own_today, 0.0)
        own_n0 = has_own.astype(float)

        def loo(sum_, cnt_):
            s = sum_ - own_y0
            k = cnt_ - own_n0
            return np.divide(s, k, out=np.full(n, np.nan), where=k > 0), k

        cell_loo, cell_n = loo(self.cell_sum[day, c], self.cell_cnt[day, c])
        rat_loo, rat_n = loo(self.rat_sum[day, r], self.rat_cnt[day, r])
        mkt_loo, _ = loo(self.mkt_sum[day], self.mkt_cnt[day])
        rat_prev = self.rat_prev[day, r]

        # own history strictly before `day`
        last_y = np.full(n, np.nan)
        last_d = np.full(n, np.nan)
        mean3 = np.full(n, np.nan)
        cnt60 = np.zeros(n)
        for k in range(n):
            i, d = bond_idx[k], day[k]
            s, e = self._start[i], self._end[i]
            days_i = self._own_d[s:e]
            j = np.searchsorted(days_i, d, "left")  # number of prints before d
            if j > 0:
                last_y[k] = self._own_y[s + j - 1]
                last_d[k] = days_i[j - 1]
                mean3[k] = self._own_y[s + max(0, j - 3) : s + j].mean()
                cnt60[k] = j - np.searchsorted(days_i, d - LIQ_WINDOW, "left")
        has_hist = np.isfinite(last_d)
        rat_prev_at_last = np.full(n, np.nan)
        rat_prev_at_last[has_hist] = self.rat_prev[last_d[has_hist].astype(int), r[has_hist]]
        drift = np.nan_to_num(rat_prev - rat_prev_at_last, nan=0.0)

        ttm = b["maturity_years"].to_numpy()[bond_idx] - day / DAYS_PER_YEAR
        if np.any(ttm <= 0):
            raise ValueError("query on or after bond maturity")
        X = pd.DataFrame(
            {
                "rating_idx": r.astype(float),
                "sector_code": self.sector_code[bond_idx],
                "ttm": ttm,
                "coupon": b["coupon"].to_numpy()[bond_idx],
                "freq": b["freq"].to_numpy()[bond_idx].astype(float),
                "log_size": np.log(b["issue_size_cr"].to_numpy()[bond_idx]),
                "own_last_spread": last_y,
                "own_days_since": day - last_d,
                "own_mean3": mean3,
                "own_count60": cnt60,
                "own_carry": last_y + drift,
                "cell_today_loo": cell_loo,
                "cell_today_n": cell_n,
                "rating_today_loo": rat_loo,
                "rating_today_n": rat_n,
                "mkt_today_loo": mkt_loo,
                "cell_prev_level": self.cell_prev[day, c],
                "rating_prev_level": rat_prev,
                "rating_today_move": rat_loo - rat_prev,
            }
        )
        return X[FEATURES]

    def build_termsheet(self, ts, day: int) -> pd.DataFrame:
        """Features for a bond with no trading history (new issue / never-printed bond)."""
        ts.validate(day)
        if not 0 <= day < self.T:
            raise ValueError("query day outside market data range")
        r = RATINGS.index(ts.rating)
        sec = self.sector_vocab.index(ts.sector) if ts.sector in self.sector_vocab else None
        c = r * (self.n_sec + 1) + (self.n_sec if sec is None else sec)
        nan = np.nan

        def mean(s, k):
            return s / k if k > 0 else nan

        rat_today = mean(self.rat_sum[day, r], self.rat_cnt[day, r])
        row = {
            "rating_idx": float(r),
            "sector_code": nan if sec is None else float(sec),
            "ttm": ts.maturity_years - day / DAYS_PER_YEAR,
            "coupon": float(ts.coupon),
            "freq": float(ts.freq),
            "log_size": float(np.log(ts.issue_size_cr)),
            "own_last_spread": nan,
            "own_days_since": nan,
            "own_mean3": nan,
            "own_count60": 0.0,
            "own_carry": nan,
            "cell_today_loo": mean(self.cell_sum[day, c], self.cell_cnt[day, c]),
            "cell_today_n": self.cell_cnt[day, c],
            "rating_today_loo": rat_today,
            "rating_today_n": self.rat_cnt[day, r],
            "mkt_today_loo": mean(self.mkt_sum[day], self.mkt_cnt[day]),
            "cell_prev_level": self.cell_prev[day, c],
            "rating_prev_level": self.rat_prev[day, r],
            "rating_today_move": rat_today - self.rat_prev[day, r],
        }
        return pd.DataFrame([row])[FEATURES]
