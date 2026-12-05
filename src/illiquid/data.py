"""Market data schema, loading, validation and spread derivation.

CSV schema (one directory):
  bonds.csv       bond_id, sector, rating, coupon, freq, maturity_years, issue_size_cr
  trades.csv      day, bond_id, price, size_cr  [optional: fair_price, fair_spread_bps]
  govt_curve.csv  day, tenor, zero_rate
`day` is an integer business-day index from the dataset origin. `fair_*` columns are
ground truth that only a simulator can provide; they are used for diagnostics only and
never enter features, training or calibration.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .bonds import DAYS_PER_YEAR, RATING_TO_IDX, VALID_FREQS, spread_from_clean_price
from .curve import fit_daily_curves

log = logging.getLogger(__name__)

BOND_COLS = ["bond_id", "sector", "rating", "coupon", "freq", "maturity_years", "issue_size_cr"]
TRADE_COLS = ["day", "bond_id", "price", "size_cr"]
CURVE_COLS = ["day", "tenor", "zero_rate"]
TRUTH_COLS = ["fair_price", "fair_spread_bps"]


@dataclass
class Market:
    bonds: pd.DataFrame  # indexed 0..n-1 via column `bidx`
    trades: pd.DataFrame  # one row per (bond, day); has spread_bps observed vs fitted curve
    curve_betas: np.ndarray  # (n_days, 3) fitted Nelson-Siegel betas
    n_days: int
    report: dict = field(default_factory=dict)  # data-quality counters

    @property
    def has_truth(self) -> bool:
        return all(c in self.trades.columns for c in TRUTH_COLS)


def _require(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing columns {missing}")


def validate_bonds(bonds: pd.DataFrame) -> pd.DataFrame:
    _require(bonds, BOND_COLS, "bonds")
    bonds = bonds.copy()
    bonds["bond_id"] = bonds["bond_id"].astype(str)
    if bonds["bond_id"].duplicated().any():
        raise ValueError("duplicate bond_id in bonds table")
    bad_rating = ~bonds["rating"].isin(list(RATING_TO_IDX))
    if bad_rating.any():
        raise ValueError(f"unknown ratings: {sorted(bonds.loc[bad_rating, 'rating'].unique())}")
    bad_freq = ~bonds["freq"].isin(VALID_FREQS)
    if bad_freq.any():
        raise ValueError(f"invalid coupon frequencies: {sorted(bonds.loc[bad_freq, 'freq'].unique())}")
    for col, lo, hi in [("coupon", 0, 30), ("maturity_years", 1e-6, 100), ("issue_size_cr", 1e-6, 1e7)]:
        v = pd.to_numeric(bonds[col], errors="coerce")
        if (~np.isfinite(v) | (v < lo) | (v > hi)).any():
            raise ValueError(f"bonds.{col} has missing or out-of-range values")
        bonds[col] = v.astype(float)
    bonds["freq"] = bonds["freq"].astype(int)
    bonds["sector"] = bonds["sector"].astype(str)
    bonds["rating_idx"] = bonds["rating"].map(RATING_TO_IDX).astype(int)
    bonds = bonds.reset_index(drop=True)
    bonds["bidx"] = np.arange(len(bonds))
    return bonds


def build_market(bonds: pd.DataFrame, trades: pd.DataFrame, curve_obs: pd.DataFrame) -> Market:
    """Validate raw tables, fit daily curves, clean trades and derive observed spreads."""
    bonds = validate_bonds(bonds)
    _require(trades, TRADE_COLS, "trades")
    _require(curve_obs, CURVE_COLS, "govt_curve")
    report: dict[str, int] = {"raw_trades": int(len(trades))}

    trades = trades.copy()
    trades["bond_id"] = trades["bond_id"].astype(str)
    trades["day"] = pd.to_numeric(trades["day"], errors="coerce")
    trades["price"] = pd.to_numeric(trades["price"], errors="coerce")
    trades["size_cr"] = pd.to_numeric(trades["size_cr"], errors="coerce").fillna(1.0)

    ok = trades["day"].notna() & (trades["day"] >= 0) & np.isfinite(trades["price"]) & (trades["price"] > 0)
    report["dropped_bad_rows"] = int((~ok).sum())
    trades = trades[ok]
    known = trades["bond_id"].isin(bonds["bond_id"])
    report["dropped_unknown_bond"] = int((~known).sum())
    trades = trades[known].copy()
    trades["day"] = trades["day"].astype(int)

    n_days = int(max(trades["day"].max() if len(trades) else 0, curve_obs["day"].max())) + 1
    betas = fit_daily_curves(curve_obs, n_days)

    # Multiple prints for the same bond on one day -> size-weighted VWAP (one row per bond-day).
    before = len(trades)
    trades["pxsz"] = trades["price"] * trades["size_cr"]
    extra = [c for c in TRUTH_COLS if c in trades.columns]
    g = trades.groupby(["bond_id", "day"], sort=False)
    out = g.agg(pxsz=("pxsz", "sum"), size_cr=("size_cr", "sum"), **{c: (c, "mean") for c in extra}).reset_index()
    out["price"] = out["pxsz"] / out["size_cr"]
    trades = out.drop(columns="pxsz")
    report["aggregated_duplicate_prints"] = int(before - len(trades))

    trades = trades.merge(bonds[["bond_id", "bidx", "coupon", "freq", "maturity_years"]], on="bond_id")
    trades["ttm"] = trades["maturity_years"] - trades["day"] / DAYS_PER_YEAR
    alive = trades["ttm"] > 1e-6
    report["dropped_post_maturity"] = int((~alive).sum())
    trades = trades[alive].copy()

    trades["spread_bps"] = spread_from_clean_price(
        betas[trades["day"].to_numpy()],
        trades["coupon"].to_numpy(),
        trades["freq"].to_numpy(),
        trades["ttm"].to_numpy(),
        trades["price"].to_numpy(),
    )
    finite = np.isfinite(trades["spread_bps"])
    report["dropped_unpriceable"] = int((~finite).sum())
    trades = trades[finite]
    trades = trades.drop(columns=["coupon", "freq", "maturity_years"])
    trades = trades.sort_values(["day", "bidx"], kind="mergesort").reset_index(drop=True)
    report["clean_trades"] = int(len(trades))
    for k, v in report.items():
        if k.startswith("dropped") and v:
            log.warning("data quality: %s = %d", k, v)
    return Market(bonds=bonds, trades=trades, curve_betas=betas, n_days=n_days, report=report)


def load_market(directory: str | Path) -> Market:
    d = Path(directory)
    return build_market(
        pd.read_csv(d / "bonds.csv"),
        pd.read_csv(d / "trades.csv"),
        pd.read_csv(d / "govt_curve.csv"),
    )
