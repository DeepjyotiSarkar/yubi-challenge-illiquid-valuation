"""End-to-end run: data -> train -> calibrate -> walk-forward test -> metrics -> report."""

from __future__ import annotations

import json
import logging
import os
import pickle
import platform
import time
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .conformal import AdaptiveCQR, MondrianCQR, conformal_quantile
from .data import Market, build_market, load_market
from .features import LIQ_BUCKETS, FeatureBuilder, liquidity_bucket
from .model import LEVELS, MEDIAN_COL, GBMParams, QuantileEnsemble, level_cols, pinball_loss
from .simulate import SimConfig, simulate, write_sample
from .valuer import Valuer, spreads_to_prices

log = logging.getLogger(__name__)


@dataclass
class RunConfig:
    data_dir: str | None = None  # None -> simulate with `sim`
    sim: SimConfig = field(default_factory=SimConfig)
    train_frac: float = 0.58
    cal_frac: float = 0.15
    warmup_days: int = 20
    holdout_bond_pct: int = 10  # % of bonds never seen in train/calibration
    gbm: GBMParams = field(default_factory=GBMParams)
    aci_gamma: float = 0.01
    aci_window: int = 300  # chosen on dev seed 11, never on the reported seed
    out_dir: str = "artifacts"
    write_artifacts: bool = True
    n_latency_samples: int = 200


def holdout_mask(bond_ids, pct: int) -> np.ndarray:
    """Deterministic, data-independent bond holdout (CRC32 of the id)."""
    return np.array([zlib.crc32(str(b).encode()) % 100 < pct for b in bond_ids])


def interval_metrics(y, lo, hi, levels=LEVELS) -> dict:
    out = {}
    for j, lv in enumerate(levels):
        a = 1 - lv
        l, h = lo[:, j], hi[:, j]
        cov = (y >= l) & (y <= h)
        width = h - l
        winkler = width + 2 / a * np.maximum(l - y, 0) + 2 / a * np.maximum(y - h, 0)
        out[f"{int(round(lv * 100))}"] = {
            "coverage": float(cov.mean()),
            "mean_width_bps": float(np.mean(width)),
            "median_width_bps": float(np.median(width)),
            "winkler_bps": float(np.mean(winkler)),
        }
    return out


def _abs_residual_intervals(point_cal, y_cal, point_test):
    """Symmetric split-conformal intervals around a point estimate (baseline UQ)."""
    r = np.abs(y_cal - point_cal)
    qh = np.array([conformal_quantile(r, 1 - lv) for lv in LEVELS])
    lo = point_test[:, None] - qh[None, :]
    hi = point_test[:, None] + qh[None, :]
    return lo, hi


def _baseline_points(X: pd.DataFrame, fallback: float) -> dict[str, np.ndarray]:
    stale = X["own_last_spread"].to_numpy().copy()
    for col in ["rating_prev_level", "rating_today_loo"]:
        stale = np.where(np.isnan(stale), X[col].to_numpy(), stale)
    stale = np.where(np.isnan(stale), fallback, stale)
    matrix = X["cell_today_loo"].to_numpy().copy()
    for col in ["rating_today_loo", "cell_prev_level", "rating_prev_level"]:
        matrix = np.where(np.isnan(matrix), X[col].to_numpy(), matrix)
    matrix = np.where(np.isnan(matrix), fallback, matrix)
    return {"last_trade": stale, "matrix": matrix}


def _run_aci(Q, y, bucket, day, cal_Q, cal_y, cal_bucket, gamma, window):
    aci = AdaptiveCQR(gamma=gamma, window=window).fit(cal_Q, cal_y, cal_bucket)
    lo = np.empty((len(y), len(LEVELS)))
    hi = np.empty_like(lo)
    for d in np.unique(day):  # walk forward one business day at a time
        m = day == d
        l, h = aci.predict(Q[m], bucket[m])
        lo[m], hi[m] = l, h
        aci.update(Q[m], y[m], bucket[m], l, h)  # outcomes revealed after the marks
    return lo, hi, aci


def load_or_simulate(cfg: RunConfig) -> tuple[Market, str]:
    if cfg.data_dir:
        return load_market(cfg.data_dir), f"csv:{cfg.data_dir}"
    bonds, trades, curve = simulate(cfg.sim)
    return build_market(bonds, trades, curve), f"simulated(seed={cfg.sim.seed})"


def run(cfg: RunConfig, keep_objects: bool = False) -> dict:
    t0 = time.perf_counter()
    timings = {}
    market, source = load_or_simulate(cfg)
    if cfg.write_artifacts and not cfg.data_dir:
        write_sample(Path(cfg.out_dir) / "data", cfg.sim)
    timings["data_s"] = time.perf_counter() - t0

    T = market.n_days
    train_end = int(T * cfg.train_frac)
    cal_end = int(T * (cfg.train_frac + cfg.cal_frac))
    tr = market.trades
    hold = holdout_mask(market.bonds["bond_id"], cfg.holdout_bond_pct)
    is_hold = hold[tr["bidx"].to_numpy()]
    day = tr["day"].to_numpy()
    m_train = (day >= cfg.warmup_days) & (day < train_end) & ~is_hold
    m_cal = (day >= train_end) & (day < cal_end) & ~is_hold
    m_test = day >= cal_end
    if m_train.sum() < 200 or m_cal.sum() < 50 or m_test.sum() < 50:
        raise ValueError(f"not enough data: train={m_train.sum()} cal={m_cal.sum()} test={m_test.sum()}")

    t = time.perf_counter()
    fb = FeatureBuilder(market)
    X_all = fb.build(tr["bidx"].to_numpy(), day)
    y_all = tr["spread_bps"].to_numpy()
    timings["features_s"] = time.perf_counter() - t

    t = time.perf_counter()
    model = QuantileEnsemble(cfg.gbm).fit(X_all[m_train], y_all[m_train])
    timings["train_s"] = time.perf_counter() - t

    Xc, yc = X_all[m_cal], y_all[m_cal]
    Xt, yt = X_all[m_test], y_all[m_test]
    Qc, Qt = model.predict(Xc), model.predict(Xt)
    bc = liquidity_bucket(Xc["own_count60"].to_numpy())
    bt = liquidity_bucket(Xt["own_count60"].to_numpy())
    dt = day[m_test]

    # --- methods -------------------------------------------------------------------
    intervals: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    fallback = float(np.median(y_all[m_train]))
    base_c = _baseline_points(Xc, fallback)
    base_t = _baseline_points(Xt, fallback)
    for name in ["last_trade", "matrix"]:
        lo, hi = _abs_residual_intervals(base_c[name], yc, base_t[name])
        intervals[name] = (base_t[name], lo, hi)
    raw_lo = np.column_stack([Qt[:, level_cols(lv)[0]] for lv in LEVELS])
    raw_hi = np.column_stack([Qt[:, level_cols(lv)[1]] for lv in LEVELS])
    intervals["gbm_raw_quantiles"] = (Qt[:, MEDIAN_COL], raw_lo, raw_hi)
    cqr = MondrianCQR().fit(Qc, yc, bc)
    lo, hi = cqr.predict(Qt, bt)
    intervals["gbm_cqr_static"] = (Qt[:, MEDIAN_COL], lo, hi)
    t = time.perf_counter()
    lo, hi, aci = _run_aci(Qt, yt, bt, dt, Qc, yc, bc, cfg.aci_gamma, cfg.aci_window)
    timings["aci_walkforward_s"] = time.perf_counter() - t
    intervals["gbm_cqr_adaptive"] = (Qt[:, MEDIAN_COL], lo, hi)

    # --- metrics -------------------------------------------------------------------
    test_rows = tr[m_test]
    betas = market.curve_betas[dt]
    bonds_t = market.bonds.iloc[test_rows["bidx"].to_numpy()]
    coupon, freq = bonds_t["coupon"].to_numpy(), bonds_t["freq"].to_numpy()
    ttm = test_rows["ttm"].to_numpy()
    price_obs = test_rows["price"].to_numpy()
    if cfg.data_dir:
        regime = np.where(dt < np.median(dt), "first_half", "second_half")
    else:
        regime = np.where(dt >= cfg.sim.stress_start, "stress", "calm")
    hold_t = is_hold[m_test]

    methods = {}
    for name, (pt, lo, hi) in intervals.items():
        px = spreads_to_prices(betas, coupon, freq, ttm, pt, lo, hi)
        res = {
            "mae_spread_bps": float(np.mean(np.abs(pt - yt))),
            "mae_price": float(np.mean(np.abs(px["point_price"] - price_obs))),
            "intervals": interval_metrics(yt, lo, hi),
            "price_coverage_90": float(np.mean((price_obs >= px["price_lo_90"]) & (price_obs <= px["price_hi_90"]))),
            "coverage_90_by_liquidity": {},
            "coverage_90_by_regime": {},
            "coverage_90_unseen_bonds": float(np.mean(((yt >= lo[:, 2]) & (yt <= hi[:, 2]))[hold_t]))
            if hold_t.any()
            else None,
        }
        if market.has_truth:
            res["mae_price_vs_fair"] = float(np.mean(np.abs(px["point_price"] - test_rows["fair_price"].to_numpy())))
        cov90 = (yt >= lo[:, 2]) & (yt <= hi[:, 2])
        for b, nm in enumerate(LIQ_BUCKETS):
            if (bt == b).any():
                res["coverage_90_by_liquidity"][nm] = {
                    "coverage": float(cov90[bt == b].mean()),
                    "n": int((bt == b).sum()),
                    "mean_width_bps": float(np.mean((hi[:, 2] - lo[:, 2])[bt == b])),
                }
        for rg in np.unique(regime):
            res["coverage_90_by_regime"][str(rg)] = {"coverage": float(cov90[regime == rg].mean()), "n": int((regime == rg).sum())}
        methods[name] = res
    methods["gbm_raw_quantiles"]["pinball_loss_bps"] = pinball_loss(yt, Qt)

    # --- serving benchmark (production valuer) ---------------------------------------
    valuer = Valuer(market, fb, model, aci)
    ids = test_rows["bond_id"].to_numpy()
    t = time.perf_counter()
    batch = valuer.value(ids, dt)
    batch_s = time.perf_counter() - t
    rng = np.random.default_rng(0)
    pick = rng.choice(len(ids), size=min(cfg.n_latency_samples, len(ids)), replace=False)
    lat = []
    for k in pick:
        s = time.perf_counter()
        valuer.value([ids[k]], dt[k])
        lat.append((time.perf_counter() - s) * 1e3)
    bench = {
        "batch_rows": int(len(ids)),
        "batch_seconds": batch_s,
        "batch_valuations_per_s": float(len(ids) / batch_s),
        "single_latency_ms_p50": float(np.percentile(lat, 50)),
        "single_latency_ms_p95": float(np.percentile(lat, 95)),
        "single_latency_ms_p99": float(np.percentile(lat, 99)),
    }
    timings["total_s"] = time.perf_counter() - t0

    result = {
        "version": __version__,
        "source": source,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
        "data": {
            **market.report,
            "n_bonds": int(len(market.bonds)),
            "n_days": T,
            "train_days": [cfg.warmup_days, train_end],
            "cal_days": [train_end, cal_end],
            "test_days": [cal_end, T],
            "n_train": int(m_train.sum()),
            "n_cal": int(m_cal.sum()),
            "n_test": int(m_test.sum()),
            "n_test_unseen_bonds": int(hold_t.sum()),
            "test_regimes": {str(k): int(v) for k, v in zip(*np.unique(regime, return_counts=True))},
        },
        "config": json.loads(json.dumps(asdict(cfg), default=str)),
        "methods": methods,
        "benchmark": bench,
        "timings": timings,
    }

    if cfg.write_artifacts:
        out = Path(cfg.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps(result, indent=2))
        batch.head(500).to_csv(out / "sample_valuations.csv", index=False)
        with open(out / "model.pkl", "wb") as f:
            pickle.dump(
                {"model": model, "conformal": aci, "sector_vocab": fb.sector_vocab, "data_dir": cfg.data_dir or str(out / "data")},
                f,
            )
        from .report import write_report

        write_report(result, intervals, yt, dt, bt, regime, cfg, out)
    if keep_objects:  # for tests / notebooks; never serialised
        result["_objects"] = {"valuer": valuer, "static_cqr": cqr, "intervals": intervals, "y_test": yt,
                              "day_test": dt, "bucket_test": bt, "batch": batch, "test_rows": test_rows}
    return result


def load_valuer(artifacts: str | Path) -> Valuer:
    with open(Path(artifacts) / "model.pkl", "rb") as f:
        st = pickle.load(f)
    market = load_market(st["data_dir"])
    fb = FeatureBuilder(market, sector_vocab=st["sector_vocab"])
    return Valuer(market, fb, st["model"], st["conformal"])


__all__ = ["RunConfig", "run", "load_valuer", "holdout_mask", "interval_metrics"]
