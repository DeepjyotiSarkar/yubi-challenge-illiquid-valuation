"""End-to-end invariants, determinism, out-of-sample worlds and adversarial inputs."""

import numpy as np
import pandas as pd
import pytest

from illiquid.bonds import TermSheet
from illiquid.data import build_market
from illiquid.model import LEVELS
from illiquid.pipeline import run
from illiquid.simulate import SimConfig, simulate

from conftest import SMALL_SIM, small_cfg

PCTS = [str(int(lv * 100)) for lv in LEVELS]


def test_output_invariants_on_every_valuation(small_run):
    out = small_run["_objects"]["batch"]
    assert len(out) > 0
    p = out["point_price"].to_numpy()
    assert np.all(np.isfinite(p)) and np.all(p > 0)
    prev_lo, prev_hi = p, p
    for k in PCTS:  # ascending coverage
        lo, hi = out[f"price_lo_{k}"].to_numpy(), out[f"price_hi_{k}"].to_numpy()
        slo, shi = out[f"spread_lo_{k}"].to_numpy(), out[f"spread_hi_{k}"].to_numpy()
        assert np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)) and np.all(lo >= 0)
        assert np.all(lo <= prev_lo + 1e-9) and np.all(hi >= prev_hi - 1e-9)  # nested, contain point
        assert np.all(slo <= out["point_spread_bps"] + 1e-9) and np.all(shi >= out["point_spread_bps"] - 1e-9)
        prev_lo, prev_hi = lo, hi


def test_price_and_spread_coverage_agree(small_run):
    """Monotone spread->price map: coverage is identical in either space."""
    for res in small_run["methods"].values():
        assert abs(res["price_coverage_90"] - res["intervals"]["90"]["coverage"]) <= 2 / small_run["data"]["n_test"]


def test_production_model_calibrated_and_beats_baselines(small_run):
    prod = small_run["methods"]["gbm_cqr_adaptive"]
    n = small_run["data"]["n_test"]
    for k, lv in zip(PCTS, LEVELS):
        tol = 4 * np.sqrt(lv * (1 - lv) / n) + 0.01  # 4 binomial SEs + regime-shift allowance
        assert abs(prod["intervals"][k]["coverage"] - lv) < tol, (k, n, prod["intervals"][k])
    assert prod["mae_spread_bps"] < small_run["methods"]["last_trade"]["mae_spread_bps"]
    assert prod["mae_spread_bps"] < small_run["methods"]["matrix"]["mae_spread_bps"]
    calm = small_run["methods"]["gbm_cqr_static"]["coverage_90_by_regime"]["calm"]["coverage"]
    assert calm > 0.85  # exchangeable period: static guarantee holds


def test_determinism_same_seed_same_numbers():
    a = run(small_cfg())
    b = run(small_cfg())
    assert a["methods"] == b["methods"]


@pytest.mark.parametrize("seed,shift", [(101, 0.0), (202, -0.8)])
def test_out_of_sample_worlds(seed, shift):
    """Unseen market realisations, including a much less liquid one."""
    sim = SimConfig(seed=seed, n_bonds=400, n_days=180, stress_start=150, liquidity_shift=shift)
    res = run(small_cfg(sim=sim))
    cov = res["methods"]["gbm_cqr_adaptive"]["intervals"]["90"]["coverage"]
    assert 0.83 <= cov <= 0.97, cov


def test_dirty_data_is_cleaned_and_reported(raw_tables):
    bonds, trades, curve = (x.copy() for x in raw_tables)
    junk = pd.DataFrame(
        {
            "day": [10, 10, 11, 12, 13],
            "bond_id": ["NOPE", trades.bond_id[0], trades.bond_id[0], trades.bond_id[1], trades.bond_id[2]],
            "price": [100.0, -5.0, np.nan, 1e9, 99.0],
            "size_cr": [1.0, 1.0, 1.0, 1.0, 1.0],
        }
    )
    dup = trades.iloc[[50]].copy()
    dup["price"] += 0.5  # second print, same bond, same day
    trades = pd.concat([trades, junk, dup], ignore_index=True)
    curve = curve[curve["day"] != 40]  # a missing curve day
    m = build_market(bonds, trades, curve)
    r = m.report
    assert r["dropped_unknown_bond"] == 1
    assert r["dropped_bad_rows"] == 2
    assert r["dropped_unpriceable"] == 1
    assert r["aggregated_duplicate_prints"] >= 1
    assert not m.trades.duplicated(["bidx", "day"]).any()
    np.testing.assert_array_equal(m.curve_betas[40], m.curve_betas[39])  # carried forward


def test_bad_reference_data_rejected(raw_tables):
    bonds, trades, curve = (x.copy() for x in raw_tables)
    bonds.loc[0, "rating"] = "D"
    with pytest.raises(ValueError, match="unknown ratings"):
        build_market(bonds, trades, curve)
    with pytest.raises(ValueError, match="missing columns"):
        build_market(raw_tables[0].drop(columns="coupon"), trades, curve)


def test_new_issue_and_unseen_sector(small_run):
    v = small_run["_objects"]["valuer"]
    day = SMALL_SIM.n_days - 5
    ts = TermSheet("NEW1", "Aviation", "A", 9.5, 2, 8.0, 150.0)  # sector never seen
    out = v.value_termsheet(ts, day).iloc[0]
    assert out["unseen_sector"] and out["no_own_history"] and out["liquidity"] == "illiquid"
    assert np.isfinite(out["price_lo_95"]) and out["price_lo_95"] <= out["point_price"] <= out["price_hi_95"]
    with pytest.raises(ValueError):
        v.value_termsheet(TermSheet("BAD", "NBFC", "A", 9.5, 3, 8.0, 150.0), day)


def test_bad_queries_rejected(small_run):
    v = small_run["_objects"]["valuer"]
    with pytest.raises(KeyError):
        v.value(["DOES-NOT-EXIST"], 10)
    with pytest.raises(ValueError):
        v.value([v.market.bonds.bond_id[0]], 10_000)
