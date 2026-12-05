"""Command line interface.

  python -m illiquid run       [--data DIR] [--seed N] [--out DIR]   full pipeline + report
  python -m illiquid simulate --out DIR [--seed N]                  write sample CSVs
  python -m illiquid value    --bond-id ID --day D [--artifacts DIR]  mark an existing bond
  python -m illiquid value-new --termsheet FILE.json --day D         mark a never-traded bond
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

import pandas as pd

from .bonds import TermSheet


def _print_valuation(df: pd.DataFrame) -> None:
    rec = df.iloc[0].to_dict()
    out = {
        "bond_id": rec["bond_id"],
        "day": int(rec["day"]),
        "liquidity_bucket": rec["liquidity"],
        "point": {"clean_price": round(rec["point_price"], 4), "spread_bps": round(rec["point_spread_bps"], 2)},
        "intervals": {
            lv: {
                "clean_price": [round(rec[f"price_lo_{lv}"], 4), round(rec[f"price_hi_{lv}"], 4)],
                "spread_bps": [round(rec[f"spread_lo_{lv}"], 2), round(rec[f"spread_hi_{lv}"], 2)],
            }
            for lv in ["50", "80", "90", "95"]
        },
        "spread_duration_years": round(rec["spread_duration"], 3),
        "flags": {"no_own_history": bool(rec["no_own_history"]), "unseen_sector": bool(rec["unseen_sector"])},
    }
    print(json.dumps(out, indent=2))


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(prog="illiquid")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="train, calibrate, evaluate and write the report")
    r.add_argument("--data", default=None, help="directory with bonds.csv/trades.csv/govt_curve.csv")
    r.add_argument("--seed", type=int, default=7, help="simulator seed (ignored with --data)")
    r.add_argument("--liquidity-shift", type=float, default=0.0, help="simulator: <0 makes the market less liquid")
    r.add_argument("--out", default="artifacts")

    s = sub.add_parser("simulate", help="write a synthetic market in the CSV schema")
    s.add_argument("--out", required=True)
    s.add_argument("--seed", type=int, default=7)

    v = sub.add_parser("value", help="value an existing bond with the trained artifacts")
    v.add_argument("--bond-id", required=True)
    v.add_argument("--day", type=int, required=True)
    v.add_argument("--artifacts", default="artifacts")

    n = sub.add_parser("value-new", help="value a never-traded bond from a JSON term sheet")
    n.add_argument("--termsheet", required=True)
    n.add_argument("--day", type=int, required=True)
    n.add_argument("--artifacts", default="artifacts")

    a = ap.parse_args(argv)
    if a.cmd == "run":
        from .pipeline import RunConfig, run
        from .simulate import SimConfig

        cfg = RunConfig(data_dir=a.data, sim=SimConfig(seed=a.seed, liquidity_shift=a.liquidity_shift), out_dir=a.out)
        res = run(cfg)
        p = res["methods"]["gbm_cqr_adaptive"]
        print(
            f"\nProduction model: MAE {p['mae_spread_bps']:.1f} bps | coverage 50/80/90/95 = "
            + "/".join(f"{p['intervals'][k]['coverage']:.3f}" for k in ["50", "80", "90", "95"])
            + f" | total {res['timings']['total_s']:.1f}s | report: {a.out}/report.md"
        )
    elif a.cmd == "simulate":
        from .simulate import SimConfig, write_sample

        print(write_sample(a.out, SimConfig(seed=a.seed)))
    elif a.cmd == "value":
        from .pipeline import load_valuer

        _print_valuation(load_valuer(a.artifacts).value([a.bond_id], a.day))
    elif a.cmd == "value-new":
        from .pipeline import load_valuer

        with open(a.termsheet) as f:
            ts = TermSheet(**json.load(f))
        _print_valuation(load_valuer(a.artifacts).value_termsheet(ts, a.day))
    return 0


if __name__ == "__main__":
    sys.exit(main())
