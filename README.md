# Illiquid Bond Valuation with Calibrated Uncertainty

**Yubi Engineering Campus Challenge, Problem 2: Illiquid Asset Valuation & Uncertainty Calibration**

The engine marks fixed-income instruments that rarely trade. Each mark has a point price and nested
50/80/90/95% price intervals. Those intervals have a finite-sample, distribution-free coverage
guarantee and stay calibrated through a credit-stress regime change.

## One command

```bash
make run          # docker build (pinned) + full pipeline on the sample market, about 1–2 minutes end to end
```

Writes `artifacts/report.md`, `report.json`, `calibration.png`, `coverage_over_time.png`,
`sample_valuations.csv`, `model.pkl` and the sample market CSVs in `artifacts/data/`.

```bash
make test         # 35 tests in the same container (unit, property-based, statistical, leakage, adversarial)
```

Without Docker: `pip install --no-deps -r requirements.lock && make local && make local-test`.

## Execution flow

```
bonds.csv  trades.csv  govt_curve.csv          (or the built-in simulator)
     │          │            │
     │          │            └─► daily Nelson–Siegel fit (closed-form OLS, fixed λ)      curve.py
     │          └─► clean / dedupe (VWAP per bond-day) / drop unpriceable                 data.py
     │               └─► observed spread = invert clean price on fitted curve (bisection)  bonds.py
     └──────────────► point-in-time features (no look-ahead, leave-one-out same day)       features.py
                       └─► anchor = best market-implied level (own carry → cell → rating)
                           └─► 9 quantile GBMs on (spread − anchor), sorted per row       model.py
                               └─► Mondrian CQR per liquidity bucket (calibration split)  conformal.py
                                   └─► ACI: online α_t updates as prints arrive
                                       └─► nested intervals ⊇ point → price intervals     valuer.py
                                           └─► metrics vs 4 baselines, plots, benchmark   pipeline.py, report.py
```

Splits are chronological: days 20–149 train, 150–188 calibrate, 189–259 test. A credit-stress regime
starts on day 215, inside the test window. About 10% of bonds (CRC32 of the id) never appear in
training or calibration, so they test the engine on bonds it has not seen.

## CLI

```bash
PYTHONPATH=src python -m illiquid run [--data DIR] [--seed N] [--liquidity-shift -0.8] [--out artifacts]
PYTHONPATH=src python -m illiquid value --bond-id INE00012 --day 250            # mark an existing bond
PYTHONPATH=src python -m illiquid value-new --termsheet examples/new_issue.json --day 250   # never traded
PYTHONPATH=src python -m illiquid simulate --out my_market --seed 99
```

`value` returns JSON with the point (clean price and spread), intervals at four levels in both price and
spread, the liquidity bucket, spread duration, and flags (`no_own_history`, `unseen_sector`).

## Bring your own data

`--data DIR` reads three CSVs (`day` = integer business-day index):

| file | columns |
|---|---|
| `bonds.csv` | bond_id, sector, rating (AAA…BBB), coupon (% p.a.), freq (1/2/4), maturity_years, issue_size_cr |
| `trades.csv` | day, bond_id, price (clean, per 100), size_cr; optional `fair_price`, `fair_spread_bps` (diagnostics only) |
| `govt_curve.csv` | day, tenor, zero_rate |

Unknown bonds, non-positive or NaN prices, prints after maturity and unpriceable prices are dropped
and counted in `report.json → data`. Duplicate prints become a size-weighted VWAP. A missing curve day
carries the previous curve forward. Unknown ratings or missing columns stop the run with a clear error.

## Results (seed 7, `make run`)

| Method | MAE (bps) | 90% cov. | 90% width | Winkler-90 |
|---|---:|---:|---:|---:|
| Last trade carried forward + conformal | 35.5 | 0.731 | 71 | 417 |
| Matrix pricing + conformal | 40.1 | 0.850 | 146 | 293 |
| Quantile GBM (uncalibrated) | 25.0 | 0.662 | 52 | 211 |
| + Mondrian CQR (static) | 25.0 | 0.747 | 65 | 186 |
| **+ ACI (production)** | **25.0** | **0.897** | 106 | **143** |

The production model's coverage at 50/80/90/95% is 0.494/0.794/0.897/0.946. Across five independent
market seeds the mean is 0.494/0.795/0.896/0.947, with a standard deviation of 0.001 at the 90% level.
Full tables, per-bucket and per-regime coverage are in `artifacts/report.md`.

![calibration](docs/calibration.png)

![coverage over time](docs/coverage_over_time.png)

## Layout

```
src/illiquid/  bonds.py curve.py data.py simulate.py features.py model.py conformal.py valuer.py pipeline.py report.py cli.py
tests/         test_bonds.py test_conformal.py test_leakage.py test_pipeline.py
examples/      new_issue.json
docs/          plots from the reference run
```
