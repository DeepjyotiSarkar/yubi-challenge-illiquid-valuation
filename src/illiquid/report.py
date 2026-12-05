"""Human-readable report: markdown tables + calibration and coverage-over-time plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .model import LEVELS  # noqa: E402

PRETTY = {
    "last_trade": "Last trade carried forward + conformal",
    "matrix": "Matrix pricing (rating x sector) + conformal",
    "gbm_raw_quantiles": "Quantile GBM, uncalibrated",
    "gbm_cqr_static": "Quantile GBM + Mondrian CQR (static)",
    "gbm_cqr_adaptive": "Quantile GBM + Mondrian CQR + ACI (production)",
}


def _plot_calibration(result, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.plot([0, 1], [0, 1], color="#999", lw=1, ls="--", label="perfect calibration")
    for name, res in result["methods"].items():
        cov = [res["intervals"][f"{int(round(lv * 100))}"]["coverage"] for lv in LEVELS]
        ax.plot(LEVELS, cov, marker="o", lw=1.6, label=PRETTY.get(name, name))
    ax.set_xlim(0.45, 1.0)
    ax.set_ylim(0.3, 1.0)
    ax.set_xlabel("Nominal coverage")
    ax.set_ylabel("Empirical coverage (test)")
    ax.set_title("Interval calibration on out-of-time test set")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "calibration.png", dpi=130)
    plt.close(fig)


def _plot_rolling(intervals, y, day, cfg, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    days = np.unique(day)
    for name in ["gbm_cqr_static", "gbm_cqr_adaptive", "gbm_raw_quantiles"]:
        _, lo, hi = intervals[name]
        cov = (y >= lo[:, 2]) & (y <= hi[:, 2])
        daily = np.array([cov[day == d].mean() for d in days])
        k = 5
        roll = np.convolve(daily, np.ones(k) / k, mode="valid")
        ax.plot(days[k - 1 :], roll, lw=1.6, label=PRETTY[name])
    ax.axhline(0.9, color="#999", ls="--", lw=1)
    if not cfg.data_dir:
        ax.axvline(cfg.sim.stress_start, color="#c0392b", lw=1)
        ax.text(cfg.sim.stress_start + 0.5, 0.965, "credit-stress regime starts", color="#c0392b", fontsize=8)
    ax.set_ylim(0.3, 1.0)
    ax.set_xlabel("Business day")
    ax.set_ylabel("90% interval coverage (5-day rolling)")
    ax.legend(fontsize=7, loc="lower left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "coverage_over_time.png", dpi=130)
    plt.close(fig)


def write_report(result, intervals, y, day, bucket, regime, cfg, out: Path) -> None:
    _plot_calibration(result, out)
    _plot_rolling(intervals, y, day, cfg, out)
    d = result["data"]
    lines = [
        "# Run report",
        "",
        f"Source: `{result['source']}` | bonds {d['n_bonds']} | days {d['n_days']} | "
        f"train/cal/test prints {d['n_train']}/{d['n_cal']}/{d['n_test']} | "
        f"unseen-bond test prints {d['n_test_unseen_bonds']}",
        "",
        "## Point accuracy and 90% intervals (test set, out-of-time)",
        "",
        "| Method | MAE spread (bps) | MAE price | 90% coverage | 90% mean width (bps) | Winkler-90 (bps) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, r in result["methods"].items():
        i90 = r["intervals"]["90"]
        lines.append(
            f"| {PRETTY.get(name, name)} | {r['mae_spread_bps']:.2f} | {r['mae_price']:.3f} | "
            f"{i90['coverage']:.3f} | {i90['mean_width_bps']:.1f} | {i90['winkler_bps']:.1f} |"
        )
    lines += ["", "## Coverage at every level", "", "| Method | " + " | ".join(f"{int(lv*100)}%" for lv in LEVELS) + " |"]
    lines.append("|---|" + "---:|" * len(LEVELS))
    for name, r in result["methods"].items():
        cells = [f"{r['intervals'][str(int(round(lv * 100)))]['coverage']:.3f}" for lv in LEVELS]
        lines.append(f"| {PRETTY.get(name, name)} | " + " | ".join(cells) + " |")
    lines += ["", "## 90% coverage by liquidity bucket and regime", ""]
    lines.append("| Method | illiquid | medium | liquid | " + " | ".join(sorted(np.unique(regime))) + " | unseen bonds |")
    lines.append("|---|" + "---:|" * (4 + len(np.unique(regime))))
    for name, r in result["methods"].items():
        lq = r["coverage_90_by_liquidity"]
        cells = [f"{lq[b]['coverage']:.3f}" if b in lq else "-" for b in ["illiquid", "medium", "liquid"]]
        cells += [f"{r['coverage_90_by_regime'][g]['coverage']:.3f}" for g in sorted(r["coverage_90_by_regime"])]
        u = r["coverage_90_unseen_bonds"]
        cells.append(f"{u:.3f}" if u is not None else "-")
        lines.append(f"| {PRETTY.get(name, name)} | " + " | ".join(cells) + " |")
    b = result["benchmark"]
    lines += [
        "",
        "## Serving benchmark",
        "",
        f"- Batch: {b['batch_rows']} valuations in {b['batch_seconds']:.2f}s -> {b['batch_valuations_per_s']:.0f}/s",
        f"- Single valuation latency: p50 {b['single_latency_ms_p50']:.1f} ms, p95 {b['single_latency_ms_p95']:.1f} ms, "
        f"p99 {b['single_latency_ms_p99']:.1f} ms",
        f"- Environment: Python {result['environment']['python']}, {result['environment']['cpu_count']} CPUs, "
        f"{result['environment']['platform']}",
        f"- Stage timings (s): " + ", ".join(f"{k}={v:.2f}" for k, v in result["timings"].items()),
        "",
        "![calibration](calibration.png)",
        "",
        "![coverage over time](coverage_over_time.png)",
        "",
    ]
    (out / "report.md").write_text("\n".join(lines))
