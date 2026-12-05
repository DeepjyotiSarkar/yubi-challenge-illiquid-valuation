**Submission Header:** Problem 2: Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** Deepjyoti Sarkar
**Institution & Roll Identifier:** VIT Chennai | 23BRS1396
**GitHub Repository Link:** https://github.com/DeepjyotiSarkar/yubi-challenge-illiquid-valuation
**Target Commit Hash:** `<SHA>`

## 1. Problem Definition
Mark rarely-traded bonds with a confidence statement a risk desk can trust. Target: the observable next
transaction price. Output: a point price plus nested 50/80/90/95%
intervals that stay calibrated for illiquid bonds, unseen bonds and through a regime break.

## 2. Solution Approach
1. The desk requests a mark for (bond, day), or for a never-traded term sheet.
2. It receives a clean price, spread, price and spread intervals, a liquidity bucket and flags.
3. Intervals widen automatically when the market stops resembling its history.

Trade-offs:
- **Spread, not price, is modelled.** Spreads are comparable across bonds, and the price map is strictly
  monotone, so price coverage equals spread coverage.
- **Conformal calibration, not a Bayesian model.** The guarantee is distribution-free and survives a
  misspecified base model; the cost is marginal, not conditional, coverage.
- **Simulated ground truth.** Real OTC prints are not public; the CSV interface accepts real data.

## 3. User Interface
A CLI with JSON output (`value`, `value-new`) and a report with calibration and coverage-over-time plots.

## 4. System Architecture & Technical Approach
- **Curve:** Nelson–Siegel with fixed λ, so each daily fit is closed-form OLS.
- **Spread:** s solves P_clean = Σ CF·e^{−(z(τ)+s)τ} − AI, by vectorised bisection (guaranteed, bit-reproducible).
- **Features:** point-in-time only. Other bonds' prints up to day d, own prints before d; same-day averages are leave-one-out.
- **Model:** nine HistGradientBoosting quantile regressors on (spread − anchor). The anchor is the own
  last print drifted by the rating index, else the rating×sector or rating average. Trees cannot
  extrapolate, so level shifts pass through the anchor. Missing history stays NaN and is routed by the
  trees. Crossing quantiles are sorted away.
- **Calibration:** CQR, Mondrian by liquidity bucket, plus adaptive conformal inference
  α_t ← α_t + γ(α − err_t) on a rolling score window.

## 5. Invariants, Concurrency & Edge Conditions
35 tests, including Hypothesis property tests:
- Price is strictly decreasing in spread, and price → spread round-trips to under 1e-6 bp.
- Intervals are nested and contain the point; post-processing only ever widens.
- No look-ahead: perturbing the target's own print or any future print, or deleting the future, leaves
  features bit-identical. A sensitivity test proves the check can fail.
- Mean coverage over 120 repetitions lies in [1−α, 1−α+1/(n+1)], even with a deliberately miscalibrated base model.
- Same seed gives identical metrics.
- Adversarial inputs: unknown bonds, negative or NaN prices, duplicate prints, missing curve days, bad
  ratings, matured bonds, new issues in unseen sectors, and a much less liquid market.

Requests are stateless apart from the ACI state, which one end-of-day writer updates.

## 6. Empirical Benchmarks
Simulator: 800 bonds, 260 days, about 11k prints. Test: days 189–259, 2,435 prints, stress from day 215.
Python 3.13, 2 CPUs.

MAE (bps) / 90% coverage / Winkler-90: last trade + conformal 35.5 / 0.731 / 417; matrix pricing + conformal
40.1 / 0.850 / 293; GBM + static CQR 25.0 / 0.747 / 186; **GBM + CQR + ACI 25.0 / 0.897 / 143**.

- Production coverage at 50/80/90/95%: 0.494/0.794/0.897/0.946.
- 90% by bucket: illiquid 0.892, medium 0.896, liquid 0.900. Unseen bonds: 0.867, a gap reported, not hidden.
- Static CQR covers 0.903 when calm and 0.589 under stress, as expected once exchangeability breaks. ACI covers 0.894 under stress.
- Five seeds: 90% coverage 0.896 ± 0.001, MAE 25.4 ± 0.9 bps. ACI settings were tuned on seed 11 only.
- Serving: about 10k valuations/s in batch; single request p50 36 ms, p99 47 ms; full run 22 s.

## 7. Trade-Off Analysis & Scalability Limits
- At 10× load, the nine `predict` calls dominate latency: batch requests or compile the trees (Treelite).
- At 10× bonds, the per-query history lookup should become incremental per-bond state in a keyed store.
- Coverage is marginal per bucket, not per bond. Clipping α_t trades some of ACI's guarantee for bounded widths.

## 8. AI Assistance Audit Log
Tool: Claude (Anthropic).
1. **Inverted nesting.** AI-written `finalize_intervals` accumulated from the widest level down, which
   would have inflated every interval to 95% width. I caught it in review, fixed the direction and added
   a regression test.
2. **Tree extrapolation.** The first model predicted absolute spreads. Under stress, uncalibrated coverage
   fell to 0.46 and MAE was 30.2 bps, because trees cannot leave the training target range. Residual
   learning on a market anchor brought MAE to 25.0 bps.
3. **Unprincipled tolerance.** A fixed ±0.05 coverage test failed at 50% with n≈1,000. I replaced it with a binomial-SE bound.
