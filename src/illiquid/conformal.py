"""Conformalized quantile regression (CQR) with Mondrian buckets and adaptive updates.

Static guarantee (Romano, Patterson & Candes 2019; Vovk Mondrian CP):
  if calibration and test points within a liquidity bucket are exchangeable, then for
  every level 1 - a,   P(y in [q_lo - Qhat, q_hi + Qhat]) >= 1 - a,
  with Qhat the ceil((n+1)(1-a))-th smallest calibration score
  E = max(q_lo - y, y - q_hi). Finite-sample, model-agnostic, distribution-free.

Adaptive conformal inference (Gibbs & Candes 2021) for regime shifts, where
exchangeability fails: after observing outcomes, a_t <- a_t + gamma * (a - err_t).
Long-run miscoverage then converges to a for *any* sequence (no distributional
assumption). We clip a_t to a band, trading a small part of that guarantee for bounded
interval widths -- an explicit, documented choice.

Post-processing invariants (only ever *widen* intervals, so guarantees survive):
  * nested: interval(level_1) subset of interval(level_2) for level_1 < level_2
  * point estimate (median) inside every interval
"""

from __future__ import annotations

from collections import deque

import numpy as np

from .model import LEVELS, MEDIAN_COL, level_cols


def conformal_quantile(scores, alpha: float) -> float:
    """Finite-sample conformal quantile. +inf when n is too small for the level."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    s = np.asarray(scores, dtype=float)
    s = s[np.isfinite(s)]
    n = s.size
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if n == 0 or k > n:
        return float("inf")
    return float(np.partition(s, k - 1)[k - 1])


def cqr_scores(Q: np.ndarray, y: np.ndarray, level: float) -> np.ndarray:
    lo_c, hi_c = level_cols(level)
    return np.maximum(Q[:, lo_c] - y, y - Q[:, hi_c])


def finalize_intervals(Q: np.ndarray, qhat: np.ndarray, levels=LEVELS):
    """Apply per-row/per-level conformal offsets, then enforce nesting + containment."""
    n = Q.shape[0]
    lo = np.empty((n, len(levels)))
    hi = np.empty((n, len(levels)))
    for j, lv in enumerate(levels):
        lo_c, hi_c = level_cols(lv)
        lo[:, j] = Q[:, lo_c] - qhat[:, j]
        hi[:, j] = Q[:, hi_c] + qhat[:, j]
    # Nesting: each level's interval becomes the union with all *lower* levels, so a
    # narrow interval never sticks out of a wider one. (Accumulating in the opposite
    # direction would silently inflate every interval to the widest one.)
    order = np.argsort(levels)
    lo[:, order] = np.minimum.accumulate(lo[:, order], axis=1)
    hi[:, order] = np.maximum.accumulate(hi[:, order], axis=1)
    point = Q[:, MEDIAN_COL][:, None]
    lo = np.minimum(lo, point)
    hi = np.maximum(hi, point)
    return lo, hi


class MondrianCQR:
    """Split-conformal CQR, calibrated separately per liquidity bucket (pooled fallback)."""

    def __init__(self, levels=LEVELS, min_bucket_n: int = 40):
        self.levels = tuple(levels)
        self.min_bucket_n = min_bucket_n
        self.qhat_bucket: dict[int, np.ndarray] = {}
        self.n_bucket: dict[int, int] = {}
        self.qhat_pooled: np.ndarray | None = None

    def fit(self, Q: np.ndarray, y: np.ndarray, bucket: np.ndarray) -> "MondrianCQR":
        self.qhat_pooled = np.array([conformal_quantile(cqr_scores(Q, y, lv), 1 - lv) for lv in self.levels])
        for b in np.unique(bucket):
            m = bucket == b
            self.n_bucket[int(b)] = int(m.sum())
            if m.sum() >= self.min_bucket_n:
                self.qhat_bucket[int(b)] = np.array(
                    [conformal_quantile(cqr_scores(Q[m], y[m], lv), 1 - lv) for lv in self.levels]
                )
        return self

    def qhat_for(self, bucket: np.ndarray) -> np.ndarray:
        if self.qhat_pooled is None:
            raise RuntimeError("conformal layer not fitted")
        out = np.tile(self.qhat_pooled, (len(bucket), 1))
        for b, qh in self.qhat_bucket.items():
            out[bucket == b] = qh
        return out

    def predict(self, Q: np.ndarray, bucket: np.ndarray):
        return finalize_intervals(Q, self.qhat_for(bucket), self.levels)


class AdaptiveCQR:
    """Online CQR: rolling score windows per bucket + ACI level updates per bucket/level."""

    def __init__(self, levels=LEVELS, gamma: float = 0.01, window: int = 300, min_bucket_n: int = 40):
        self.levels = tuple(levels)
        self.gamma = gamma
        self.window = window
        self.min_bucket_n = min_bucket_n
        self.alpha_nominal = np.array([1 - lv for lv in self.levels])
        self.scores: dict[int, list[deque]] = {}
        self.pooled: list[deque] = [deque(maxlen=window) for _ in self.levels]
        self.alpha_t: dict[int, np.ndarray] = {}

    def _ensure(self, b: int) -> None:
        if b not in self.scores:
            self.scores[b] = [deque(maxlen=self.window) for _ in self.levels]
            self.alpha_t[b] = self.alpha_nominal.copy()

    def _push(self, Q, y, bucket) -> None:
        for j, lv in enumerate(self.levels):
            s = cqr_scores(Q, y, lv)
            self.pooled[j].extend(s.tolist())
            for b in np.unique(bucket):
                self._ensure(int(b))
                self.scores[int(b)][j].extend(s[bucket == b].tolist())

    def fit(self, Q, y, bucket) -> "AdaptiveCQR":
        self._push(Q, y, bucket)
        return self

    def predict(self, Q, bucket):
        qhat = np.empty((len(bucket), len(self.levels)))
        for b in np.unique(bucket):
            b = int(b)
            self._ensure(b)
            m = bucket == b
            for j in range(len(self.levels)):
                win = self.scores[b][j] if len(self.scores[b][j]) >= self.min_bucket_n else self.pooled[j]
                qhat[m, j] = conformal_quantile(np.fromiter(win, float), self.alpha_t[b][j])
        return finalize_intervals(Q, qhat, self.levels)

    def update(self, Q, y, bucket, lo, hi) -> None:
        """Feed back realised outcomes for intervals previously issued by predict()."""
        miss = (y[:, None] < lo) | (y[:, None] > hi)
        for b in np.unique(bucket):
            b = int(b)
            self._ensure(b)
            m = bucket == b
            step = self.gamma * np.sum(self.alpha_nominal[None, :] - miss[m], axis=0)
            a = self.alpha_t[b] + step
            self.alpha_t[b] = np.clip(a, 0.1 * self.alpha_nominal, np.minimum(0.99, 2.0 * self.alpha_nominal))
        self._push(Q, y, bucket)
