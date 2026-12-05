"""Quantile gradient-boosting ensemble for the spread distribution.

One HistGradientBoostingRegressor per quantile (pinball loss). Chosen because it
handles missing values natively (illiquid bonds have no own history -> NaN, which the
trees route explicitly rather than us imputing), supports categorical sectors, is fast on
CPU, and is deterministic with a fixed random_state and early stopping disabled.
Quantile crossing is removed by sorting each row (monotone rearrangement,
Chernozhukov et al. 2010), which never increases pinball loss.

Residual learning: trees cannot extrapolate beyond the target range seen in training,
which matters in a credit-stress regime when every spread gaps wider. So the model
predicts quantiles of (spread - anchor), where the anchor is the best market-implied
level available at valuation time (own last print carried by the rating index, else the
same-day rating x sector print average, else the rating average, else smoothed levels).
Level shifts pass straight through the anchor; the trees learn the corrections.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .features import CATEGORICAL, FEATURES

QUANTILES: tuple[float, ...] = (0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975)
LEVELS: tuple[float, ...] = (0.5, 0.8, 0.9, 0.95)  # central interval coverages
MEDIAN_COL = QUANTILES.index(0.5)


ANCHOR_CHAIN = ("own_carry", "cell_today_loo", "rating_today_loo", "cell_prev_level", "rating_prev_level")


def compute_anchor(X: pd.DataFrame, fallback: float) -> np.ndarray:
    a = np.full(len(X), np.nan)
    for col in ANCHOR_CHAIN:
        a = np.where(np.isnan(a), X[col].to_numpy(dtype=float), a)
    return np.where(np.isnan(a), fallback, a)


def level_cols(level: float) -> tuple[int, int]:
    a = 1 - level
    return QUANTILES.index(round(a / 2, 6)), QUANTILES.index(round(1 - a / 2, 6))


@dataclass
class GBMParams:
    max_iter: int = 300
    learning_rate: float = 0.05
    max_leaf_nodes: int = 31
    min_samples_leaf: int = 40
    l2_regularization: float = 1.0
    random_state: int = 0


class QuantileEnsemble:
    def __init__(self, params: GBMParams = GBMParams(), quantiles=QUANTILES):
        self.params = params
        self.quantiles = tuple(quantiles)
        self.models: list[HistGradientBoostingRegressor] = []
        self.fallback: float = 0.0

    def _design(self, X: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        anchor = compute_anchor(X, self.fallback)
        Z = X[FEATURES].copy()
        Z["anchor"] = anchor
        return Z, anchor

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "QuantileEnsemble":
        y = np.asarray(y, dtype=float)
        if not np.all(np.isfinite(y)):
            raise ValueError("training targets must be finite")
        self.fallback = float(np.median(y))
        Z, anchor = self._design(X)
        cat = [c in CATEGORICAL for c in Z.columns]
        self.models = []
        for q in self.quantiles:
            m = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=q,
                max_iter=self.params.max_iter,
                learning_rate=self.params.learning_rate,
                max_leaf_nodes=self.params.max_leaf_nodes,
                min_samples_leaf=self.params.min_samples_leaf,
                l2_regularization=self.params.l2_regularization,
                categorical_features=cat,
                early_stopping=False,
                random_state=self.params.random_state,
            )
            m.fit(Z, y - anchor)
            self.models.append(m)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.models:
            raise RuntimeError("model not fitted")
        Z, anchor = self._design(X)
        Q = np.column_stack([m.predict(Z) for m in self.models]) + anchor[:, None]
        return np.sort(Q, axis=1)


def pinball_loss(y: np.ndarray, Q: np.ndarray, quantiles=QUANTILES) -> float:
    q = np.asarray(quantiles)[None, :]
    diff = y[:, None] - Q
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))
