"""Illiquid fixed-income valuation with calibrated uncertainty.

Pipeline: market data -> Nelson-Siegel risk-free curve -> observed credit spreads
-> point-in-time features -> quantile gradient boosting -> conformal calibration
(Mondrian by liquidity bucket, adaptive over time) -> price intervals.
"""

__version__ = "1.0.0"
