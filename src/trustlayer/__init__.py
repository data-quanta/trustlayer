"""Calibrated error bars, out-of-distribution alarms and few-shot recalibration for any model."""
from .alarms import MahalanobisAlarm, SpreadAlarm
from .conformal import conformal_quantile, group_quantiles
from .layer import TrustedPrediction, TrustLayer

__version__ = "0.1.0"
__all__ = [
    "MahalanobisAlarm",
    "SpreadAlarm",
    "TrustLayer",
    "TrustedPrediction",
    "conformal_quantile",
    "group_quantiles",
]
