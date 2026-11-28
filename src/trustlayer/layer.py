"""Calibrated intervals, alarms and decisions around any model's predictions."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .alarms import MahalanobisAlarm, SpreadAlarm
from .conformal import conformal_quantile, group_quantiles

_EPS = 1e-12


@dataclass
class TrustedPrediction:
    prediction: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    input_alarm: np.ndarray
    spread_alarm: np.ndarray

    @property
    def trusted(self) -> np.ndarray:
        return ~(self.input_alarm | self.spread_alarm)

    def decide(self, budget: float, safe_below: bool = True) -> np.ndarray:
        """'accept' if the interval is on the safe side of `budget`, 'reject' if on the other,
        'run physics code' if it straddles the budget or an alarm fired."""
        lo, hi, b = ((self.lower, self.upper, budget) if safe_below
                     else (-self.upper, -self.lower, -budget))
        out = np.full(len(self.prediction), "run physics code", dtype=object)
        out[(hi < b) & self.trusted] = "accept"
        out[(lo > b) & self.trusted] = "reject"
        return out


class TrustLayer:
    """Wraps a surrogate's predictions; never sees the model itself.

    calibrate() on held-out cases, predict() on new ones, recalibrate() with a few labelled cases
    of a new setting. Optional: X for the input alarm, spread for the spread alarm, scale for
    adaptive (normalised) intervals, groups for per-group intervals.
    """

    def __init__(self, alpha: float = 0.1, alarm_quantile: float = 0.99):
        self.alpha = alpha
        self.alarm_quantile = alarm_quantile

    def calibrate(self, pred, y, X=None, spread=None, scale=None, groups=None):
        self.normalised_ = scale is not None
        self.input_alarm_ = None if X is None else MahalanobisAlarm(self.alarm_quantile).fit(X)
        self.spread_alarm_ = None if spread is None else SpreadAlarm(self.alarm_quantile).fit(spread)
        self._fit(self._scores(pred, y, scale), groups)
        return self

    def recalibrate(self, pred, y, scale=None, groups=None):
        """Replace the interval calibration with cases from the new setting; alarms are kept."""
        self._fit(self._scores(pred, y, scale), groups)
        return self

    def predict(self, pred, X=None, spread=None, scale=None, groups=None) -> TrustedPrediction:
        pred = np.asarray(pred, float)
        q = self.q_ if self.groups_q_ is None else np.array(
            [self.groups_q_.get(g, np.inf) for g in np.asarray(groups)])
        if self.normalised_:
            q = q * self._check_scale(scale)
        no_alarm = np.zeros(len(pred), bool)
        return TrustedPrediction(
            prediction=pred,
            lower=pred - q,
            upper=pred + q,
            input_alarm=no_alarm if self.input_alarm_ is None or X is None else self.input_alarm_(X),
            spread_alarm=(no_alarm if self.spread_alarm_ is None or spread is None
                          else self.spread_alarm_(spread)),
        )

    def _scores(self, pred, y, scale):
        r = np.abs(np.asarray(y, float) - np.asarray(pred, float))
        return r / self._check_scale(scale) if self.normalised_ else r

    def _check_scale(self, scale):
        if scale is None:
            raise ValueError("calibrated with scale=, so pass scale= here too")
        return np.maximum(np.asarray(scale, float), _EPS)

    def _fit(self, scores, groups):
        self.q_ = conformal_quantile(scores, self.alpha)
        self.groups_q_ = None if groups is None else group_quantiles(scores, groups, self.alpha)
