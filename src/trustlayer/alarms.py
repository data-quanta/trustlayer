"""Out-of-distribution alarms, fitted on in-distribution data only."""
from __future__ import annotations

import numpy as np


class MahalanobisAlarm:
    """Fires when an input is farther from the calibration inputs than `quantile` of them."""

    def __init__(self, quantile: float = 0.99, ridge: float = 1e-3):
        self.quantile = quantile
        self.ridge = ridge

    def fit(self, X):
        X = np.asarray(X, float)
        self.mean_, self.std_ = X.mean(0), X.std(0) + 1e-12
        Z = (X - self.mean_) / self.std_
        self.precision_ = np.linalg.inv(np.cov(Z, rowvar=False) + self.ridge * np.eye(Z.shape[1]))
        self.threshold_ = float(np.quantile(self.score(X), self.quantile))
        return self

    def score(self, X):
        Z = (np.asarray(X, float) - self.mean_) / self.std_
        return np.sqrt(np.einsum("ij,jk,ik->i", Z, self.precision_, Z))

    def __call__(self, X):
        return self.score(X) > self.threshold_


class SpreadAlarm:
    """Fires when ensemble spread (or any uncertainty score) exceeds `quantile` of calibration."""

    def __init__(self, quantile: float = 0.99):
        self.quantile = quantile

    def fit(self, spread):
        self.threshold_ = float(np.quantile(np.asarray(spread, float), self.quantile))
        return self

    def __call__(self, spread):
        return np.asarray(spread, float) > self.threshold_
