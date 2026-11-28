import numpy as np

from trustlayer import MahalanobisAlarm, SpreadAlarm


def test_mahalanobis_alarm_rate(make_data):
    X, _, _ = make_data(5000, seed=1)
    alarm = MahalanobisAlarm(quantile=0.99).fit(X)
    assert alarm(make_data(5000, seed=2)[0]).mean() < 0.02
    assert alarm(make_data(5000, shift=2.0, seed=3)[0]).mean() > 0.5


def test_spread_alarm():
    alarm = SpreadAlarm(quantile=0.9).fit(np.linspace(0, 1, 101))
    assert list(alarm(np.array([0.5, 0.95]))) == [False, True]
