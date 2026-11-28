import numpy as np

from trustlayer import conformal_quantile, group_quantiles


def test_finite_sample_index():
    assert conformal_quantile(np.arange(1, 20), 0.1) == 18


def test_too_few_scores_give_infinite_quantile():
    assert conformal_quantile(np.arange(1, 9), 0.1) == np.inf
    assert conformal_quantile(np.arange(1, 10), 0.1) == 9
    assert conformal_quantile([], 0.1) == np.inf


def test_group_quantiles():
    q = group_quantiles([1, 2, 3, 10, 20, 30], ["a", "a", "a", "b", "b", "b"], 0.5)
    assert q == {"a": 2.0, "b": 20.0}
