import numpy as np
import pytest


@pytest.fixture
def make_data():
    """Linear truth, Gaussian noise; the 'model' is the clean linear part. `shift` moves inputs
    and adds a bias the model does not know about."""
    def _make(n, shift=0.0, seed=0):
        rng = np.random.default_rng(seed)
        X = rng.normal(shift, 1.0, size=(n, 3))
        pred = X @ np.array([1.0, -0.5, 0.2])
        y = pred + rng.normal(0.0, 0.3 + 0.2 * shift, n) + 0.5 * shift
        return X, pred, y
    return _make
