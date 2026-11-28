import numpy as np
import pytest

from trustlayer import TrustLayer


def coverage(y, out, mask=slice(None)):
    return np.mean((y[mask] >= out.lower[mask]) & (y[mask] <= out.upper[mask]))


@pytest.mark.parametrize("alpha", [0.1, 0.2])
def test_marginal_coverage(make_data, alpha):
    covs = []
    for s in range(200):
        _, pc, yc = make_data(300, seed=2 * s)
        _, pt, yt = make_data(300, seed=2 * s + 1)
        covs.append(coverage(yt, TrustLayer(alpha).calibrate(pc, yc).predict(pt)))
    assert abs(np.mean(covs) - (1 - alpha)) < 0.01


def test_shift_is_flagged_and_recalibration_restores_coverage(make_data):
    Xc, pc, yc = make_data(2000, seed=1)
    Xs, ps, ys = make_data(2000, shift=2.0, seed=2)
    tl = TrustLayer(0.1).calibrate(pc, yc, X=Xc)

    out = tl.predict(ps, X=Xs)
    assert coverage(ys, out) < 0.8
    assert (~out.trusted).mean() > 0.5

    _, pf, yf = make_data(60, shift=2.0, seed=3)
    assert coverage(ys, tl.recalibrate(pf, yf).predict(ps)) > 0.85


def test_normalised_intervals_adapt():
    rng = np.random.default_rng(5)
    sc, st = rng.uniform(0.05, 1.0, 4000), rng.uniform(0.05, 1.0, 4000)
    yc, yt = rng.normal(0, sc), rng.normal(0, st)
    zeros = np.zeros(4000)
    fixed = TrustLayer(0.1).calibrate(zeros, yc).predict(zeros)
    adaptive = TrustLayer(0.1).calibrate(zeros, yc, scale=sc).predict(zeros, scale=st)
    hard = st > 0.8
    assert abs(coverage(yt, adaptive) - 0.9) < 0.02
    assert coverage(yt, adaptive, hard) > 0.85
    assert coverage(yt, fixed, hard) < 0.8


def test_scale_must_be_passed_consistently():
    tl = TrustLayer(0.1).calibrate(np.zeros(20), np.ones(20), scale=np.ones(20))
    with pytest.raises(ValueError):
        tl.predict(np.zeros(3))


def test_group_intervals():
    groups = np.repeat(["small", "large"], 100)
    y = np.r_[np.linspace(-0.1, 0.1, 100), np.linspace(-1, 1, 100)]
    out = TrustLayer(0.1).calibrate(np.zeros(200), y, groups=groups).predict(
        np.zeros(2), groups=np.array(["small", "large"]))
    assert out.upper[0] < 0.2 < out.upper[1]


def test_decisions():
    tl = TrustLayer(0.1).calibrate(np.zeros(100), np.linspace(-0.1, 0.1, 100),
                                   spread=np.full(100, 0.01))
    out = tl.predict(np.array([0.0, 0.5, 0.25, 0.0]), spread=np.array([0.01, 0.01, 0.01, 1.0]))
    assert list(out.decide(0.25)) == ["accept", "reject", "run physics code", "run physics code"]
    assert list(out.decide(0.25, safe_below=False)[:2]) == ["reject", "accept"]
