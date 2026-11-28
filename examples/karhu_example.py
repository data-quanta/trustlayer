"""Wrap a scikit-learn surrogate of pedestal stability, trained on low-triangularity shapes, and
query it on high-triangularity shapes it never saw.

    python examples/karhu_example.py interpolated64.h5
"""
import sys

import h5py
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from trustlayer import TrustLayer

SCALARS = ["b0", "betan", "betap", "bmag", "bt", "bvac", "ip", "q_at_boundary", "q_on_axis",
           "radius", "rmag", "rvac", "total_current"]


def load(path):
    with h5py.File(path, "r") as f:
        y = f["scalars/max_gr_mishka"][...]
        r, th = f["profiles/boundary_polar"][:, 0], f["profiles/boundary_polar"][:, 1]
        profiles = np.hstack([f[f"profiles/{k}"][...] for k in ("p0", "qs", "rbphi")] + [r])
        scalars = np.stack([f[f"scalars/{s}"][...] for s in SCALARS], 1)
    R, Z = r * np.cos(th), r * np.sin(th)
    a, R0 = (R.max(1) - R.min(1)) / 2, (R.max(1) + R.min(1)) / 2
    rows = np.arange(len(R))
    triangularity = ((R0 - R[rows, Z.argmax(1)]) + (R0 - R[rows, Z.argmin(1)])) / (2 * a)
    X = np.hstack([profiles, scalars])
    alarm_inputs = np.column_stack([scalars, triangularity])
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    return X[ok], y[ok], triangularity[ok], alarm_inputs[ok]


def coverage(y, out):
    return np.mean((y >= out.lower) & (y <= out.upper))


def main(path):
    X, y, tri, A = load(path)
    rng = np.random.default_rng(0)
    low = rng.permutation(np.flatnonzero(tri <= np.median(tri)))
    high = np.flatnonzero(tri > np.median(tri))
    train, cal, test = np.split(low, [int(0.6 * len(low)), int(0.8 * len(low))])

    model = HistGradientBoostingRegressor(max_iter=400, random_state=0).fit(X[train], y[train])
    tl = TrustLayer(alpha=0.1).calibrate(model.predict(X[cal]), y[cal], X=A[cal])

    same = tl.predict(model.predict(X[test]), X=A[test])
    new = tl.predict(model.predict(X[high]), X=A[high])
    print(f"same shapes : coverage {coverage(y[test], same):.3f}, bar ±{tl.q_:.4f}")
    print(f"new shapes  : coverage {coverage(y[high], new):.3f}, alarm on {(~new.trusted).mean():.1%}")

    covs, bars = [], []
    for seed in range(20):
        few, rest = np.split(np.random.default_rng(seed).permutation(high), [30])
        tl.recalibrate(model.predict(X[few]), y[few])
        covs.append(coverage(y[rest], tl.predict(model.predict(X[rest]))))
        bars.append(tl.q_)
    print(f"30 new cases: coverage {np.mean(covs):.3f} (20 draws), bar ±{np.median(bars):.4f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
