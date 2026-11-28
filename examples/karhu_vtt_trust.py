"""Wrap VTT's published KARHU models with the trust layer (predictions from karhu_vtt_predict.py).

    python examples/karhu_vtt_trust.py preds.npz interpolated64.h5
"""
import sys

import h5py
import numpy as np

from trustlayer import TrustLayer


def coverage(y, out, mask=slice(None)):
    return np.mean((y[mask] >= out.lower[mask]) & (y[mask] <= out.upper[mask]))


def split(idx, frac=0.3, seed=0):
    idx = np.random.default_rng(seed).permutation(idx)
    return idx[: int(frac * len(idx))], idx[int(frac * len(idx)):]


def main(preds, data):
    d = np.load(preds)
    y = d["y"]
    with h5py.File(data, "r") as f:
        A = np.column_stack([f["profiles/p0"][:, ::8], f["profiles/qs"][:, ::8],
                             f["profiles/rbphi"][:, ::8], f["profiles/boundary_polar"][:, 0, ::16],
                             f["scalars/bmag"][...], f["scalars/rmag"][...]])
    ok = np.isfinite(y)

    # 1. JET model: calibrate inside its training ranges, query inside and outside them
    pred, inside = d["pred_jet_2H"], ok & d["inrange_jet_2H"]
    cal, test = split(np.flatnonzero(inside))
    outside = np.flatnonzero(ok & ~d["inrange_jet_2H"])
    tl = TrustLayer(0.1).calibrate(pred[cal], y[cal], X=A[cal])
    o_in, o_out = tl.predict(pred[test], X=A[test]), tl.predict(pred[outside], X=A[outside])
    print(f"JET model, inside range : coverage {coverage(y[test], o_in):.3f}, bar ±{tl.q_:.4f}, "
          f"false alarms {(~o_in.trusted).mean():.1%}")
    print(f"JET model, outside range: coverage {coverage(y[outside], o_out):.3f}, "
          f"flagged {(~o_out.trusted).mean():.1%}")

    # 2. ensemble: is its spread an honest error bar, and does a conformal scale fix it?
    mu, sd = d["pred_ensemble"].mean(0), d["pred_ensemble"].std(0)
    cal, test = split(np.flatnonzero(ok & d["inrange_ensemble"]))
    hard = sd[test] >= np.quantile(sd[test], 0.9)
    raw = np.mean(np.abs(y[test] - mu[test]) <= 1.645 * sd[test])
    fixed = TrustLayer(0.1).calibrate(mu[cal], y[cal])
    adaptive = TrustLayer(0.1).calibrate(mu[cal], y[cal], scale=sd[cal])
    o_f, o_a = fixed.predict(mu[test]), adaptive.predict(mu[test], scale=sd[test])
    print(f"ensemble mean ± 1.645σ  : coverage {raw:.3f}")
    print(f"fixed conformal bar     : coverage {coverage(y[test], o_f):.3f} "
          f"(hardest 10%: {coverage(y[test], o_f, hard):.3f}), bar ±{fixed.q_:.4f}")
    print(f"conformal × spread      : coverage {coverage(y[test], o_a):.3f} "
          f"(hardest 10%: {coverage(y[test], o_a, hard):.3f}), factor {adaptive.q_:.2f}σ, "
          f"median bar ±{np.median(o_a.upper - mu[test]):.4f}")

    # 3. cross-machine: the DIII-D model on JET-like cases, recalibrated with 30 labels
    pred, pool = d["pred_diii-d"], np.flatnonzero(inside)
    covs, bars = [], []
    for seed in range(20):
        few, rest = split(pool, frac=30 / len(pool), seed=100 + seed)
        tl = TrustLayer(0.1).calibrate(pred[few], y[few])
        covs.append(coverage(y[rest], tl.predict(pred[rest])))
        bars.append(tl.q_)
    r2 = 1 - np.sum((pred[pool] - y[pool]) ** 2) / np.sum((y[pool] - y[pool].mean()) ** 2)
    print(f"DIII-D model on JET-like: R² {r2:.2f}; after 30 labels coverage {np.mean(covs):.3f}, "
          f"bar ±{np.median(bars):.4f}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
