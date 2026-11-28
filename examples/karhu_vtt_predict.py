"""Run VTT's published KARHU models (github.com/DIGIfusion/karhu) on the public dataset.

    python examples/karhu_vtt_predict.py <karhu repo> interpolated64.h5 preds.npz
"""
import json
import os
import sys

import h5py
import numpy as np
import torch


def main(repo, data, out):
    sys.path.insert(0, os.path.join(repo, "src"))
    from karhu.models import GMaxPredictor
    from karhu.utils_input import scale_model_input, scale_model_output

    with h5py.File(data, "r") as f:
        y = f["scalars/max_gr_mishka"][...]
        profiles = [f[f"profiles/{k}"][...] for k in ("p0", "qs", "rbphi")]
        profiles.append(f["profiles/boundary_polar"][:, 0, :])
        scalars = [f["scalars/bmag"][...], f["scalars/rmag"][...]]

    def load(weights, config):
        cfg = json.load(open(config))
        model = GMaxPredictor(cfg)
        model.load_state_dict(torch.load(weights, weights_only=True))
        return model.eval(), cfg["scaling_params"]

    def predict(model, sp, batch=4096):
        out = []
        for s in range(0, len(y), batch):
            x = [torch.tensor(p[s:s + batch], dtype=torch.float32).unsqueeze(1) for p in profiles]
            x += [torch.tensor(v[s:s + batch], dtype=torch.float32) for v in scalars]
            with torch.no_grad():
                out.append(scale_model_output(model(*scale_model_input(x, sp)).squeeze(-1).numpy(), sp))
        return np.concatenate(out)

    def in_range(sp):
        ok = np.ones(len(y), bool)
        for p, key in zip(profiles, ("p", "qs", "rbphi", "shape")):
            ok &= (p.min(1) >= sp[key][0]) & (p.max(1) <= sp[key][1])
        return ok

    res = {"y": y}
    for name in ("jet_2H", "diii-d"):
        d = os.path.join(repo, "model", name)
        model, sp = load(os.path.join(d, "model.pt"), os.path.join(d, "model_config.json"))
        res[f"pred_{name}"], res[f"inrange_{name}"] = predict(model, sp), in_range(sp)

    ens = os.path.join(repo, "model_ensemble", "jet_diii-d")
    members = sorted(m for m in os.listdir(ens) if os.path.isdir(os.path.join(ens, m)))
    loaded = [load(os.path.join(ens, m, "model.pt"), os.path.join(ens, "model_config.json"))
              for m in members]
    res["pred_ensemble"] = np.stack([predict(m, sp) for m, sp in loaded])
    res["inrange_ensemble"] = in_range(loaded[0][1])
    np.savez(out, **res)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
