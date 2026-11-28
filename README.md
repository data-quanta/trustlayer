# trustlayer

Calibrated error bars, out-of-distribution alarms and few-shot recalibration for any surrogate
model. It works on predictions only, so it fits any framework and runs on your own machines.

Method and tests: [arXiv:2611.06597](https://arxiv.org/abs/2611.06597).

## Install

```bash
pip install -e .
```

## Usage

```python
from trustlayer import TrustLayer

tl = TrustLayer(alpha=0.1).calibrate(pred_cal, y_cal, X=X_cal, spread=spread_cal)

out = tl.predict(pred, X=X, spread=spread)
out.lower, out.upper        # 90% interval
out.trusted                 # False where an alarm fired
out.decide(budget=0.25)     # 'accept' / 'reject' / 'run physics code'

tl.recalibrate(pred_new, y_new)   # onboard a new device or shape with a few labelled cases
```

- **Interval**: split conformal, valid for cases like the calibration set. `scale=` (e.g. ensemble
  spread) gives adaptive intervals; `groups=` gives one interval per group.
- **Alarms**: input distance (Mahalanobis) and ensemble spread, thresholds set on calibration data.
- **Recalibration**: a few dozen labelled cases restore coverage after a shift.

## Examples

Data: [KARHU dataset](https://doi.org/10.5281/zenodo.18629219) (VTT, CC BY 4.0).

```bash
pip install -e ".[examples]"
curl -L -o interpolated64.h5 "https://zenodo.org/api/records/18629219/files/interpolated64.h5/content"
python examples/karhu_example.py interpolated64.h5
```

Wrapping VTT's published [KARHU](https://github.com/DIGIfusion/karhu) models:

```bash
git clone https://github.com/DIGIfusion/karhu.git && pip install -e "karhu[dev]"
python examples/karhu_vtt_predict.py karhu interpolated64.h5 preds.npz
python examples/karhu_vtt_trust.py preds.npz interpolated64.h5
```

| | coverage (target 0.90) | interval |
|---|---|---|
| KARHU JET model, inside its training range | 0.900 | ±0.022 |
| same model, outside its range (84% flagged) | 0.27 | ±0.022 |
| KARHU ensemble, mean ± 1.645σ | 0.76 | ensemble σ |
| KARHU ensemble, conformal × σ (hardest 10%: 0.93) | 0.90 | median ±0.014 |
| KARHU DIII-D model on JET-like cases, 30 labels | 0.90 | ±0.106 |

## Tests

```bash
pip install -e ".[test]" && pytest
```

## License

Apache-2.0. KARHU models and data are VTT's and keep their own licences.
