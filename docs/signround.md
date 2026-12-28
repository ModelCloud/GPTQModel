# SignRound weight quantization

SignRound is a calibrated weight-only quantizer that learns rounding offsets and
per-group clipping multipliers with sign-based gradient descent.  The exported
tensors use the ordinary GPTQ_V2 affine layout, so inference reuses the existing
GPTQ kernels without training state or extra overhead.

- Paper: [SignRound: Sign-based Optimization for Post-training Quantization](https://arxiv.org/abs/2309.05516v5)
- Reference implementation: [intel/auto-round](https://github.com/intel/auto-round)
- GPT-QModel implementation: `gptqmodel/quantization/signround.py` (clean-room
  implementation from the paper; no reference code is copied)

## Objective and updates

For one linear layer with weight `W` shaped `[out, in]` and calibration rows `X`
shaped `[tokens, in]`, the layer-local objective is

```
minimize ||X W^T - X Wq^T||_F^2
```

where `Wq` is decoded from per-group FP16 scales `s` and logical zero points
`z`.  Each weight has a learned rounding offset `V`; each group has clipping
increments `max_scale` and `min_scale` in `[-1, 0]`, so the clipping factors are
`alpha = 1 + max_scale` and `beta = 1 + min_scale`.

Per group, with `M = 2^bits - 1`:

```
l = beta * min(0, min(W))        u = alpha * max(0, max(W))
(l, u) = (-1, 1) if l == u == 0
s = FP16((u - l) / M)            z = round(-l / s)
q = clamp(round(W / s + V) + z, 0, M)
Wq = s * (q - z)
```

Tail groups pad `W` and `V` with zeros on the right and crop the result.  The
zero point is rounded after `round(W/s + V)`, and both rounding operations use a
straight-through estimator.  Non-finite or zero scales and out-of-range zero
points are rejected.

Each iteration samples `batch_size` calibration rows without replacement,
computes MSE between teacher and student outputs, snapshots the pre-update
parameters when the loss strictly improves, then applies

```
parameter <- parameter - lr_t * sign(gradient)
```

with `lr_t = learning_rate * (1 - step / iters)`.  Zero gradients do not move
the parameter.  By default the best snapshot is restored before packing.

## Bit widths, groups and checkpoint layout

`SignRoundConfig` accepts 2-8 bits and reuses GPTQ packing, kernels and
checkpoint formats (`gptq`, `gptq_v2`, `gptq_p`, `marlin`, `bitblas`).  The
checkpoint publishes `quant_method: gptq` and records `method: signround`,
`iters`, `batch_size`, `learning_rate`, `seed`, `use_best_mse` and
`calibration_rows` in metadata.  `group_size=-1` uses one group per output row.
The default is asymmetric (`sym=False`) with `desc_act=False`.

This implementation trains each linear layer against its captured calibration
inputs, which is the single-linear-layer specialization of the paper's block
objective.  Joint multi-layer block training is not implemented.

## Example

```python
from gptqmodel import CalibrationConfig, GPTQModel, SignRoundConfig

qcfg = SignRoundConfig(bits=4, group_size=128, iters=200, batch_size=8)
model = GPTQModel.load("/path/to/model", quant=qcfg)
model.quantize(CalibrationConfig(dataset=["calibration text"]))
model.save("/path/to/output")
```
