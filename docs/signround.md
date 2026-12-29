# SignRound weight quantization

SignRound is a calibrated weight-only quantizer that learns rounding offsets and
per-group clipping multipliers with sign-based gradient descent.  The exported
tensors use the ordinary GPTQ_V2 affine layout, so inference reuses the existing
GPTQ kernels without training state or extra overhead.

- Paper: [Optimize Weight Rounding via Signed Gradient Descent for the Quantization of LLMs](https://arxiv.org/abs/2309.05516v5)
- Reference implementation: [Intel AutoRound v0.1 asymmetric grid](https://github.com/intel/auto-round/blob/514aa493734e7cbcfad077247d667a5cd0b9235c/auto_round/utils.py#L69)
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
s = FP16(clamp((u - l) / M, 2^-24, 65504))
z = clamp(round(-l / s), 0, M)
q = clamp(round(W / s + V) + z, code_min, code_max)
Wq = s * (q - z)
```

Tail groups pad `W` and `V` with zeros on the right and crop the result.
As in the Intel reference, the rounded zero point is added after rounding
`W/s + V`, and both rounding operations use a straight-through estimator.
The code interval starts at `[0, M]` and is narrowed when necessary so the
affine reconstruction fits the source dtype used for replay.

Each iteration samples up to `batch_size` calibration rows without replacement,
computes the mean squared projection error on that batch, then applies

```
parameter <- parameter - lr_t * sign(gradient)
```

with `lr_t = learning_rate * (1 - step / iters)`. Zero gradients leave the
parameter unchanged. With `use_best_mse=True`, a fixed sample of rows scores
each pre-update state (including the initial grid) and the last completed
update, for up to `iters + 1` candidates. The last update replaces the best
pre-update snapshot only if it improves the fixed-row score and its MSE on
the entire calibration reservoir is at most the initial-grid MSE. Otherwise
the best pre-update snapshot is checked against the initial grid on the full
reservoir and falls back to the initial grid if it scores worse or is
non-finite. The reported MSE uses the full reservoir. With `use_best_mse=False`,
the solver exports the final update.

## Calibration, replay and packing

| Stage | GPTQ | SignRound |
| --- | --- | --- |
| Capture | Accumulate the calibration Gram | Accumulate per-column input energy and a uniform reservoir of at most `calibration_rows` rows per projection |
| Solve | Use the Gram for error feedback | Reduce the energy to its diagonal, release the capture buffers, and optimize against the reservoir in bounded output-row chunks |
| Replay and save | Hand off source-dtype replay and a packing source | Use the same handoff and GPTQ checkpoint writer |

```mermaid
flowchart TD
    Capture["SignRound.add_batch: energy vector + CPU reservoir"] --> Solve["SignRound._quantize_impl"]
    Solve -->|Embedding, convolution or calibration fallback| GPTQ["GPTQ._quantize_impl"]
    Solve -->|Calibrated linear| Mask["Reduce the energy vector to a dead-column mask"]
    Mask --> Release["release_hessian_state"]
    Release --> Train["signround_train: bounded row chunks"]
    Train -->|Accelerator allocation failure| Retry["Retry signround_train on CPU"]
    Train -->|Finite reconstruction| Handoff["GPTQ.finalize_replay_pack"]
    Retry -->|Finite reconstruction| Handoff
    GPTQ --> Handoff
    Handoff --> Pack["GPTQProcessor packs the projection"]
```

Embeddings and convolutions use the existing GPTQ path. For calibrated linears,
the per-column energy mask keeps live columns eligible for the clipping grid
even when the reservoir missed them. Tensor-parallel padding is excluded from
the training objective. Accelerator allocation failures retry the training
step with the captured rows, mask, and weights on the CPU.

The calibration reservoir stays on CPU in the source FP16/BF16 precision when
possible and is fed to the solver in bounded chunks. The solver decodes and
backpropagates output-row chunks so full-size dequantization, error and
autograd planes do not coexist; the final weights and INT32 codes are filled
chunk by chunk. Peak-memory measurements and the scratch contract are in
[kernel scratch lifecycle](kernel-scratch-lifecycle.md#signround-calibration-and-solver-scratch).

## Bit widths, groups and checkpoint layout

`SignRoundConfig` accepts 2–8 bits with `sym=False`. It reuses existing
GPTQ packing, kernels and backend format constraints. The default checkpoint
format is `gptq`, and 5–7 bit layers use the planar `gptq_p` format. The
checkpoint publishes `quant_method: gptq` and records `method: signround`,
`iters`, `batch_size`, `learning_rate`, `seed`, `use_best_mse` and
`calibration_rows` in metadata.  `group_size=-1` uses one group per output row.
The default is asymmetric (`sym=False`) with `desc_act=False`.

This implementation specializes the paper's block objective to one linear at
a time. The Intel reference trains blocks jointly and supports other scale
dtypes. GPT-QModel uses FP16 scales and GPTQ checkpoints. On the tiny Llama
round-trip fixture, 327,680 source projection weights use 197,632 payload
bytes at 4 bits (4.825 BPW) and 239,872 bytes at 5 bits (5.85625 BPW). These
counts include packed weights, zero points, scales and group indices across
the quantized projections.

## Example

```python
from gptqmodel import Quantize, SignRoundConfig

qcfg = SignRoundConfig(bits=4, group_size=128, iters=200, batch_size=8)
Quantize(qcfg, model="/path/to/model", data=["calibration text"]).Run().save("/path/to/output")
```
