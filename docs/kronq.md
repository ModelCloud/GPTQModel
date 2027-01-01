# KronQ

KronQ is a calibrated weight-only quantizer that applies bidirectional
incoherence processing (BiIP) to both the input and output dimensions before a
GPTAQ-style affine solve. It follows the published research clean-room; the
implementation is in `gptqmodel/quantization/kronq.py`,
`gptqmodel/quantization/kronq_codec.py`, `gptqmodel/quantization/kronq_grad.py`,
`gptqmodel/looper/kronq_processor.py`, and
`gptqmodel/nn_modules/qlinear/kronq.py`.

## Quantization and load flow

| Stage | Existing quantizer paths | KronQ path |
| --- | --- | --- |
| Calibration | The run plan selects the processor for the configured method. | `KronQProcessor` reuses the native activation capture and consumes a Fisher-sampled output-gradient diagonal per quantized projection. |
| Quantize | The solver consumes the input Hessian and optional drift. | `KronQ` applies BiIP scaling and randomized Hadamard transforms, then runs block feedback with asymmetric affine grids. |
| Save and load | Each kernel declares its checkpoint tensors. | `KronQLinear` validates and stores the `kronq-v1` payload. `GPTQModel.load` resolves it through the method/format registry. |
| Inference | The selected kernel owns decode and the linear epilogue. | `KronQLinear` decodes output-row tiles, applies the online Hadamard transform and folded multipliers, and adds FP32 bias before the output cast. |

```mermaid
flowchart TD
    A["GPTQModel.quantize"] --> B["KronQProcessor"]
    B --> C["Accumulate output-gradient variances"]
    C --> D["Native input capture builds Hessian H and drift C"]
    D --> E["KronQ.quantize"]
    E --> F["BiIP: dead-channel neutralization, scaling, signed Hadamard"]
    F --> G["solve_kronq_weight"]
    G --> H["Packed codes and FP16 grids"]
    H --> I["KronQLinear.pack"]
    I --> J["GPTQModel.save"]
    J --> K["GPTQModel.load"]
    K --> L["KronQLinear.forward"]
```

## Method

KronQ minimizes the Kronecker-factored objective
`tr(G (E A E^T - 2 W C E^T))`, where `A` is the input activation covariance,
`C` is the asymmetric input drift, and `G` is the output-gradient covariance.
BiIP only needs `diag(G)` and the largest absolute entry of `G`. A Gram
matrix is positive semidefinite, so its largest absolute entry lies on the
diagonal. Calibration accumulates squared output gradients from seeded
Fisher-sampled labels directly into a vector per projection.

BiIP normalizes the input Hessian and output-gradient Gram, scales each input
column and output row by fourth-root diagonal ratios, and applies deterministic
signed Hadamard transforms to both sides. Dead input or output channels are
neutralized before the transform. The working coordinates are then quantized by
a block feedback solver with an optional GPTAQ-style drift term controlled by
`alpha` (default `0.25`). The Hessian damping is `damp_percent` (default `0.01`).

Each output row and input group fits an asymmetric affine grid
`w ~= scale * (code - zero)` with `code` in `0 .. 2**bits - 1`. The fit searches
80 shrink factors from `1.0` to `0.21` in steps of `0.01`, scoring candidates by
`sum(|q - w|^2.4)` and keeping the first strict improvement. Group endpoints
include zero; an all-zero row uses the `[-1, 1]` interval. Group scales and zero
points are stored in FP16. Codes are recovered from the stored grid before
packing, and any rounding-induced mismatch is reported in diagnostics. The
reconstructed weight is checked after casting to the model dtype used for
calibration replay.

## Checkpoint layout

The persisted layout is `kronq-v1`:

* `kronq_codes`: `uint8`, one byte per `8 / bits` input positions. The first
  code occupies the least significant bits, followed by the other codes in
  input-column order.
* `kronq_scale` and `kronq_zero`: `float16`, one value per output row and group
  (`[out_features, groups]`). For `group_size=-1`, there is one group per row.
* `kronq_input_mul` and `kronq_output_mul`: `float16` folded BiIP multipliers of
  length `in_features` and `out_features`.
* `kronq_gid`: `int32` length `in_features`, present only for positive
  `group_size`, mapping each input column to its affine group.
* `bias`: `float32` length `out_features` when the source linear has a bias.

`in_features` must be divisible by `8 / bits` so every packed code row is whole
bytes. For `K = in_features`, `N = out_features`, `G` groups per row, and `b`
bits, the projection payload is `N * (K * b / 8 + 4 * G) + 2 * (K + N)` bytes
for per-row or grouped grids, plus `4 * K` bytes for the group map when
`group_size > 0`, plus `4 * N` bytes for an FP32 bias. Exact stored BPW is
`8 * payload_bytes / (K * N)`. For square `4096 x 4096` projections, the
without-bias figures are 2.015625 (2-bit, per row), 4.015625 (4-bit, per row),
and 4.265625 (4-bit, group 128).

The [paper](https://arxiv.org/abs/2607.07964v2) and [reference implementation](https://github.com/Intelligent-Computing-Lab-Panda/KronQ/tree/c1f84d2f556a2906bd8ac8e0faebe42a9faaf10b)
use the same BiIP and blocked feedback stages. GPT-QModel names and stores
its own checkpoint buffers, fixes affine grids and multipliers to FP16 and
stores bias in FP32. The per-row grids have shape `[N, 1]` here and `[N]` in
the reference. The extra dimension costs no tensor payload bytes. The
reference stores grids and multipliers in the model weight dtype. Published
reference checkpoints require their own loader.

The module retains only the packed payload, folded multipliers, optional group
map, and canonical bias. During inference, bounded output-row tiles are decoded
in FP32, the activation is transformed and multiplied in the working frame, the
output is unrotated and rescaled, and the bias is added once in the wide
accumulator before casting to the input dtype.

| Kernel contract | Portable Torch backend |
| --- | --- |
| Operation | Decode affine codes, apply folded input multiplier and Hadamard transform, multiply, apply inverse Hadamard and output multiplier, and add the canonical bias once. |
| Dispatch | `METHOD.KRONQ` and `FORMAT.KRONQ` select `BACKEND.KRONQ_TORCH` with AUTO or explicit backend selection. CPU, CUDA and ROCm are supported. |
| Shapes | Input width must be divisible by the packed codes per byte. Output width is arbitrary. All batch sizes use the same path; empty batches bypass decoding. |
| Layout | Row-major `uint8` codes with low-order codes first, FP16 scales, zeros and multipliers, optional int32 group map. `post_init` validates shapes, code values, finite parameters and padding. |
| Numerics | FP32 decoded weights, reduction and bias addition across FP16, BF16 and FP32 activations. The FP32 epilogue disables ambient autocast. The result uses the input dtype. Torch reduction order can vary with matrix shape. |
| Resources | Decoded weight tiles target at most 1,048,576 FP32 values, with a minimum of one output row. Forward owns one FP32 activation buffer, one preallocated FP32 output buffer, and one half-size temporary per Hadamard butterfly stage; single-group grids broadcast without expanding to `[rows, columns]`, and grouped grids expand one scale or zero plane at a time. The module retains only the packed payload and bias. See [kernel scratch lifecycle](kernel-scratch-lifecycle.md#kronq-forward-scratch). |
| Runtime | Eager Torch operations use the current stream. Input gradients recompute decoded tiles during backward. Graph capture and training the quantized weights are unsupported. Device movement and offload follow the weight-only module path. |

## Solver and calibration scratch

`solve_kronq_weight` runs on the calibration device before packing.  BiIP
mutates an owned working copy in place when the caller passes tensors the
solver may consume; borrowed inputs receive one working plane.  Column and row
norm reductions, finiteness checks, grid fitting, descending-activation
permutation, trailing weight write-back, stored-grid verification and
effective-weight construction are bounded to row or column chunks sized by a
few MiB.  The block feedback loop reads its working weight through views, and
the trailing drift and feedback products keep one full GEMM result so their
accumulation order stays bitwise identical to the baseline.  The
`collect_kronq_gradients` hook similarly makes one FP32 copy and scales,
squares and reduces it in place.

Peak scratch and before/after measurements are in
[KronQ quantization solver and gradient scratch](kernel-scratch-lifecycle.md#kronq-quantization-solver-and-gradient-scratch).
The forward-path buffers are in
[KronQ forward scratch](kernel-scratch-lifecycle.md#kronq-forward-scratch).

`KronQProcessor` builds the FP32 calibration difference `w - wq` by copying and
subtracting bounded row chunks into the required result plane, and keeps the
replay weight's storage until `submodule_finalize` moves it to CPU once.
`KronQ.quantize` hands the solver the borrowed source weight after normalizing
its layout; TP padding, unsupported dtypes and FP64 metadata keep the
`clone_module` fallback. `KronQLinear.pack` copies payloads directly into its
destination buffers, and the affine codec keeps scale and zero grids compact
until one grid at a time is expanded in place. Peak measurements and old/new
flows are in
[KronQ processor, replay and codec scratch](kernel-scratch-lifecycle.md#kronq-processor-replay-and-codec-scratch).

## Configuration

Use `KronQConfig` with `bits` in `{2, 4}` and a positive `group_size` or `-1`.
`desc_act` is supported, including stable descending activation ordering.
`rotation` selects `"hadamard"` (the default) or `"none"` for an ablation without
BiIP transforms. `alpha`, `block_size`, `seed`, `fisher_samples`, `damp_percent`,
and `damp_auto_increment` control the solver. Fisher sampling requires a seed
in the range 0 through 2⁶⁴ − 1. Per-layer `dynamic` overrides may
only change `bits`. `sym` must remain `False`, and `layout_version` is fixed at
`kronq-v1`.

Hadamard rotation requires both input and output widths to be supported by the
Hadamard transform implementation. The portable Torch kernel is the only
backend in this release; there is no native fused kernel. The paper's
inter-layer mixed-precision sensitivity allocation is not part of this layout.
Hadamard gradient calibration requires the dense causal LM to fit on the
calibration device. CPU-offload dispatch hooks are unsupported during this
pass. Token exclusions require projection rows that align with the original
token sequence. When `alpha > 0`, the native capture stream cannot be
checkpointed for mid-run resume.
The checkpoint format is not compatible with Transformers or vLLM runtime
loaders; load it with `GPTQModel.load`. Dense export is not provided.
