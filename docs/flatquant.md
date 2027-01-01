# FlatQuant

FlatQuant is a calibrated block-wise quantization method for decoder models.
It learns an invertible Kronecker-factored transformation of the input
channels together with learnable weight and activation clipping thresholds,
then quantizes the transformed weights and, optionally, per-token
activations.

* [FlatQuant: Flatness Matters for LLM Quantization](https://arxiv.org/abs/2410.09426v4)
  by Yuxuan Sun, Ruikang Liu, Haoli Bai, Han Bao, Kang Zhao, Yuening Li,
  Jiaxin Hu, Xianzhi Yu, Lu Hou, Chun Yuan, Xin Jiang, Wulong Liu, and Jun Yao.
  [Citation and BibTeX](citations.md#citations)
* Reference implementation [ruikangliu/FlatQuant](https://github.com/ruikangliu/FlatQuant)
  ([commit 9d88ffc](https://github.com/ruikangliu/FlatQuant/tree/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1), MIT).

GPT-QModel independently implements the published algorithm. The reference
repository was consulted for algorithm and storage behavior. No reference
code was copied.

## Quantization flow

For a linear projection with weight `W[out, in]` and an input row
`x[in]`, the learned input transform is

```
P = D (L ⊗ R)
```

where `D = diag(d)` is a positive per-channel scaling, `L` is an `r × r`
invertible matrix, `R` is an `s × s` invertible matrix, and `r * s = in`.
`factor_dims(in)` selects the balanced integer pair with `r <= s` and
minimal `r + s`. The online transformed activation is

```
a = x P = (x D)(L ⊗ R)
```

For row vectors, the Kronecker product is applied without materializing the
full `in × in` matrix: reshape `x D` into an `r × s` matrix `X`, compute
`Lᵀ X R`, and flatten back to `in` entries. The helper `kron_right(x, L, R)`
implements this operation.

The transformed weight is folded into the stored grid:

```
B = W P⁻ᵀ = (W D⁻¹)(L⁻ᵀ ⊗ R⁻ᵀ)
```

`fold_weight(W)` applies `W D⁻¹` followed by the inverse Kronecker factors.
The model-frame effective weight is recovered as

```
W_eff = B Pᵀ = kron_right(B, Lᵀ, Rᵀ) · d
```

Training optimizes the block output rather than only the weight error. For a
decoder block `F_l` with frozen pristine parameters and student parameters
`Θ` (the factors, channel scaling, and clipping logits), the objective over
calibration inputs `X_i` is

```
min_Θ  Σ_i || F_l(X_i) − F̂_l(X_i; Θ) ||²_F
```

Every forward during optimization applies the straight-through estimator
for rounding to the transformed weight and, when enabled, to the transformed
activations. With `lwc=True`, the transformed weight is first clipped per
output row to

```
[ min(row_min, 0) · sigmoid(low_logit),  max(row_max, 0) · sigmoid(up_logit) ]
```

and then quantized on a symmetric per-output-row, per-group grid. The weight
scale for a group of `bits`-bit codes is `max(group_peak, 1e-5) / qmax`, with
`qmax = 2^(bits - 1) - 1`; signed codes are clamped to
`[-(qmax + 1), qmax]`. With `lac=True` and `a_bits < 16`, activations are
clipped per token with a shared pair of sigmoid factors applied to the
row's negative and positive extremes, then quantized symmetrically per token
on the same code range. A row whose clipping produces a zero-width grid
decodes to zeros.

The transform factors are parameterized by Cayley orthogonal matrices and
positive singular-value scales, so their inverses stay well-defined during
optimization. `transform_init="identity"` starts from the identity;
`transform_init="random"` uses a seeded orthogonal initialization. The
channel scaling starts at ones (`diag_init="ones"`) or from activation and
weight channel peaks (`diag_init="smoothquant"`, controlled by `alpha`).
`lwc` and `lac` enable the weight and activation clipping logits, both
initialized at `clip_init_logit`.

1. Each decoder block captures its clean prefix input and its frozen teacher
   output. The student is a float32 copy of the block with the calibrated
   projections wrapped in trainable transforms. The teacher is the pristine
   block.
2. Projections that consume the same input share one transform: `q`, `k`, and
   `v` share the attention-input transform when `share_qkv=True`, and `gate`
   and `up` share the MLP-input transform within their MLP or expert when
   `share_gate_up=True`. Other
   projections, including `o` and `down`, own separate transforms. Clipping
   parameters remain per projection. An unobserved expert uses unit channel
   scales if retained by the coverage fallback. With `fallback=None`, the
   subset coverage policy can leave unobserved projections dense.
3. The block is optimized with AdamW against the MSE between the student and
   teacher block outputs. Transform parameters and clipping logits use
   separate learning rates (`lr` and `clip_lr`). A cosine schedule decays each
   group's rate to `1e-3` of its initial value; `warmup_steps` optionally
   applies a linear warmup. With `epochs=0`, the initial state is evaluated
   and encoded without optimizer steps.
4. After training, the factors and channel scaling are rounded to their
   stored FP16 values. The pristine weight is folded with the inverse of
   those stored factors. Singular factors or invalid channel scales fail
   before packed replay is installed. If `lwc=True`, packing uses the same
   row clipping rule as training, then encodes the result on symmetric
   FP16-readback group grids. Activation clipping factors are stored as a two-element
   vector when `lac=True` and `a_bits < 16`, and as `[1, 1]` otherwise.
5. The block is replayed with temporary packed projections so the next block
   receives the quantized prefix output. The temporary forward is removed at
   layer post-quantize; a failed quantization run releases it and restores the
   original linear forward.
6. Packed projections replace the live layers when the layer finalizes, and
   the checkpoint stores only the packed buffers and optional FP32 bias.

```mermaid
flowchart TD
    A[GPTQModel.quantize] --> B[Capture clean prefix and frozen teacher output]
    B --> C[Build float32 student block with shared transforms]
    C --> D[Initialize Kronecker factors, channel scaling and clip logits]
    D --> E[Optimize block output MSE with AdamW and cosine schedule]
    E --> J[Convert factors and channel scales to FP16]
    J -->|Valid| F[Fold stored transform into weight and clip]
    J -->|Singular or invalid| K[Stop before packed replay]
    F --> G[Encode FP16-readback group grids and store factors]
    G --> H[Replay packed projections for the next block]
    H --> I[Publish packed modules and save checkpoint]
```

| Step | Existing quantization paths | FlatQuant |
| --- | --- | --- |
| Calibration | The selected quantizer consumes its configured calibration data. | `FlatQuantProcessor` captures clean block inputs and teacher outputs. |
| Weight encoding | The selected method encodes its own weight layout. | `FlatQuantBlockTrainer` folds the FP16-readback transform and writes symmetric group codes. |
| Replay and inference | The selected backend consumes the checkpoint's weight layout. | `FlatQuantLinear` transforms inputs, applies the optional activation grid, and decodes packed weight tiles. |

## Storage layout

The native checkpoint layout is `flatquant-v1` (`layout_version` field and
checkpoint metadata `layout_version`):

* `fq_codes`: `uint8` `[out_features, ceil(in_features * bits / 8)]`.
  Codes are packed row-major, low-bit-first across each row. Signed codes
  `[-2^(bits-1), qmax]` are stored unsigned after adding `2^(bits-1)`.
  Unused high bits in the final byte must be zero; the decoder rejects
  non-zero padding.
* `fq_scales`: FP16 `[out_features, groups]`, positive. One scale per output
  row and contiguous input group. Columns are split into groups of
  `group_size`; `group_size=-1` uses one group spanning all input columns,
  and a partial tail group uses only its valid columns.
* `fq_left`: FP16 `[r, r]`, the left Kronecker factor `L`.
* `fq_right`: FP16 `[s, s]`, the right Kronecker factor `R`.
* `fq_diag`: FP16 `[in_features]`, the positive channel scaling `d`.
* `fq_act_clip`: FP16 `[2]`, the activation clipping factors in `[0, 1]`
  (stored as `[1, 1]` when activation clipping is disabled).
* `bias`: optional FP32 `[out_features]`. The projection owns no `weight`
  buffer; the canonical bias is preserved in FP32 and added once after the
  wide reduction.

For `N = out_features`, `K = in_features`, `G` groups, `r` and `s` the
Kronecker factor dimensions, `bits` the weight width, and `bias` a flag for
whether the projection owns a bias, the payload size in bytes is

```
N * ceil(K * bits / 8)          # packed codes
+ N * G * 2                     # FP16 per-group scales
+ (r * r + s * s) * 2           # FP16 left and right factors
+ K * 2                         # FP16 channel scaling
+ 2 * 2                         # FP16 activation clipping factors
+ (N * 4 if bias else 0)        # optional FP32 folded bias
```

Stored bits per weight is `8 * payload_bytes / (N * K)`. It includes padding
in the final code byte and all owned metadata, and excludes file headers and
unquantized layers. For example, a square 4096 × 4096 projection with 4-bit
codes, `r = s = 64`, and no bias stores 8,421,380 bytes with one group
(4.0156 stored bits per weight) or 8,675,332 bytes with 128-column groups
(4.1367 stored bits per weight).

The factors, channel scaling, and clipping metadata are stored per
projection in this layout even when projections share the same learned
transform. The reference repository uses a different deployment packing and
metadata representation; `flatquant-v1` is not byte-compatible with the
reference checkpoint format. The codec and the reference repository are
compared only at the mathematical level.

## Kernel contract

| Field | `FlatQuantLinear` |
| --- | --- |
| Operation | Transform the input in FP32 (`x * diag`, then `kron_right` with the stored factors), optionally quantize the activation per token with the stored clipping factors, decode a bounded output-row tile of transformed weight codes on demand, multiply in FP32, add the FP32 bias once, and cast back to the input dtype. |
| Regimes | Decode and prefill share one portable Torch path. No specialized small-M or large-M kernel is provided. |
| Dispatch domain | `METHOD.FLATQUANT` and `FORMAT.FLATQUANT` select `BACKEND.FLATQUANT_TORCH` through `AUTO` or explicit selection. Supported weight bits: 2, 3, 4, 8; activation bits: 2, 3, 4, 8, 16; `group_size` positive or `-1`; symmetric grids only (`sym=True`); `desc_act=False`; arbitrary positive input and output widths. |
| Layouts | `fq_codes`, `fq_scales`, `fq_left`, `fq_right`, `fq_diag`, `fq_act_clip`, and optional `bias` as described above. Buffers are validated on pack and on the first forward after state-dict loading. |
| Numerics | FP16, BF16, and FP32 activation dtypes with matching output dtype. The transform, activation quantization, weight decode, reduction, and bias addition run in FP32. The first eager forward fixes the activation dtype; later dtype changes raise. |
| Determinism | Same inputs, weights, and device produce the same result. No atomics, split-K, or device-dependent reduction ordering are used. |
| Graph capture | Not supported (`no KERNEL_FEATURE.GRAPH_CAPTURE`); eager only (`CONSTRAINTS.compile_level = EAGER`). |
| Devices | CPU, NVIDIA CUDA, and AMD ROCm through portable Torch. No CUDA/HIP/Triton kernel is added. |
| Storage lifetime | The module retains only packed codes, scales, factors, channel scaling, activation clipping factors, and optional bias. Forward scales one owned FP32 activation plane in place, releases it before the second Kronecker matmul, quantizes activations in place in bounded row chunks, and fills one preallocated output in the input dtype from bounded decoded weight tiles. `dequantize_weight` and `effective_weight` are explicit export APIs. See [FlatQuant codec and forward scratch](kernel-scratch-lifecycle.md#flatquant-codec-and-forward-scratch). |

## Configuration

`FlatQuantConfig` defaults to:

| Field | Default |
| --- | --- |
| `method` / `format` | `METHOD.FLATQUANT` / `FORMAT.FLATQUANT` |
| `bits` | `4` (supported: 2, 3, 4, 8) |
| `a_bits` | `4` (supported: 2, 3, 4, 8, 16) |
| `group_size` | `-1` (one group per output row; positive values set group width) |
| `desc_act` | `False` (must remain false) |
| `sym` | `True` (must remain true) |
| `epochs` | `15` |
| `lr` | `5e-3` |
| `clip_lr` | `5e-2` |
| `weight_decay` | `0.0` |
| `micro_batch` | `4` |
| `transform_init` | `"random"` (`"identity"` or `"random"`) |
| `seed` | `0` |
| `clip_init_logit` | `4.0` |
| `diag_init` | `"smoothquant"` (`"ones"` or `"smoothquant"`) |
| `alpha` | `0.3` (in `[0, 1]`) |
| `lwc` / `lac` | `True` / `True` |
| `share_qkv` / `share_gate_up` | `True` / `True` |
| `warmup_steps` | `0` |
| `layout_version` | `"flatquant-v1"` |
| `offload_to_disk` | `False` |
| `lm_head` | `False` |

`desc_act=True`, `sym=False`, `lm_head=True`, unsupported
`transform_init`/`diag_init` values, non-finite numeric options, non-positive
learning rates, negative weight decay, invalid epoch/micro-batch/warmup/seed
values, and any `layout_version` other than `flatquant-v1` are rejected.
Per-layer `dynamic` overrides may only change `bits`. Shared calibration
options that FlatQuant does not consume (such as `static_groups`,
`act_group_aware`, Hessian damping grids, GPTAQ/FOEM/G2PTQ/JointQ/MoEQuant/GSQ,
and weight smoothers) are rejected rather than silently persisted.
Block optimization keeps modules resident, so `offload_to_disk=True` is
disabled with a warning.

## Evaluation

`scripts/benchmark_flatquant_ppl.py` compares the dense model, RTN W4A16, an
untrained identity-transform W4A4 baseline, and trained FlatQuant W4A4 and
W4A16 under identical WikiText-2 calibration and evaluation windows. It saves
checkpoints and results only under the directory passed to `--output-dir`;
it does not publish fixed quality or performance numbers.

## Limitations and notes

* Only `nn.Linear` projections inside decoder blocks are transformed and
  quantized. Embeddings, normalization, attention heads, and `lm_head` remain
  dense.
* The implementation does not quantize the KV cache or learn per-head
  transforms, and does not fold transforms across RoPE or grouped-query
  attention heads. It covers the block-level projection transform and
  per-token activation quantization of the paper.
* No GPTQ-style Hessian pass or error-feedback solver is applied after the
  block optimization; final weights use the symmetric group grid described
  above.
* The kernel is portable Torch only, eager only, and does not support graph
  capture or `torch.compile`. No native CUDA, HIP, or Triton kernel is
  provided.
* Packed codes are `uint8`; all stored transform metadata is FP16 except for
  the optional FP32 bias. Values that are non-finite or not representable in
  FP16 are rejected at packing. The packed result and projection must agree
  on bias presence. Packing and checkpoint validation check that both
  Kronecker factors remain invertible at their stored FP16 precision.
* Training validates finite transforms with positive singular scales and a
  bounded condition estimate; non-finite or ill-conditioned factors fail
  instead of being silently damped.
* `flatquant-v1` checkpoints are native to GPT-QModel and are not readable by
  Transformers, vLLM, or SGLang. Load them with `GPTQModel.load`; dense export
  is not provided.
* Inference and codec scratch is call-local and bounded by row/output tiles;
  outputs are bitwise identical to the previous full-plane path.  See
  [FlatQuant codec and forward scratch](kernel-scratch-lifecycle.md#flatquant-codec-and-forward-scratch).
* Processor replay and trainer fake quantization reuse prepared inputs and
  replay kwargs, bound activation/weight peak scans and fake-quant planes by
  row chunks, and checkpoint chunked fake quantization only when gradients are
  enabled.  Peak storage is bounded without changing values or gradients; see
  [FlatQuant trainer and processor scratch](kernel-scratch-lifecycle.md#flatquant-trainer-and-processor-scratch).
