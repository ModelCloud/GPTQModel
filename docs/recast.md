# ReCast

ReCast is a calibrated weight-only quantization method for decoder blocks. It
optimizes a floating-point copy of the current block together with the fixed
codes and trainable scale/zero grids of the preceding blocks, then rounds the
shaped weights on those grids. The implementation follows the published
algorithm in [ReCast](https://arxiv.org/abs/2612.19368) and is clean-room: no
official implementation was available, so no code was copied.

## Quantization flow

1. Each block captures its input second moments `h_j = sum_t x_tj^2 / T` from
   the quantized prefix stream.
2. For every linear layer, Eq. 12-13 enumerates clipping ratios and zero-point
   candidates and picks the grid minimizing the second-moment-weighted rounding
   error. The search and shaping constrain scale magnitudes to the positive
   FP16 range. Signed, asymmetric and ternary grids are supported.
3. The block is shaped with Adam for `steps` iterations. The objective combines
   the squared per-token output error against the pristine block output with a
   grid-attraction penalty on the current block. Power-of-two normalization
   before subtraction and squaring preserves the token ratios for large
   finite activations. Earlier blocks in the prefix
   window only update their scale/zero parameters while their codes stay fixed.
4. After shaping, prefix grids are rounded to FP16. Replay refreshes every
   downstream cached input in the active prefix window, including the current
   block input. The current block uses fixed-grid `gptq` (sequential error
   feedback on the damped calibration Hessian with blockwise propagation to
   the remaining columns) or `rtn` to assign codes.
   If the mean Hessian diagonal is nonpositive or factorization fails numerically, the solver
   falls back to `rtn`. Backend errors such as out-of-memory failures propagate.
5. Codes are packed into `recast-uniform-v1`, scales and asymmetric zero points
   are stored as FP16, and the module decodes output-row tiles on the fly.

```mermaid
flowchart TD
    A[GPTQModel.quantize] --> B[ReCastProcessor captures clean targets and quantized inputs]
    B --> C[Initialize grids using each projection's resolved bit width]
    C --> D[ReCastBlockOptimizer shapes weights and rescales fixed-code prefix]
    D --> E[Round prefix grids and replay each block in the window]
    E --> F[Publish rounded grids and refresh downstream inputs]
    F --> G[Capture projection inputs and assign fixed-grid codes]
    G --> H[ReCastLinear.pack]
    H --> I[Save and load packed safetensors]
    I --> J[ReCastLinear.forward decodes output-row tiles]
```

The prefix begins at the current decoder branch and covers a contiguous run of
packed blocks within `prefix_width`. A fully excluded block ends that run.

## Quantization scratch

Grid initialization reuses one quotient/code, decoded and error buffer set per
row group. Candidate codes stay in the work dtype while comparing candidates,
and only the selected per-group codes are converted to `int64` once. This
removes the per-candidate `int64` conversion and decoded/error plane copies.

GPTQ finalization takes ownership of one clone of the mutable work weight and
Hessian, releases the Hessian before the Cholesky factor is built, and releases
the inverse after factorization. Signed tail padding writes into one
preallocated padded buffer rather than a padding tensor plus `torch.cat`, and
work/code planes are released before the decoded FP32 weight is allocated.
Scales and zero points are read-only during the fixed-grid pass. No scratch is
retained between calls.

The packed payload, FP16 grid rounding and decoded weights are bitwise
unchanged. See
[CDQuant and ReCast quantization scratch](kernel-scratch-lifecycle.md#cdquant-and-recast-quantization-scratch)
for the old/new tensor lifecycle and measurements.

The processor replay path also bounds its scratch. Block shaping skips copying
target projection weights that are immediately replaced, converts each live
tensor once, checkpoints the grid-attention penalty per projection, and
checkpoints each `ReCastPrefixLinear` decode so only one FP32 prefix weight
plane is live at a time. Publishing shaped grids transfers CPU ownership
instead of copying device staging planes, and `process()` releases the solver
weight, Hessian and task before casting the replay weight back to the module
dtype. These changes keep the quantized payload bitwise identical. See
[ReCast and CDQuant processor replay scratch](kernel-scratch-lifecycle.md#recast-and-cdquant-processor-replay-scratch)
for the old/new flow and measurements.

The codec, grid penalty and inference tile scratch are bounded independently.
`pack_recast_codes`, `unpack_recast_codes`, `encode_recast_codes`,
`decode_recast_weight` and signed canonicalization process row chunks of at
most 2M elements, write directly into preallocated outputs and broadcast group
scales and zeros in place instead of expanding full `[rows, columns]` matrices.
The differentiable `recast_grid_penalty` uses a chunked analytic-gradient path
for planes above 1M elements, and finiteness scans process 1M-element row
chunks. Codec and forward outputs stay bitwise identical to the full-plane
formula; the penalty scalar and gradients match an FP64 oracle within the
documented gate. See
[ReCast codec, penalty and forward scratch](kernel-scratch-lifecycle.md#recast-codec-penalty-and-forward-scratch)
for the old/new lifecycle and measurements.

## Storage and decode

`recast_codes` stores row-major uniform codes. Signed and asymmetric modes pack
the `bits`-bit code stream low-bit first with zero padding at the row end.
Ternary mode packs five base-3 trits per byte, lowest digit first, and rejects
invalid full or partial bytes.

`recast_scales` stores one FP16 scale per row group. Signed mode encodes a
mirrored zero candidate `z = z0 - 1` by negating the scale and storing the
complementary code `M - K`, so decoding always uses the fixed zero `z0`. This
preserves the sign without an extra direction bit. Asymmetric mode also stores
`recast_zeros` in FP16. Ternary mode has a fixed zero of one and stores no zero
tensor.

For `out_features = N`, `in_features = K`, and `G` groups, a projection stores
`N * (packed_code_bytes + 2 * G)` bytes for signed or ternary mode, and
`N * (packed_code_bytes + 4 * G)` bytes for asymmetric mode. The signed 2-bit
layout at 4096x4096 with group size 128 is 2.125 bits per weight; asymmetric is
2.25 bits per weight; ternary is 1.7265625 bits per weight. These counts include
FP16 group metadata and code padding but exclude the linear bias, file headers,
and unquantized tensors.

The kernel keeps only the packed buffers and canonical linear bias. Inference
decodes bounded output-row tiles in wide precision, runs the reduction in FP32,
adds the bias once in the wide accumulator, and casts back to the input dtype.
Graph capture, compilation and training are not supported.

| Kernel contract | `ReCastLinear` |
| --- | --- |
| Dispatch | `METHOD.RECAST` and `FORMAT.RECAST` select `BACKEND.RECAST_TORCH` through `AUTO` or explicit selection. The portable Torch path declares CPU, CUDA and ROCm. |
| Shapes | Decode and prefill share the same path. Positive input and output widths may have tails. Group size is positive or `-1` for one group per row. Signed and asymmetric modes support 2, 3 and 4 bits. Ternary uses `bits=2`. |
| Arithmetic | FP16, BF16 or FP32 activation input and matching output dtype. Decode `(code - zero) * scale` and reduce in FP32, then add the FP32 bias before output rounding. The first eager forward fixes the activation dtype. |
| Storage | Row-major `uint8` codes, FP16 group grids and optional FP32 bias. Output-row tiles decode on demand on the current Torch stream. Multi-tile output is staged directly into one output buffer in the activation dtype after the wide bias addition, so tiles are not retained for concatenation and the result is not cast again. Pack and checkpoint initialization validate the stored buffers. Direct state-dict loading clears that validation, so the first nonempty forward checks the new payload before decoding. Forward tiles reuse the validated buffers without host scalar reads. Standalone decode validates its input by default. The module retains only the packed payload between calls. |

## Configuration

`ReCastConfig` defaults to signed 2-bit weights, group size 128, `gptq`
rounding, 1000 shaping steps, prefix width 2, and a micro-batch of 2. Set
`ternary=True` with `bits=2` and `sym=True` for ternary weights, or
`sym=False` for asymmetric weights. `desc_act`, `lm_head` quantization, and
shared calibration options that ReCast does not run are rejected. Prefix
optimization keeps modules resident, so `offload_to_disk` is disabled.
Per-layer `dynamic` overrides may only change `bits`. `layout_version` is fixed
at `recast-uniform-v1`.

The checkpoint layout is native to GPT-QModel and is not readable by
Transformers, vLLM, or SGLang. Load it with `GPTQModel.load`; dense export is
not provided.
