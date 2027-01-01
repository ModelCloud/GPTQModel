# AffineQuant

AffineQuant is a calibrated weight-only quantization method for decoder blocks.
It learns an invertible affine transformation of the input channels and a
translation per linear projection, then quantizes the transformed weight on a
group grid. The implementation follows the published algorithm in
[AffineQuant](https://arxiv.org/abs/2403.12544v1) and is clean-room: the paper
and the public reference repository at commit
`0f3ba9392bb0037f30750c4b2dbdd38469a2d7da` were read for algorithm and storage
behavior, and no code was copied.

## Quantization flow

For PyTorch weight `P[out, in]`, an invertible matrix `A[in, in]`, shift
`delta[in]`, and bias `b[out]`, the transformed weight is `B = P @ A^T`.
The forward output is

```
z = (x - delta) @ A^-1
y = z @ B^T + (b + delta @ P^T)
```

The bias fold is computed from the source weight before quantization. In the
packed layout the stored inverse is applied in FP32 on the input, and the
folded bias is added once after the output reduction.

1. Each decoder block captures its clean teacher output and its prefix input
   stream. The student receives the quantized prefix output; the teacher is a
   frozen copy of the block. The optional augmented loss also evaluates the
   quantized block on the clean input against the clean teacher output.
2. Every linear projection initializes its diagonal transform from the
   activation and weight channel peaks, `max(1e-5, a^alpha / w^(1-alpha))`.
   `use_matrix=False` keeps a diagonal transform; `use_shift` adds the learned
   translation.
3. The transform is optimized with AdamW against block output MSE. A gradual
   mask widens from the diagonal over `epochs`. Entries outside the band
   stay zero. Enabled off-diagonal entries are multiplied by `stability_factor`,
   and diagonal entries stay `1`. Attention output projections use one band
   per head when the attention module or model config exposes the head width.
4. Each forward during optimization applies the straight-through group grid to
   the transformed weight. `lwc=True` learns independent low/up clipping
   factors per row and group. The packed grid uses the resulting clipping
   bounds and selects codes after reading back the FP16 scales.
5. After optimization, the final transform is inverted in FP64 and checked for
   finite values and infinity-norm residual `<= 1e-9`; singular or inaccurate
   transforms fail rather than silently damping. The transformed weight is
   encoded into the `affinequant-v1` packed layout.
6. The block is replayed with the packed projection so the next block receives
   the quantized prefix output. Packed projections replace the live layers when
   the layer finalizes.

```mermaid
flowchart TD
    A[GPTQModel.quantize] --> B[Capture clean teacher and noisy prefix]
    B --> C[Initialize per-projection diagonal transform]
    C --> D[Optimize transform, shift and LWC with gradual mask]
    D --> E[Validate the FP64 inverse and compute final clipping bounds]
    E --> F[Encode codes and metadata with FP16 scale read-back]
    F --> G[Replay block with packed projections]
    G --> H[Publish packed modules and save checkpoint]
```

## Storage layout

The native checkpoint format is `affinequant-v1`:

* `aq_codes`: row-major `uint8` bytes, `out_features * ceil(in_features * bits / 8)`.
  Codes are packed low-bit-first across each row; unused high bits in the last
  byte must be zero. Input columns are split into contiguous groups of
  `group_size`, with a tail group using only its valid columns.
* `aq_scales`: FP16 `[out_features, groups]`. One scale per output row and
  contiguous input group. Symmetric grids use the fixed zero point
  `2^(bits-1) - 1`; asymmetric grids use zero-inclusive low/high bounds, round
  the FP32 scale to FP16 and read it back before selecting zero points and
  codes, and reject zero points outside the unsigned code range. All-zero
  groups use scale `1` and zero point `0`.
* `aq_zeros`: for `sym=False` only, packed low-bit-first `uint8`
  `[out_features, ceil(groups * bits / 8)]`. Symmetric checkpoints omit this
  buffer.
* `aq_inverse`: FP16 inverse transform. For a matrix transform it is
  `[in_features, in_features]`; for a diagonal transform (`use_matrix=False`)
  it is the one-dimensional `[in_features]` vector of `A^-1` diagonal values.
* `aq_shift`: FP16 `[in_features]`, the stored `delta`.
* Folded bias: FP32 `[out_features]`. When the source projection owns a bias,
  it is stored in the canonical `bias` buffer; when the source has no bias, the
  folded shift term is stored in `aq_bias`. Exactly one FP32 bias vector is
  stored per projection.

For `N = out_features`, `K = in_features`, `G` groups, `P = ceil(K * bits / 8)`
code bytes and `Z = ceil(G * bits / 8)` zero bytes, the payload excluding the
inverse is `N * (P + 2 * G + (0 if sym else Z))` bytes. A square inverse adds
`K * K * 2` bytes; a diagonal inverse adds `K * 2` bytes. The shift adds
`K * 2` bytes, and the folded bias adds `N * 4` bytes.
Stored bits per weight is `8 * total_bytes / (N * K)`; it includes padding in
the final byte and all owned metadata, and excludes file headers and
unquantized layers. The inverse transform is shared conceptually by the
projection. Each projection owns a separate inverse buffer in this layout.

A square 4096 × 4096 projection with 4-bit asymmetric codes and groups of 128
stores 42,295,296 bytes with a square inverse, or 20.17 stored bits per weight.
With a diagonal transform (`use_matrix=False`) the same projection stores
8,749,056 bytes, or 4.17 stored bits per weight, saving 33,546,240 payload
bytes by replacing the 33,554,432-byte square inverse with an 8,192-byte
vector. The published inference procedure folds eligible transforms into
neighboring operations. This layout applies its stored inverse during each
forward.

### Inverse shape

Within `affinequant-v1`, `use_matrix=False` requires a vector and
`use_matrix=True` requires a square matrix.
Saving requires `layout_version` and `use_matrix` to match the packed
projections.

Old flow:

```mermaid
flowchart LR
    D0["diagonal transform values"] --> M0["torch.diag square matrix"]
    M0 --> I0["invert and store square inverse"]
    I0 --> F0["forward multiplies full inverse"]
    F0 --> Z0["zero off-diagonal work in bounded tiles"]
```

New flow:

```mermaid
flowchart LR
    D1["train a_diag directly"] --> I1["invert_transform reciprocates in FP64"]
    I1 --> V1["store FP16 vector in aq_inverse"]
    V1 --> F1["subtract shift in FP32 then multiply vector"]
    F1 --> W1["effective weight scales decoded columns"]
```

| Area | Previous lifetime | Current lifetime |
| --- | --- | --- |
| Diagonal training | Square mask refreshed each epoch; square FP32 transform and inverse at finalization | Train `a_diag` directly and invert the one-dimensional FP32 result |
| Persistent inverse | FP16 square `[K, K]` for every layout | FP16 vector `[K]` for diagonal transforms, square for matrix transforms |
| Forward transform | Dense matrix multiply in bounded tiles | Shift subtraction in FP32, then vector multiply in bounded rows |
| Effective weight | `B @ inverse.T` | `B * inverse` column scaling for diagonal |
| Metadata validation | Shape did not distinguish diagonal and square layouts | Layout version and `use_matrix` select the expected shape and reject mismatches |

The reference repository and GPT-QModel use different packing containers and
metadata layouts; `affinequant-v1` is not byte-compatible with the reference
checkpoint format. The codec and the reference repository are compared only at
the mathematical level.

## Scratch bounds

The codec, calibration trainer and portable forward keep bounded transient
scratch while leaving the persistent payload unchanged. `encode_weight` and
`decode_weight` process rows in `_CHUNK_ELEMENTS` chunks and write directly
into preallocated code, scale, zero-point and decoded outputs; packed streams
unpack through `int32` chunk planes, and group metadata expands over a reshaped
group view instead of a full column plane. `fake_quantize_weight` computes the
group grid once and runs checkpointed row chunks into one preallocated output.
`AffineQuantLinear.forward` casts a matrix inverse in column tiles or a
diagonal inverse once as a vector, applies the shift in place to a row chunk of
the FP32 activation copy, and writes each decoded output-row tile into one
preallocated output tensor in the activation dtype. The processor passes clean
inputs and replay kwargs without an extra clone before the trainer prepares
them. Activation and weight peak scans stream bounded row tiles and compute
`amax`/`amin` per column without an absolute-value plane. The trainer's folded
bias is computed from the stored FP16 shift, so result assembly reuses it
instead of casting the pristine source weight to FP32 again. `encode_weight`
accepts `return_decoded=False` so result assembly skips the unused decoded
plane, and each target's transform and transformed weight are released once
their packed payload is built. For the optional EoRA difference, diagonal
replays decode bounded row chunks and fill preallocated CPU `w_wq_diff` and
`wq` planes; matrix replays keep the full GEMM so the effective weight remains
bitwise identical to the previous path.

The codec and fake-quantization results and gradients are bitwise identical to
the previous full-plane implementation. The bounded forward transform can
select a different GEMM shape for large projections, so its output is checked
against an independent FP64 oracle within the inference tolerance rather than
bitwise against the previous GEMM. The mechanism, diagrams and measured
before/after table are in [kernel scratch lifecycle](kernel-scratch-lifecycle.md#affinequant-codec-forward-and-trainer-scratch)
and [processor capture and EoRA diff scratch](kernel-scratch-lifecycle.md#affinequant-processor-capture-and-eora-diff-scratch).
The processor peak scans, folded-bias reuse, result assembly and EoRA diff are
measured by
[`scripts/bench_affinequant_processor_scratch.py`](../scripts/bench_affinequant_processor_scratch.py).
The regressions are in
[tests/test_affinequant_scratch_memory.py](../tests/test_affinequant_scratch_memory.py).

## Kernel contract

| Field | `AffineQuantLinear` |
| --- | --- |
| Operation | Apply `(x - shift) @ inverse` for matrices or `(x - shift) * inverse` for diagonal vectors in FP32 with bounded rows and tiles, decode a bounded output-row tile of transformed codes on demand, reduce in FP32, add the folded FP32 bias once, and fill one preallocated output in the input dtype. |
| Regimes | Decode and prefill share one portable Torch path. No specialized small-M or large-M kernel is provided. |
| Dispatch domain | `METHOD.AFFINEQUANT` and `FORMAT.AFFINEQUANT` select `BACKEND.AFFINEQUANT_TORCH` through `AUTO` or explicit selection. Supported bits: 2, 3, 4, 8; group size positive or `-1`; symmetric and asymmetric grids; `desc_act=False`; arbitrary positive input/output widths. |
| Layouts | `aq_codes`, `aq_scales`, optional `aq_zeros`, `aq_inverse`, `aq_shift`, and folded bias as described above. `affinequant-v1` uses `[K]` for diagonal inverse and `[K, K]` for matrix inverse. Buffers and metadata are validated on pack and on the first forward after state-dict loading. |
| Numerics | FP16, BF16, and FP32 activation dtypes with matching output dtype. The transform, decode reduction, and bias addition run in FP32. The first eager forward fixes the activation dtype; later dtype changes raise. |
| Determinism | Same inputs, weights, and device produce the same result. No atomics, split-K, or device-dependent reduction ordering are used. |
| Graph capture | Not supported (`no KERNEL_FEATURE.GRAPH_CAPTURE`); eager only. |
| Devices | CPU, NVIDIA CUDA, and AMD ROCm through portable Torch. No CUDA/HIP/Triton kernel is added. |
| Storage lifetime | The module retains only packed codes, scales, zero points, inverse (vector or square), shift, and folded bias. Decoded weight tiles, the FP32 inverse column tile and the transformed plane are temporary inside `forward`; `dequantize_weight` and `effective_weight` are explicit export APIs. |

## Configuration

`AffineQuantConfig` defaults to 4-bit, group size 128, asymmetric grids,
`alpha=0.5`, `stability_factor=1.0`, 10 epochs, `let_lr=5e-3`, `lwc_lr=1e-2`,
`micro_batch=2`, `lwc=True`, `use_matrix=True`, `use_shift=True`, and
`aug_loss=False`. Supported bit widths are 2, 3, 4, and 8. `desc_act=True`,
`lm_head=True`, unsupported shared calibration options, and any
`layout_version` other than `affinequant-v1` are
rejected. Per-layer `dynamic`
overrides may only change `bits`. Block optimization keeps modules resident, so
`offload_to_disk=True` is disabled with a warning.

## Limitations and notes

* The stored inverse and shift are FP16; values that overflow FP16 are rejected
  during packing rather than silently clipped.
* If FP16 rounding alone pushes an asymmetric zero point beyond the code
  range, the encoder uses the next larger FP16 scale and recomputes the
  zero point and codes. Zero points outside the range after scale capping
  still fail validation.
* The optimizer computes `A^-1` inside each block forward during training; this
  is the main calibration cost. The inference kernel performs the inverse
  transform once per input batch and decodes output tiles on demand.
* The method is weight-only. It does not quantize activations, and it is not
  claimed to be a W4A4 implementation.
* `affinequant-v1` checkpoints are native to GPT-QModel and
  are not readable by Transformers, vLLM, or SGLang. Load them with
  `GPTQModel.load`; dense export is not provided.
