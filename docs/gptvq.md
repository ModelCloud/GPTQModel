# GPTVQ

GPTVQ is a calibrated weight-only vector quantization method from
[GPTVQ: The Blessing of Dimensionality for LLM Quantization](https://arxiv.org/abs/2402.15319v2).
GPT-QModel implements the published algorithm clean-room and defines its own
`gptvq-d2-v1` checkpoint layout; no reference code was copied.

## Method

GPTVQ extends GPTQ from scalar rounding to vectors of `d` consecutive input
columns. This version fixes `d = 2`: each pair of weights in one output row is
replaced by one index into a per-group codebook of 16 two-dimensional
centroids, so each weight costs a nominal 2 bits.

Groups are `8` output rows by `256` input columns (2048 weights). A projection
therefore has one codebook per row block and column block, and its dimensions
must be divisible by 8 and 256. The calibration objective is the usual
layerwise output error with `H = 2XX^T/T`:

1. Neutralize calibration-dead columns, damp `H` by `damp_percent`, and form
   the upper triangular factor `U` with `U^T U = (H + lambda I)^-1`.
2. For each group, initialize 16 centroids from evenly spaced Mahalanobis
   ranks of the group's vectors. Covariance inversion uses the validated LU
   path where available, with a CPU fallback for the small covariance batch.
   Fit the centroids with 100 weighted EM iterations by default.
   The assignment and centroid weights use the paper's
   `D = diag(1 / P_jj)` convention, where `P = (H + lambda I)^-1`. The
   M-step divides each coordinate by its positive weight sum and uses zero
   for coordinates with zero total weight.
3. Quantize each group's centroids to an INT8 table with one FP32 scale per
   group. A zero table stores scale 1 and zero codes; non-finite or
   underflowed scales are rejected.
4. Walk the columns left to right in vector pairs, assigning each compensated
   vector to its group codebook and applying the GPTQ error update to the
   remaining columns through the upper-triangular factor. The error update
   accumulates both coordinates of a pair before propagating them.

Codebook fine-tuning, blockwise normalization and SVD compression are out of
scope for this first version.

## Quantization and load flow

```mermaid
flowchart LR
    A[GPTQModel.quantize] --> B[GPTVQProcessor captures input rows]
    B --> R[ModuleLooper materializes and binds the source]
    R --> C[GPTVQ fits and packs codebooks]
    C --> D[GPTVQProcessor replays decoded weights]
    D --> E[GPTVQLinear owns packed buffers]
    E --> F[GPTQModel.save]
    F --> G[GPTQModel.load validates packed buffers]
    G --> H[GPTVQLinear decodes and reduces row tiles]
```

## Storage and decode

The `gptvq-d2-v1` layout stores three tensors per quantized linear:

* `gptvq_indices`: `uint8`, shape `(groups, 512)`. Groups are ordered by row
  block, then column block. Inside a group, indices are ordered by row, then
  column pair. Each byte packs two vector indices, with the earlier index in
  the low nibble.
* `gptvq_codebook`: `int8`, shape `(groups, 16, 2)`.
* `gptvq_codebook_scale`: `float32`, shape `(groups,)`.

The canonical bias remains a separate FP32 buffer. Decoding a vector selects
the centroid row from `gptvq_codebook` and multiplies both coordinates by the
group's FP32 scale.

Each group stores `512 + 32 + 4 = 548` bytes for 2048 weights, or
**2.140625 bits per weight** excluding bias, headers and unquantized tensors.
The paper's formula `log2(k)/d + k*d*8/group_size` gives 2.125; the extra
0.015625 is the FP32 group scale in this layout.

`GPTVQLinear` keeps only the packed buffers and bias. Forward decodes output
row tiles in FP32 on the current Torch stream, performs the reduction in FP32,
adds the FP32 bias once in place, and writes each tile directly into an output
buffer of the activation dtype. Low-precision prefill batches split the FP32
activation widening into bounded row chunks (an 8 MiB budget, at most eight
chunks), while FP32 inputs and small batches keep one GEMM. The first eager
forward fixes the activation dtype; graph capture, compilation and training are
not supported. Forward runs with gradient recording disabled and releases its
decoded tiles and activation chunks after use.

`decode_gptvq_weight` validates once and always unpacks and gathers bounded
row-block chunks directly into a preallocated output, for standalone decodes
and `GPTVQLinear` forward tiles alike.  Each chunk independently bounds its
index plane (2 MiB) and gathered value plane (2 MiB on CPU, 3 MiB on
accelerators); CPU uses vectorized INT64 nibble unpacking while accelerators
write INT32 indices in place.  The permuted chunk is copied directly into the
output view, so neither a full INT64 index plane nor a second contiguous
decoded weight is materialized beside the result.

Quantization-time scratch is bounded as well: the solver reuses an owned
Hessian, releases it before allocating the weight work plane, stores 4-bit
indices in `uint8`, packs in bounded chunks, accumulates large centroid
distances one coordinate at a time, and evaluates the FP64 calibration loss in
row and column chunks.  See
[GPTVQ quantization scratch](kernel-scratch-lifecycle.md#gptvq-quantization-scratch)
for the quantization lifecycle and contract, and
[AQLM and GPTVQ inference scratch](kernel-scratch-lifecycle.md#aqlm-and-gptvq-inference-scratch)
for the decode/forward lifecycle and measured peaks.

`GPTVQProcessor` builds `w - wq` in one owned FP32 plane: it copies the source
weight into FP32 and subtracts the replay weight in place, so the two widening
copies never coexist. When EoRA is requested, the replay weight is staged on
its device instead of materializing a second full CPU copy beside the device
tensor; `submodule_finalize` releases the EoRA difference before moving the
replay weight to CPU and packing. See
[GPTVQ processor and prefill scratch](kernel-scratch-lifecycle.md#gptvq-processor-and-prefill-scratch)
for the processor and prefill lifecycle, bounds and measurements.

| Kernel contract | `GPTVQLinear` |
| --- | --- |
| Dispatch | `METHOD.GPTVQ` and `FORMAT.GPTVQ` select `BACKEND.GPTVQ_TORCH` through `AUTO` or explicit selection. CPU, CUDA and ROCm use the same portable Torch path. |
| Shapes | `in_features` is divisible by 256 and `out_features` by 8. The full width is required; partial groups are rejected. All batch sizes share the path, and empty batches bypass decoding. |
| Layout | Group-major UINT8 nibble stream, INT8 centroid table and FP32 per-group scale. The module declares its checkpoint tensor rules and validates loaded buffers. |
| Numerics | FP32 decode, reduction and bias addition for FP16, BF16 and FP32 activations. The output uses the input dtype. |
| Resources | Decoded tiles target at most 1,048,576 FP32 values and align to complete row groups; low-precision prefill activation chunks target an 8 MiB FP32 budget (at most eight chunks). Tiles and chunks are released after their reduction; the module retains only the packed payload and bias. |
| Runtime | Eager Torch operations on the current stream. Graph capture, compilation and training are unsupported. |

## Configuration

`GPTVQConfig` defaults to:

```python
GPTVQConfig(
    bits=2,
    group_size=2048,
    group_columns=256,
    group_rows=8,
    vector_size=2,
    index_bits=4,
    block_size=128,
    kmeans_iters=100,
    damp_percent=0.01,
    layout_version="gptvq-d2-v1",
)
```

`bits` is the nominal bits per weight; `index_bits` is the width of one vector
index. `block_size` bounds the number of 8-row group blocks fitted in one
batched EM pass; it does not change storage geometry or the left-to-right
GPTQ update order. `block_size` and `kmeans_iters` accept positive integers.
The checkpoint geometry is fixed. `desc_act` must be false, `sym` must be true, `lm_head` quantization is rejected, and shared
calibration options that GPTVQ does not run (`static_groups`,
`damp_auto_increment`, `act_group_aware`, GPTAQ, FOEM, G2PTQ, JointQ,
MoEQuant and GSQ) are rejected at config construction. Per-layer `dynamic`
overrides may only set `bits` to 2.

The checkpoint layout is native to GPT-QModel and is not readable by
Transformers, vLLM or SGLang. Load it with `GPTQModel.load`; dense export is
not provided.
