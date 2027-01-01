# bitsandbytes 4-bit decoding

The standalone decoder reads a flat NF4 or FP4 stream and writes one
caller-owned dense weight.  The native CUDA decoder and the fused Triton GEMM
read compressed block scales directly from the nested codebook/scale metadata;
only non-standard compressed state falls back to the chunked FP32 expansion.
The fused GEMM decodes packed nibbles during its reduction and never calls the
dense decoder.  This leaves the vendor CUDA default and ROCm GEMM gate intact.

```mermaid
flowchart LR
    A["Compressed scales"] --> B{"Standard nested metadata?"}
    B -->|Yes| C["Decode or fused kernel reads it directly"]
    B -->|No| D["Chunked Torch expansion to FP32 scales"]
    C --> E["Standalone decode or fused GEMM"]
    D --> E
    F["Uncompressed scales"] --> E
```

| Contract | Behavior |
| --- | --- |
| Layout | Each byte holds the even element in its high nibble. Odd row widths continue across byte boundaries. A final unused low nibble is ignored. |
| Arithmetic | Compressed scale expansion rounds the FP32 multiply before the offset add. The decoder multiplies the 16-entry codebook by FP32 block scales and rounds once to FP16, BF16 or FP32. |
| Dispatch | Native CUDA requires SM80+, CUDA Python bindings and NVRTC. Four decoded values share one scale when the block size is divisible by four. Standard contiguous FP32 compressed metadata is read directly; non-standard state falls back to `_absmax_fp32`. Other block sizes, ROCm and CPU use Torch. |
| Resources | No persistent decoded weights. CUDA decode allocates the requested output only: compressed scales and uniformly strided packed bytes are read in place, and non-standard compressed state falls back to `_absmax_fp32`. The Triton fused GEMM also reads nested scales directly and passes operand strides without contiguous copies. Portable decode bounds index scratch to chunks of at most 1,048,576 elements. |
| Execution | CUDA launches on the operand device and current stream with 64-bit element offsets. Empty output returns before launch. |
| Coverage | [Standalone checks](../tests/kernels/test_bitsandbytes_cuda_decode.py) cover short buffers, tails, replay and re-reading scales. [CUDA scratch tests](../tests/kernels/test_bitsandbytes_cuda_scratch.py) cover independent FP32/FP64 oracles, strided packed bytes, forbidden scale expansion and output-only peaks. [Packed layout tests](../tests/kernels/test_bitsandbytes_triton_odd_width.py) compare odd and strided operands against independent decoding. [Triton scratch tests](../tests/kernels/test_bitsandbytes_triton_scratch.py) cover compressed-scale peak ceilings, FP64 parity and graph replay. |

## FP16 4-bit product range

The vendor CUDA 4-bit kernel can form each product in the activation dtype
before accumulating in FP32. When the stored weight bound exceeds one, a
finite FP16 activation can make an individual product exceed the FP16 range.
Exact cancellation then leaves `inf` or `NaN` even when the final sum is
representable, and a finite bias cancellation can become `inf` before the bias
is added.

`post_init` computes and caches a scalar weight bound from the codebook and
per-block scale metadata, including nested compressed scales. State-dict
loading clears the bound and the reconstructed quantization state so the
next probe uses the newly loaded scale offset. Prepared modules read the
bound without host synchronization.

For NVIDIA CUDA, FP16 compute, and a range-risky layer, fewer than eight rows
use the vendor path with FP32 activations. Layers whose decoded weight bound
exceeds FP16 range also use this path so the weight stays representable.
Grad-enabled activations or bias use flattened rows for the vendor bias
backward. That backward reconstructs weights from the packed representation
when needed.
Larger inference batches dequantize the weight for one GEMM with FP32
output, add the stored bias at FP32, and round to the input dtype. Both
paths protect the bias epilogue from ambient autocast.
Safe-weight layers and CPU, ROCm and non-FP16 compute paths keep their existing
dispatch.

```mermaid
flowchart TD
    A["BitsAndBytesLinear.forward 4-bit"] --> B{"NVIDIA CUDA, FP16 compute, risky weight bound?"}
    B -- "no" --> Z["Existing vendor FP16 dispatch"]
    B -- "yes" --> C{"grad on input or bias?"}
    C -- "yes" --> H["Flatten rows for backward"]
    H --> E["Vendor FP32 matmul_4bit"]
    C -- "no" --> D{"Rows < 8 or FP16 weight range exceeded?"}
    D -- "yes" --> E
    D -- "no" --> F["Decode once; matmul_fp32_reduce"]
    E --> G["Cast to input dtype"]
    F --> G
    Z --> G
```

| Stage | Before | After |
| --- | --- | --- |
| Range metadata | Vendor dispatch uses shape and dtype | `BitsAndBytesLinear.post_init` or the first eligible forward probes codebook and scale metadata. State-dict loading invalidates the bound and decoded metadata. |
| Forward dispatch | The default FP16 vendor route can select narrow products | `BitsAndBytesLinear.forward` sends range-risky NVIDIA FP16 inputs through the wide path |
| Risky reduction | FP16 products can overflow before cancellation | `_range_safe_4bit_linear` uses the vendor FP32 path for short or differentiable calls and weights potentially outside FP16 range. Other batches decode a temporary weight and call `matmul_fp32_reduce`. |
| Failure path | Non-finite cancellation propagates | Malformed or unavailable range metadata takes the conservative guarded path instead of disabling the check |

| Field | Contract |
| --- | --- |
| Operation | NF4/FP4 dequantize-and-matmul, with optional same-dtype bias; range-risky FP16 calls use FP32 products and accumulation before one cast to the input dtype. |
| Regimes | For range-risky FP16 layers, `M < 8`, differentiable calls, or weight bounds above the FP16 limit use the vendor FP32-activation path. Other batches use an FP32-output GEMM with FP16 operands. Safe-weight layers keep the vendor FP16 path. |
| Dispatch domain | `BitsAndBytesLinear`, 4-bit, NVIDIA CUDA (`torch.version.hip is None`), FP16 compute activation, and a cached weight bound exceeding one. Applies to NF4 and FP4 with compressed or uncompressed scales. Non-CUDA, non-FP16 and safe-weight paths are unchanged. |
| Layouts | Packed `uint8` NF4/FP4 weights and the existing `weight_absmax`, nested scale, codebook and bias buffers; no new persistent tensor or layout. |
| Numerics | FP32 products and accumulation, one FP32 bias addition, then one cast to the input dtype. Inference prefill uses FP16-reconstructed weights. Autocast is disabled in the guarded epilogue. |
| Determinism | No new split-K or atomics; repeated calls with the same input, weight and device select the same path, and graph replay matches eager execution. |
| Arch coverage | Guard runs on NVIDIA CUDA; exercised on Ada (sm89). Other NVIDIA architectures use the same arithmetic path but were not separately run. |
| Resources | Short, block-aligned rows use packed weights directly. Larger inference calls use a transient decoded weight and FP32 product. Differentiable calls use the vendor backward with packed weights. |
| Runtime contract | No per-call host synchronization after the cached range probe; CUDA-graph replay matches eager execution. |
| Selectability | The guard uses weight metadata. An explicit Triton backend selection is resolved before the guard. |

[`tests/test_bitsandbytes_4bit_fp16_cancellation_12005.py`](../tests/test_bitsandbytes_4bit_fp16_cancellation_12005.py)
covers NF4/FP4, compressed and uncompressed scales, bias-free and finite-bias
cancellation, multiple output widths, the small-row dispatch boundary, a
strided batch, autocast, state-dict reload, weights outside FP16 range, input
and bias gradients, and CUDA-graph replay with changed input.

On NVIDIA GB10, 11,008 × 4096 BF16 decoding with compressed scales and
128-element blocks took 562.03 µs versus 694.90 µs for Triton. The isolated
scale expansion took 49.58 µs versus 68.27 µs. These are medians of 30
CUDA event measurements per implementation after five warmups with alternating
launch order. They exclude model execution. Those expansion timings describe
the fallback path retained for non-standard compressed state; standard native
decode now reads the nested metadata in its decode kernel. ROCm performance
remains unmeasured.

Forcing the unchanged fused GEMM with compressed 1024 × 1024 weights and
64-element blocks isolated how the new expansion affects a consumer. With
BF16 inputs, median latency fell from 128.85 to 111.81 µs for one row and
from 201.68 to 184.34 µs for 512 rows. These timings used the same protocol
and do not change automatic dispatch on NVIDIA hardware.

## Native CUDA decode scale and stride lifecycle

The native `cutlass_bnb_decode` launcher used to call `_absmax_fp32` for
compressed statistics and force a contiguous copy of the packed weight before
launch.  It now validates the packed, codebook and scale bounds before any
expansion, passes the nested metadata directly to a `COMPRESSED` decode kernel
variant when that metadata is standard contiguous FP32, and passes a uniform
flat byte stride for strided `uint8` packed weights.  Non-standard compressed
state still falls back to `_absmax_fp32`'s native or bounded portable FP32
expansion.  The kernel keeps the same separately rounded FP32 multiply and
offset add, so decoded bits match the previous expansion path.

| Contract | Before | After |
| --- | --- | --- |
| Compressed scale scratch | Full FP32 `[blocks]` vector per call | Nested metadata read in kernel; non-standard state falls back to `_absmax_fp32` |
| Strided packed weight | Full contiguous copy | Uniform flat byte stride passed to kernel |
| Persistent scratch | None | None |

See
[BitsAndBytes CUDA 4-bit decode scratch](kernel-scratch-lifecycle.md#bitsandbytes-cuda-4-bit-decode-scratch)
for the old/new diagrams, measured peaks and the benchmark script.

## Fused GEMM scale and stride lifecycle

The fused Triton GEMM used to call `_absmax_fp32` for compressed statistics and
to materialize contiguous copies of strided activations, packed weights,
codebooks and bias before launch.  It now receives the packed weight,
codebook, block scales and bias as flat streams with an element stride, and
reads the nested `uint8` scale index, nested codebook, nested scale and offset
inside the kernel.  When both the row width and the K tile are multiples of
`blocksize`, one scale is loaded per block and broadcast across its run;
otherwise each element load indexes the same stored metadata.  The portable
fallback expands compressed scales in 65,536-element chunks.  No expanded
scale vector or contiguous operand copy is retained after the call.

| Contract | Before | After |
| --- | --- | --- |
| Compressed scale scratch | Full FP32 `[blocks]` vector per call | Nested metadata read in kernel; fallback expands in bounded chunks |
| Strided activation | Full contiguous copy | Row and column strides passed to kernel |
| Strided packed weight, codebook, scale or bias | Full contiguous copy | Uniform flat stride passed to kernel |
| Persistent scratch | None | None |

See
[BitsAndBytes Triton 4-bit GEMM scratch](kernel-scratch-lifecycle.md#bitsandbytes-triton-4-bit-gemm-scratch)
for the old/new diagrams, measured peaks and the benchmark script.

## Wide-bias fallback scratch

When the stored bias is wider than the compute dtype (for example an FP32
bias on an FP16 4-bit layer), `BitsAndBytesLinear.forward` cannot narrow the
bias before the reduction.  The old fallback called `dequantize_weight()` and
`linear_wide_bias`, materializing the full dense weight and FP32 product plane
on every call.  The fallback now keeps the wide bias exact without that full
staging:

- Up to 2 decode rows, plus 3-4 rows for layers whose full weight is at least
  64 MiB, on NVIDIA CUDA with FP16 compute and an FP32 1-D bias: the vendor
  `matmul_4bit` takes an FP32 activation and the stored FP32 bias, accumulates
  in FP32, and casts once to the input dtype.  No dense weight is materialized.
  The vendor fast kernel requires `in_features` to be a multiple of the block
  size. Misaligned widths use FP32 row tiles when the shape admits tiling, or
  an explicit full FP32 decode otherwise. Both preserve the vendor fallback's
  weight precision before bias cancellation. Grad-enabled calls keep the
  differentiable full path.
- Larger output widths (`out_features > 4096`) whose full weight is at least
  48 MiB: `dequantize_4bit_rows` decodes aligned output-row tiles directly from
  the packed bytes and block scales, and `linear_wide_bias_tiled` adds the
  FP32 bias once per row chunk before rounding the output.  Decode uses a
  4096-column tile (6144 on Blackwell). The FP32 decode path starts from half
  that width to account for the larger elements and tiles only when an aligned
  tile fits the 64 MiB weight budget. Ada prefill uses a 2048-column tile.
  Blackwell prefill and unmeasured device families keep the full-weight path.
- Smaller layers, non-tileable bias shapes, FP64 bias and the remaining shapes
  keep the full-weight fallback; splitting them did not beat the full GEMM.

`dequantize_4bit_rows` uses the native compressed-scale decode helper on
NVIDIA CUDA and rebuilds a bounded nested `QuantState` for CPU and ROCm.  The
forward dispatch itself selects row tiling only on measured Ada and Blackwell
families, so CPU and ROCm forwards retain the full path.  No tile, product
plane or reconstructed weight survives the forward.

| Contract | Before | After |
| --- | --- | --- |
| Dense weight | Full `out_features x in_features` weight per call | Aligned vendor decode: none. Misaligned small decode: one FP32 tile where eligible, full FP32 decode otherwise. |
| FP32 product | Full `rows x out_features` plane | Row chunk bounded by the 24 MiB `linear_wide_bias_tiled` budget |
| Output dtype | Input dtype | Input dtype |
| Autograd | Differentiable full path | Grad-enabled calls keep the full path |
| Persistent state | None | None |

[`tests/test_bitsandbytes_wide_bias_scratch.py`](../tests/test_bitsandbytes_wide_bias_scratch.py)
covers independent FP64 parity for compressed and uncompressed scales in FP16
and BF16, forced multi-tile decode and prefill, partial trailing tiles, the
FP32-bias cancellation boundary across tile boundaries, small decode through
the vendor FP32 activation path, misaligned decode peak ceilings and
cancellation, the grad-enabled fallback, CUDA graph replay and the CPU
row-tile path.  The peak ceilings fail on the full-weight revision.

See
[BitsAndBytes 4-bit wide-bias fallback scratch](kernel-scratch-lifecycle.md#bitsandbytes-4-bit-wide-bias-fallback-scratch)
for the old/new diagrams, measured peaks and the benchmark script.
