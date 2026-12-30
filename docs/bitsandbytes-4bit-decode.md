# bitsandbytes 4-bit decoding

The standalone decoder reads a flat NF4 or FP4 stream and writes one
caller-owned dense weight.  The fused GEMM decodes packed nibbles during its
reduction and reads compressed block scales directly from the nested
codebook/scale metadata; only non-standard compressed state falls back to the
chunked FP32 expansion.  It never calls the dense decoder.  This change leaves
the vendor CUDA default and ROCm GEMM gate intact.

```mermaid
flowchart LR
    A["Compressed scales"] --> B{"Native CUDA available?"}
    B -->|Yes| C["Expand codes and nested scales in CUDA"]
    B -->|No| D["Torch gather and broadcast"]
    C --> E["FP32 scales"]
    D --> E
    F["Uncompressed scales"] --> E
    E --> G["Standalone decode to caller output"]
    A --> H["Fused Triton GEMM reads nested metadata directly"]
    F --> H
```

| Contract | Behavior |
| --- | --- |
| Layout | Each byte holds the even element in its high nibble. Odd row widths continue across byte boundaries. A final unused low nibble is ignored. |
| Arithmetic | Scale expansion rounds FP32 multiplication before offset addition. The decoder multiplies the 16-entry codebook by FP32 block scales and rounds once to FP16, BF16 or FP32. |
| Dispatch | Native CUDA requires SM80+, CUDA Python bindings and NVRTC. Four decoded values share one scale when the block size is divisible by four. Other block sizes, ROCm and CPU use Torch. |
| Resources | No persistent decoded weights. CUDA decode allocates the requested output and the compressed metadata expansion; the Triton fused GEMM reads nested scales directly and passes operand strides without contiguous copies. Portable decode bounds index scratch to chunks of at most 1,048,576 elements. |
| Execution | CUDA launches on the operand device and current stream with 64-bit element offsets. Empty output returns before launch. |
| Coverage | [Standalone checks](../tests/kernels/test_bitsandbytes_cuda_decode.py) cover short buffers, tails, replay and re-reading scales. [Packed layout tests](../tests/kernels/test_bitsandbytes_triton_odd_width.py) compare odd and strided operands against independent decoding. [Scratch tests](../tests/kernels/test_bitsandbytes_triton_scratch.py) cover compressed-scale peak ceilings, FP64 parity and graph replay. |

On NVIDIA GB10, 11,008 × 4096 BF16 decoding with compressed scales and
128-element blocks took 562.03 µs versus 694.90 µs for Triton. The isolated
scale expansion took 49.58 µs versus 68.27 µs. These are medians of 30
CUDA event measurements per implementation after five warmups with alternating
launch order. They exclude model execution. ROCm performance remains unmeasured.

Forcing the unchanged fused GEMM with compressed 1024 × 1024 weights and
64-element blocks isolated how the new expansion affects a consumer. With
BF16 inputs, median latency fell from 128.85 to 111.81 µs for one row and
from 201.68 to 184.34 µs for 512 rows. These timings used the same protocol
and do not change automatic dispatch on NVIDIA hardware.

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
