# bitsandbytes 4-bit decoding

The standalone decoder reads a flat NF4 or FP4 stream and writes one
caller-owned dense weight. The fused GEMM consumes the same expanded scales
and decodes packed nibbles during its reduction. It never calls the dense
decoder. This change leaves the vendor CUDA default and ROCm GEMM gate intact.

```mermaid
flowchart LR
    A["Compressed scales"] --> B{"Native CUDA available?"}
    B -->|Yes| C["Expand codes and nested scales in CUDA"]
    B -->|No| D["Torch gather and broadcast"]
    C --> E["FP32 scales"]
    D --> E
    F["Uncompressed scales"] --> E
    E --> G["Standalone decode to caller output"]
    E --> H["Optional fused GEMM"]
```

| Contract | Behavior |
| --- | --- |
| Layout | Each byte holds the even element in its high nibble. Odd row widths continue across byte boundaries. A final unused low nibble is ignored. |
| Arithmetic | Scale expansion rounds FP32 multiplication before offset addition. The decoder multiplies the 16-entry codebook by FP32 block scales and rounds once to FP16, BF16 or FP32. |
| Dispatch | Native CUDA requires SM80+, CUDA Python bindings and NVRTC. Four decoded values share one scale when the block size is divisible by four. Other block sizes, ROCm and CPU use Torch. |
| Resources | No persistent decoded weights. CUDA allocates the requested output and the compressed metadata expansion. Portable decode bounds index scratch to chunks of at most 1,048,576 elements. |
| Execution | CUDA launches on the operand device and current stream with 64-bit element offsets. Empty output returns before launch. |
| Coverage | [Standalone checks](../tests/kernels/test_bitsandbytes_cuda_decode.py) cover short buffers, tails, replay and re-reading scales. [Packed layout tests](../tests/kernels/test_bitsandbytes_triton_odd_width.py) compare odd and strided operands against independent decoding. |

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
