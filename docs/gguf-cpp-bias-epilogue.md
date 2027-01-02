<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# GGUF C++ bias epilogue

The CPU and CUDA GGML backends return a quantized matrix product to
`GGUFCppKernel` or `GGUFCudaKernel`. A stored FP32 bias must be added before a
low-precision activation result is rounded. This flow was corrected in the
GGUF C++ bias epilogue PR. On CUDA, the GGML output may be FP32 even when
its product has already lost precision or overflowed. The output dtype
alone therefore cannot establish that adding bias to the native result is
accurate.

```mermaid
flowchart TD
    A["GGUFCudaKernel.forward"] --> M{"Bias present?"}
    M -- Yes --> N["Resolve shared packed weight"]
    N --> D
    M -- No --> B
    O["GGUFCppKernel native CPU path"] --> B["Run selected GGML matmul"]
    B --> C{"Bias and low-precision native output?"}
    C -- Yes --> D["Temporarily decode packed weight to FP32"]
    D --> E["FP32 matmul plus FP32 bias"]
    E --> F["Round once to activation dtype"]
    C -- No --> G["Add bias in native output dtype"]
    G --> F
    H["CPU Torch fallback"] --> I["Pass bias into fused or dense matmul"]
    I --> F
    J["Old flow"] --> K["Round native or Torch product before bias"]
    K --> L["Overflow or cancellation error"]
    classDef failure fill:#fdd,stroke:#c33
    class L failure
```

| Path | Before | After |
| --- | --- | --- |
| CPU GGML FP32 output | Converted product to FP16/BF16 before adding bias | Adds original bias in FP32, then rounds output once |
| GGML low-precision output | Added bias to an already rounded product | Recomputes this biased case with a temporary FP32 decoded weight |
| CUDA GGML FP32 output | Ran and discarded the native product before recomputing biased output | Forms the biased FP32 product directly from shared packed weight |
| CPU Torch fallback | Called fused/dense matmul without bias, then added it after rounding | Passes bias into the existing wide epilogue |
| CPU autotuning | Timed the product without bias | Times the complete biased path, including rare fallback |

The packed Q8_0 regression checks a 100000 product canceled by a -100000 FP32
bias against an independent FP64 decode and matmul. It covers GGML FP32 and
low-precision outputs and the CPU Torch fallback. The decoded FP32 weight is
temporary; the module retains only packed checkpoint buffers.

The CUDA regression also checks a finite 50000 product that GGML rounded to
49984, and the 100000 case with FP16, BF16, and FP32 activations. Biased CUDA
forwards resolve the canonical shared packed weight then go directly to the
temporary FP32 decode and matmul. No native ggml plan is needed for that
branch. Small layers still materialize one transient FP32 weight; large layers
reconstruct bounded output-feature tiles and row chunks, as described below.
No expanded weight survives the forward. Unbiased CUDA forwards keep the
native result.

On an RTX 4090 with PyTorch 2.15.0+cu132, the independent FP64 oracle for
Q8_0 at 1×32×1 gave zero for all four CUDA cases (FP16 activations 500 and
1000, BF16 1000, FP32 1000). The corrected outputs were exactly zero. Before
the fix, the corresponding FP16 outputs were -16 and `inf`, while the FP32
output was 12.5. With a synthetic FP16 Q8_0 1×1024×1024 layer, five
interleaved rounds of ten synchronized forwards measured median latencies of
0.050 ms before and 0.118 ms after the fix. The packed weight occupied
1,114,112 bytes; each corrected biased forward used a transient 4,194,304-byte
FP32 weight and retained zero dense-weight bytes afterward.

On CPU the native FP32 result is not mutated. The non-grad epilogue preallocates
the public-dtype result and adds the stored bias in bounded 2 MiB row chunks
instead of materializing a second full-width FP32 add plane beside the cast.
On a 2048-row `2048 x 8192` Q8_0 layer the isolated epilogue allocation peak
fell from 96.0 MiB to 34.0 MiB, the full forward allocation peak from 160.0 MiB
to 98.0 MiB, and median latency from 81.20 ms to 72.55 ms across three alternating runs (the shared host load varied widely); outputs stay
bitwise equal to the full-plane add. Grad-enabled calls keep the out-of-place
add. See [GGUF residual decoder, packer, epilogue and FP16 load scratch](kernel-scratch-lifecycle.md#gguf-residual-decoder-packer-epilogue-and-fp16-load-scratch).

## Exact-bias fallback tiling

`_ggml_exact_bias_product` used to build its own full FP32 decoded weight and
full FP32 product before adding the FP32 bias and rounding once.  It now narrows
the stored bias to FP32 and delegates to `GGUFTorchLinear._forward_wide_dequant`,
which tiles large layers into bounded output-feature tiles and row chunks while
keeping the same FP32 reduction, single output rounding, and no retained dense
weight.  Small layers, grad-enabled calls, and biases that cannot be sliced keep
the historical full-plane path.  A CPU low-precision native fallback also gains
the existing per-tile non-finite repair; finite outputs are unchanged.

The same commit A/B on an RTX 4090 (SM89, GPU 0, torch 2.15.0+cu132, Q8_0,
`2048 x 8192`, BF16, `bias=True`, six alternating rounds of ten synchronized
calls) measured:

| Rows | Peak before (MiB) | Peak after (MiB) | Median before (ms) | Median after (ms) | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 128.00 | 48.02 | 0.4059 | 0.2160 | 1.88x |
| 2048 | 152.13 | 104.13 | 1.7712 | 1.4968 | 1.18x |
| 4096 | 232.13 | 136.13 | 3.1885 | 2.9410 | 1.08x |

The noise floor was 3.0% for each row.  The full table, diagrams and CPU numbers
are in [GGUF dense fallback output-column tiling scratch](kernel-scratch-lifecycle.md#gguf-dense-fallback-output-column-tiling).
The regression is
[`tests/kernels/test_gguf_dense_tiling_memory.py`](../tests/kernels/test_gguf_dense_tiling_memory.py).
