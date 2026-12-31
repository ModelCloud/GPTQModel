# Swordfish kernel contract and wide-bias scratch

Swordfish is the Blackwell (SM100/SM103/SM110) weight-quantized GEMM family
used by `SwordfishLinear` and `AwqSwordfishLinear` under `BACKEND.SWORDFISH`.
The packed ABI v1 weight is `(NB, KB, words)` int32 block-linear: `kBlockN = 64`
columns and `kBlockK = 64` rows per block, with 512 int32 words per 4-bit block
and 1024 per 8-bit block. The packed weight, group scales, and optional
pre-scaled group zero points are the only retained weight state.

## Kernel contract

| Field | Contract |
| --- | --- |
| Operation | `D = A * W` for `A: [M, K]` in FP16/BF16 and `W` decoded in-register from the Swordfish ABI v1 packed weight, group scales and optional zero points. Accumulation is FP32 and the output rounds once to the activation dtype. The Python biased epilogue adds a checkpoint bias to a complete FP32 reduction and casts once; the bias is not narrowed to the activation dtype first. |
| Regimes | Decode `M = 1..127` (fused atomic, Stream-K and multi-tile kernels) and prefill `M >= 56` when the `tcgen05` grid fills the machine or `M >= 96`; dense-tier crossover above `M = 4096` (4-bit) or `M = 1024` (8-bit) on parts with at least 100 SMs, and later on smaller parts. MoE decode via `swordfish_moe_mm`. Group sizes `-1`, `32`, `64`, `128`; 4-bit and 8-bit weights; FP16 and BF16 activations. |
| Dispatch domain | `BACKEND.SWORDFISH` with `METHOD.GPTQ` (`FORMAT.GPTQ`) or `METHOD.AWQ` (`FORMAT.GEMM`); `K % 64 == 0`, `N % 64 == 0`; `K % 128 == 0` and `N % 128 == 0` for prefill; 8-bit prefill requires group size 128 and no zero points. The C++ launcher selects dense tier, prefill, or decode per call from `M`, `K`, `N`, SM count, dtype, bits, and group size. `dense_m_override` (typed `KernelConfig.swordfish_dense_m`) overrides the dense crossover; `deterministic=True` forces the non-atomic single-tile decode kernel. There is no environment switch. |
| Layouts | Packed weight `b_packed` int32 `[N/64, K/64, 512 or 1024]`; `group_scales` `[groups, N]` in activation dtype; optional `group_zps` `[groups, N]` in activation dtype; activation `[M, K]` contiguous row-major in activation dtype; output `[M, N]` row-major in activation dtype. The wide-bias path decodes whole 64-column packed blocks; scale and zero slices for a tile are contiguous column slices. |
| Numerics | FP32 accumulation in every tier; output dtype equals the activation dtype. The biased wide path computes an FP32 product and adds the stored bias in FP32 (or the wider bias dtype), then rounds once. Column tiling can select a different cuBLAS kernel than the single-panel GEMM, so the two are bounded within the `2e-3` inference acceptance gate rather than bitwise identical; the tiled vs FP64 oracle check is in `tests/kernels/test_swordfish_wide_bias_scratch.py`. |
| Determinism | `deterministic=True` selects the non-atomic single-tile decode kernel; default decode Stream-K/atomic and prefill tiers can reorder FP32 partial sums across runs. The packed weight, scales, zero points and outputs are deterministic for fixed inputs under the deterministic flag. |
| Architecture coverage | NVIDIA SM100/SM103/SM110 only (CUDA 12.8+ build with the Blackwell `a` suffix targets). The extension compiles those targets; this repository's available Ada (SM89) and consumer Blackwell (SM120) GPUs cannot execute the kernel. |
| Resources | Decode and prefill have no per-call Python staging beyond the packed activation copy. Prefill splits M into chunks whose activation footprint is capped near 12 MiB and reuses one call-local CUTLASS workspace across chunks; the default epilogue's workspace size is zero, so no allocation is made. The dense tier allocates a call-local `[K, N]` activation-dtype weight panel (residual, not changed here). The biased wide path bounds the reconstructed weight and FP32 product to panels of at most 1024 columns and a 64 MiB row-chunk budget for batches `>= 2048` rows; smaller batches and grad-enabled calls keep the single full-weight GEMM to preserve decode latency and autograd. |
| Runtime contract | `CONSTRAINTS.compile_level = EAGER`, `no KERNEL_FEATURE.GRAPH_CAPTURE`; custom ops have no fake/meta implementation. Streams are the current CUDA stream and the device guard follows the input tensor's ordinal. |
| Selectability | `BACKEND.SWORDFISH` selects the family; `KernelConfig.swordfish_dense_m` pins the dense-tier crossover and `KernelConfig.swordfish_deterministic` pins the deterministic decode kernel. The reference comparison is `BACKEND.GPTQ_TORCH` (or `BACKEND.AWQ_GEMM_TRITON` for AWQ) plus `linear_wide_bias`. |

The contract is mirrored in the native entry points
(`gptqmodel_ext/swordfish/libtorch_stable/quantization/swordfish/swordfish_mm.cu`,
`swordfish_prefill.cu`, `swordfish_dense_tier.cu`, and `swordfish_moe.cu`).

## Biased epilogue scratch

The Swordfish GEMM has no bias epilogue. A biased layer therefore reconstructs
the weight for one call, multiplies it into an FP32 product, adds the stored
bias to that complete reduction, and rounds once to the activation dtype. The
pre-fix wrapper reconstructed the whole `[K, N]` weight and held the whole
`[M, N]` FP32 product at once, so a `4096 x 4096` prefill held 32 MiB of weight
and 64 MiB of FP32 output before the final cast.

`_wide_bias_linear` now slices the packed weight and its scale / zero tables on
64-column block boundaries and calls `linear_wide_bias_tiled` (the same helper
used by Marlin and AWQ wide fallbacks). It tiles output columns into balanced
panels of at most 1024 columns and chunks rows under a 64 MiB FP32 product
budget. The final output tensor is still full size (it is returned to the
caller); only the
reconstructed weight and FP32 product are bounded.

```mermaid
flowchart LR
    subgraph OLD["Old biased forward"]
        X1["x: M x K"] --> W1["reconstruct full weight: K x N"]
        W1 --> G1["one FP32 GEMM: M x N"]
        G1 --> B1["add bias in place"]
        B1 --> O1["cast once to activation dtype"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["New biased forward (M 2048+)"]
        X2["x: M x K"] --> T2["output-column tiles, 1024 cols"]
        T2 --> W2["reconstruct K x 1024 panel"]
        W2 --> G2["row-chunked FP32 GEMM"]
        G2 --> B2["add bias slice in place"]
        B2 --> O2["copy into full output tile"]
    end
```

Smaller batches (`M < 2048`), grad-enabled calls, non-contiguous scale tables,
and non-tileable biases keep the original single-GEMM path. This preserves
decode latency: on an RTX 4090, decode peaks and medians were unchanged while
prefill peaks fell by 38-61% (see
[kernel scratch lifecycle](kernel-scratch-lifecycle.md#swordfish-wide-bias-column-tiling)).

Measured with `scripts/bench_swordfish_wide_bias_scratch.py`; the native
SM100/SM103/SM110 kernel was not executed on the available GPUs, so the
dequantizer is a call-local stand-in that allocates the same panels while the
GEMM, bias add, cast and block slicing are the real wrapper code.
