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
| Resources | Prepack writes directly into the final `(NB, KB, 512 or 1024)` block layout: GPTQ uses the Marlin tile permutation without a flat Marlin plane, and AWQ reads one 64 x 64 N-packed block at a time into 2 KiB of shared memory without a GPTQ staging plane. Decode and prefill have no per-call Python staging beyond the packed activation copy. Prefill splits M into chunks whose activation footprint is capped near 12 MiB and reuses one call-local CUTLASS workspace across chunks; the default epilogue's workspace size is zero, so no allocation is made. The dense tier dequantizes one `[K, panel]` activation-dtype weight panel at a time (0 = full width, otherwise a 64-column block-aligned width from `_swordfish_dense_panel_plan`; K-heavy and 4-bit wide-N layers cap the panel at the largest power of two within 16 MiB, at least 512 columns). The biased wide path bounds the reconstructed weight and FP32 product to panels of at most 1024 columns and a 64 MiB row-chunk budget for batches `>= 2048` rows; smaller batches and grad-enabled calls keep the single full-weight GEMM to preserve decode latency and autograd. |
| Runtime contract | `CONSTRAINTS.compile_level = EAGER`, `GRAPH_CAPTURE is absent from SUPPORTS`; custom ops have no fake/meta implementation. Streams are the current CUDA stream and the device guard follows the input tensor's ordinal. |
| Selectability | `BACKEND.SWORDFISH` selects the family; `KernelConfig.swordfish_dense_m` pins the dense-tier crossover and `KernelConfig.swordfish_deterministic` pins the deterministic decode kernel. The `swordfish_mm` op accepts an explicit `dense_panel_cols` (0 = full width), which the Python wrapper derives from the K/N/bit-width policy. The reference comparison is `BACKEND.GPTQ_TORCH` (or `BACKEND.AWQ_GEMM_TRITON` for AWQ) plus `linear_wide_bias`. |

The contract is mirrored in the native entry points
(`gptqmodel_ext/swordfish/libtorch_stable/quantization/swordfish/swordfish_mm.cu`,
`swordfish_prefill.cu`, `swordfish_dense_tier.cu`, and `swordfish_moe.cu`).

## Prepack scratch

`swordfish_prepack_B` used to allocate a flat Marlin repack plane and then
retile it into a second full Swordfish block buffer. `AwqSwordfishLinear.post_init`
additionally staged a full GPTQ-packed plane through
`repack_awq_packed_to_gptq`, so AWQ prepack held three packed-weight planes at
once. The repack kernel now writes each k16 x n64 tile directly into its
Swordfish block offset, and the new `swordfish_prepack_awq_B` op reads AWQ's
N-packed words one 64 x 64 block at a time and writes the final block words
directly. The existing `swordfish_prepack_B` signature and packed layout are
unchanged; the new op is exposed by
`gptqmodel/utils/swordfish.py` and consumed by `AwqSwordfishLinear.post_init`.

```mermaid
flowchart LR
    subgraph OLD["Old Swordfish prepack"]
        Q0["GPTQ qweight: K/4 x N"] --> M0["gptq_marlin_repack<br/>flat Marlin plane"]
        A0["AWQ qweight: K x N/8"] --> R0["repack_awq_packed_to_gptq<br/>full GPTQ staging plane"]
        R0 --> M0
        M0 --> T0["retile_marlin_to_blocks<br/>full Swordfish output"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["New Swordfish prepack"]
        Q1["GPTQ qweight: K/4 x N"] --> P1["cutlass_swordfish_prepack_gptq_kernel<br/>direct block write"]
        A1["AWQ qweight: K x N/8"] --> P2["cutlass_prepack_awq4_to_blocks<br/>direct block write"]
        P1 --> O1["Swordfish output: NB x KB x 512 or 1024 words"]
        P2 --> O1
    end
```

| Path | K x N | Peak before (MiB) | Peak after (MiB) | Before (us) | After (us) |
| --- | --- | ---: | ---: | ---: | ---: |
| GPTQ 4-bit | 4096 x 4096 | 16.00 | 8.00 | 28.4 | 21.8 |
| GPTQ 4-bit | 4096 x 11008 | 43.00 | 21.50 | 59.3 | 43.2 |
| GPTQ 4-bit | 14336 x 4096 | 56.00 | 28.00 | 99.8 | 49.1 |
| GPTQ 8-bit | 4096 x 4096 | 32.00 | 16.00 | 70.7 | 60.1 |
| GPTQ 8-bit | 4096 x 11008 | 86.00 | 43.00 | 213.5 | 144.7 |
| GPTQ 8-bit | 14336 x 4096 | 112.00 | 56.00 | 288.2 | 187.0 |
| AWQ 4-bit | 4096 x 4096 | 24.00 | 8.00 | 2928.2 | 16.7 |
| AWQ 4-bit | 4096 x 11008 | 64.50 | 21.50 | 8541.6 | 31.0 |
| AWQ 4-bit | 14336 x 4096 | 84.00 | 28.00 | 10137.9 | 37.3 |

Measured with `scripts/bench_ab.py` on an idle RTX 4090 (SM89, torch
2.15.0+cu132) using standalone SM89 builds of the old and new prepack kernels;
the observed noise floor was 3.0-5.8%. The full SM100/SM103/SM110 extension was
not executed on Ada. Bitwise parity covered GPTQ 4-bit and 8-bit, a permuted
4-bit case, and AWQ 4-bit shapes from 64x64 through 512x1024, plus an
independent Torch layout oracle. The forward path is unchanged; see the
[kernel scratch lifecycle](kernel-scratch-lifecycle.md#swordfish-prepack-scratch)
for the full table, forward A/B numbers, and regression references.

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

## Dense-tier column panels

The dense tier used to allocate the full `[K, N]` dequantized weight before
its cuBLAS GEMM (`86 MiB` for a `4096 x 11008` FP16 layer, `112 MiB` for
`14336 x 4096`). `swordfish_mm` now passes an explicit block-aligned
`dense_panel_cols` to `swordfish_dense_tier_mm`, which dequantizes one
`[K, panel]` panel and issues one cuBLAS GEMM into the matching output column
slice. The final output remains full size.

The Python planner keeps the full width for square/near-square layers and for
8-bit wide-N layers, where the narrower cuBLAS shape regressed measured
latency. It tiles K-heavy layers (`K >= 2N`) and 4-bit wide-N layers
(`N > 2K`) with power-of-two panel widths within a 16 MiB budget and at least
512 columns; every panel and the final remainder are 64-column block aligned.

```mermaid
flowchart LR
    subgraph OLD["Old dense tier"]
        X0["x: M x K"] --> W0["dequant full weight: K x N"]
        W0 --> G0["one cuBLAS GEMM: M x N"]
        G0 --> O0["output: M x N"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["New dense tier"]
        A1["swordfish_mm"] --> V1["validate dense_panel_cols"]
        V1 --> P1["panel loop: K x panel_cols"]
        V1 -.->|"invalid width"| F1["STD_TORCH_CHECK failure"]
        X1["x: M x K"] --> G1["cuBLAS GEMM into output column slice"]
        P1 --> D1["cutlass_swordfish_dequant_dense_kernel<br/>64-column block slice"]
        D1 --> G1
        G1 -->|"next panel"| P1
        G1 --> O1["output: M x N"]
    end
    classDef failure fill:#f8d7da,stroke:#b00020,color:#000
    class F1 failure
```

On an idle RTX 4090 with standalone SM89 builds of the old and new native
sources (the SM100 extension could not execute on Ada), peak `K x N` weight
scratch fell from `112 MiB` to `14 MiB` for `14336 x 4096` 4-bit, and from
`86 MiB` to `16 MiB` for `4096 x 11008` 4-bit. Measured prefill rows were
faster or within the 3-5% noise floor; square and 8-bit wide-N control shapes
kept the full-width GEMM unchanged. The full table, boundary oracle checks and
measurement conditions are in
[kernel scratch lifecycle](kernel-scratch-lifecycle.md#swordfish-dense-tier-column-panels).
