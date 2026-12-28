<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# FP8 W8A16 decode: exact codes, transposed view, FP32 scale epilogue

`TorchFP8Linear` stores E4M3/E5M2 codes plus a scale. The default
`FP8Config()` is weight-only W8A16: the packed weight is consumed by the
current matmul and activations stay in their input FP16/BF16 dtype. This page
describes how the layer feeds that GEMM without materialising a decoded weight
(#5146).

The pre-fix forward rebuilt the whole decoded weight on every call:

1. `weight.to(torch.float32)` — a 4 B/element write;
2. an in-place FP32 divide by the expanded scale — a read and a write;
3. `.to(activation_dtype)` — an FP32 read and an FP16 write;
4. `.transpose(0, 1).contiguous()` — a full transpose copy, needed only so
   `matmul_fp32_reduce` received an `[in, out]` operand.

That is about 23 B of traffic per weight element for a 1 B/element format,
before the GEMM. At batch-1 decode the weight traffic, not the GEMM, dominates.

## Old flow

```mermaid
flowchart TD
    A["TorchFP8Linear.forward"] --> B["_forward_dequant_matmul"]
    B --> C{"_native_gemm_eligible"}
    C -- "range-safe FP16/BF16 CUDA" --> D["dequantize_weight(dtype)"]
    C -- "not range-safe" --> E["dequantize_weight(FP32)<br/>FP32 matmul"]
    D --> F["_dequantize_native<br/>FP8 to FP32, FP32 divide,<br/>narrow, transpose copy"]
    F --> G["matmul_fp32_reduce"]
    E --> H["output.to(dtype)"]
    classDef cost fill:#fdd,stroke:#c00,color:#000
    class F cost
```

| Mechanism | Before (`902f1a42e`) |
| --- | --- |
| Decode entry | `_forward_dequant_matmul`, `gptqmodel/nn_modules/qlinear/fp8.py:938` |
| Full-weight decode | `dequantize_weight`, `:588` |
| Native arithmetic | `_dequantize_native`, `:628` |
| Transpose copy | `_dequantize_native`, `:628-669` |
| GEMM operand | contiguous `[in, out]` weight |

## New flow

The FP8 code is exact in FP16/BF16 (E4M3 has 3 mantissa bits, E5M2 has 2;
both dtypes hold at least 7). CUDA is assumed to qualify that cast; on ROCm,
where it was previously rejected wholesale, a once-per-process probe casts all
256 codes of the layer's format and compares them bit-for-bit with the CPU
cast before the lean path is taken (#5429). For a row or tensor scale, that
scale is constant across the reduction for each output row, so it can move to
the output:

`y = sum_k x_k * code_k / s = (sum_k x_k * code_k) / s`

The GEMM therefore runs on the `[out, in]` weight's transposed view with an
FP32 output, the scale is applied to that FP32 product, and the result is
rounded once. No decoded weight exists, and no transpose copy is made.
The FP32 output is required because the codes carry the inverse scale: the
unscaled product can exceed the activation dtype's finite range even when the
decoded weight is in range. The BF16 row/tensor GEMM sees only FP8 codes, so
the scaled output can remain finite even when an individual decoded weight
exceeds the FP32 range.

BF16 activations add a second range guard: an unscaled reduction can overflow
FP32 when a row's magnitude is large enough (`|x|max * |code|max * K` above
the FP32 headroom). The ordinary path keeps one `M`-row GEMM and passes its
FP32 product to `fp8_lean_epilogue`, which applies the scale and bias and
recomputes only the nonfinite elements in FP64 from the exact BF16 codes and
activations. The recompute runs in the same Triton launch, so no host read
decides a branch and the forward stays CUDA-graph capturable. On a CPU, when
Triton is unavailable, or inside a `torch.compile` trace where the opaque
launch cannot be traced, `_prescale_lean_activations` keeps the Torch split
path: it prepares large and small BF16 operands so the GEMM stays finite and
the epilogue restores both parts. That fallback is traceable and remains
bit-exact with the FP64 oracle for extreme rows.

Block scales vary per `(block_row, block_col)` and cannot be factored out of
the reduction. Those cast the exact codes to the activation dtype and divide
them in place with the scale kept in FP32; the mixed-dtype op promotes to FP32,
divides there and rounds once. That is the same arithmetic as
`weight.float() / scale` followed by `.to(dtype)`, without the FP32 weight
temporary or the transpose copy.

```mermaid
flowchart TD
    A["TorchFP8Linear.forward"] --> B["_forward_dequant_matmul"]
    B --> C{"_lean_epilogue_eligible"}
    C -- "row or tensor, BF16 or range-safe FP16" --> D["_forward_lean_scaled_matmul<br/>cast codes, mm on .t(),<br/>FP32 output scale"]
    C -- "range-safe block" --> E["cast codes, in-place FP32-opmath divide,<br/>mm on .t()"]
    C -- "native cast not bit-exact, E8M0,<br/>autocast, zero scale, padded block,<br/>autograd, not range-safe" --> F["dequantize_weight<br/>reference path"]
    D --> D1{"BF16, eager or captured, Triton available"}
    D1 -- "yes" --> D2["one M-row FP32 GEMM<br/>fp8_lean_epilogue: scale + bias<br/>repair nonfinite elements in FP64"]
    D1 -- "no" --> D3["_prescale_lean_activations<br/>two M-row operands, FP32 epilogue"]
    D2 --> G["BF16 output, rounded once"]
    D3 --> G
    E --> H["matmul_fp32_reduce"]
    F --> I["existing dequantize-then-matmul"]
    classDef fallback fill:#ffd,stroke:#a60,color:#000
    classDef repair fill:#e8f,stroke:#60a,color:#000
    class F,I fallback
    class D3 fallback
    class D2 repair
```

| Mechanism | After |
| --- | --- |
| Decision | `_lean_epilogue_eligible`, `gptqmodel/nn_modules/qlinear/fp8.py:1091` |
| Lean decode | `_forward_lean_scaled_matmul`, `:1387` |
| Entry point | `_forward_dequant_matmul`, `:1517` |
| Row/tensor operand | `codes.t()` view, `:1453` |
| BF16 ordinary epilogue | `fp8_lean_epilogue`, `gptqmodel/utils/fp8_lean_triton.py:140` |
| BF16 fallback split | `_prescale_lean_activations`, `fp8.py:1482` |
| Block scale | in-place FP32-opmath divide, `:1429-1430` |
| Reference path | `dequantize_weight` + `matmul_fp32_reduce`, unchanged |

## BF16 range-guard contract

| Field | Contract |
| --- | --- |
| Operation | `y = (x @ codes.T) / s` for inverse scales or `y = (x @ codes.T) * s` for multiplier scales, plus optional FP32 bias, rounded once to BF16. |
| Regimes | Any `M` (decode `M=1` through large prefill); row and tensor scales; inverse and multiplier semantics; `K` from the layer's `in_features`. |
| Dispatch domain | `x.dtype == bfloat16`, non-empty `x`, row or tensor scale, `not _is_compiling()`, a Triton-capable CUDA/ROCm device, and no higher-than-1-D bias. Everything else keeps the Torch prescale split path; FP16 and empty batches keep the plain single-GEMM epilogue. |
| Layouts | Codes are `[out, in]` FP8 cast in place to BF16 for this call; activations and codes accept arbitrary 2-D strides; row scale is `[out]`, tensor scale is scalar; output is contiguous BF16 `[M, out]`. |
| Numerics | Ordinary elements use one FP32 GEMM plus FP32 scale/bias and one BF16 cast. Nonfinite elements are recomputed in FP64 from the exact BF16 codes and activations, then scaled and biased in FP64 before the BF16 cast. Ordinary outputs stay within the FP64 oracle at the FP16/BF16 rounding limit; extreme rows match the FP64 oracle. |
| Determinism | No atomics; the same input, layout and device produce bit-identical output. The repair path is element-local and does not change reduction order. |
| Arch coverage | CUDA and ROCm paths exercised; other accelerators keep the Torch fallback. |
| Resources | One temporary FP32 `[M, out]` product per forward and a BF16 output; no decoded weight or persistent workspace. The FP64 repair loop runs only for tiles containing nonfinite elements. |
| Runtime contract | No host sync or data-dependent Python branch; supports explicit CUDA-graph capture. `torch.compile` traces use the Torch fallback because the Triton launch is opaque to dynamo. |
| Selectability | n/a; internal epilogue of `TorchFP8Linear`'s lean path. The Torch prescale path is the reference fallback when compiling or when Triton is unavailable. |

## Failure and ambiguity contract

| Situation | Behaviour |
| --- | --- |
| Decoded weights exceed the finite range for FP16 or for BF16 block scales | reference FP32 dequant + FP32 matmul |
| Zero inverse scale | reference path; the epilogue cannot reproduce `0/0` rows |
| Block scale shape does not match the weight | reference path; padded/cropped scales keep `_expanded_scale_inv` |
| `float8_e8m0fnu` | reference path; its CUDA cast produces NaNs |
| Native FP8 cast not bit-exact, or unmeasured in a capture/trace | reference path; CUDA casts are qualified, ROCm is measured once per process (#5429) |
| Autocast active | reference path; the GEMM operands are narrowed by autocast |
| Autograd needs the wide-GEMM `Function` | reference path |
| Native cast previously disabled | reference path |

The lean gate is evaluated per call from host-visible state only, so a module
that moves, reloads or changes its payload re-evaluates it. The range and
zero-scale facts are derived from the packed scale and cached until the payload
changes (`_invalidate_compiled`).

## Storage contract

`_forward_lean_scaled_matmul` allocates the cast codes for the current call and
releases them when the call returns. Block scaling mutates that fresh tensor in
place; it never mutates the packed weight. No decoded tensor is stored in a
module attribute, buffer, closure or compiled graph constant, so repeated
forwards re-read the packed payload and observe any mutation of it.

## Validation

| Test | Invariant |
| --- | --- |
| `tests/kernels/test_fp8_lean_decode_5146.py::test_fp8_lean_decode_matches_fp64_oracle` | Row/tensor epilogue and block in-dtype divide match an independent FP64 oracle for tensor/row/block scales, inverse and multiplier semantics, FP16 and BF16, at M=1 and M=257; the pre-fix path is not more accurate |
| `tests/kernels/test_fp8_lean_decode_5146.py::test_fp8_lean_decode_retains_only_packed_weights` | Repeated forwards leave only FP8 codes, FP32 scales and the FP32 bias; no decoded weight is materialised |
| `tests/kernels/test_fp8_lean_decode_5146.py::test_fp8_lean_decode_does_not_regress_to_fp32_roundtrip` | A 4096x14336 M=1 layer stays within 1.8x of the cast + GEMM + epilogue emulation and 6x of dense FP16 |
| `tests/kernels/test_fp8_bf16_lean_10896.py::test_fp8_bf16_ordinary_lean_path_does_not_double_gemm_rows` | Ordinary BF16 rows run one `M`-row GEMM and match the FP64 oracle at M=1 and M=256 |
| `tests/kernels/test_fp8_bf16_lean_10896.py::test_fp8_bf16_mixed_range_repairs_extreme_rows_against_fp64_oracle` | Ordinary and extreme rows in one batch match the FP64 oracle for row/tensor, inverse/multiplier and bias cancellation |
| `tests/kernels/test_fp8_bf16_lean_10896.py::test_fp8_bf16_lean_path_is_cuda_graph_capturable` | Eager and captured BF16 forwards match before and after replay with changed input |
| `tests/kernels/test_fp8_bf16_lean_10896.py::test_fp8_bf16_lean_path_is_fullgraph_compilable` | The compile-time Torch fallback traces as one graph and matches eager |
| `scripts/benchmark_fp8_bf16_lean_10896.py` | Interleaved A/B and FP64-oracle check for M=1, 256 and 2048 ordinary BF16 rows |
| `tests/kernels/test_fp8_kernel.py::test_fp8_default_forward_is_w8a16` | Default W8A16 output matches the FP64 oracle at `rtol=atol=2e-3` |
| `tests/test_fp8_native_cast_probe_5429.py` | The cast probe covers all 256 codes of all four FP8 formats, caches one verdict per device/dtype pair, stays unmeasured (and uncached) during capture/tracing, and the lean gate follows the verdict |
| `tests/test_fp8_dequant_inplace.py` | The reference `_dequantize_native` arithmetic is unchanged |
| `scripts/benchmark_fp8_decode_5146.py --check` | Manual/CI ratio check for the Llama-3.1-8B projection shapes |

Measured on an RTX 4090 (sm_89, torch 2.15.0+cu132), M=1, 4096x14336:
dense FP16 96.9 us, pre-fix FP8 1552 us, lean FP8 299 us (5.2x faster than
pre-fix, 3.1x dense). The remaining cost is the per-call code cast; a fused
W8A16 FP8 kernel is the follow-up that would remove it.

For the BF16 range guard (#10896), 2048x2048 with all-ones codes and inverse
scale 128, the single-GEMM epilogue reduced median M=1 from 0.258 ms to
0.051 ms and M=256 from 0.250 ms to 0.065 ms on CUDA; the same fixture on
ROCm moved from 0.322/0.449 ms to 0.078/0.109 ms. The independent FP64 oracle
stayed exact in every cell.

Introduced for issue #5146.
