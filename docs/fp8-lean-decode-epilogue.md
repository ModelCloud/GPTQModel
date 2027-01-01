<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# FP8 W8A16 decode: exact codes, transposed view, wide scale epilogue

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
exceeds the FP32 range. With a bias, the Torch BF16 fallback restores the unscaled
product, applies the weight scale and adds the bias in FP64 before rounding to
BF16. A product such as `2**128` can then cancel with a bias of `-2**127`.
The CPU FP32 fallback retries a nonfinite bias-added BF16 result with a
fresh FP64 decode from the stored FP8 codes, followed by FP64 reduction
and bias addition. Reusing a decoded FP32 weight would preserve any infinity
introduced by scaling before the reduction.

BF16 activations add a second range guard: an unscaled reduction can overflow
FP32 when a row's magnitude is large enough (`|x|max * |code|max * K` above
the FP32 headroom). `fp8_lean_prescale` uses a power-of-two shift on rows above
that bound and emits one `M`-row operand. After the GEMM, `fp8_lean_epilogue`
restores those rows in FP64 before applying the weight scale and bias. It also
uses FP64 scale and bias arithmetic for near cancellation. The prescale kernel
withholds small terms at risk of underflow. The epilogue sums them separately
in FP64 after the large-term GEMM has completed, preserving them when large
terms cancel. Nonfinite results recompute the dot from the original operands.
Both native CUDA kernels make these decisions on device, including during graph replay.

Output columns are independent in that reduction, so `_forward_lean_scaled_matmul`
no longer casts the whole weight or holds the whole FP32 product.  It selects a
bounded output-column tile (`_lean_tile_columns`) and runs
`fp8_lean_epilogue_tiled`: cast the weight panel, run one FP32 GEMM for that
panel, and write the epilogue result into the strided output view
`out[:, start:stop]`.  The epilogue kernel takes an explicit output row stride
`os`, so the returned contiguous `[M, out]` tensor is filled without a second
copy.  The prescaled activation operand and final output stay whole.

The prior Torch flow used `_prescale_lean_activations` to concatenate large
and small BF16 contributions into a `2M`-row operand for one GEMM and restore
each contribution in the epilogue. That flow serves compile traces, input
widths beyond 32768, unavailable CUDA kernels, and bias gradients. CPU
uses the portable dequantize-then-matmul path.

The Torch fallback writes both parts directly into the operand in row tiles.
Previously each magnitude tile and its mask stayed live into the next iteration.
The comparison now releases the magnitude tile before combining masks, and
the last masked write releases the mask before the next tile.

```mermaid
flowchart LR
    A["BF16 row tile"] --> B["Compute magnitude and restore factor"]
    B --> C["Compare and release magnitude"]
    C --> D["Combine masks and write both parts"]
    D --> E["Release mask"]
    E -->|more rows| A
    E -->|done| F["Return operand and restore factors"]
```

Block scales vary per `(block_row, block_col)` and cannot be factored out of
the reduction. Those cast the exact codes to the activation dtype and divide
them in place with the scale kept in FP32; the mixed-dtype op promotes to FP32,
divides there and rounds once. That is the same arithmetic as
`weight.float() / scale` followed by `.to(dtype)`, without the FP32 weight
temporary or the transpose copy.  Native NVIDIA block payloads instead use the
one-pass decode and fused W8A16 product in
[FP8 block-scale decode](fp8-block-scale-decode.md); the single-pass decode
bounds its decoded weight and FP32 product with
[output-column panels](kernel-scratch-lifecycle.md#fp8-block-scale-decode-output-column-tiling).

```mermaid
flowchart TD
    A["TorchFP8Linear.forward"] --> B["_forward_dequant_matmul"]
    B --> C{"_lean_epilogue_eligible"}
    C -- "row or tensor, BF16 or range-safe FP16" --> D["_forward_lean_scaled_matmul<br/>cast codes, mm on .t(),<br/>FP32 reduction"]
    C -- "range-safe block" --> E["cast codes, in-place FP32-opmath divide,<br/>mm on .t()"]
    C -- "native cast not bit-exact, E8M0,<br/>autocast, zero scale, padded block,<br/>autograd, not range-safe" --> F["dequantize_weight<br/>reference path"]
    D --> D1{"BF16, eager or captured, supported width and bias,<br/>native CUDA kernels available"}
    D1 -- "yes" --> P["fp8_lean_prescale<br/>shift high-magnitude rows"]
    P --> T{"_lean_tile_columns<br/>full panel within budget?"}
    T -- "yes" --> D2["full-width cast + one M-row FP32 GEMM"]
    T -- "no" --> TL["fp8_lean_epilogue_tiled<br/>per tile: cast codes, FP32 GEMM,<br/>epilogue into out[:, start:stop]"]
    D2 --> S["fp8_lean_epilogue<br/>restore, scale and add bias"]
    TL --> S2["cutlass_fp8_lean_epilogue<br/>same repair per output tile"]
    S --> R{"Nonfinite result or small terms<br/>at risk from the shift"}
    S2 --> R
    R -- "yes" --> W["FP64 repair from original operands<br/>withheld small terms or nonfinite dot"]
    W --> G["BF16 output, rounded once"]
    R -- "no" --> G
    D1 -- "no" --> D3["Torch epilogue<br/>_prescale_lean_activations for BF16"]
    D3 --> G2["FP64 scale and bias for biased BF16<br/>Round to activation dtype"]
    TL -- "unsupported width/stride" --> X["RuntimeError / ValueError<br/>caller keeps Torch fallback"]
    E --> H["matmul_fp32_reduce"]
    F --> I["existing dequantize-then-matmul"]
    classDef fallback fill:#ffd,stroke:#a60,color:#000
    classDef repair fill:#e8f,stroke:#60a,color:#000
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class F,I fallback
    class D3 fallback
    class W repair
    class X failure
```

| Mechanism | Before | After |
| --- | --- | --- |
| BF16 row/tensor GEMM | `2M`-row operand from `_prescale_lean_activations` | `M`-row operand from `fp8_lean_prescale` in `_forward_lean_scaled_matmul`, `gptqmodel/nn_modules/qlinear/fp8.py:1387` |
| BF16 range protection | Restore the large and small partial products | Restore shifted rows and repair exceptional elements in `fp8_lean_epilogue`, `gptqmodel/utils/fp8_lean_cuda.py` |
| BF16 code cast and FP32 product | Whole `[out, in]` cast plus `[M, out]` FP32 product | Power-of-two output-column tiles under `_FP8_LEAN_TILE_*`; `fp8_lean_epilogue_tiled` writes into one strided output |
| Torch BF16 fallback | `_prescale_lean_activations` | `_prescale_lean_activations`, `gptqmodel/nn_modules/qlinear/fp8.py:1501` |

## BF16 range-guard contract

| Field | Contract |
| --- | --- |
| Operation | `y = (x @ codes.T) / s` for inverse scales or `y = (x @ codes.T) * s` for multiplier scales, plus optional FP32 bias, rounded once to BF16. |
| Regimes | Any `M` (decode `M=1` through large prefill); row and tensor scales; inverse and multiplier semantics; `K` from the layer's `in_features`. Output-column tiles use 48 MiB total / 32 MiB code budgets for `M <= 256`, and 64 MiB / 64 MiB above that. |
| Dispatch domain | A nonempty BF16 call on the row/tensor lean path, input width 1–32768, outside `torch.compile`, with NVIDIA SM80+, CUDA Python bindings and NVRTC, and a scalar or 1-D bias that requires no gradient. An absent bias is supported. The full-width path runs when the whole code+product panel fits the row budget; otherwise a power-of-two tile width (4096 down to 512, 128 fallback) is chosen from the budgets. |
| Layouts | The `[out, in]` FP8 codes use a call-local BF16 cast, now per output-column tile. Activations and codes accept arbitrary 2-D strides. Scale and bias may be per output feature or broadcast from one element. Output is contiguous BF16 `[M, out]`; the tiled epilogue writes a row-strided view of it. |
| Numerics | One FP32 GEMM per output-column tile. Shifted rows and near bias cancellation use FP64 restore, scale and bias arithmetic. The epilogue sums withheld small terms separately and recomputes nonfinite elements in FP64 before rounding to BF16. Tiling can select a different cuBLAS reduction order for the FP32 sum; measured BF16 results differ from the full-width path by at most one BF16 ULP and keep the same FP64-oracle error class. |
| Determinism | The repair is element-local, without atomics. The tile width depends only on `(rows, out_features, in_features)`, so a shape uses one deterministic reduction order. The FP64 repair and the FP32 GEMM can use different reduction orders. |
| Arch coverage | Native prescale tested on NVIDIA GB10. ROCm, older GPUs and installations without CUDA bindings use the Torch fallback. |
| Resources | A temporary BF16 `[M, in]` prescaled operand, one FP32 restore factor per row, one bounded `[C, in]` BF16 code tile and `[M, C]` FP32 product per tile, and the BF16 `[M, out]` output. Each CUDA thread repairs its own output when a nonfinite dot or withheld terms require it. One CUDA block reduces each row on the current stream. Aligned 32768-wide rows use 128-bit loads and stores. Misaligned rows use scalar accesses. Non-unit column strides require a contiguous input copy. |
| Runtime contract | No host sync or data-dependent Python branch; supports explicit CUDA-graph capture. `torch.compile` traces use the Torch fallback because the CUDA launch is opaque to dynamo. |
| Selectability | n/a; internal epilogue of `TorchFP8Linear`'s lean path. The Torch prescale path is the reference fallback when compiling or when native CUDA is unavailable. |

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

## Row and tensor scales beyond the FP32 decode range

| Torch fallback | Before | After |
| --- | --- | --- |
| FP32 range established | FP32 decode, reduction and bias | FP32 decode, reduction and bias |
| Row/tensor weight bound exceeds FP32 or is unavailable during trace/capture | FP32 decode can overflow before the dot product | FP64 reduction, scale and bias in `_forward_wide_matmul` |

A finite out-of-range bound lets the FP64 path apply the scale to the reduced
output. An unbounded or unknown range requires applying the scale to each code
before the dot product. This preserves IEEE division behavior for zero inverse
scales, including when other rows in the same payload need the extra range.
The path adds the checkpoint bias before casting to the input dtype. It serves
any batch size reaching the Torch fallback with row or tensor E4M3/E5M2 weights
and an unknown or out-of-range bound. Devices without FP64 execute this fallback
on CPU and return the result to the input device.

The temporary decoded operand uses eight bytes per weight element, plus the
FP32 cast during conversion. For a differentiable forward, activation
checkpointing keeps the packed operands for recomputation during backward.
The fallback uses Torch reductions with backend-dependent floating-point
rounding. It reads no scale values on the host during CUDA/ROCm graph capture.

## Storage contract

`_forward_lean_scaled_matmul` allocates the cast codes for the current call and
releases them when the call returns.  When output-column tiling is active, each
tile's code panel and FP32 product are released before the next tile is
allocated.  The portable block branch checks native eligibility before casting
anything and, when the native single-pass path is unavailable, decodes one
block-aligned output-column panel at a time under the same 80 MiB combined
budget.  Block scaling mutates that fresh tensor in place; it never mutates the
packed weight.  No decoded tensor is stored in a module attribute, buffer,
closure or compiled graph constant, so repeated forwards re-read the packed
payload and observe any mutation of it.

## Validation

| Test | Invariant |
| --- | --- |
| `tests/kernels/test_fp8_lean_decode_5146.py::test_fp8_lean_decode_matches_fp64_oracle` | Row/tensor epilogue and block in-dtype divide match an independent FP64 oracle for tensor/row/block scales, inverse and multiplier semantics, FP16 and BF16, at M=1 and M=257; the pre-fix path is not more accurate |
| `tests/test_fp8_bias_range.py::test_fp8_epilogue_cancels_scaled_overflow_with_bias` | Finite bias cancellation for both signs and scale semantics, with a finite-product control, on the CPU FP32 fallback and GPU BF16 lean path |
| `tests/kernels/test_fp8_lean_decode_5146.py::test_fp8_lean_decode_retains_only_packed_weights` | Repeated forwards leave only FP8 codes, FP32 scales and the FP32 bias; no decoded weight is materialised |
| `tests/kernels/test_fp8_lean_decode_5146.py::test_fp8_lean_decode_does_not_regress_to_fp32_roundtrip` | A 4096x14336 M=1 layer stays within 1.8x of the cast + GEMM + epilogue emulation and 6x of dense FP16 |
| `tests/kernels/test_fp8_bf16_lean_10896.py::test_fp8_bf16_lean_path_does_not_double_gemm_rows` | Ordinary and high-magnitude BF16 rows run one `M`-row GEMM and match the FP64 oracle at M=1 and M=256 |
| `tests/kernels/test_fp8_bf16_lean_10896.py::test_fp8_bf16_mixed_range_repairs_extreme_rows_against_fp64_oracle` | Ordinary and extreme rows in one batch match the FP64 oracle for row/tensor, inverse/multiplier and bias cancellation |
| `tests/kernels/test_fp8_bf16_lean_10896.py::test_fp8_bf16_mixed_range_keeps_small_term_between_cancelling_large_terms` | A tiny activation survives cancellation between high-magnitude contributions in the same dot |
| `tests/kernels/test_fp8_bf16_lean_10896.py::test_fp8_bf16_lean_path_is_cuda_graph_capturable` | Eager and captured BF16 forwards match before and after replay with changed input |
| `tests/kernels/test_fp8_bf16_lean_10896.py::test_fp8_bf16_lean_path_is_fullgraph_compilable` | The compile-time Torch fallback traces as one graph and matches eager |
| `scripts/benchmark_fp8_bf16_lean_10896.py` | Interleaved A/B and FP64-oracle check for M=1, 256 and 2048, with `--activation` for high-magnitude fixtures |
| `tests/kernels/test_fp8_lean_tile_scratch.py::test_fp8_lean_tile_policy_selects_bounded_power_of_two_panels` | Row-dependent total/code budgets select only power-of-two output-column tiles, keeping the 4096 x 4096 decode panel whole and capping wide panels |
| `tests/kernels/test_fp8_lean_tile_scratch.py::test_fp8_bf16_lean_tiled_path_bounds_peak_scratch` | At M=1 and M=2048, a 14336 x 4096 layer's peak transient allocation falls below 60% of the full-panel path and outputs stay bitwise equal on the exact fixture |
| `tests/kernels/test_fp8_lean_tile_scratch.py::test_fp8_bf16_lean_tiled_path_matches_fp64_oracle` | Row/tensor scales, inverse/multiplier semantics, per-feature bias and both tile boundaries match an independent FP64 oracle |
| `tests/kernels/test_fp8_lean_tile_scratch.py::test_fp8_bf16_lean_tiled_path_repairs_mixed_range_rows` | Mixed-range extreme rows and bias cancellation are repaired inside a tiled forward and match the FP64 oracle exactly |
| `tests/kernels/test_fp8_lean_tile_scratch.py::test_fp8_bf16_lean_tiled_path_is_cuda_graph_capturable` | Tiled forward capture/replay matches eager before and after changing the static input |
| `scripts/bench_fp8_lean_scratch.py` | Interleaved full-panel vs tiled A/B for decode and prefill shapes with peak-memory and latency output |
| `tests/kernels/test_fp8_lean_prescale_scratch.py::test_fp8_lean_prescale_matches_torch_oracle_bitwise` | The prescale output and restore vector match an independent Torch oracle bitwise for widths 1, 17, 4096, 14336 and 32768, including inf, NaN, signed zero and mixed-range rows |
| `tests/kernels/test_fp8_lean_prescale_scratch.py::test_fp8_lean_prescale_wide_row_has_no_register_spills` | The CUDA driver reports zero local bytes per thread for an aligned 32768-element row |
| `tests/kernels/test_fp8_lean_fallback_scratch.py::test_fp8_lean_fallback_bounds_peak_scratch` | At M=1 and M=2048, a 14336 x 4096 Torch fallback's peak transient allocation falls below 90% of whole-plane staging and below 96 / 320 MiB with bitwise-equal output |
| `tests/kernels/test_fp8_lean_fallback_scratch.py::test_fp8_lean_fallback_tiled_chunked_matches_fp64_oracle` | Decode column tiles and prefill row chunks match an independent FP64 oracle for row/tensor scales, both scale semantics and bias across FP16/BF16 and mixed-range BF16 rows |
| `tests/kernels/test_fp8_lean_fallback_scratch.py::test_fp8_lean_fallback_tiling_is_bitwise_equal_on_exact_fixture` | Exact fixtures stay bitwise equal across column tile and row chunk boundaries |
| `tests/kernels/test_fp8_lean_fallback_scratch.py::test_fp8_lean_fallback_row_chunks_preserve_bias_gradient` | Trainable bias keeps its exact gradient through the staged output copy |
| `tests/kernels/test_fp8_lean_fallback_scratch.py::test_fp8_lean_fallback_chunked_path_is_fullgraph_compilable` | The chunked Torch fallback traces as one graph and matches eager |
| `scripts/bench_fp8_lean_fallback_scratch.py` | Interleaved whole-plane vs bounded staging A/B for decode and prefill shapes with peak memory and latency |
| `tests/kernels/test_fp8_lean_block_scratch.py::test_fp8_lean_block_portable_bounds_peak_scratch` | A 14336 x 4096 portable block layer at M=2048 splits into panels, stays under 200 MiB and matches the analytic output; the base tree holds about 280 MiB |
| `tests/kernels/test_fp8_lean_block_scratch.py::test_fp8_lean_block_tiled_path_matches_fp64_oracle` | Portable block panels match an independent FP64 oracle for FP16/BF16, both scale semantics and scalar, 1-D and `1 x N` bias |
| `tests/kernels/test_fp8_lean_block_scratch.py::test_fp8_lean_block_tiled_fixture_is_bitwise_equal` | Exact fixtures stay bitwise equal across a tile boundary |
| `tests/kernels/test_fp8_lean_block_scratch.py::test_fp8_lean_block_tiled_bias_gradient_matches_full_width` | Trainable bias keeps its exact gradient through the paneled path |
| `tests/kernels/test_fp8_lean_block_scratch.py::test_fp8_lean_block_tiled_path_is_cuda_graph_capturable` | Captured/replayed portable block panels match eager before and after changing the static input |
| `tests/kernels/test_fp8_lean_block_scratch.py::test_fp8_lean_block_tiled_path_is_fullgraph_compilable` | The paneled portable branch traces as one full graph and matches the analytic output |
| `tests/kernels/test_fp8_lean_block_scratch.py::test_fp8_lean_block_checks_native_eligibility_before_cast` | An eligible direct call returns the native single-pass decode without casting the full weight; the base tree casts it first |
| `scripts/bench_fp8_lean_block_scratch.py` | Interleaved same-commit full-width vs paneled portable block A/B for decode and prefill shapes with peak memory and latency |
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


### CUDA prescale timings

On NVIDIA GB10, the native prescale reduced median latency in all 20 cases
with 1, 16, 512, 2048 or 4096 rows and 4096, 11008, 14336 or 32768 features.
CUDA events measured 50 calls per implementation after 10 warmups, alternating
the launch order. At 4096 features a single row took 49.63 µs versus 57.81 µs
for Triton. At 4096 × 32768 the difference was small (2242.78 versus
2255.71 µs). These measurements exclude GEMM and the output epilogue.

### Native CUDA output epilogue

The native kernel applies scale and optional bias to the FP32 product and
writes BF16 output. It uses 64 threads per block for up to 16 rows and 256
otherwise. Only the smaller launch unrolls the FP64 repair loop eightfold.
Both kernels use the activation device and current stream. The lean path
requires no Triton import.

On NVIDIA GB10, the CUDA epilogue matched the Torch reference across 32
ordinary cases (1, 16, 512 or 2048 rows, 4096 or 14336 outputs, both scale
directions, with and without bias). At 4096 outputs with inverse scale and
bias, one row took 50.90 µs versus 55.36 µs for Triton. For a mixed row
with a nonfinite dot, the same shape took 237.92 µs versus 363.94 µs.
CUDA events measured medians in alternating order after ten warmups, with
50 calls per ordinary case and 15 per repair case. Timings exclude GEMM.

### Bounded output-column tiles

On an idle RTX 4090 (SM 89, `torch 2.15.0+cu132`, CUDA 13.2), measured with
`scripts/bench_fp8_lean_scratch.py` in one process with alternating arm order.
Peak is the `torch.cuda.max_memory_allocated` delta including the required
output; latency is the interleaved median of eight rounds of 20 calls.

| Layer N x K | M | Peak before | Peak after | Median before | Median after |
| --- | ---: | ---: | ---: | ---: | ---: |
| 14336 x 4096 | 1 | 120.19 MiB | 40.18 MiB | 0.3296 ms | 0.2779 ms |
| 14336 x 4096 | 2048 | 280.01 MiB | 112.13 MiB | 1.7337 ms | 1.3910 ms |
| 11008 x 4096 | 1 | 94.18 MiB | 40.17 MiB | 0.2537 ms | 0.2091 ms |
| 11008 x 4096 | 2048 | 215.01 MiB | 99.13 MiB | 1.3477 ms | 1.0936 ms |
| 4096 x 14336 | 1 | 120.17 MiB | 36.16 MiB | 0.3324 ms | 0.2776 ms |
| 4096 x 14336 | 2048 | 208.13 MiB | 116.13 MiB | 1.7067 ms | 1.7401 ms |
| 4096 x 11008 | 1 | 94.16 MiB | 29.66 MiB | 0.2540 ms | 0.2151 ms |
| 4096 x 11008 | 2048 | 169.13 MiB | 126.13 MiB | 1.3268 ms | 1.3380 ms |
| 4096 x 4096 | 1 | 40.15 MiB | 40.15 MiB | 0.0904 ms | 0.0904 ms |
| 4096 x 4096 | 2048 | 88.13 MiB | 72.13 MiB | 0.5049 ms | 0.4280 ms |

All cells stayed within the 3-6% measured noise floor or improved.  The
4096 x 4096 decode case is below the 48 MiB small-row budget and keeps the
single-panel path.  The wider memory-lifecycle comparison and diagrams are in
[FP8 lean output-column tiling](kernel-scratch-lifecycle.md#fp8-lean-output-column-tiling).

### Torch fallback row and column staging

The Torch fallback in `_forward_lean_scaled_matmul` serves FP16 row/tensor
layers and BF16 layers during compilation, without native CUDA kernels, or
with a trainable bias.  It used to cast the whole `N x K` weight to the
activation dtype, hold a full `2M x N` (BF16) or `M x N` (FP16) FP32 product,
and build full `M x N` FP64 restore, scale and bias planes.  Decode-sized
batches (`rows <= 16`) now use bounded output-column tiles; larger batches
keep the full output width and chunk rows, while the epilogue slices its FP64
planes independently.  Layers whose whole-plane staging estimate is at most
64 MiB keep the original single-panel path.

Measured on an idle RTX 4090 (SM 89, `torch 2.15.0+cu132`, CUDA 13.2) with
`scripts/bench_fp8_lean_fallback_scratch.py`: a 14336 x 4096 layer at M=2048
drops from 1040.01 to 247.97 MiB (BF16) and from 392.00 to 204.12 MiB (FP16),
with the BF16 prefill 1.37x faster and every measured cell within its noise
floor or faster.  Full diagrams, the before/after table and validation notes
are in
[FP8 lean Torch fallback row and column staging](kernel-scratch-lifecycle.md#fp8-lean-torch-fallback-row-and-column-staging).

### Portable block-scale branch

The portable block branch of `_forward_lean_scaled_matmul` runs for block-scale
payloads the native single-pass decode declines: `torch.compile`/`export`,
non-contiguous activations, capture without a warmed block plan, and ROCm
devices whose native FP8 cast is bit-exact.  It now checks native eligibility
before casting anything, and otherwise decodes one block-row-aligned
output-column panel at a time under the same 80 MiB combined decoded-panel plus
FP32-product budget as the native single-pass decode.  On a 14336 x 4096 layer
the peak falls from 144.05 to 72.05 MiB at M=1 and from 280.00 to 168.00 MiB
at M=2048 on an RTX 4090; decode runs 1.11-1.12x faster and the 2048-row
prefill stays within the 3% noise floor.  Full diagrams, contract and
before/after tables are in
[FP8 portable block-scale lean output-column tiling](kernel-scratch-lifecycle.md#fp8-portable-block-scale-lean-output-column-tiling).
