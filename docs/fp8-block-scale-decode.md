<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# FP8 block-scale decode: one pass, and a fused W8A16 product at decode sizes

`TorchFP8Linear` stores E4M3/E5M2 codes plus a scale. The production
block-scaled checkpoints (transformers `FineGrainedFP8`, DeepSeek/Qwen) use
`weight_block_size=[128, 128]` with the `weight_scale_inv` multiplier. The
row/tensor epilogue in [lean decode](fp8-lean-decode-epilogue.md) cannot cover
that layout: a block scale varies along both axes of the reduction, so
`y = sum_k x_k * code_k / s` has no single `s` to move to the output and the
decoded weight has to exist for the GEMM.

The pre-fix block path built it in two full-weight passes on every forward:

1. `codes = weight.to(activation_dtype)` — read 1 B, write 2 B per element;
2. `blocks.div_(scale[:, None, :, None])` — read 2 B, write 2 B per element;
3. `matmul_fp32_reduce(x, codes.t())` — read 2 B per element.

That is ~9 B of traffic per weight element for a 1 B/element format, where
dense FP16 needs 2 B. At batch-1 decode the weight traffic, not the GEMM,
decides the latency.

## Old flow

```mermaid
flowchart TD
    A["TorchFP8Linear.forward"] --> B["_forward_dequant_matmul"]
    B --> C{"_lean_epilogue_eligible"}
    C -- "row/tensor, range-safe" --> D["_forward_lean_scaled_matmul"]
    C -- "block" --> E["cast to activation dtype<br/>full-weight write"]
    E --> F["blocks.div_ or mul_<br/>full-weight read and write"]
    F --> G["matmul_fp32_reduce"]
    classDef cost fill:#fdd,stroke:#c00,color:#000
    class E,F cost
```

| Mechanism | Before (`67de3469f`) |
| --- | --- |
| Block decode entry | `_forward_lean_scaled_matmul`, `gptqmodel/nn_modules/qlinear/fp8.py:907` |
| Full-weight cast | `fp8.py:925` |
| In-place block scale | `fp8.py:944` |
| GEMM | `matmul_fp32_reduce`, `fp8.py:947` |

## New flow

```mermaid
flowchart TD
    A["TorchFP8Linear.forward"] --> B["_forward_dequant_matmul"]
    B --> C{"_block_decode_eligible<br/>fused=True"}
    C -- "block payload, rows <= fused limit" --> D["_forward_block_gemv<br/>scale inside the K loop"]
    C -- "no" --> E{"_block_decode_eligible<br/>fused=False"}
    E -- "block payload" --> F["_forward_block_decode<br/>one pass per bounded output-column panel"]
    F --> G["matmul_fp32_reduce per panel<br/>write out[:, start:stop]"]
    E -- "no" --> H["_lean_epilogue_eligible"]
    H -- "row/tensor" --> I["_forward_lean_scaled_matmul"]
    H -- "no" --> J["portable dequantize_weight"]
    D --> K["output"]
    G --> K
    I --> K
    J --> K
```

| Path | Weight traffic per forward | Enabled when |
| --- | --- | --- |
| `_forward_block_gemv` (`gptqmodel/utils/fp8_block_triton.py`) | reads the 1 B/element payload once; no decoded temporary | block payload, `float8_e4m3fn`/`float8_e5m2`, CUDA, a target that can lower that FP8 operand, FP16/BF16 activations, exact divisible 128-wide column blocks, decoded weights within the activation dtype's finite range, no autocast or autograd graph, row count at or below the measured fused limit |
| `_forward_block_decode` | reads 1 B/element once per bounded output-column panel; holds one decoded panel and its FP32 product | exactly divisible NVIDIA payloads with native CUDA support, decoded weights within range, autocast disabled |
| `_forward_lean_scaled_matmul` | reads 1 B/element, no decoded temporary | row/tensor scales (unchanged, #5146) |
| portable decode | the two-pass cast and scale, in bounded output-column panels | every payload the predicates above reject: E8M0, AMD `fnuz` formats, padded/cropped block scales, non-CUDA, ROCm, an FP8 operand the target cannot lower, `torch.compile`/`export`, autocast, non-contiguous activations |

The fused limit is not a correctness boundary. It is where a general GEMM
overtakes the decode-in-the-loop tiling that the fused kernel uses; past it the
single-pass decode plus the shared FP32-reduced GEMM is faster than the fused
kernel. The two thresholds are measured, not tuned per call:

| Projection width | Fused product used up to |
| --- | --- |
| `out_features < 2048` | M = 64 |
| `out_features >= 2048` | M = 192 |

## Bounded single-pass decode panels

The single-pass decode used to materialise the whole `[N, K]` activation-dtype
weight and hold the whole `[M, N]` FP32 product beside it.  Output columns are
independent in the reduction, so `_forward_block_decode` now decodes and GEMMs
block-row-aligned output-column panels under an 80 MiB combined decoded-panel
plus FP32-product budget.  `_block_decode_tile_columns` prefers the measured
widths (`5120`, `4096`, `2048` down to `128`) and falls back to a block-aligned
width for unusual block rows.  When the whole weight fits the budget, the
original single-GEMM path runs unchanged.  Each panel's decoded weight is
released after its GEMM and repair, and the output is filled in place; a
differentiable call concatenates the panel results so autograd still covers
every column.

The old/new flow, measured before/after table, and CUDA-graph/determinism notes
live in [FP8 block-scale decode output-column tiling](kernel-scratch-lifecycle.md#fp8-block-scale-decode-output-column-tiling).

The portable block branch of `_forward_lean_scaled_matmul` shares the same
80 MiB decoded-panel-plus-product budget.  It checks native eligibility before
any weight cast, and otherwise decodes one block-row-aligned output-column
panel at a time, writes each panel result into the activation-dtype output, and
keeps full-width staging only when the bias cannot be sliced along output
columns or the whole panel already fits.  The old/new flow, contract and
measurements live in
[FP8 portable block-scale lean output-column tiling](kernel-scratch-lifecycle.md#fp8-portable-block-scale-lean-output-column-tiling).

| Single-pass decode | Contract |
| --- | --- |
| Operation | Decode one block-scale FP8 weight panel to the activation dtype and compute its FP32-reduced GEMM (plus bias), repeating over output columns. |
| Regimes | Outside the fused product: M above the fused limit (64 for `N < 2048`, 192 otherwise), or a payload the fused gate declines; small-M decode is covered by the fused GEMV and the portable fallback. |
| Dispatch domain | Exact divisible block payloads with native CUDA support and an activation dtype in `{float16, bfloat16, float32}`.  The panel width is chosen by `_block_decode_tile_columns`; a non-tileable bias (more than one leading axis) keeps the full-width path.  Rejected payloads keep the portable decode. |
| Layouts | Weight is `[out, in]` FP8; the scale grid is `[out / block_rows, in / block_cols]`.  Each panel slices the weight rows and the corresponding scale rows, preserving the exact block layout.  Output is contiguous `[M, out]` in the activation dtype. |
| Numerics | Same arithmetic as the full-weight path: the native decoder multiplies or divides each FP8 code by its FP32 block scale and rounds once into the activation dtype; the shared FP32-reduced GEMM adds bias before one output rounding.  Panel splitting changes only the GEMM tile shape and therefore the reduction order. |
| Determinism | The tile width depends only on shape, dtype and block rows, never on tensor values.  A shape uses one deterministic panel width and reduction order; BF16 outputs can differ from the full-width path by at most one BF16 ULP, with unchanged FP64-oracle error. |
| Arch coverage | Same as the native block decoder: NVIDIA SM89+ for E4M3, SM80+ for E5M2; validated on RTX 4090 (SM89) and RTX 5090 (SM120).  ROCm keeps the portable decode. |
| Resources | At most 80 MiB of decoded panel plus FP32 product (subject to one block-row minimum), plus the output tensor.  No persistent decoded weight or panel is retained.  Native decoder uses 128 threads per block and no shared memory. |
| Runtime contract | No host sync or data-dependent branch; supports explicit CUDA-graph capture when the plan is warmed.  `torch.compile`/`export` keep the Torch decode; autocast keeps the wide path. |
| Selectability | n/a; internal single-pass path selected by `_block_decode_eligible(fused=False)`.  The fused product remains selectable through the row threshold and payload gate. |

## W8A8 per-token epilogue and wide-fallback row tiling

`TorchFP8Linear._forward_quantized_wide_matmul` is the explicit per-token W8A8
path.  Its block-scale fast branch used to allocate a full `[M, N]` FP64 plane
for the per-token scale epilogue, and its FP64 wide fallback materialised the
full `[M, K]` FP64 activation plane, a full-`M` FP64 product per column chunk,
and a `parts` list that `torch.cat` copied into a second `[M, N]` output.

The epilogue now scales and rounds bounded row slices under
`_FP8_W8A8_EPILOGUE_SCRATCH_BYTES` (24 MiB) and copies directly into the
activation-dtype output.  The wide fallback keeps its original whole-batch
path while the FP64 activation plane fits `_FP8_W8A8_WIDE_ROW_BYTES`
(128 MiB); above that it slices rows into 1024-row-aligned chunks, decodes each
FP64 weight column chunk once and writes every row slice straight into the
preallocated output.  The weight chunk budget stays 64 MiB.

The block fast branch also bounded its two remaining full planes: when the
whole FP32 activation (`x_q.float()`) and FP32 product exceed
`_FP8_W8A8_BLOCK_FULL_BYTES` (64 MiB), `_forward_quantized_block_decode`
processes row chunks under `_FP8_W8A8_BLOCK_ACT_BYTES` (64 MiB) and
block-aligned output-column panels under the 80 MiB
`_FP8_BLOCK_DECODE_SCRATCH_BYTES` budget.  It picks the cheaper of row-outer
and column-outer order from the shape alone, reuses each decoded weight panel
or FP32 activation slice within that order, and passes each FP32 product tile
straight to `_scale_per_token_output` with the final output view as `out`,
avoiding a second output-sized copy.  The whole-plane
path stays for small shapes that fit the 64 MiB combined budget.

The old/new flow and measured before/after table are in
[FP8 W8A8 per-token epilogue and wide-fallback row tiling](kernel-scratch-lifecycle.md#fp8-w8a8-per-token-epilogue-and-wide-fallback-row-tiling).
The fast-branch tiling flow and measurements are in
[FP8 W8A8 block fast-branch row and column tiling](kernel-scratch-lifecycle.md#fp8-w8a8-block-fast-branch-row-and-column-tiling).

| W8A8 block-scale path | Contract |
| --- | --- |
| Operation | Quantize each activation row to FP8 codes plus one FP32 inverse scale; compute the unscaled block-scaled product (FP32 single-pass block decode when the decoded-weight bound is safe, otherwise the FP64 wide fallback); apply the per-token scale, optional bias and one rounding to the activation dtype. |
| Regimes | Explicit `activation_quant_method="per_token"` block-scale payloads. Small-M decode (M = 1, 16, 128) keeps its original whole-batch planes and latency; large-M prefill slices the epilogue, tiles the fast-branch activation/product planes once `M * (K + N) * 4 > 64 MiB`, and the FP64 fallback slices rows only when `M * K * 8 > 128 MiB`. |
| Dispatch domain | The block fast branch runs when the decoded-weight bound and the block-product bound fit FP32; otherwise the FP64 fallback runs. Both are opt-in through `activation_quant_method="per_token"`; `torch._scaled_mm` handles other per-token payloads when enabled. |
| Layouts | Weight `[out, in]` FP8 and block scale `[out/br, in/bc]`; activations `[M, in]` in the activation dtype; output contiguous `[M, out]` in the activation dtype. |
| Numerics | Fast branch: native FP32 block decode, FP32 GEMM, FP64 per-token scale/bias, one cast. Wide fallback: FP64 decoded weight, FP64 product, FP64 scale and bias, one cast. Row and column slices preserve the per-element arithmetic order; column-only tiling is bitwise identical to the whole-plane path, and row chunking differs by at most one activation-dtype rounding step while matching the FP64 oracle within the activation-dtype tolerance. |
| Determinism | Tile and row widths depend only on shape, dtype and block rows. No data-dependent host branch; repeated runs are bitwise identical. |
| Arch coverage | NVIDIA SM89 (RTX 4090) and SM120 (RTX 5090) measured; ROCm and CPU keep the portable Torch path. No new native kernel. |
| Resources | Fast-branch FP32 activation row slice bounded to 64 MiB (256-row alignment); decoded FP32 weight panel plus FP32 product bounded to 80 MiB; epilogue FP64 working plane bounded to 24 MiB; wide fallback FP64 activation-plus-product row slice bounded to 128 MiB (1024-row alignment, minimum 1024 rows); FP64 weight chunk 64 MiB; plus the activation-dtype output. No persistent scratch. |
| Runtime contract | No host sync or data-dependent allocation; CUDA-graph capturable. The output dtype equals the activation dtype. |
| Selectability | n/a; internal row budgets only, no environment switches or backend config. The baseline is reproduced by restoring the row budgets. |

## Device and format qualification

The former single-pass decode used a Triton tile for every supported payload.
The CUDA decoder in `gptqmodel_ext/fp8/block_decode.cu` now handles the weight
conversion independently of the fused W8A16 kernel.

```mermaid
flowchart TD
    A["Divisible block payload on NVIDIA"] --> B{"Eligible for fused Triton GEMV?"}
    B -- "yes" --> F["Fused product"]
    B -- "no" --> C{"Native format and CUDA bindings available?"}
    C -- "no" --> P["Portable decode"]
    C -- "yes" --> E["Native block decode and FP32-reduced GEMM"]
```

| Native block decoder | Contract |
| --- | --- |
| Operation | Multiply or divide each FP8 code by its FP32 block scale. Bias belongs to the downstream GEMM. |
| Regimes | Any activation batch, including decode and prefill, outside the fused product. Positive block dimensions must divide both weight axes. Each axis is below 2³¹. |
| Dispatch | NVIDIA SM89+ for E4M3 and SM80+ for E5M2 with CUDA Python bindings and NVRTC. FP16, BF16 and FP32 work without Triton. |
| Layout | Strided codes and scales, exact scale grid, contiguous output. Each thread writes 16 bytes when the block width and alignment permit, otherwise one scalar. Offsets use 64-bit arithmetic. |
| Numerics | FP32 multiplication or round-to-nearest division, then one cast to FP16, BF16 or FP32. Deterministic and free of atomics. Compare against Torch FP32 elementwise scaling. |
| Resources and runtime | 128 threads per block, no shared memory, no persistent decoded weights. Use the current stream on the payload device. Warm before graph capture. Traces use Torch. |
| Validation | NVIDIA GB10, 36 alternating comparisons against the prior Triton decoder. Both FP8 formats, all three outputs, both scale conventions and weight shapes 512 × 512, 4096 × 4096 and 14336 × 4096 matched Torch exactly. |

The alternating-order `scripts/bench_ab.py` harness measured a 3% A/A noise
floor. CUDA had a lower median in all 36 isolated decode comparisons. One
512 × 512 BF16 case initially fell within noise and cleared the measured
noise floor in a longer run. For the single-pass FP16 decode followed by
GEMM, a 4096 × 4096 projection measured as follows on GB10. These calls
forced `_forward_block_decode` so the comparison excludes the optional fused
small-batch path.

| Activation rows | Triton decode + GEMM | CUDA decode + GEMM | Measured noise floor |
| --- | ---: | ---: | ---: |
| 1 | 395.4 µs | 363.2 µs | 3.0% |
| 16 | 429.4 µs | 383.5 µs | 3.0% |
| 512 | 617.5 µs | 584.8 µs | 3.0% |

The fused GEMV uses Triton's own architecture gates. Its E4M3 operand also
requires SM89 or newer (#5400).

| Decision input | Before #5400 | After #5400 |
| --- | --- | --- |
| Runtime family | CUDA, not ROCm | unchanged |
| Device capability | not consulted | `TRITON_FP8_MIN_CAPABILITY[format]`, `(8, 9)` for `float8_e4m3fn`, `(0, 0)` for `float8_e5m2` |
| Payload format | membership in `TRITON_FP8_FORMATS` only | the same membership, then the capability lookup for that format |
| Ampere (SM 8.0/8.6) + `float8_e4m3fn` | fused or single-pass launch, Triton compile error | portable decode, reference result |

The capability is read with `torch.cuda.get_device_capability(device)` for the
ordinal that owns the payload, inside the payload-derived decode plan, so it is
cached with the plan. The native launcher checks its inputs independently.

## Failures and fallbacks

- A zero inverse scale decodes a code to `inf` and can turn a zero product
  into `NaN`, so those payloads keep the exact portable reference path.
- The single-pass decode and fused product narrow decoded weights to the
  activation dtype. The scale-derived bound must fit the finite maximum for
  FP16 and BF16. Above the rounding boundary, narrowing a finite weight
  produces `inf` and can turn a finite dot product into `NaN`. The fallback
  decodes and multiplies in FP32, then casts the result to the activation dtype.
- Under autocast, block payloads use the FP32 Torch path with autocast disabled
  for the product. This preserves the operand range and the public output dtype.
- A target whose Triton backend cannot lower the payload's FP8 operand keeps
  the portable decode (#5400). Triton only accepts `fp8e4nv` (`float8_e4m3fn`)
  at SM 8.9 and later, so an Ampere layer decodes through the portable path
  instead of failing to compile inside its forward.
- `torch.compile`/`export` never see the launch. The decode plan is declined
  inside a trace, so the traced graph keeps the Torch decode, and
  `CONSTRAINTS.compile_level` is unchanged. CUDA-graph capture is supported: the
  launch is graph-safe when the plan has been resolved for the current payload.
- The module keys its decode plan and range bound on the payload metadata,
  including the scale's storage and version. An eager forward can refresh a
  stale bound. During capture or tracing, a stale or missing bound selects the
  FP32 path without reading scale values on the host. Export also takes that
  path because its substituted buffers may lack storage metadata.

## Validation

| Test | Invariant |
| --- | --- |
| `tests/kernels/test_fp8_block_decode_5318.py::test_block_decode_matches_oracle_and_avoids_the_two_pass_cast` | The forward runs no full-weight in-place scale, and its output matches an independent FP64 oracle for FP16/BF16, biased and bias-free, M in 1/3/16/64/128; fails on the pre-fix tree with `forward ran a full-weight in-place scale: ['div_']` |
| `...::test_block_decode_and_portable_decode_agree` | The accelerated and portable block decodes agree within the activation dtype's rounding limit |
| `...::test_block_decode_keeps_no_decoded_weight_after_forward` | The single-pass temporary is released before the forward returns and is not retained on the module |
| `...::test_block_decode_declines_unsupported_payloads` | Unavailable CUDA bindings, padded block scales, non-contiguous activations and row/tensor payloads keep the portable decode |
| `...::test_block_decode_tiles_are_the_measured_ones` | The fused GEMV launch tiles are the measured ones |
| `...::test_block_decode_keeps_an_out_of_fp16_range_payload_finite` | A decoded weight of 65536 (both scale conventions) stays finite and exact in FP16/BF16/FP32; the FP16 payload leaves the single-pass decode, BF16/FP32 keep it; fails on the pre-fix tree with `non-finite output for torch.float16: tensor([[nan, ...]])` |
| `...::test_block_decode_range_gate_keeps_the_in_range_fast_path` | The range gate does not move an in-range payload off the fused product: one fused launch, no single-pass decode |
| `...::test_block_dispatch_skips_an_operand_the_device_cannot_lower` | An SM 8.0 capability keeps the block forward on the portable path and returns the reference value, while the same payload still takes the fused product at the host's real capability; fails on the pre-fix tree with `ValueError: type fp8e4nv not supported in this architecture` |
| `tests/test_fp8.py::test_block_triton_operand_capability_table` | `float8_e4m3fn` needs SM 8.9+, `float8_e5m2` needs no minimum, and a format outside the table is never a Triton operand |
| `tests/kernels/test_fp8_kernel.py`, `tests/test_fp8_dequant_inplace.py`, `tests/test_fp8_packed_weight_lifecycle.py`, `tests/test_rocm_fp8_gating.py` | Existing FP8 forward, decode arithmetic, storage lifecycle and ROCm gating behaviour |
| `tests/kernels/test_fp8_block_decode_tile_scratch.py::test_fp8_block_decode_tile_policy_keeps_block_aligned_budgeted_panels` | The 80 MiB panel policy selects the measured widths, keeps widths block-aligned, and falls back for unusual block rows; fails on the pre-change tree where the helper does not exist |
| `...::test_fp8_block_decode_tiled_path_bounds_peak_scratch` | An 8192 x 4096 BF16 block layer at M=1024 splits into bounded panels, keeps bitwise parity with the same-commit full-width path, and cuts peak transient allocation by more than 16 MiB |
| `...::test_fp8_block_decode_tiled_path_matches_fp64_oracle` | FP16/BF16, inverse/multiplier semantics, biased and bias-free tiled outputs match an independent FP64 decode-then-matmul oracle within the activation-dtype rounding limit |
| `...::test_fp8_block_decode_tiled_w8a8_bounds_scratch_and_matches_oracle` | An 8192 x 4096 W8A8 per-token block fallback at M=128 uses bounded panels, matches an FP64 oracle, and lowers peak transient memory by more than 16 MiB |
| `...::test_fp8_block_decode_tiled_bf16_repairs_each_panel` | Each BF16 output panel runs the nonfinite repair on its own decoded panel and bias slice, matching the exact expected result |
| `...::test_fp8_block_decode_tiled_path_is_cuda_graph_capturable` | Tiled eager and captured/replayed outputs stay bitwise equal before and after changing the static input |
| `...::test_fp8_block_decode_keeps_no_tiled_panel_after_forward` | Every decoded panel is released before the forward returns; no decoded tensor is retained on the module |
| `...::test_fp8_block_tiled_grad_path_matches_full_panel` | The differentiable tiled branch matches the full-panel output, input gradient and bias gradient on a fixed fixture |
| `tests/kernels/test_fp8_forward_scratch_bounds.py::test_fp8_w8a8_block_fast_epilogue_bounds_fp64_plane` | An 8192 x 4096 W8A8 block fast branch at M=2048 keeps its peak under 192 MiB and matches the analytic output; fails on the base tree at 232.0 MiB |
| `...::test_fp8_w8a8_block_wide_row_chunks_bound_activation_plane` | A 4096 x 14336 W8A8 block wide fallback at M=2048 keeps its peak under 260 MiB and matches the analytic `2**127` output; fails on the base tree at 338.1 MiB |
| `...::test_fp8_w8a8_epilogue_row_chunks_are_bitwise_identical` | Row-sliced per-token epilogues are bitwise identical to the unbounded plane for block/row scales, inverse/multiplier semantics, FP16/BF16 and bias, and match an independent FP64 oracle |
| `...::test_fp8_w8a8_block_wide_row_chunks_match_unbounded` | The 1024-row-sliced FP64 wide fallback matches the unbounded whole-batch output bitwise |
| `...::test_fp8_w8a8_row_slices_are_cuda_graph_capturable` | Captured/replayed row-sliced outputs match eager before and after changing the static input |
| `tests/kernels/test_fp8_w8a8_block_fast_scratch.py::test_w8a8_block_fast_branch_bounds_fp32_planes` | A 4096 x 4096 block fast branch at M=8192 keeps its peak under 300 MiB and matches the analytic output; fails on the base tree at 344.2 MiB |
| `...::test_w8a8_block_tiled_fast_branch_avoids_full_fp32_planes` | The tiled branch never allocates a full `M x K` or `M x N` FP32 plane; fails on the base tree with a 524,800-element plane |
| `...::test_w8a8_block_tiled_fast_branch_matches_oracle_and_whole_plane` | Multi-row-chunk tiling matches the whole-plane path within one activation rounding step and an independent FP64 oracle across FP16/BF16, inverse/multiplier semantics and bias |
| `...::test_w8a8_block_tiled_fast_branch_handles_other_block_shapes` | Non-128 block rows/columns stay block-aligned while tiling both axes |
| `...::test_w8a8_block_column_only_tiling_is_bitwise_identical` | With one activation row chunk, column tiling keeps every output bit |
| `...::test_w8a8_block_tiled_fast_branch_is_deterministic_and_graph_safe` | Repeated tiled forwards are bitwise identical and CUDA-graph capture/replay matches eager after input changes |
| `...::test_w8a8_block_tiled_fast_branch_releases_weight_panels` | Every decoded weight panel is released before the forward returns and none is retained on the module |
| `scripts/bench_fp8_block_w8a8_scratch.py` | Interleaved same-process budget A/B for the fast epilogue and FP64 wide fallback, reporting peak memory and decode/prefill latency |
| `scripts/bench_fp8_w8a8_block_fast_scratch.py` | Interleaved same-commit whole-plane vs tiled fast-branch A/B for decode and prefill shapes, reporting peak memory and latency |
| `scripts/bench_fp8_block_scratch.py` | Interleaved same-commit full-panel vs tiled A/B for small-M decode and large-M prefill shapes, reporting peak memory and latency |
| `tests/kernels/test_fp8_lean_block_scratch.py::test_fp8_lean_block_portable_bounds_peak_scratch` | The portable block lean path splits 14336 output columns, stays under 200 MiB at M=2048 and matches the analytic output; the base tree holds the full weight and product at about 280 MiB |
| `tests/kernels/test_fp8_lean_block_scratch.py::test_fp8_lean_block_tiled_path_matches_fp64_oracle` | Bounded panels match an independent FP64 oracle for FP16/BF16, inverse/multiplier semantics and scalar, 1-D and `1 x N` bias |
| `tests/kernels/test_fp8_lean_block_scratch.py::test_fp8_lean_block_tiled_fixture_is_bitwise_equal` | Exact fixtures stay bitwise equal across a tile boundary |
| `tests/kernels/test_fp8_lean_block_scratch.py::test_fp8_lean_block_tiled_bias_gradient_matches_full_width` | Trainable bias keeps its exact gradient through the paneled path |
| `tests/kernels/test_fp8_lean_block_scratch.py::test_fp8_lean_block_tiled_path_is_cuda_graph_capturable` | Captured/replayed portable block panels match eager before and after changing the static input |
| `tests/kernels/test_fp8_lean_block_scratch.py::test_fp8_lean_block_tiled_path_is_fullgraph_compilable` | The paneled portable branch traces as one full graph and matches the analytic output |
| `tests/kernels/test_fp8_lean_block_scratch.py::test_fp8_lean_block_checks_native_eligibility_before_cast` | An eligible direct call returns the native single-pass decode without casting the full weight; the base tree casts it first |
| `scripts/bench_fp8_lean_block_scratch.py` | Interleaved same-commit full-width vs paneled portable block A/B for decode and prefill shapes, reporting peak memory and latency |

Measured on sm_89 (torch 2.15.0+cu132, Triton 3.9) with an L2 flush before each
timed call, batch-1 decode:

| Projection (K x N) | Before | After | Dense FP16 | Gain |
| --- | --- | --- | --- | --- |
| 4096 x 1024 | 52.2 us | 14.3 us | 19.6 us | 3.6x |
| 4096 x 4096 | 156.7 us | 28.7 us | 48.1 us | 5.5x |
| 4096 x 14336 | 581.6 us | 84.1 us | 128.0 us | 6.9x |
| 14336 x 4096 | 574.5 us | 89.1 us | 136.2 us | 6.4x |

Introduced for issue #5318.

## BF16 accumulation range

A finite BF16 activation multiplied by a finite decoded BF16 weight can
overflow the FP32 accumulator. When the products should cancel, the visible
output can still be finite. The fused W8A16 path detects nonfinite reductions
inside the launch and revisits them from the packed FP8 codes.

For BF16 inference with single-pass decode, `gptqmodel_ext/fp8/block_repair.cu`
reuses the GEMM's temporary decoded weight. The CUDA kernel scans eight
aligned BF16 outputs per thread or one for scalar and strided layouts. It
recomputes only nonfinite elements in FP64, adds bias, and rounds once to
BF16. The temporary is released after repair. Both paths inspect live values
during CUDA graph replay.

```mermaid
flowchart TD
    A["BF16 inference"] --> B{"Fused geometry and Triton available?"}
    B -->|Yes| C["Fused product checks FP32 reductions"]
    B -->|No| D["CUDA decode and GEMM"]
    D --> E["CUDA scans BF16 results"]
    C --> F{"Nonfinite results?"}
    E --> F
    F -->|No| G["Return existing result"]
    F -->|Yes| H["Recompute affected reductions and bias in FP64"]
    H --> I["Round once to BF16"]
```

On GB10, isolated repair calls including launch overhead were 1.27×–1.28×
faster than the previous Triton repair for finite outputs and 1.14×–9.79×
faster with one infinity. The alternating benchmark used eight rounds of
16 calls with no bias, a 3% noise floor, and E4M3 weights with 128 × 128
blocks. Shapes were M = 1, 4, 16, 128 and 1024 with K = N = 4096, plus
M = 1 with (K, N) = (512, 512) and (4096, 14336).

### MiMo-V2 source keys during calibration replay

The checkpoint loader handles released MiMo-V2 projection keys. Once the
layer is materialized for calibration, the module-local source decoder also
receives canonical runtime keys. Both spellings identify the same packed
storage. Routed `gate`, `up`, and `down` projections decode their MXFP4
companion scales. A `fused_qkv` projection uses its TP rank geometry and
reassembles the query, key, and value rows before Hessian capture. Previously
that runtime name used the generic FP8 scale grid and rejected valid per-rank
scale rows.

```mermaid
flowchart TD
    C["Checkpoint source key or canonical replay key"] --> P["decode_mimo_weight"]
    P --> E{"Routed expert with MXFP4 storage?"}
    E -- "yes" --> X["Decode the expert's packed scale companion"]
    E -- "no" --> A{"Fused QKV owner?"}
    A -- "yes" --> Q["Decode scale grids per TP rank and assemble Q, K, V"]
    A -- "no" --> F["Decode ordinary FP8 block scales"]
```
