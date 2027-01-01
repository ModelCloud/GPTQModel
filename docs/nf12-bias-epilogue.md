<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# NF12 fallback epilogue

`NF12Linear.forward` keeps the stored bias dtype and the full BF16 weight
range until after the temporary decoded weight and activation have been
multiplied. Native BF16 CUDA can use a BF16-equivalent FP32 bias. Before each
native launch it reads the live bias values and verifies a lossless conversion,
including writes made through `.data` that do not advance the tensor version.
Each native launch converts only the call’s local bias operand. A changed or
inexact conversion calls the wide fallback. Introduced in PR #3730,
corrected for mixed-dtype bias in PR #3735, and corrected for FP16 activation
range loss in the follow-up that added `test_linear_fallback_preserves_bf16_weight_range`.

NF12 checkpoints are lossless BF16. The format range is therefore the BF16
range, not the activation range: `65536` is a representable weight, and
`65536 * 2**-16` is exactly `1` even though `65536` is outside the FP16 range.
A decoded weight narrowed to FP16 becomes `inf` before the product, so a finite
final result is lost.

```mermaid
flowchart TD
    A["NF12Linear.forward"] --> M{"Input device is meta?"}
    M -- Yes --> M1["empty_linear_output metadata result"]
    M -- No --> R["Apply online Hadamard rotation if enabled"]
    R --> Z{"Zero logical rows?"}
    Z -- Yes --> Z1["empty_linear_output empty result"]
    Z -- No --> B{"BF16 input and bias absent, BF16, or verified exact for CUDA?"}
    B -- Yes --> C["_native_forward attempts HIP or CUDA kernel"]
    B -- No --> D["Use decoded fallback"]
    C --> E{"Native result available?"}
    E -- Yes --> F["Return native output"]
    E -- No --> D
    D --> G{"CPU, dtype not lossless for BF16, autocast narrows, or bias dtype differs?"}
    G -- Yes --> H["dequantize_weight to the wide scratch dtype"]
    H --> I["wide mm with autocast disabled plus widened bias"]
    I --> J["Round once to input dtype"]
    G -- No --> K["linear_fp32_reduce with matching dtype"]
    classDef fail fill:#fdd,stroke:#c33
    class D,H,I fail
```

The meta branch answers before the online Hadamard transform. That transform
preserves shape, dtype, and device, but its native operator has no meta kernel,
so a rotation-enabled lazy-load shell would still raise if the rotation ran
first. Both empty paths call `empty_linear_output()` directly; that helper
already applies the adapter exactly once.

| Mechanism | Before | After |
| --- | --- | --- |
| Bias cast | `gptqmodel/nn_modules/qlinear/nf12.py:377-378` (pre-#3735) converted bias to input dtype before dispatch | The stored bias retains its dtype through the fallback epilogue |
| Native eligibility | `_native_forward` received the narrowed bias | The current exact CUDA bias values use native BF16. Inexact values, including `.data` rewrites, use the wide fallback |
| Fallback operands | The wide branch cast `x` with `.float()`, so a float64 activation re-entered the GEMM as float32 | The wide product multiplies `x` in the scratch dtype and adds the bias in that same dtype before one output rounding |
| Decoded weight dtype | `nf12.py:392` decoded to `x.dtype` on any non-CPU device, so FP16 activation narrowed BF16 weights to `inf` or zero | `_weight_dtype_is_lossless()` sends FP16 activations to the wide decode and product |
| Wide scratch dtype | FP32 only | Follows the activation: `float64` keeps a float64 decode and GEMM on an accelerator, every other wide case uses FP32, and CPU stays FP32 by design |
| Wide GEMM under autocast | Not applicable: the wide branch did not exist on accelerators | The FP32 product runs under `torch.autocast(..., enabled=False)` so autocast cannot narrow it back to FP16 |
| Narrow branch under autocast | An FP16 autocast context narrowed BF16/FP32 activations too, because autocast rewrites GEMM operands; CUDA hid this only through its FP32 `out_dtype` request, while HIP returned `inf` | `_autocast_narrows_weight_range()` widens whenever the active autocast dtype cannot hold every BF16 weight |

The autocast guard is keyed on the device's autocast state, not on the device
type: CPU autocast narrows an FP32 `mm` to the autocast dtype just like the
CUDA path, so a CUDA-only guard would leave the CPU fallback vulnerable.

The context dtype, not the activation dtype, decides correctness. A `bfloat16`
or `float32` activation is lossless on its own, but an FP16 autocast context
rewrites the GEMM operands to FP16 before the product. On CUDA that was masked
by `_wants_fp32_reduce` requesting an FP32 `out_dtype`; HIP keeps low-precision
operands by design, so the same call returned `inf` for an exact `1.0`.
`_autocast_narrows_weight_range()` therefore routes an FP16 context to the wide
branch regardless of the activation dtype, and `float64` stays exempt because
autocast never narrows it.

`_weight_dtype_is_lossless()` admits `float64` as well. It is outside
`CONSTRAINTS.dtypes`, but a caller that already holds float64 activations must not
have the decoded weight, or the GEMM operands, narrowed to float32 on an
accelerator. The wide scratch dtype therefore follows the activation:
`float64` decodes and multiplies in float64, and every other wide case uses
FP32. CPU keeps its FP32 decode for every activation dtype, which is the
documented existing behavior; a CPU float64 caller is still within `2e-3` of
the float64 oracle, not bitwise exact.

The operands were the actual defect, not the bias add: the former branch cast
`x` with `.float()`, so a float64 activation re-entered the GEMM as float32.
`bias.float()` is lossless for the FP16/BF16/FP32 checkpoint bias, which is why
widening the bias alone changes nothing measurable. The bias is still sent to
the scratch dtype so a float64 bias is not narrowed by the epilogue, matching
the operand dtype. On an accelerator the fixed float64 path is bitwise equal to
the float64 oracle across twelve seeds with no bias and with a stored BF16
bias; the unfixed `x.float()` path was not bitwise for any of six seeds with a
mixed bias, at up to `1.4e-4` pointwise relative on a `256x256` matrix. No bias
was needed for the error: the cast alone rounds every partial sum.

The meta and zero-row branches return `self.empty_linear_output(x)` directly.
That helper already applies the adapter exactly once; applying it again in the
caller doubled the adapter contribution on both paths. The meta check runs
before the online rotation, and the zero-row branch runs on the real device
after it, so each path is covered by its own test.

Measured on the decoded fallback with a BF16 weight `65536` and an FP16
activation `2**-16`: CPU returned `1` before and after; the accelerator fallback
returned `inf` before and `1` after. The test matrix also covers negative weight
range, a BF16 weight below the FP16 subnormal range, a weight that needs FP32
accumulation, and a BF16 activation whose bias cancels an out-of-FP16 sum.

The regressions `test_linear_fallback_preserves_bf16_weight_range`,
`test_linear_fallback_rounds_only_the_final_bf16_output`,
`test_linear_fallback_preserves_bf16_range_under_autocast`,
`test_linear_fallback_preserves_bf16_range_for_lossless_activation_under_autocast`,
`test_linear_fallback_keeps_float64_activation_precision`, and
`test_linear_fallback_keeps_float64_multiply_wide_for_mixed_bias` compare the
packed forward result to an independent FP64 Torch reference on CPU and on the
available accelerator. No dense weight is retained after forward.

## Metadata-only inputs

A meta module answers `forward` from its metadata alone. Lazy-load and offload
shells construct quant-linear layers on the meta device, so the packed buffers
hold no values; decoding them or reading `exp_base` would raise
`Tensor.item() cannot be called on meta tensors`. `forward` returns the
shape/dtype-correct empty output from `empty_linear_output()` before the online
rotation and before the decode path, matching the zero-row contract and the
other quant-linear layers.

### NVIDIA packed output range

The native BF16 dot and decoded prefill dot accumulate in FP32.
Their biased output can still be nonfinite when the pre-bias FP32 product
overflows, even if adding the checkpoint bias gives a finite BF16 value.
The PyTorch native operator now checks biased packed outputs on device.
Only nonfinite entries are recomputed from the packed checkpoint with an
FP64 dot and bias, then rounded directly to BF16. The repair uses no
dense weight, temporary buffer or host read.

```mermaid
flowchart LR
    A["Packed NF12 linear or decoded prefill dot"] --> B["Write BF16 output"]
    B --> C{"Biased packed output is nonfinite?"}
    C -- Yes --> D["Decode requested weights and reduce in FP64"]
    D --> E["Add BF16 bias and round to BF16"]
    C -- No --> F["Keep native output"]
```

## Bounded fallback decode tiles

The Torch fallback now decodes output rows in 16-row-aligned tiles under a
16 MiB budget instead of materializing the full `N x K` decoded weight. Each
tile is multiplied, biased, rounded into the activation dtype, and released
before the next tile. CPU always tiles when the weight exceeds the budget;
CUDA tiles only short batches (`rows <= 64`) whose decoded working plane is at
least 96 MiB, because column splitting regressed large-M prefill on RTX 4090
and RTX 5090. Full details and measurements are in
[kernel scratch lifecycle](kernel-scratch-lifecycle.md#nf12-linear-fallback-decode-tiles).

```mermaid
flowchart LR
    A["NF12Linear fallback"] --> B{"CPU, or CUDA rows <= 64<br/>and weight >= 96 MiB?"}
    B -- "yes" --> C["Decode 16-row-aligned tile<br/>under 16 MiB budget"]
    C --> D["Tile GEMM, bias, cast into output slice"]
    D --> E{"More output rows?"}
    E -- "yes" --> C
    E -- "no" --> F["Activation-dtype result"]
    B -- "no" --> G["Single full-width decoded GEMM"]
    G --> F
```

| Field | Value |
| --- | --- |
| Operation | Decode 16-row-aligned NF12 output slices and compute `x @ W.T + bias` per tile into one activation-dtype result; no dense weight survives the call |
| Regimes | CPU fallback at every M (decode and prefill) when the full decoded plane exceeds the tile budget; CUDA/HIP fallback at short batches `M <= 64` when the decoded plane is at least 96 MiB |
| Dispatch domain | `_fallback_should_tile`: CPU and `tile_rows < out_features`; CUDA and `rows <= 64` and `out_features * in_features * working_bytes >= 96 MiB`; 16 MiB budget, 16-row alignment. All other shapes, single-tile layers and non-1D biases keep the previous single full-width GEMM. Non-CUDA accelerators keep the previous path. No AUTO selection |
| Layouts | Unchanged packed `[N, K*3/2]`, global escape table and `exp_base`; row slices are 16-row aligned and retain the whole escape table; no repack or padding change |
| Numerics | Decode is bit-exact; the wide branch keeps the activation compute dtype (`FP32`, or `FP64` for float64 on an accelerator); CPU non-finite retry still recomputes the whole output in FP64. FP64 oracle sweep: worst relative error `2.1e-4` for FP16/BF16, `1.6e-7` for FP32, `2.8e-17` for FP64; base-vs-candidate parity bitwise on CPU and untiled shapes, at most `1.5e-5` relative on tiled GPU FP16 |
| Determinism | Fixed ascending output-row order, no atomics or data-dependent selection; repeated runs are bitwise identical |
| Arch coverage | CPU, NVIDIA RTX 4090 (SM 8.9) and RTX 5090 (SM 12.0) run. ROCm/RDNA4, XPU, MPS and NPU fallback tiling were not run; those devices keep the full-weight path |
| Resources | One tile of at most 16 MiB working plane plus the preallocated activation-dtype output; one tile live at a time; no retained scratch, cache or dense weight |
| Runtime contract | No environment switch or global state; no host sync in the loop; CPU `torch.compile` tiled forward matched eager bitwise; graph capture is unchanged (`SUPPORTS_GRAPH_CAPTURE = False`). Grad-mode forwards are differentiable; autograd saves each decoded tile for backward as it did the full weight before |
| Selectability | No new backend or switch. `dequantize_weight` remains the explicit full export; compare against base `e19873f86` or pass a base checkout to `scripts/bench_nf12_linear_scratch.py --baseline-root` |
