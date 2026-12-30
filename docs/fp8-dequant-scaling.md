# FP8 dequantization scaling and AWQ GEMM dispatch

FP8 inference keeps the checkpoint weight in its packed FP8 representation and
dequantizes it into a transient FP32 buffer for the current forward. The scale
is stored as an inverse scale (`weight_scale_inv`), so dequantization is an
element-wise division, not a multiplication. This page describes the two
performance paths changed by issue #3971's follow-up work in issue #3984:

1. FP8 dequantization divides the FP32 weight buffer **in place** instead of
   materialising a full `N x K` FP32 scale tensor.
2. AWQ GEMM switches from the native split-K kernel to dequantise + FP32-output
   GEMM from 640 rows, instead of waiting for 1024 rows.

Both changes are fail-closed on shape/scale mismatches and keep no dense weight
or scale cache between calls.

## New FP8 dequantization flow

```mermaid
flowchart TD
    A["TorchFP8Linear.forward"] --> B["dequantize_weight"]
    B --> C{"prefer_cpu_dequant?"}
    C -- "yes" --> D["_dequantize_cpu"]
    C -- "no" --> E["_dequantize_native"]
    E --> F["deq = weight.to(torch.float32)"]
    F --> G{"weight_scale_method"}
    G -- "tensor" --> H["deq.div_(scale_inv)"]
    G -- "row" --> I["deq.div_(scale_inv.view(-1, 1))"]
    G -- "block, divisible" --> J["deq.view(nb, br, kb, bc).div_(scale_inv[:, None, :, None])"]
    G -- "block, non-divisible" --> K["_expanded_scale_inv padded/cropped fallback"]
    H --> L["deq.to(target_dtype).transpose(0, 1).contiguous()"]
    I --> L
    J --> L
    K --> L
    classDef fallback fill:#fff4e5,stroke:#b26a00,color:#111;
    class K fallback;
```

The common path allocates exactly one full-size buffer: the FP32 dequantization
result. FP8 to FP32 is exact, and the element-wise division order is unchanged,
so the output is bitwise identical to the previous `weight / expanded_scale`
formulation for divisible block shapes.

`_expanded_scale_inv` remains for non-divisible block shapes. It repeats each
block scale and then crops the result to the weight shape; if a floor-shaped
scale leaves rows or columns uncovered, the last scale row/column is replicated
first. The fallback never runs for the common 128x128 block shapes.

## New AWQ GEMM dispatch

```mermaid
flowchart TD
    A["AwqGemmFn.forward"] --> B["rows = input_rows(x)"]
    B --> C{"rows > 1024?"}
    C -- "yes" --> E["awq_dequantize_weights + _awq_fp32_output_mm"]
    C -- "no" --> D{"rows >= 640 and fp32_accum?"}
    D -- "yes" --> E
    D -- "no" --> F["_awq_cuda_gemm_forward (native split-K)"]
    E --> G["add bias in fp32, cast once to x.dtype"]
    F --> H["add bias in the native output dtype"]
    classDef native fill:#eef6ff,stroke:#1f5f9e,color:#111;
    class F,H native;
```

`_awq_fp32_output_mm` uses `torch.mm(..., out_dtype=torch.float32)` on CUDA so
the GEMM, the bias add, and the final cast each round once. The `out_dtype`
overload is CUDA-only; the helper uses an FP32-input `torch.mm` on CPU so the
unit tests remain portable. Production `AwqGEMMLinear` is CUDA-only.

Rows below 640 stay on the native split-K kernel, which is faster there. The
historical `rows > 1024` path keeps its dispatch and now also produces FP32,
which removes the fp16-before-bias rounding it previously had.

The tensor lifetimes for the large-M fallback, the wide-scale FP32 epilogue
and the backward weight reconstruction are documented in [legacy AWQ GEMM
dequantize-then-GEMM scratch](kernel-scratch-lifecycle.md#legacy-awq-gemm-dequantize-then-gemm-scratch).

## Before / after

| Area | Before (`origin/main`) | After |
| --- | --- | --- |
| FP8 block scale | `fp8.py:_dequantize_native` called `_expanded_scale_inv`, which ran two `repeat_interleave` calls, then `weight / expanded` | `fp8.py:520` divides `deq.view(nb, br, kb, bc)` in place with `scale_inv[:, None, :, None]` |
| FP8 row scale | `weight / scale_inv.view(-1, 1)` allocated a second full-size FP32 tensor | `fp8.py:534` `deq.div_(scale_inv.view(-1, 1))` |
| FP8 non-divisible block | full expansion could not broadcast to a smaller weight | `fp8.py:536` `_expanded_scale_inv` pads the last scale row/column and crops to the weight shape |
| AWQ threshold | `gemm_awq.py:84` `rows > 1024` | `gemm_awq.py:101` `rows > 1024 or (rows >= 640 and fp32_accum)` |
| AWQ output precision | `torch.matmul(x_2d, weight.to(x.dtype))` produced fp16/bf16 before the bias add | `gemm_awq.py:58` `_awq_fp32_output_mm` returns FP32; bias is added in FP32 and cast once |
| AWQ CPU tests | n/a | `_awq_fp32_output_mm` falls back to an FP32-input `torch.mm` |

## Contracts

- **No retained dense state.** The FP32 dequantization buffer and the
  dequantized AWQ weight are local to the call. Neither is stored on the module.
- **Bitwise FP8 equivalence.** Divisible tensor/row/block shapes produce the
  same bytes as the previous FP32 division. The regression test compares the
  in-place path with the old formulation using `torch.equal`.
- **Non-divisible fallback.** The fallback pads with the last scale row/column
  and crops to the weight shape. It is the only path that materialises the full
  expanded scale.
- **Dispatch contract.** `rows < 640` always uses the native AWQ kernel.
  `fp32_accum=False` keeps the historical `rows > 1024` dispatch. No
  `GPTQMODEL_*` switch selects either path.
- **Accuracy.** The FP32-output GEMM is accuracy-neutral or better than the
  native split-K kernel against an FP64 reference built from the dequantized
  weight.

Introduced by issue #3984.

## AWQ Triton GEMM with wide checkpoint scales

AWQ Triton computes the activation times the packed affine weight
`(code - zero) * scale` and adds the checkpoint bias before the output cast.
The fused kernel reduces each K tile within a single scale group. FP16 input
with FP16 scales uses the existing tile arithmetic. With BF16 input or wider
scales, the kernel applies the original scale in FP64 and keeps the scaled
partials in FP64. A BF16 tile uses an FP64 dot if its unscaled FP32 reduction
could overflow or its inputs contain subnormals.

The scheduler's dense plan preallocates one activation-dtype output. Wide
prefill calls decode bounded output-column weight panels and reduce bounded
input-row chunks into that output: FP16-scale layers use 16/8 MiB panels above
8192 output columns from 1024 rows, narrow widths use 32/16 MiB, and
FP32/FP64-scale layers use 32/16 MiB from 2048 rows. Decode rows, non-tileable
bias shapes and narrow FP32/FP64 layers retain the input-row K-chunk path.
Wide dense calls use FP32 GEMM for ordinary operands and evaluate a range check on the same
stream. For extreme inputs or scales, the packed FP64 repair replaces each
intermediate product tile before the bias add. A requested dense plan that
cannot use the packed repair uses FP64 decoded tiles directly. Wide input
gradients multiply by each decoded tile's transpose in FP64. Scratch holds one
bounded weight panel and one product tile beside the output, or one K chunk
when tiling is disabled.

```mermaid
flowchart TD
    A["AwqGEMMTritonLinear.forward"] --> B["select_awq_triton_plan"]
    B -->|Fused| C{"Activation and scales"}
    B -->|Dense| D["_dense_awq_forward decodes bounded panels"]
    C -->|FP16 pair| E["Existing FP16 tile arithmetic"]
    C -->|Wide| F["awq_gemm_kernel reduces codes and applies scales in FP64"]
    F --> G["Add bias and cast to the input dtype"]
    E --> G
    D -->|Wide, compatible geometry| H{"awq_dense_range_flag"}
    D -->|Other wide calls| I["FP64 tiled GEMM"]
    D -->|FP16 pair| G
    H -->|Ordinary operands| G
    H -->|Range risk| J["repair_awq_dense_output recomputes the product"]
    J --> G
    I --> G
```

### Old and new dispatch

| Stage | Before | After |
| --- | --- | --- |
| Plan selection | The module bypassed the scheduler for non-FP16 scales on ROCm. | `AwqGemmTritonFn.forward` selects a plan for every nonempty forward. |
| Fused math | `awq_gemm_triton` accepted FP16 activations and FP16 or FP32 scales. | Accepts FP16/BF16 activations and FP16/BF16/FP32 scales. Wide tiles use an FP64 epilogue and range-safe FP64 arithmetic when a BF16 unscaled dot requires it. |
| Dense plan and gradients | The full weight was decoded for GEMM or the input gradient. | `_dense_awq_forward` preallocates the output and decodes bounded output-column panels and input-row chunks for wide prefill; decode rows and non-tileable biases retain the K-chunk path. `_dense_awq_grad_input` releases each decoded tile after use. A device-side predicate selects range repair on wide dense forwards. |
| Dtype declaration | The class declared FP16 activation support. | `AwqGEMMTritonLinear` declares FP16 and BF16. BF16 AUTO keeps the portable reader on ROCm. |

### Kernel contract

| Field | Contract |
| --- | --- |
| Dispatch | `BACKEND.AWQ_GEMM_TRITON` serves W4 AWQ `FORMAT.GEMM` on CUDA and ROCm. K is a multiple of 32, N is a multiple of 8, and the group size is 32, 64, 128, or K (`-1`). BF16 Triton is opt-in through the explicit backend. The existing FP16 AUTO ranking is retained. |
| Regimes | Fused decode and dense prefill. The generic plan switches to dense for M above 128. A warmed device-specific plan or explicit schedule can select a different legal tile. A module handles M=0 before launch. MoE expert selection is outside this kernel. |
| Layout | Contiguous INT32 `qweight[K, N/8]`, INT32 `qzeros[K/G, N/8]`, and FP16, BF16, or FP32 `scales[K/G, N]`. There is no `g_idx` or automatic padding. Output preserves the input batch axes and replaces K with N. |
| Numerics | FP16/BF16 input and matching output dtype. Bias enters the wide sum once. Wide-path oracle tests compare to FP64 on both runtimes, including overflow, cancellation, and graph replay. |
| Determinism | The generic scheduler uses one K split under Torch deterministic algorithms. Explicit or legacy split-K plans may sum atomic partials in different orders. |
| Resources | Fused work uses output-sized accumulation storage. Dense work adds one decoded tile and activation/GEMM scratch. Packed storage is retained across calls. Register and shared-memory use depend on the selected tile. |
| Runtime | Eager execution and graph capture after warming the exact plan. Range selection stays on the input device's current stream. CPU offload materializes packed tensors before forward. |
| Selectability | Use `BACKEND.AWQ_GEMM_TRITON` to select this reader or `BACKEND.AWQ_TORCH` for the portable reader. |
