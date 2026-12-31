<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# FP8 weight-only dispatch: W8A16 by default

`TorchFP8Linear` stores FP8 weights. By default it **dequantizes the weight
tile for the current matmul and keeps activations in their input FP16/BF16
dtype**, so the layer is **W8A16**. The GPU `torch._scaled_mm` path quantizes
activations; it is taken **only** when the module is explicitly switched to
`activation_quant_method="per_token"`, which makes the layer **W8A8** with one
activation scale per token.

There is deliberately no per-tensor activation mode. A per-tensor `amax` makes
one row's output depend on the largest activation batched beside it, so the
same rows produce different results depending on their neighbours. That is a
semantic defect, not an accuracy budget: measured on an R9700, the default
per-tensor W8A8 path was 10-25x over the `2e-3` inference tolerance and moved
rows by ~4% when a `2000.0` activation joined the batch.

## Old flow

`_can_use_scaled_mm` admitted every tensorwise FP8 module on CUDA/ROCm, and
`_quantize_input_for_scaled_mm` reduced the activation `amax` over the whole
batch. A "weight-only" layer therefore ran W8A8 on GPU.

```mermaid
flowchart TD
    A["TorchFP8Linear.forward"] --> B{"_can_use_scaled_mm"}
    B -- "weight_scale_method == tensor<br/>CUDA or ROCm, FP16/BF16" --> C["_forward_scaled_mm"]
    C --> D["_quantize_input_for_scaled_mm<br/>per-tensor amax over all tokens"]
    D --> E["torch._scaled_mm W8A8"]
    B -- "row or block scales" --> F["_forward_dequant_matmul W8A16"]
    E --> G["a row's output depends on<br/>the other rows in the batch"]
    classDef failure fill:#fdd,stroke:#c00,color:#000
    class D,E,G failure
```

| Mechanism | Before | After |
| --- | --- | --- |
| Dispatch gate | `weight_scale_method == "tensor"` alone selected `_scaled_mm` (`gptqmodel/nn_modules/qlinear/fp8.py:630` at the parent revision) | `activation_quant_method == "per_token"` is required (`:677`) |
| Activation scale | `amax()` over all tokens for tensorwise weights (`:605-613` at the parent revision) | `amax(dim=1, keepdim=True)`, one scale per token (`:650-657`) |
| Default arithmetic | W8A8 on CUDA/ROCm, W8A16 elsewhere | W8A16 everywhere |
| Scale shape passed to `_scaled_mm` | per-tensor scalar | rowwise `scale_a` `(tokens, 1)` and `scale_b` `(1, out_features)` |
| Accuracy coverage | `tests/kernels/test_fp8_kernel.py` disabled the path | the default path is tested against an independent FP64 weight-only oracle |

## New flow

`activation_quant_method="none"` keeps the default W8A16 path. The explicit
W8A8 mode uses the same per-token FP8 activation codes in the native and Torch
paths. Gradients through the input, weight, or weight scales use W8A16.

```mermaid
flowchart TD
    A["TorchFP8Linear.forward"] --> B{"_can_use_scaled_mm"}
    B -- "native rowwise kernel eligible" --> S{"_scaled_mm_weight_scale_is_finite"}
    S -- "yes" --> C["_forward_scaled_mm"]
    C --> E["torch._scaled_mm rowwise W8A8"]
    B -- "native kernel ineligible" --> F["_forward_dequant_matmul"]
    F --> D{"_uses_per_token_activations"}
    D -- "none or base operand requires grad" --> W["W8A16 matmul"]
    D -- "per_token" --> G["_forward_quantized_wide_matmul"]
    S -- "no" --> G
    E -- "kernel rejects the format" --> H["one-time warning<br/>_scaled_mm_hard_disabled = True"]
    H --> F
    E -- "allocation fails" --> X["propagate the error"]
    classDef failure fill:#fdd,stroke:#c00,color:#000
    class H,X failure
```

`_quantize_input_for_scaled_mm` computes FP8 codes and one FP32 scale per
activation row. The Torch fallback applies block weight scales before reducing
over the input channels. Tensor and row weight scales can be applied after the
reduction. It applies the activation scale and checkpoint bias in FP64 before
casting to the input dtype. The block path uses an FP64 reduction when the
decoded weights and unscaled activation codes could exceed the FP32 range
or their smallest nonzero product could fall below the FP32 normal range.
The token scale can bring that product back into range after reduction.
The per-token scale and bias are applied in bounded row slices, and the FP64
wide fallback bounds its activation and product planes with 1024-row-aligned
slices above 128 MiB; see
[FP8 W8A8 per-token epilogue and wide-fallback row tiling](kernel-scratch-lifecycle.md#fp8-w8a8-per-token-epilogue-and-wide-fallback-row-tiling).
The block-scale fast branch also bounds its FP32 activation and product planes
with row chunks and output-column panels once their combined size exceeds
64 MiB; see
[FP8 W8A8 block fast-branch row and column tiling](kernel-scratch-lifecycle.md#fp8-w8a8-block-fast-branch-row-and-column-tiling).

The opt-in is the module method `set_activation_quant_method`, or the
`activation_quant_method` constructor keyword:

```python
from gptqmodel.nn_modules.qlinear.fp8 import TorchFP8Linear

weight_only = TorchFP8Linear(
    bits=8, group_size=128, sym=True, desc_act=False,
    in_features=4096, out_features=4096, weight_scale_method="tensor",
)  # W8A16
weight_only.set_activation_quant_method("per_token")  # explicit W8A8
```

`FP8Config` does not emit this keyword, so loaded checkpoints
stay on the W8A16 default. The opt-in is an inference-time module switch for
callers that want W8A8 and accept its accuracy contract.

## Failure and ambiguity contract

| Situation | Before | After |
| --- | --- | --- |
| Default tensorwise FP8 on GPU | W8A8 with a per-tensor activation scale | W8A16; `_can_use_scaled_mm` returns `False` |
| `activation_quant_method="per_token"`, e4m3, bias-free | not expressible | W8A8 with per-token scales |
| `activation_quant_method="per_token"`, e5m2 | e5m2 W8A8 on ROCm; unsupported on CUDA | `_scaled_mm` rejects it, one warning, per-token quantized fallback |
| `activation_quant_method="per_token"`, native kernel ineligible | fallback used wide activations | per-token FP8 codes and wide scaling and bias epilogue |
| `activation_quant_method="per_token"`, HIP with FP16 inputs or bias | native FP16 requests rounded through BF16; biased requests fell back to W8A16 | Torch W8A8 fallback rounds once to the input dtype |
| `activation_quant_method="per_token"`, `float8_e8m0fnu` | silently ran W8A16 | `ValueError` at construction or `set_activation_quant_method` |
| Unknown `activation_quant_method` | silently per-tensor W8A8 | `ValueError` at construction or `set_activation_quant_method` |
| Input, weight, or scale requires gradients | differentiable W8A16 | differentiable W8A16 |
| Empty input | returns an empty output | returns an empty output |

## Hardware support for the W8A8 opt-in

| Device | e4m3 rowwise `_scaled_mm` | e5m2 rowwise `_scaled_mm` |
| --- | --- | --- |
| CUDA (RTX 4090, torch 2.16+cu130) | FP16, BF16, and FP32 output | rejected by cuBLASLt |
| ROCm (R9700/gfx1201, torch 2.16+rocm10.1) | BF16 output only | rejected by hipBLASLt |

Native rowwise `_scaled_mm` requires aligned tensor or row scales and a passing
capability probe for the requested output. The HIP path additionally requires a
bias-free layer with BF16 input. Other inference calls in `per_token` mode use
the Torch fallback. FP8 conversion and the FP64 epilogue run on CPU when the
input is on a device outside the CPU and CUDA/HIP paths.

## Validation

| Test | Invariant |
| --- | --- |
| `tests/kernels/test_fp8_kernel.py::test_fp8_default_forward_is_w8a16` | Default tensor/row/block e4m3 and e5m2 match an independent FP64 weight-only oracle within `2e-3`; `_can_use_scaled_mm` is `False` |
| `tests/kernels/test_fp8_kernel.py::test_fp8_default_forward_is_batch_invariant` | The same four rows are unchanged when a `2000.0` row is batched beside them |
| `tests/kernels/test_fp8_kernel.py::test_fp8_w8a8_is_opt_in_and_uses_per_token_scales` | W8A8 is reachable only through the explicit method, `scale_a` is `(tokens, 1)`, and per-row codes/scales are bitwise independent of neighbours |
| `tests/kernels/test_fp8_kernel.py::test_fp8_w8a8_forward_is_batch_invariant` | The explicit W8A8 path is batch-invariant too |
| `tests/kernels/test_fp8_kernel.py::test_fp8_forward_matches_dequantized_reference` | The shipped default path is tested without disabling `_scaled_mm` |
| `tests/kernels/test_fp8_kernel.py::test_fp8_w8a8_per_token_fallback_quantizes_activations` | Padded widths and a zero bias keep the same per-token quantized projection on CPU and GPU |
| `tests/kernels/test_fp8_kernel.py::test_fp8_w8a8_fallback_keeps_activation_scale_wide_through_bias` | Tensor, row, and block scales preserve the exact cancellation residual with autocast enabled |
| `tests/kernels/test_fp8_kernel.py::test_fp8_w8a8_block_fallback_keeps_scaled_product_in_range` | An overflowing FP32 intermediate can still yield a finite BF16 output |
| `tests/kernels/test_fp8_kernel.py::test_fp8_w8a8_hip_fp16_skips_bf16_output_kernel` | Aligned FP16 calls on HIP preserve values between BF16 outputs |
| `tests/kernels/test_fp8_kernel.py::test_fp8_w8a16_default_does_not_quantize_activations` | The default W8A16 path keeps activations wide |
| `tests/kernels/test_fp8_kernel.py::test_fp8_w8a8_per_token_rejects_unsigned_e8m0_format` | `per_token` rejects the unsigned E8M0 weight format |
| `tests/kernels/test_fp8_w8a8_block_fast_scratch.py` | The block fast branch bounds its FP32 activation/product planes, matches the whole-plane path and FP64 oracle, and stays deterministic and CUDA-graph capturable |

Introduced for issue #4177; fallback consistency fixed for issue #10895.
