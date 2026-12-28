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

The default module never quantizes activations. The W8A8 opt-in is a separate,
explicit request, and every inference fallback keeps its per-token activation
quantization. Autograd stays on the differentiable W8A16 fallback.

```mermaid
flowchart TD
    A["TorchFP8Linear.forward"] --> B{"_can_use_scaled_mm"}
    B -- "activation_quant_method == none<br/>default, or autograd" --> F["_forward_dequant_matmul W8A16"]
    B -- "activation_quant_method == per_token<br/>and tensor or row weight scales" --> C["_forward_scaled_mm"]
    C --> D["_quantize_input_for_scaled_mm<br/>one amax per token"]
    D --> E["torch._scaled_mm rowwise W8A8"]
    B -- "per_token inference fallback:<br/>block scales, padded shape, biased HIP" --> G["_forward_dequant_matmul<br/>per-token activation quantization"]
    E -- "kernel rejects the format" --> H["one-time warning<br/>_scaled_mm_hard_disabled = True"]
    H --> G
    classDef failure fill:#fdd,stroke:#c00,color:#000
    class H failure
```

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
stays on the W8A16 default. The opt-in is an inference-time module switch for
callers that want W8A8 and accept its accuracy contract.

## Failure and ambiguity contract

| Situation | Before | After |
| --- | --- | --- |
| Default tensorwise FP8 on GPU | W8A8 with a per-tensor activation scale | W8A16; `_can_use_scaled_mm` returns `False` |
| `activation_quant_method="per_token"`, e4m3, bias-free | not expressible | W8A8 with per-token scales |
| `activation_quant_method="per_token"`, e5m2 | e5m2 W8A8 on ROCm; unsupported on CUDA | `_scaled_mm` rejects it, one warning, per-token quantized fallback |
| `activation_quant_method="per_token"`, padded width or HIP with bias | fallback did not quantize activations | per-token quantized fallback; HIP adds the bias after the wide reduction |
| `activation_quant_method="per_token"`, `float8_e8m0fnu` | silently ran W8A16 | `ValueError` at construction or `set_activation_quant_method` |
| Unknown `activation_quant_method` | silently per-tensor W8A8 | `ValueError` at construction or `set_activation_quant_method` |
| Autograd or empty input | dequant fallback | unchanged: dequant fallback (empty input stays empty) |

## Hardware support for the W8A8 opt-in

| Device | e4m3 rowwise `_scaled_mm` | e5m2 rowwise `_scaled_mm` |
| --- | --- | --- |
| CUDA (RTX 4090, torch 2.16+cu130) | FP16, BF16, and FP32 output | rejected by cuBLASLt |
| ROCm (R9700/gfx1201, torch 2.16+rocm10.1) | BF16 output only | rejected by hipBLASLt |

Inference fallbacks for unsupported `_scaled_mm` combinations keep the explicit
W8A8 request by quantizing activations per token before the dequantize + matmul
fallback. They never switch silently to W8A16 or to a per-tensor activation
scale. Autograd stays on the differentiable W8A16 fallback.

## Validation

| Test | Invariant |
| --- | --- |
| `tests/kernels/test_fp8_kernel.py::test_fp8_default_forward_is_w8a16` | Default tensor/row/block e4m3 and e5m2 match an independent FP64 weight-only oracle within `2e-3`; `_can_use_scaled_mm` is `False` |
| `tests/kernels/test_fp8_kernel.py::test_fp8_default_forward_is_batch_invariant` | The same four rows are unchanged when a `2000.0` row is batched beside them |
| `tests/kernels/test_fp8_kernel.py::test_fp8_w8a8_is_opt_in_and_uses_per_token_scales` | W8A8 is reachable only through the explicit method, `scale_a` is `(tokens, 1)`, and per-row codes/scales are bitwise independent of neighbours |
| `tests/kernels/test_fp8_kernel.py::test_fp8_w8a8_forward_is_batch_invariant` | The explicit W8A8 path is batch-invariant too |
| `tests/kernels/test_fp8_kernel.py::test_fp8_forward_matches_dequantized_reference` | The shipped default path is tested without disabling `_scaled_mm` |
| `tests/kernels/test_fp8_kernel.py::test_fp8_w8a8_per_token_fallback_quantizes_activations` | Padded widths and a zero bias keep the same per-token quantized projection on CPU and GPU |
| `tests/kernels/test_fp8_kernel.py::test_fp8_w8a16_default_does_not_quantize_activations` | The default W8A16 path keeps activations wide |
| `tests/kernels/test_fp8_kernel.py::test_fp8_w8a8_per_token_rejects_unsigned_e8m0_format` | `per_token` rejects the unsigned E8M0 weight format |

Introduced for issue #4177; fallback consistency fixed for issue #10895.
