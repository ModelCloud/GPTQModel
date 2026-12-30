<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Adapter output in quantized projections

Use [the shared output helpers](../gptqmodel/nn_modules/qlinear/_adapter_output.py)
when implementing a quantized projection. A backend selects its base kernel,
computes a biased or bias-free result, and supplies the activation in the
coordinates used by the adapter. The shared helper applies the binding once.
The binding owns scaling and request selection.

## Choosing an output operation

| Helper | Use | Precision and layout |
| --- | --- | --- |
| `finish_adapter` | The base already includes any bias. | Preserve the adapter result unless the backend requests a final `output_dtype`. |
| `finish_flat_adapter` | Empty or meta outputs where the adapter expects matrices. | Supply the row count explicitly so zero rows and zero feature widths remain unambiguous. Restore the original output shape afterwards. |
| `finish_awq_output` | AWQ projections that round before adapter application. | GEMV and GEMV_FAST pass a pending bias only when the native kernel did not fuse the addition. Add it once before rounding. |
| `apply_adapter_output` | Torch linear with optional native LoRA decode. | Request an activation-dtype result. Fall back to `finish_adapter` when the specialized implementation declines. |

## What remains backend-specific

Previously every projection repeated the binding call. After migration,
`finish_adapter` owns the sole direct generic adapter call under
`nn_modules/qlinear`. Keep these decisions with the backend.

- **Coordinates.** Paro Triton preserves the input from before its pair
  rotations. TritonV2 passes its rotated activation in the original shape.
  The output helper cannot infer either convention from a packed weight.
- **Empty and meta execution.** BaseQuantLinear and FP8 first retain the
  differentiable zero contributions of trainable operands. NF12 validates
  the meta input width. These paths then use the shared flattening helper
  when a binding exists, without decoding any weight.
- **Result shape.** GGUF, Paro and FP8 apply adapters to flattened rows
  before restoring leading dimensions. QQQ Torch supplies a flat input
  and a base already reshaped to the output dimensions. Keep each call
  consistent with the caller's tensor shapes.
- **Rounding.** AQLM, ExLlamaV2, FITQ, native QQQ and Torch Tetra request
  a final cast after adapter addition. BitBLAS requests that cast only for
  supported input dtypes. See [adapter forward dtypes](adapter-forward-dtype.md)
  for the AWQ and Torch variants.
- **Specialized LoRA.** Torch rank-16 decode and prefill operate directly
  on low-rank factors. Prefill needs the output tile coordinates and a wide
  reduction before the final store. A completed native route returns its
  result immediately. Sending that result through the generic helper again
  would double the update.

## Validation

Run `python -m pytest -q tests/test_adapter_output_contract.py tests/test_awq_adapter_output.py tests/test_empty_batch_adapter_once_10337.py`
to check ownership, rounding, application count, shapes and gradients. For a
new backend, also compare ordinary nonempty decode and prefill with its
independent reference on each supported device.
