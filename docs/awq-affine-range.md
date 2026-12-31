<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# AWQ affine range and packed decode

AWQ staging must choose scales and zero points that remain finite after the
selected checkpoint layout packs and decodes them. This is especially relevant
for FP16 weights near ±65504. The boundary repair introduced in PR #3722 is
localized to groups whose affine scale or decoded endpoint exceeds the dtype
range; ordinary groups retain their existing rounding path.

| Before | After |
| --- | --- |
| `AWQProcessor.pseudo_quantize_tensor` repaired only nonfinite scale subtraction (`gptqmodel/looper/awq_processor.py:1990` at the PR's previous revision). | `_awq_affine_qparams` also checks the largest code's decoded range and the GEMV-fast scaled zero offset. |
| Staging clamped a nonfinite reconstructed weight, which could differ from the packed code's output. | `_awq_bound_affine_codes` chooses a finite code before reconstruction; the in-place clip path uses the same rule. |
| `AwqGEMVFastLinear.pack` could reject an infinite FP16 scaled zero offset. | `apply_quant` passes the resolved format to staging so GEMV-fast/LLM-AWQ metadata can fit the stored offset. |

```mermaid
flowchart TD
    A["AWQProcessor.apply_quant"] --> B["pseudo_quantize_tensor with resolved FORMAT"]
    B --> C["_awq_affine_qparams includes zero in range"]
    C --> D{"Scale or endpoint outside dtype range?"}
    D -- No --> E["Keep ordinary rounding path"]
    D -- Yes --> F["Refit overflowing BF16 spans in FP64 and lower overflowing one-sided endpoints"]
    F --> G{"GEMV_FAST or LLM_AWQ?"}
    G -- Yes --> H["Constrain scale and exact FP16 scaled zero offset"]
    G -- No --> I["Compute integer zero point"]
    H --> P{"Representable within code limit?"}
    P -- Yes --> I
    P -- No --> X["Raise if no finite offset can be represented"]
    I --> J["Round and clamp integer codes"]
    J --> K["_awq_bound_affine_codes on repaired groups"]
    E --> J
    K --> L["Stage reconstructed weights and metadata"]
    L --> M["AwqTorchLinear or AwqGEMVFastLinear pack"]
    classDef failure fill:#fdd,stroke:#c00,color:#000
    class X failure
```

For the GEMM layout, decoding is `(code - zero) * scale` in the stored scale
dtype. GEMV-fast and LLM-AWQ store `-scale * zero` in FP16 and their native
decode uses a half FMA. Boundary repair therefore chooses an exactly
representable offset, so a packed zero weight remains zero. Unit tests check
complete packed words and both decode formulas against a separate scalar
reference at extrema and half-step neighbors.

## Group metadata during pack

`awq_affine_codes` broadcasts scale and zero values for regular groups with
a known size. Previously every pack request gathered both metadata tensors
at weight-matrix shape. Explicit column-to-group maps and partial groups
still use indexed selection.

```mermaid
flowchart LR
    A["awq_affine_codes"] --> B{"Complete consecutive groups?"}
    B -- "Yes" --> C["View code rows as groups and broadcast metadata"]
    B -- "No" --> D["Select metadata using the input column map"]
    C --> E["Round and clamp packed codes"]
    D --> E
```

When the group index is irregular and the weight is 2-D, `awq_affine_codes`
tiles the output rows: each tile gathers its divisor columns and converts its
zero points into an owned tile before rounding and clamping into the output.
The regular integer-group path stays a broadcast over grouped rows, and scalar
or small shapes keep the single-expression fallback. The bounded scratch is
documented in [AWQ packing, affine rounding and repack scratch](kernel-scratch-lifecycle.md#awq-packing-affine-rounding-and-repack-scratch).

## Standalone finite-grid validation

The standalone packer reuses the source extrema for both fitting and validation.
After code repair, each group's smallest and largest used code bound its
reconstructed values on the stored affine grid.

```mermaid
flowchart TD
    A["quantize_awq_weight reduces source extrema"] --> B["_quantize_affine_groups fits scales and repairs codes"]
    B --> C["quantize_awq_weight reduces used codes and decodes their endpoints"]
    A --> D{"Source and decoded extrema finite?"}
    C --> D
    D -- Yes --> E["pack_awq writes the checkpoint tensors"]
    D -- No --> F["Raise ValueError"]
    classDef failure fill:#fdd,stroke:#c00,color:#000
    class F failure
```

The affine fit uses a tensor divisor so CUDA divides the span directly.
A rounded reciprocal can move an exact BF16 storage tie across the midpoint.
The repair gate tests the largest code's actual rounded decode, which also
catches FP32 products whose scale exactly equals the rounded scale limit.

When repair is needed, `_quantize_affine_groups` checks each group's greatest
possible code distance from zero. If only a minority can overflow, the
repair reads and updates those rows. A dense repair uses the contiguous
path to avoid copying most of the grid through indexing.

```mermaid
flowchart TD
    A["_awq_affine_qparams fits the span using tensor division"] --> B{"Stored endpoint decode overflows?"}
    B -- No --> C["_awq_round_affine_codes selects codes"]
    B -- Yes --> D["_awq_affine_qparams repairs one-sided scales"]
    D --> C
    C --> P{"Repair requested?"}
    P -- Yes --> E["_quantize_affine_groups checks each group's possible decode endpoints"]
    E -- Sparse --> F["_awq_bound_affine_codes repairs indexed rows"]
    E -- Dense --> G["_awq_bound_affine_codes repairs the contiguous grid"]
    E -- "All endpoints fit" --> H["Return codes on the stored grid"]
    F --> H
    G --> H
    P -- No --> H
```

Both `_awq_round_affine_codes` and `_awq_bound_affine_codes` bound their
scratch by row tiles on large grids. The FP32 direct path writes the
FP64-rounded quotient into the FP32 result slice without a second FP32 tile;
FP16 and BF16 results receive one FP32 tile at a time. `_awq_bound_affine_codes`
clones the input once and updates each tile in place, while
`_awq_bound_affine_codes_inplace` applies the same mask updates to freshly
owned dense-repair codes without allocating a second code plane. FP64 sources,
small grids, scalar shapes and sparse indexed repair keep their existing
paths. `_awq_round_affine_codes` also accepts an explicit `result_dtype`;
`quantize_awq_weight` uses `torch.uint8` because every code fits in one byte.
For `uint8` codes, `_awq_bound_affine_into` keeps the decoded endpoint in the
scale/zero dtype instead of casting it back to the code dtype, so overflow
detection is unchanged. The packed checkpoint bytes remain bitwise identical.
See [AWQ packing, affine rounding and repack scratch](kernel-scratch-lifecycle.md#awq-packing-affine-rounding-and-repack-scratch)
and [AWQ quantization uint8 code plane](kernel-scratch-lifecycle.md#awq-quantization-uint8-code-plane).
