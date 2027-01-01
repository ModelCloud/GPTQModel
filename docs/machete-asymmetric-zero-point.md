<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Machete asymmetric zero points: one dtype, one rounding step

Asymmetric Machete layers load GPTQ or AWQ checkpoints whose weights are
`(code - zero) * scale`. Two things have to hold for the native kernel to
produce that value:

1. `forward` must pass the activation, group scale and group zero point with
   the same dtype. The generated kernels declare
   `b_group_zeropoint` equal to the activation type
   (`gptqmodel_ext/machete/generate.py:634`), and `mm_dispatch` matches the
   signature exactly (`generate.py:116-158`); any other combination ends in
   `TORCH_CHECK_NOT_IMPLEMENTED`.
2. The mainloop must round once, after subtracting the integer zero point and
   multiplying by the scale. A pre-rounded `-zero * scale` offset added after
   the multiply rounds twice and can move a finite weight by one storage step.

This page documents the operand and rounding contract that both
`MacheteLinear` and `AwqMacheteLinear` now share, and the fail-closed checks
that run before the checkpoint layout is replaced.

## Contract

| Surface | Value | Owner |
| --- | --- | --- |
| Checkpoint `qzeros` | packed integer words (GPTQ: packed along `in_features`; AWQ: packed along `out_features`, interleaved) | checkpoint |
| `module.qzeros` after `post_init()` | **logical** zero points in the scale dtype, shape `(num_groups, out_features)` | `zero_points_in_scale_dtype` (`gptqmodel/utils/packing_math.py:42`) |
| `b_group_scales` / `b_group_zeros` at launch | activation dtype, derived per call; storage is not mutated | `MacheteLinear.forward` (`gptqmodel/nn_modules/qlinear/machete.py:352`), `AwqMacheteLinear.forward` (`machete_awq.py:240`) |
| Dequantized weight | `round((code - zero) * scale)` in the scale dtype | `transform_A_kblock` (`gptqmodel_ext/machete/machete_mainloop.cuh:1365`) |
| Symmetric layer | `qzeros` emptied, `has_zero_points = False`, zero path not compiled into the kernel | `MacheteLinear.post_init` |

`module.qzeros` is a runtime table, not a checkpoint round trip: `post_init()`
also sets `_native_shuffled = True` because `qweight` is Machete-prepacked.

## New flow

```mermaid
flowchart TD
    A["checkpoint qweight + qzeros + scales"] --> B["post_init: unpack qzeros to int32"]
    B --> C["zero_points_in_scale_dtype"]
    C -->|"not exactly representable"| X1["ValueError<br/>checkpoint tensors untouched"]
    C --> D["permute packed qweight rows<br/>(bounded tiles)"]
    D --> E["validate_packed_narrow_products"]
    E -->|"product overflows scale dtype"| X2["ValueError<br/>checkpoint tensors untouched"]
    E --> F["transpose packed qweight,<br/>store logical qzeros"]
    F --> G["_native_shuffled = True"]
    G --> H["forward: activation_dtype = input.dtype"]
    H --> I["b_group_scales and b_group_zeros cast to activation_dtype"]
    I --> J["machete_mm dispatch matches one dtype"]
    J --> K["transform_A_kblock"]
    K --> L["upcast code to scale type"]
    L --> M["subtract zero point (exact integers)"]
    M --> N["multiply by scale (single rounding)"]
    N --> O["round((code - zero) * scale)"]
```

## Before the fix

```mermaid
flowchart TD
    A["checkpoint qzeros"] --> B["scaled_zero_offset: round(-zero * scale) into scale dtype"]
    B --> C["module.qzeros holds a pre-rounded offset"]
    C --> D["forward casts scales to activation dtype"]
    C --> E["MacheteLinear forward forwards qzeros with its storage dtype"]
    D --> F{"mm_dispatch dtype match"}
    E --> F
    F -->|"FP16 table, BF16 activation"| G["TORCH_CHECK_NOT_IMPLEMENTED"]
    F -->|"matching dtype"| H["mainloop: round(code * scale)"]
    H --> I["add pre-rounded offset"]
    I --> J["double rounding distorts finite weights"]
```

`AwqMacheteLinear.forward` already cast both operands, so the AWQ path only
had the double-rounding defect.

The issue fixtures show both failures: on the GPTQ path a BF16 activation with
an FP16 zero table is rejected by dispatch, and a same-dtype FP16 layer decodes
`code = 14`, `zero = 10`, `scale = 5000` to `inf` because `code * scale`
overflows before the offset is added. The new order stays finite at `20000`.

## Failure paths

| Situation | Before | After |
| --- | --- | --- |
| Activation dtype differs from the stored zero table | native dispatch error at first forward | operands cast per call; kernel sees one dtype |
| Zero point not exactly representable in the scale dtype | silently rounded into the offset | `ValueError("Zero points cannot be stored exactly ...")` in `post_init` |
| `(code - zero) * scale` outside the scale dtype range | `inf` in the decoded weight, or an `inf` offset rejected later | `ValueError("Scaled zero-point product is not finite ...")` before any registered tensor is rewritten |
| Symmetric checkpoint | `qzeros` discarded | unchanged |

Both validations run before `machete_prepack_B`, `scales`, `qweight` or
`qzeros` are replaced, so a rejected load leaves the checkpoint layout intact
(`tests/test_packing_numeric_boundaries.py::test_machete_rejects_affine_overflow_before_repacking`).

## Bounded post-init scratch

`MacheteLinear.post_init` and `AwqMacheteLinear.post_init` used to unpack the
full `[K, N]` int32 code matrix, permute or undo the AWQ interleave on it, and
repack it before `machete_prepack_B`. For a 4096x4096 4-bit layer the packed
payload is 8 MiB, while that intermediate plus the repacked/transposed copies
peaked at 128 MiB on an RTX 4090.

Both paths now use `gptqmodel/utils/packed_repack.py`:

- `permute_gptq_packed_rows` gathers and shifts packed rows in 4 MiB tiles for
  the `desc_act` reorder.
- `repack_awq_packed_to_gptq` converts AWQ N-packed words to GPTQ K-packed
  words in the same bounded tiles.
- `validate_packed_narrow_products` decodes one tile at a time while keeping
  the original group scope, dtype rounding order and error messages.

Measured on an RTX 4090 with a 4096x4096 4-bit layer (8 MiB payload):

| Path | Before peak | After peak | Before time | After time |
| --- | --- | --- | --- | --- |
| GPTQ `desc_act` row permute | 128.0 MiB | 20.1 MiB | 1.9 ms | 0.9 ms |
| AWQ Machete repack | 128.0 MiB | 17.5 MiB | 46.2 ms | 3.1 ms |
| AWQ Swordfish repack | 128.0 MiB | 17.5 MiB | 48.7 ms | 3.3 ms |
| Packed narrow-product validation | 129.4 MiB | 6.5 MiB | 2.0 ms | 5.9 ms |

These are post-init measurements; runtime forward kernels are unchanged. The
tiled validation is slower per layer because it decodes groups sequentially,
but it runs once at load time and replaces a full `[K, N]` materialization.
The repacked output is bit-identical to the previous unpack/permute/repack
path, covered by `tests/test_packed_repack_scratch.py`. As before, native
Machete prepack/forward kernels are SM90-only and were not executed on the RTX
4090; the module integration tests mock `machete_prepack_B` and assert the
exact packed tensor and layout handed to it.

## Evidence and limits

CPU tests pin the Python launch contract, the runtime representation and a CPU
mirror of the new operand order:
`tests/test_machete_asymmetric_zero_point_5800.py`. Native Machete kernels are
Hopper-only, so the C++ ordering change in `transform_A_kblock` is not executed
on non-SM90 hosts; the SM90 real-model comparison remains
`tests/kernels/test_asymmetric_real_models.py` (skipped off SM90). Treat the
native numeric delta as unmeasured until that test runs on Hopper hardware.

Introduced in [PR #5914](https://github.com/ModelCloud/GPTQModel/pull/5914) for issue #5800.

## GPTQ zero point unpacking

Asymmetric Machete and Swordfish prepare logical zero points before inference. For 4-bit and 8-bit codes in INT32 words, unpacking preserves the low-to-high lane order along the packed dimension, including the sign bit. Other formats keep the existing loop.

| Stage | Before | After |
|---|---|---|
| Shift | One packed-size temporary per iteration | Broadcast shifts into an explicit contiguous output |
| Mask | Second packed-size temporary, then copy | In place on the output |

```mermaid
flowchart LR
    A[Packed words] --> B[Shift one lane] --> C[Mask into temporary] --> D[Copy into strided slice]
    D --> B
```

```mermaid
flowchart LR
    A[Packed words] --> B[Shift into output lanes] --> C[Mask output in place] --> D[Restore axis order]
```

## Affine product validation

Machete checks whether dequantized GPTQ and AWQ products fit the scale dtype before installing packed weights. Each decoded INT32 tile belongs to the validator. When each column has one INT32 zero point, the validator can subtract that row directly from the tile. The packed checkpoint and zero points remain read-only.

| Stage | Before | After |
|---|---|---|
| INT32 zero per column | Allocate a second INT32 tile | Subtract in place |
| Other affine inputs | Use Torch promotion and broadcasting | Unchanged |
| Range check | Reduce absolute differences and reject nonfinite scaled maxima | Unchanged |

```mermaid
flowchart LR
    A[Decode tile] --> B[Allocate difference tile] --> C[Release codes] --> D[Check scaled maxima]
```

```mermaid
flowchart LR
    A[Decode tile] --> B{One INT32 zero per column?}
    B -->|Yes| C[Subtract in place]
    B -->|No| D[Allocate promoted difference]
    C --> E[Check scaled maxima]
    D --> E
```

## AWQ zero point unpacking

Machete prepares one contiguous INT32 table for validation. It extracts each field in logical output order on the weight device and masks the shifted values in place. A signed top field therefore decodes as an unsigned code. The packed checkpoint stays unchanged.

| Format | Before | After |
|---|---|---|
| AWQ 4-bit | Expand on CPU, transfer, then gather a second table | Extract lanes 0, 4, 1, 5, 2, 6, 3, 7 directly |
| AWQ 8-bit | Expand on CPU, then transfer | Extract lanes 0, 1, 2, 3 directly |

```mermaid
flowchart LR
    A[Packed zeros] --> B[Expand on CPU] --> C[Transfer table]
    C -->|4-bit| D[Gather logical columns] --> E[Validate]
    C -->|8-bit| E
```

```mermaid
flowchart LR
    A[Packed zeros] --> B[Place packed words on weight device]
    B --> C[Shift into logical columns] --> D[Mask in place] --> E[Validate]
```

## Zero point storage validation

Machete checks that storing a logical zero point in the scale dtype preserves its value. Every INT32 value is finite and exactly representable in FP64. Comparing the converted value in FP64 with the original INT32 therefore rejects both rounding and nonfinite casts. CUDA promotes the INT32 operand inside the comparison kernel.

| Source | Before | After |
|---|---|---|
| INT32 | Widen both tables and separately check finiteness | Widen the converted table and compare directly with the source |
| Other dtypes | Check finiteness and FP64 equality | Same checks |

```mermaid
flowchart LR
    A[INT32 zeros] --> B[Cast to scale dtype]
    A --> C[Widen source to FP64]
    B --> D[Widen stored zeros to FP64]
    C --> E[Compare]
    D --> E
    B --> F[Check finiteness]
    E --> G[Require both checks]
    F --> G
```

```mermaid
flowchart LR
    A[INT32 zeros] --> B[Cast to scale dtype] --> C[Widen stored zeros to FP64]
    A --> D[Compare in FP64]
    C --> D
    D --> E[Reject any mismatch]
```
