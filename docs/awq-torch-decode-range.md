<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# AWQ Torch forward decode range

`AwqTorchLinear` is the portable AWQ reference kernel. Its forward decodes the
packed INT4 codes of the current call, multiplies, and rounds once. The decode
dtype therefore decides the representable set of the reconstructed weight, and
the reference kernel must not narrow a checkpoint scale into a range or
precision that the checkpoint itself does not have. The standalone
`gptqmodel_torch.awq.awq_linear` path uses the same decision.

## What the checkpoint actually stores

`pack()` stores the source `scales` (one row per group) without narrowing them,
and the codes are integers in `[0, 2**bits - 1]`. The decoder reconstructs

```text
weight[row, column] = (code - zero) * scale[group(row), column]
```

`dequantize_gemm` materializes that product in the dtype of the scale operand it
receives. The previous forward passed `_scales_for_compute(..., dtype=compute_dtype)`,
so an FP16/BF16 activation decoded every weight into the half dtype *before* the
product and before any wide reduction.

## The failure

| Stored scale | Code | Input | Previous output | FP64 oracle |
| --- | --- | --- | --- | --- |
| FP32 `10000` | 7 | `0.001` | `inf` | `8963.623046875` |
| FP32 `1e-8` | 1 | `60000` | `0` | `0.07680000000000024` |

Both cases are 128/128 wrong with the packed codes intact, so the corruption is
the scale-to-weight product, not the packing. `7 * 10000 = 70000` exceeds the
FP16 maximum, and `1e-8` is below the smallest FP16 subnormal (`2**-24`), so the
half decode produces `inf` and `0` for every element. `matmul_fp32_reduce` widens
the operands it is given; it cannot restore a value that the decoder already
destroyed.

The AWQ search bounds its own scale range, so an internally produced checkpoint
does not normally reach these values. A portable checkpoint that stores FP32 or
BF16 scales, or one written by another tool, can.

## Flow

```mermaid
flowchart TD
    A["awq_linear / AwqTorchLinear.forward"] --> B["minimum_decode_dtype(scale_dtype, activation_dtype)"]
    B --> C{"activation fp64 or scale fp64?"}
    C -- "yes" --> D["candidate = float64"]
    C -- "no" --> E{"activation fp32?"}
    E -- "yes" --> F["candidate = float32"]
    E -- "no" --> G{"scale values round-trip<br/>through activation dtype?"}
    G -- "yes" --> H["candidate = activation dtype"]
    G -- "no" --> F
    D --> I["range_safe_decode_dtype(candidate, range_fits)"]
    F --> I
    H --> I
    I --> J{"candidate float64?"}
    J -- "yes" --> K["decode_dtype = float64"]:::wide
    J -- "no" --> L{"span times scale finite<br/>and nonzero scale stays nonzero?"}
    L -- "yes" --> M["decode_dtype = candidate"]
    L -- "no" --> N{"float32 range fits?"}
    N -- "yes" --> O["decode_dtype = float32"]:::wide
    N -- "no" --> K
    M --> P["dequantize_gemm with call-local scales.to(decode_dtype)"]
    O --> P
    K --> P
    P --> Q["reduce, add bias, round once to activation dtype"]
    classDef wide fill:#e8f0fe,stroke:#1a4b8c,color:#111
```

`minimum_decode_dtype` and `range_safe_decode_dtype` live in
`gptqmodel_torch/decode_dtype.py`. The precision step promotes when the
activation is wider than the stored scales or when a stored scale value does not
round-trip through the activation dtype exactly. The range predicate evaluates
the cast the decoder performs: the scale must stay finite, `span * scale`
(`span = 2**bits - 1`) must stay finite, and a nonzero scale must not round to
zero. It is conservative — it does not decode the packed codes — so a layer
whose codes happen to stay in range may still take the wide decode. The cost is
a wider temporary, never a wrong value.

## Before and after

| Mechanism | Before (`ce1329bfe`) | After |
| --- | --- | --- |
| Decode dtype in `forward` | `compute_dtype` (activation dtype) at `torch_awq.py:312` | `_decode_dtype_for_activation(compute_dtype)`, precision- and range-derived |
| Decode operand | `_scales_for_compute(..., dtype=compute_dtype)` at `torch_awq.py:191` | decode dtype from the same helper |
| Half-dtype decode of a wide scale | materialized `inf` / `0` weights | decode stays finite in FP32/FP64 |
| Wide decode epilogue | not reachable | `linear_wide_bias`: promote for the call, accumulate in FP32, round once |
| Stored buffers | kept checkpoint dtype | unchanged |
| Persistent weights | packed only | packed only; the wide decode is call-local |

Backend selection for `AwqTorchLinear` advertises FP16 and BF16.
Direct FP32 and FP64 forwards preserve the activation precision in the
decode and reduction. The returned tensor keeps the activation dtype.

## Mixed scale and activation precision

The standalone and integrated paths previously disagreed when the stored scale
dtype differed from the activation dtype:

| Checkpoint scales | Activation | Before: standalone | Before: integrated | After: both |
| --- | --- | --- | --- | --- |
| FP16 | FP32 | FP16 decode | FP16 decode | FP32 decode |
| BF16, exact in FP16 | FP16 | BF16 decode | FP16 decode | FP16 decode |
| BF16, inexact in FP16 | FP16 | BF16 decode | FP16 decode | FP32 decode |
| FP16, inexact in BF16 | BF16 | FP16 decode | BF16 decode | FP32 decode |
| FP32, lossy in half | FP16/BF16 | FP32 (standalone scale dtype) | half decode without wide bias | FP32 decode |
| FP32, exact in half | FP16/BF16 | FP32 decode | half decode | half decode |

`scales_exact_in_dtype` checks the actual stored values by a round-trip cast, so
an FP32 scale such as `1 + 2**-12` promotes while `1 + 2**-10` stays in FP16.
Both modules prepare the scales' representability and decoded range for
candidate operand dtypes. Forward selects one decode dtype from those facts
and the module's activation dtype without scanning the scale tensor.

## Failure and ambiguity contract

| Situation | Before | After |
| --- | --- | --- |
| FP32 scale `10000`, FP16 activation | all outputs `inf` | `8960` (FP16 rounding of `8963.62`) |
| FP32 scale `1e-8`, FP16 activation | all outputs `0` | `0.0767822265625` |
| FP16 scale at `finfo(fp16).max / 15` | decode `inf` | wide decode, finite output |
| FP16 scale below the smallest subnormal | decode `0` | wide decode, nonzero output |
| Zero scale stored in the checkpoint | decode `0` | stays `0` (checkpoint value, not a cast) |
| BF16 scale `1e38`, four bits | FP32 decode also `inf` | FP64 decode; BF16 output finite |
| `torch.compile` / inductor on a prepared module | eager decode | uses prepared scale properties without reading a device scalar |
| CUDA graph capture on a prepared module | eager decode | uses prepared scale properties without a host sync |
| Scale replaced or mutated | decode followed the buffer | cache key uses identity/version/device/dtype/shape; `clear_weight_cache()` also resets |
| BF16 scale exact in FP16, FP16 activation | standalone BF16 decode | both decode FP16; scale values preserved |
| FP16 scale, FP32 activation | standalone FP16 decode | both decode FP32 |
| FP32 scale not exact in half, half activation | integrated half decode | both decode FP32 |
| Meta / empty scales | `True` (narrow decode) | unchanged; nothing to decode |

## Scope

This contract governs `AwqTorchLinear`, its `AwqDecodeRangeMixin` subclasses,
and the standalone `awq_linear` / `_AWQLinear` path. `ParoLinear` reaches the
same helper through `_forward_dense`, which already requests an FP32 decode.
`AwqGEMMLinear` and the native GEMV/GEMV-fast kernels keep their own operand
contracts and were not measured here. The decode branches were exercised on CPU
and on an accelerator in both the CUDA and the HIP runtime.

## Validation

`tests/kernels/test_awq_torch.py` builds each layer from known codes and packed
bytes and compares against an FP64 oracle that decodes the words itself from the
source scale value (never `module.scales`):

- `test_awq_torch_decode_range_matches_fp64_oracle` — the two reported cases,
  CPU and CUDA.
- `test_awq_torch_decode_range_keeps_checkpoint_scale_precision` — FP16, BF16,
  and FP32 checkpoint scales; `state_dict()` bytes unchanged after the forward.
- `test_awq_torch_decode_range_threshold_neighbors` — one representable FP16 step
  either side of the upper (`finfo(fp16).max / 15`) and lower (`2**-24`)
  boundaries.
- `test_awq_torch_decode_range_both_activation_dtypes` — FP16 and BF16.
- `test_awq_torch_decode_range_is_call_local` — repeated forwards, no retained
  dense weight, decision follows a replaced or mutated scale buffer.
- `test_awq_torch_decode_range_bound_is_conservative` — an in-range code grid may
  still take the wide decode.
- `test_awq_torch_decode_range_widens_past_fp32` — a BF16 scale beyond the FP32
  weight range decodes in FP64.
- `test_awq_decode_dtype_mixed_precision.py` — the standalone and integrated
  paths select the same decode dtype for mixed precision, match an independent
  FP64 oracle, and preserve FP32 and FP64 activation values through the full
  forward. The standalone module uses the prepared scale properties under
  compilation and rejects dtype changes after its first eager forward.
- `test_awq_fp32_scale_wide_bias_5764.py` — a lossy FP32 scale stays wide even
  with a half bias; an exact FP32 scale keeps the half decode.

On the pre-fix revision these tests report 24 failures (the 4 that pass assert
unchanged checkpoint buffers and the zero-scale case); with the change they
pass. The AWQ CPU regression baseline from the AWQ safety skill and the Torch
oracle suites (`test_awq_dequantize_tiling.py`,
`test_awq_runtime_dtype_storage.py`, `test_paro.py`) also pass.

## Standalone AWQ weight range

A stored FP16 scale can be finite even when multiplying it by an INT4 code
difference exceeds the FP16 range. For example, a scale of 8192 gives a
coefficient of 122880 at code difference 15. A small activation can still
produce the exactly representable FP16 result 3.75.

The previous standalone projection reconstructed in the live scale buffer's
dtype before multiplying by the activation. The loader could also round the
saved scale into the activation dtype before the projection saw it. The
standalone loader now preserves packed scales and prepares their range and
exactness properties. A raw eager tensor call to `awq_linear` determines the
same answer at the call boundary. Under compilation or graph capture, a raw
call without an explicit `decode_dtype` uses a conservative wide decode to
avoid a host-side value read.

| Path | Previous behavior | Current behavior |
| --- | --- | --- |
| Standalone module scale load | Stored a decode decision for each activation dtype | Stores scale properties and selects the decode dtype for the module's fixed input dtype |
| Integrated direct FP32 or FP64 forward | Cast the input to FP16 before dtype selection | Uses the input's dtype through selection and wide reduction |
| Standalone CUDA narrow decode with FP64 bias | Converted the bias to FP32 for the reduction | Uses an FP64 reduction and adds the original bias before rounding |

```mermaid
flowchart LR
    A["Checkpoint scales"] --> B["_AWQLinear.set_scales"]
    B --> C["Keep scales in checkpoint dtype"]
    B --> D["decode_scale_properties"]
    C --> E["_AWQLinear.forward"]
    D --> E
    E --> F{"Input dtype matches first eager forward?"}
    F -- "no" --> J["Raise RuntimeError"]
    F -- "yes or first forward" --> G["Select decode dtype from scale properties and x.dtype"]
    G --> H["awq_linear"]
    H --> I["Decode, reduce, add bias, and round to activation dtype"]
```
