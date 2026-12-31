# QQQ activation INT8 grid contract

QQQ is a W4A8 method: packed INT4 weights multiply an INT8 activation and a
per-row FP32 scale. That activation grid is defined once, in
`gptqmodel/quantization/qqq_activation.py::qqq_activation_quantize`, and both
the portable inference kernel and the GSQ calibration statistics call it. This
page records the arithmetic contract, why the calibration used to disagree with
it, and how the two consumers stay pinned together.

A single-device QQQ calibration reuses the collected Gram and cross moments
when solving on the same device. With multiple devices, `QQQ.quantize` starts
the ordered reduction at the first part and adds the later parts out of place,
preserving the captured source buffers. Previously Python's implicit scalar
zero copied each first part, including the complete single-device case.

## The deployed grid

For one activation row `x` with `a = max_j |x_j|`:

```text
scale = a / 127            (FP32)
code_j = clamp(round(x_j / scale), -128, 127)    (INT8)
dequantized_j = code_j * scale                   (FP32)
```

The maximum and the division happen in FP32, and the scale is FP32.
`127`, not `128`, is the divisor; `-128` is reachable only through rounding.
Two rows do not follow the plain quotient, and the rule that selects between
them is decided from `a`, never from the quotient:

- `a == 0` is the all-zero row: it receives `scale = 1` and decodes to exactly
  zero without dividing by zero.
- `a > 0` but `a / 127` rounds to zero is a scale-representation limit, not an
  all-zero row. The row is still finitely encodable because the scale may be a
  subnormal, so the scale is floored at `2**-149`, the least positive FP32
  subnormal. `a = 7 * 2**-149` therefore keeps codes `[7]` on scale `2**-149`
  and reconstructs its input bit for bit instead of collapsing to `[0]` on the
  unit scale. The floor cannot introduce saturation: it applies only when the
  quotient rounds to zero, which requires `a < 63.5 * 2**-149`, so every code
  on that path is bounded by `63`.

`QQQLinear.dynamic_quant` uses the frozen Torch path when the CUDA quantizer is
unavailable, and the CUDA (`qqq_cuda.py`) and Metal (`mlx_qqq.py`) kernels
evaluate the same expression with FP32 operands. The Torch path is the
reference those kernels are compared against. The CUDA kernel mirrors both
the zero-row decision and the floor.

### Not covered: the Metal quantizer

The Metal quantizer (`gptqmodel/nn_modules/qlinear/mlx_qqq.py`) already selects
its unit scale from `maxima[0] == 0.0f` rather than from the quotient, so it
does not turn a positive row into the unit scale. Its remaining behaviour at
that boundary is unverified: whether the backend preserves a subnormal row
maximum through `float(...)` and the threadgroup reduction decides between two
outcomes, and neither was measured here. A flushing backend reaches the
zero-row branch with an already-zero maximum, while a preserving backend
evaluates `maxima[0] / 127.0f` to `0` and would emit a zero scale, which the
failure contract below rejects. The same floor therefore belongs in that kernel
if a Metal device preserves the inputs, together with a device test; until then
the floor is limited to the Torch and CUDA paths. Stored FP16 activations
cannot reach this boundary because their smallest subnormal (`2**-24`) widens
to a normal FP32 value.

## CUDA activation quantization

On NVIDIA SM80+ with CUDA Python bindings and NVRTC, QQQ dispatches FP16, BF16
and FP32 rows of width 1–32768 to one block per row. The kernel uses the input
device's current stream and 64-bit row offsets. Contiguous rows, and 1-D or 2-D
strided views with uniform row and column strides, are read directly from the
caller's storage. Higher-rank strided views collapse their leading axes into an
outer grid stride (looping any axes that do not collapse linearly), so they also
need no input copy. The INT8 codes are always contiguous. Aligned contiguous rows
with width divisible by four use vector loads and stores; other rows use scalar
accesses. Each row produces INT8 codes and one FP32 scale, which propagates NaNs.
A custom operator keeps pointer handling outside compiled graphs. ROCm, older
GPUs, missing bindings and unsupported layouts use the Torch path. The portable
helper bounds its FP32 work plane to a 16 MiB chunk and slices a leading axis
directly from large strided N-D inputs; see
[QQQ native activation quantization scratch](kernel-scratch-lifecycle.md#qqq-native-activation-quantization-scratch)
and
[QQQ higher-rank activation quantization scratch](kernel-scratch-lifecycle.md#qqq-higher-rank-activation-quantization-scratch).

On NVIDIA GB10, the CUDA quantizer matched Torch exactly and reduced median
latency across 36 combinations of 1, 16, 512 and 2048 rows, widths 4096,
11008 and 32768, and all three dtypes. CUDA events timed each quantizer
in alternating order with 10 warmups and 50 measured calls per case.
These timings cover activation quantization alone.

| Input | Rows × width | Triton (µs) | CUDA (µs) |
| --- | --- | ---: | ---: |
| FP16 | 1 × 4096 | 63.23 | 49.82 |
| FP16 | 2048 × 11008 | 326.91 | 312.67 |
| BF16 | 2048 × 32768 | 872.35 | 860.35 |
| FP32 | 2048 × 4096 | 347.14 | 205.33 |

## Calibration moment precision

`qqq_calibration_moments` contracts the FP32 deployed INT8 replay and the
FP32 teacher residual with autocast disabled. Both the Gram and cross moment
are accumulated in FP32 even if calibration enters or leaves an ambient
autocast scope between batches. Previously the first autocast batch stored
its narrowed contractions for every later update.

## Before and after

The GSQ calibration built its own grid instead of reusing the kernel's:

| Step | Before (`gsq_qqq.py:85-95`) | After |
| --- | --- | --- |
| Operand | `inputs.half()` | `inputs.float()` |
| Row maximum | FP16 `amax` | FP32 `amax` |
| Scale | `(maximum / 127).float()` — division in FP16 | `maximum / 127` in FP32 |
| Zero row | `scale > 0` mask, codes forced through a unit divisor | helper's unit scale, codes exactly zero |
| Tiny row | raised `runtime token scale underflows` when FP16 divided to zero | same FP32 scale the kernel deploys |
| Code/scale source | private copy of the kernel's expression | shared helper |

The zero-row decision itself was also wrong for a finite FP32 subnormal row: it
tested the quotient rather than the maximum, so a positive `a` whose `a / 127`
underflowed to zero took the unit scale meant for an all-zero row and its codes
were erased.

| Input (single-element row) | Before (scale / code) | After (scale / code) |
| --- | --- | --- |
| `0` | `1` / `0` | `1` / `0` |
| `7 * 2**-149` | `1` / `0` | `2**-149` / `7` |
| `63 * 2**-149` | `1` / `0` | `2**-149` / `63` |
| `64 * 2**-149` | `2**-149` / `64` | `2**-149` / `64` |
| `127 * 2**-149` | `2**-149` / `127` | `2**-149` / `127` |
| `200 * 2**-149` | `2 * 2**-149` / `100` | `2 * 2**-149` / `100` |

The last three rows already had a nonzero quotient and are the control that
keeps the normal path unchanged.

`[2**-20, 2**-22]` is the sharpest case: the FP16 scale `2**-20 / 127` is a
subnormal that rounds to zero, so the old calibration raised while the deployed
kernel used the representable FP32 scale `7.5092466e-9` and codes `[127, 32]`.
For ordinary rows the FP16 division also rounded the scale away from the FP32
value, so every moment carried a small, silent error:

| Input (FP16) | Old Hessian relative error | Old outcome |
| --- | ---: | --- |
| `[1, 0.25]` | `1.220694e-4` | accepted, silently wrong |
| `[0.001, 0.00025]` | `2.381857e-3` | accepted, silently wrong |
| `[2**-20, 2**-22]` | n/a | raised, though the kernel deploys a finite grid |

Both columns are gone after the change: the same helper produces the codes, the
FP32 scale and the moments, and the FP64 oracle in
`tests/test_gsq_qqq_activation_contract.py` agrees to `1e-6` normalized error.

## Flow

```mermaid
flowchart TD
    X["activation rows, last axis = in_features"] --> H{"QQQLinear.dynamic_quant"}
    H -- "CUDA, supported width and dtype, native kernel available" --> T["qqq_cuda.dynamic_quant<br/>INT8 codes + FP32 scale"]
    H -- "otherwise" --> S["qqq_activation_quantize<br/>INT8 codes + FP32 scale"]
    X --> C["qqq_calibration_moments"]
    C --> S
    S --> M["Hq = Xq.T @ Xq<br/>D = (Xteacher - Xq).T @ Xq"]
    T -.->|"pinned by kernel tests"| M
    M --> R["refine_qqq_codes"]
    style T fill:#d1e7dd,stroke:#198754,stroke-width:2px
    style S fill:#d1e7dd,stroke:#198754,stroke-width:2px
```

The CUDA and Metal kernels are separate implementations of the same grid, so
they are qualified by their own tests rather than by routing through the Torch
helper. `tests/test_gsq_qqq_activation_contract.py::test_cuda_quantizer_matches_the_torch_grid`
compares their codes and scales for supported dtypes; `tests/test_nan_activation_quantizers_4220.py`
covers nonfinite rows, where the scale is poisoned instead of folded into a code.
`tests/kernels/test_qqq_native_activation_scratch.py` pins the strided native
views and their bounded scratch, and `tests/test_qqq_activation_scratch.py`
pins the portable work-plane bound and its bitwise parity with the full-plane
formula.

## Failure contract

- A non-floating or empty operand is rejected by the helper.
- A nonfinite activation is rejected by the calibration entry point, not
  silently clamped.
- No activation int8 row may have a nonpositive or nonfinite scale.
- The calibration never substitutes a different grid when the kernel's own
  contract rejects an input; it fails instead of fitting statistics for an
  operand the runtime will not produce.

## Consumers and tests

| Consumer | Location | Guarantee |
| --- | --- | --- |
| Portable kernel | `gptqmodel/nn_modules/qlinear/qqq.py::QQQLinear.dynamic_quant` | uses the shared helper |
| CUDA kernel | `gptqmodel/nn_modules/qlinear/qqq_cuda.py::dynamic_quant` | matches codes/scale; reads 1-D/2-D and higher-rank strides directly and returns contiguous codes |
| GSQ moments | `gptqmodel/quantization/gsq_qqq.py::qqq_calibration_moments` | uses the shared helper |
| GSQ fitter | `gptqmodel/quantization/gsq_qqq.py::refine_qqq_codes` | consumes the moments unchanged |

## Row-chunked GSQ objective

`refine_qqq_codes` scores a reconstruction as squared error divided by teacher
energy. When the candidate budget splits a projection, the fitter recovers
each chunk's raw error using its local normalizer, adds the raw errors, then
divides by the total teacher energy once. Zero-target rows can contribute
error while adding zero teacher energy. The small-energy fallback is applied
to the full projection. The previous weighted average counted each local
fallback as additional teacher energy.

The fitter also keeps the candidate grid compact: a full grid is a 16-byte
expanded `uint8` view, `qqq_candidate_values` owns one FP32 work plane instead
of materializing shifted, multiplied and rounded planes beside each other, and
the relaxation step reuses its Gumbel-noise and score planes in place. The
selected codes, scores and histories are bitwise identical to the previous
formula; see
[GSQ local-refinement candidate scratch](kernel-scratch-lifecycle.md#gsq-local-refinement-candidate-scratch)
for the diagrams and measurements.

```mermaid
flowchart LR
    A["refine_qqq_codes row chunks"] --> B["Local normalized error and teacher energy"]
    B --> C["Undo each local error normalization"]
    C --> D["Sum raw errors"]
    B --> E["Sum actual teacher energy"]
    D --> F["Divide by the global normalizer"]
    E --> F
```
