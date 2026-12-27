<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Quantization: triangular solves

Several quantizers solve small triangular systems while they build their
block-feedback and compensator terms. Those systems are tiny (16–24 rows) with
wide right-hand sides, so the calls are launch-bound rather than math-bound, and
a library trsm spends most of its time in dispatch. `gptqmodel.utils.triangular`
routes them through the compiled kernel in
`gptqmodel_torch/csrc/unit_lower_solve.cu` and keeps
`torch.linalg.solve_triangular` as the fallback.

The same extension serves the chunked gated delta rule
([gated delta triangular solve](gated-delta-triangular-solve.md)); that path
keeps its own fully unrolled, differentiable unit-lower kernels.

## What the kernel covers

`triangular_solve(system, rhs, upper=False, unit_diagonal=False)` solves
`X = A^-1 B` for:

- **FP32 and FP64.** FP64 matters: CPTC YAQA solves its Cholesky blocks in FP64
  on purpose, and NF57 stores FP64 losslessly, so an accuracy-critical path must
  not be narrowed to FP32 to use a fast kernel. The kernel keeps the operand
  dtype and the FP64 error against an FP64 oracle is 2.8e-16.
- **Lower or upper** triangles, with a **unit or non-unit** diagonal. Only the
  used triangle is read; for `unit_diagonal=True` the stored diagonal is
  ignored, exactly like `unitriangular=True`.
- **1 to 32 rows.** Smaller systems are padded to a 16 or 32 row kernel
  instantiation. Larger systems stay on the library solve, because the compact,
  un-unrolled kernel stops winning there (64×64 on ROCm measured 0.85x).
- **NF12 is the exception at 64 rows.** Its codec requires `K % 64 == 0`, so a
  square system is at least 64×64; the fused NF12 path supports exactly that
  size and accumulates in FP32 (see below).
- **Any right-hand-side width**, split across `blockIdx.y` column tiles so a
  single system with a wide right-hand side still fills the device.

One lane owns one right-hand-side column and keeps that column of the solution
in shared memory, so the sweep needs no block synchronization. The kernel is
deliberately not unrolled: it exists for launch-bound shapes, and a compact
kernel keeps the JIT build fast.

This entry point is **forward only**. Callers that need gradients keep using
`torch.linalg.solve_triangular`; the differentiable path is
`unit_lower_solve` in the delta-rule module.

## Dispatch

```mermaid
flowchart TD
    A["quantization call site<br/>cptc_yaqa / fitq / tetra / leapquant"] --> B["gptqmodel.utils.triangular.solve_triangular"]
    B --> C{"gradients required?"}
    C -->|"yes"| T["torch.linalg.solve_triangular"]
    C -->|"no"| D{"gptqmodel_torch importable?"}
    D -->|"no"| T
    D -->|"yes"| E{"triangular_solve_supported<br/>FP32/FP64, one CUDA/ROCm device,<br/>n &lt;= 32, matching batches"}
    E -->|"no"| T
    E -->|"yes"| F{"JIT build available?"}
    F -->|"no"| T
    F -->|"yes"| K["compiled triangular kernel"]
```

Every failure path falls back to the library solve instead of raising, so a
host without a CUDA/HIP toolchain still quantizes.

## What changed

Before, each site called `torch.linalg.solve_triangular` directly.

| Site | Before (`main`) | After |
| --- | --- | --- |
| CPTC YAQA block feedback | `gptqmodel/quantization/cptc_yaqa.py:83` | `gptqmodel/quantization/cptc_yaqa.py:84` |
| FITQ block LDLQ | `gptqmodel/quantization/fitq.py:208` | `gptqmodel/quantization/fitq.py:209` |
| Tetra block LDLQ | `gptqmodel/quantization/tetra.py:556` | `gptqmodel/quantization/tetra.py:557` |
| LeapQuant compensator fit | `gptqmodel/utils/leapquant.py:195` | `gptqmodel/utils/leapquant.py:197` |
| NPU linalg | `gptqmodel/quantization/npu_linalg.py:88,114` | unchanged (torch_npu has no CUDA/ROCm kernel) |

`gptqmodel/utils/mlx_linalg.py` keeps its own Metal implementation.

## Measured impact

Per-call medians of 100 iterations after 30 warmups, comparing
`torch.linalg.solve_triangular` with the compiled kernel on the same operands.

RTX 4090, torch 2.15.0+cu132:

| Site | Shape | torch | compiled | Speedup |
| --- | --- | ---: | ---: | ---: |
| CPTC YAQA | 16×16 upper FP64, 256 systems, 4096 columns | 2443 µs | 334 µs | **7.3x** |
| CPTC YAQA | 16×16 upper FP64, 688 systems, 11008 columns | 16810 µs | 2262 µs | **7.4x** |
| FITQ | 16×16 lower FP32, 4096 rows, 256 tiles | 3.93 ms | 1.42 ms | **2.8x** |
| FITQ | 16×16 lower FP32, 11008 rows, 688 tiles | 10.60 ms | 3.88 ms | **2.7x** |
| Tetra | 24×24 lower FP32, 4096 rows, 170 blocks | 2.63 ms | 1.82 ms | **1.5x** |
| Tetra | 24×24 lower FP32, 11008 rows, 458 blocks | 6.89 ms | 4.94 ms | **1.4x** |
| LeapQuant | 16×16 lower FP32, 256 systems, 128 columns | 18.4 µs | 6.1 µs | **3.0x** |
| LeapQuant | 24×24 lower FP32, 256 systems, 128 columns | 22.6 µs | 11.8 µs | **1.9x** |
| LeapQuant | 32×32 lower FP32, 256 systems, 128 columns | 31.3 µs | 12.2 µs | **2.6x** |

Radeon AI PRO R9700, torch 2.16.0.dev20261119+rocm10.1:

| Site | Shape | torch | compiled | Speedup |
| --- | --- | ---: | ---: | ---: |
| CPTC YAQA | 16×16 upper FP64, 256 systems, 4096 columns | 1578 µs | 768 µs | **2.1x** |
| CPTC YAQA | 16×16 upper FP64, 688 systems, 11008 columns | 11059 µs | 4817 µs | **2.3x** |
| FITQ | 16×16 lower FP32, 4096 rows, 256 tiles | 5.09 ms | 2.00 ms | **2.5x** |
| FITQ | 16×16 lower FP32, 11008 rows, 688 tiles | 14.9 ms | 6.6 ms | **2.3x** |
| Tetra | 24×24 lower FP32, 4096 rows, 170 blocks | 4.13 ms | 1.85 ms | **2.2x** |
| Tetra | 24×24 lower FP32, 11008 rows, 458 blocks | 12.4 ms | 5.9 ms | **2.1x** |
| LeapQuant | 16×16 lower FP32, 256 systems, 128 columns | 41.8 µs | 10.0 µs | **4.2x** |
| LeapQuant | 32×32 lower FP32, 256 systems, 128 columns | 86.8 µs | 29.8 µs | **2.9x** |

Accuracy, against a float64 oracle over every combination of lower/upper,
unit/non-unit and 1–32 rows: FP32 relative error 5.3e-8 (tolerance 1e-6), FP64
relative error 2.8e-16. FP32 agrees with the library FP32 solve to 1.8e-7.

## NF12, NF28 and NF57

`gptqmodel_nfx.nf12` is a lossless BF16 codec (1 sign + 4 exponent-delta + 7
mantissa bits), `nf28` is lossless FP32 (1 + 4 + 23 bits) and `nf57` is lossless
FP64 (1 + 4 + 52 bits). They are payload containers, not arithmetic: the
package contains no `torch.linalg` call, no Cholesky, and no triangular solve.
Their decoded payloads are ordinary BF16/FP32/FP64 tensors, so they feed the
dense kernel directly — covered by `tests/test_nfx_triangular_solve.py`, which
round-trips a triangular system and its right-hand side through the codecs
bit-exactly and then solves.

When a caller already holds the system **packed**, `solve_triangular_nfx`
(`gptqmodel.utils.triangular`) and `gptqmodel_nfx.triangular_solve` decode it
inside the kernel and solve in one launch. The kernel stages the decoded system
in shared memory, so no dense global `A` is allocated. `rhs` stays dense: it is
the wide operand and the solve writes it once. Decoding is bit exact, so the
fused FP32/FP64 result is bit-identical to decoding first and calling the dense
kernel (asserted for lower/upper × unit/non-unit × 8/16/24/32 rows).

NF12 stores BF16 in a tiled super-atom layout, and its codec requires
`N % 16 == 0` and `K % 64 == 0`, so a square system is 64×64. The fused NF12
path unpacks that layout in-kernel, converts each BF16 value to FP32, solves in
FP32, and rounds once to BF16 on output; it never does BF16 arithmetic. It is
matched against the FP64 oracle of the decoded system within BF16 resolution.

```python
from gptqmodel.utils.triangular import solve_triangular_nfx
from gptqmodel_nfx import nf57

packed, escapes, exp_base = nf57.encode(system)   # [n, n], FP64, n <= 32
x = solve_triangular_nfx(packed, escapes, exp_base, rhs)  # [n, m]
```

The fused kernel is single-system. A batch of systems is a Python loop, which
is slower than the dense batched kernel because each system is a separate
launch; use it when the system is already packed, not to avoid a dense batch.

```mermaid
flowchart TD
    A["packed NF12/NF28/NF57 system<br/>+ dense rhs"] --> B["solve_triangular_nfx"]
    B --> C{"gradients or torch.compile?"}
    C -->|"yes"| D["decode system<br/>+ solve_triangular"]
    C -->|"no"| E{"gptqmodel_nfx build<br/>has the triangular op?"}
    E -->|"no"| D
    E -->|"yes"| F["fused kernel<br/>decode A into shared memory, solve"]
```

| Caller state | Before | After |
| --- | --- | --- |
| System packed, dense `rhs` | `codec.decode(A)` then `solve_triangular` | one `solve_triangular_nfx` launch |
| System already dense | `solve_triangular` | unchanged |

Per-call medians of 100 iterations after 20 warmups, one 4096-column right-hand
side, RTX 4090:

| System | library | native decode + compiled solve | fused | fused vs decode+solve |
| --- | ---: | ---: | ---: | ---: |
| 16×16 FP32 | 21.2 µs | 17.3 µs | 10.2 µs | **1.7x** |
| 16×16 FP64 | 25.6 µs | 24.4 µs | 14.3 µs | **1.7x** |
| 24×24 FP32 | 20.6 µs | 22.5 µs | 12.3 µs | **1.8x** |
| 24×24 FP64 | 31.6 µs | 35.6 µs | 21.2 µs | **1.7x** |
| 32×32 FP32 | 22.3 µs | 22.5 µs | 15.4 µs | **1.5x** |
| 32×32 FP64 | 37.7 µs | 35.8 µs | 28.7 µs | **1.2x** |
| 64×64 BF16 (NF12) | — | 28.5 µs (decode + FP32 solve) | 27.6 µs | **1.03x** |
