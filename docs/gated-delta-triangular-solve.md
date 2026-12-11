<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Gated delta rule: unit lower-triangular solve

`gptqmodel_torch.qwen_delta.torch_chunk_gated_delta_rule` is the chunked
gated DeltaNet prefill used by the standalone and native Qwen3-Next,
Qwen3.5, Qwen4, OLMo Hybrid and related linear-attention layers. Each chunk
of `C` tokens solves two unit lower-triangular systems: one for the corrected
values and one for the decayed history keys. Both share the same `[C, C]`
system.

## Why a Triton solve

The solve used to be `torch.linalg.solve_triangular(..., unitriangular=True)`,
which runs cuBLAS batched trsm on CUDA. `unit_lower_solve_triton` replaces it
with one Triton program per (system, 64 right-hand-side columns). Each program
performs forward substitution with the solution held in registers and FP32
FMA. Backward runs back substitution for `dB = L^-T dX`, then computes
`dL = -strict_lower(dB X^T)` with `tl.dot(input_precision="ieee")`.

- **No library workspace.** No cuBLAS, cuSOLVER or MAGMA routine runs, so
  nothing allocates device memory outside PyTorch's caching allocator.
- **Accuracy.** The relative error against an FP64 solve is lower: 2.7e-8,
  compared with 6.8e-8 for FP32 trsm.
- **Speed.** These H100 measurements use 32 heads, 64 chunks and 64 x 64
  systems with 128 right-hand-side columns:

  | Direction | Triton | cuBLAS trsm |
  | --- | --- | --- |
  | Forward | 0.26 ms | 0.50 ms |
  | Backward | 0.59 ms | 0.65 ms |

Only the strict lower triangle of `system` is read. The diagonal is taken as
one, exactly as with `unitriangular=True`.

## Dispatch

`unit_lower_solve(system, rhs, solver)` makes the choice.
`torch_chunk_gated_delta_rule(..., triangular_solver=...)` passes its
argument through. The default is `"auto"`.

```mermaid
flowchart TD
    A["torch_chunk_gated_delta_rule<br/>triangular_solver"] --> B["unit_lower_solve(system, rhs, solver)"]
    B --> V{"solver value"}
    V -->|"other"| E1["ValueError"]
    V -->|"torch"| T["torch.linalg.solve_triangular"]
    V -->|"triton"| I{"triton importable"}
    I -->|"no"| E2["RuntimeError"]
    I -->|"yes"| S{"unit_lower_solve_supported"}
    S -->|"no"| E3["ValueError"]
    S -->|"yes"| K["Triton forward / backward kernels"]
    V -->|"auto"| J{"triton importable<br/>and not compiling<br/>and supported"}
    J -->|"yes"| K
    J -->|"no"| T
```

`unit_lower_solve_supported` accepts these operands:

- FP32 `system` and `rhs` on the same CUDA device, with `torch.version.hip is None`;
- a square system whose size `C` is a power of two and at least 16.

Any other operands keep the Torch solve under `"auto"`: CPU, ROCm, FP64 or
other dtypes, chunk sizes below 16 or not a power of two, a missing `triton`
package, and calls traced by `torch.compile`. ROCm stays on Torch because
these kernels are not yet qualified on AMD hardware.

Before and after:

| Situation | Before | After (`"auto"`) |
| --- | --- | --- |
| FP32 NVIDIA CUDA, chunk 16/32/64/... | cuBLAS trsm | Triton kernels |
| CPU, ROCm, FP64, chunk < 16 or not a power of two | `solve_triangular` | `solve_triangular` (unchanged) |
| Triton not installed | `solve_triangular` | `solve_triangular` (unchanged) |
| Under `torch.compile` | `solve_triangular` | `solve_triangular` (unchanged) |

## Threading

libtriton's compiler is not free-thread safe. `gptqmodel_torch` ships as a
standalone distribution and cannot import `gptqmodel.utils.triton_jit`, so the
module serializes its own launches, and with them each first compile, under
one process lock. Each launch runs under `torch.cuda.device(system.device)` so
that a tensor on `cuda:N` launches on device `N`.

## Tests

`tests/test_qwen_delta_unit_lower_solve.py` covers:

- **Solve accuracy.** Forward and both gradients against an FP64
  `solve_triangular`. The cases include a right-hand-side width that is not a
  power of two, a partial last column block, a broadcast system batch, and
  junk on and above the diagonal.
- **Dispatch.** `"auto"` uses Triton for eligible operands and Torch for each
  ineligible case; `"triton"` rejects ineligible operands.
- **Empty operands.** A zero-width right-hand side and an empty batch.
- **Chunk-rule parity.** `torch_chunk_gated_delta_rule` agrees between the
  Triton and Torch solvers in its output, final state and all six input
  gradients, and both agree with an independent FP64 token-by-token
  recurrence.
