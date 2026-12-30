<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Gated delta rule: unit lower-triangular solve

`gptqmodel_torch.qwen_delta.torch_chunk_gated_delta_rule` is the chunked
gated DeltaNet prefill used by the standalone and native Qwen3-Next,
Qwen3.5, Qwen4, OLMo Hybrid and related linear-attention layers. Each chunk
of `C` tokens solves two unit lower-triangular systems: one for the corrected
values and one for the decayed history keys. Both share the same `[C, C]`
system.

## Why a dedicated solve

The solve used to be `torch.linalg.solve_triangular(..., unitriangular=True)`,
which runs cuBLAS batched trsm on NVIDIA CUDA and rocBLAS trsm on ROCm.
`unit_lower_solve_cuda` replaces it with a compiled kernel that keeps each
right-hand-side column of the solution in registers:

- **No library workspace.** No cuBLAS, cuSOLVER, rocBLAS or rocSOLVER routine
  runs, so nothing allocates device memory outside PyTorch's caching allocator.
- **Accuracy.** The relative error against an FP64 solve is 3.4e-8 for the
  forward and 2.1e-7 for the gradients, tighter than FP32 trsm.
- **Speed.** These batched systems are latency-bound, not compute-bound, so a
  library trsm and a Triton program both spend most of their time waiting.
  Holding the solution in registers removes the per-step shared-memory round
  trip and makes the kernel bandwidth-bound instead. Measured below.

The compiled kernel is the default on both NVIDIA and AMD GPUs.
The Triton solver was removed in 8.0. Replace `solver="triton"` or
`triangular_solver="triton"` with `"auto"`. Explicit requests for the
retired solver raise `ValueError`.

Only the strict lower triangle of `system` is read. The diagonal is taken as
one, exactly as with `unitriangular=True`.

## Kernel layout

`gptqmodel_torch/csrc/unit_lower_solve.cu` is one source for CUDA and ROCm.

- One lane owns one right-hand-side column and keeps that whole column of the
  solution in registers. The triangular sweep is fully unrolled at compile
  time, so `L` is the only shared operand.
- Two systems share a block (`spb`), so a narrow right-hand side still fills
  the block. Shared memory stays under 48 KiB, so no dynamic shared-memory
  carveout is requested.
- The wavefront width is read at runtime (32 on NVIDIA, 64 on ROCm), so one
  binary-free JIT build serves both vendors.
- Backward runs back substitution for `dB = L^-T dX`, then computes
  `dL = -strict_lower(dB X^T)` as an 8x8 register-tiled GEMM.
- All arithmetic is FP32 FMA, so rounding follows a substitution (trsm) rather
  than a tensor-core inverse.

`gptqmodel_torch/unit_lower_solve_cuda.py` builds the extension lazily on the
first eligible call and caches it. It is part of the standalone
`gptqmodel-torch` distribution, so it never imports `gptqmodel`; the source is
shipped in the wheel under `gptqmodel_torch/csrc/`.

## Scratch and memory

`torch_chunk_gated_delta_rule` builds one contiguous FP32 block per query, key
and value operand; `blocks` writes into a fresh allocation, zeros only a
partial tail, and `q` is scaled in place.  The solve receives the strict lower
triangle directly, because both the compiled kernel and
`torch.linalg.solve_triangular(..., unitriangular=True)` ignore the diagonal.
In inference, the fresh right-hand-side blocks are multiplied in place
(`v * rate`, `weighted_key * gate.exp()`) instead of allocating another full
block, and the large intermediates are released before the final concatenation
and transpose.  The differentiable path keeps its out-of-place operands.

`_UnitLowerSolve.backward` checks `ctx.needs_input_grad`, so a right-hand-side-
only backward does not run `dl` or allocate a system-sized gradient.  For an
empty right-hand side, `uls_dl` allocates one zero system gradient instead of
an empty output followed by `zeros_like`.  The native forward, back-substitution
and `dl` kernels allocate no global scratch: they use fixed shared memory (32
KiB for the chunk-64 forward, 18 KiB for `dl`).  Paged-KV single-query decode
also keeps no transient global scratch beyond its output and the small
page-pointer table.

The before/after diagrams, measurement table and regression coverage are in
[kernel scratch lifecycle](kernel-scratch-lifecycle.md#gated-delta-and-unit-lower-solve-scratch).
Reproduce the numbers with `scripts/bench_gated_delta_scratch.py`.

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
    V -->|"cuda"| N{"compiled kernel<br/>supported and buildable"}
    N -->|"no"| E2["RuntimeError"]
    N -->|"yes"| K1["compiled forward / backward kernels"]
    V -->|"auto"| C1{"compiled kernel supported<br/>and not compiling<br/>and buildable"}
    C1 -->|"yes"| K1
    C1 -->|"no"| T
```

`unit_lower_solve_supported` accepts these operands:

- FP32 `system` and `rhs` on one CUDA or ROCm device;
- a square system whose size is 16, 32 or 64, matching the chunk size;
- identical batch dimensions in `system` and `rhs`.

Every other case, including chunk sizes above 64, `torch.compile` tracing, a
missing toolchain and broadcast batch dimensions, falls back to
`torch.linalg.solve_triangular`.

## What changed

| Input | Previous automatic fallback | Current automatic fallback |
| --- | --- | --- |
| Eligible 16/32/64-row systems with a working toolchain | Compiled CUDA or ROCm | Compiled CUDA or ROCm |
| Larger NVIDIA systems or broadcast batches | Triton when supported | Torch CUDA triangular solve |
| Missing toolchain | Triton when supported | Torch triangular solve |
| CPU, unsupported dtypes and compilation | Torch | Torch |

On an NVIDIA GB10 with PyTorch 2.15 and CUDA 13.2, the new automatic
path beat the former Triton solver for 1, 16 and 128 systems with 128
right-hand sides. Median forward latency in microseconds for 16 systems
was measured after five warmups over 13 iterations.

| Rows | Triton | Current |
| ---: | ---: | ---: |
| 16 | 90.7 | 35.7 |
| 32 | 89.9 | 35.0 |
| 64 | 91.6 | 35.2 |
| 128 | 146.6 | 82.0 |
| 256 | 5020.1 | 144.6 |

## Historical comparisons

Forward and backward (autograd through the solve) per call, medians of 100
iterations after 20 warmups. `nsys` is the number of `[C, C]` systems, so
`512` is a batch-1, 2048-token, 16-head prefill at chunk 64.

RTX 4090, torch 2.15.0+cu132, Triton 3.9.0, 128 right-hand-side columns:

| nsys | chunk | torch fwd | Triton fwd | compiled fwd | compiled / torch | compiled / Triton |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 64 | 0.141 ms | 0.056 ms | 0.018 ms | 7.8x | 3.1x |
| 2048 | 64 | 0.620 ms | 0.282 ms | 0.181 ms | 3.4x | 1.56x |
| 4096 | 64 | 1.152 ms | 0.508 ms | 0.358 ms | 3.2x | 1.42x |
| 2048 | 32 | 0.189 ms | 0.051 ms | 0.026 ms | 7.2x | 1.92x |
| 8192 | 16 | 0.152 ms | 0.042 ms | 0.026 ms | 6.0x | 1.63x |

| nsys | chunk | torch bwd | Triton bwd | compiled bwd | compiled / torch | compiled / Triton |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 64 | 0.205 ms | 0.130 ms | 0.081 ms | 2.5x | 1.60x |
| 2048 | 64 | 0.862 ms | 0.613 ms | 0.397 ms | 2.2x | 1.55x |
| 2048 | 32 | 0.398 ms | 0.189 ms | 0.146 ms | 2.7x | 1.30x |

Radeon AI PRO R9700 (gfx1201), torch 2.16.0.dev+rocm10.1, Triton 3.9.0:

| nsys | chunk | torch fwd | Triton fwd | compiled fwd | compiled / torch | compiled / Triton |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 64 | 0.373 ms | 0.101 ms | 0.063 ms | 6.0x | 1.62x |
| 2048 | 64 | 1.495 ms | 0.400 ms | 0.299 ms | 5.0x | 1.34x |
| 4096 | 64 | 3.132 ms | 0.821 ms | 0.589 ms | 5.3x | 1.39x |
| 2048 | 32 | 0.496 ms | 0.166 ms | 0.124 ms | 4.0x | 1.34x |
| 8192 | 16 | 0.248 ms | 0.130 ms | 0.123 ms | 2.0x | 1.06x |

| nsys | chunk | torch bwd | Triton bwd | compiled bwd | compiled / torch | compiled / Triton |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 64 | 0.532 ms | 0.905 ms | 0.558 ms | 0.95x | 1.62x |
| 2048 | 64 | 1.956 ms | 3.182 ms | 2.084 ms | 0.94x | 1.53x |

The backward pass writes the `[C, C]` system gradient and moves roughly twice
the bytes of the forward, so it is closer to the memory floor; on the R9700
rocBLAS' trsm backward is the fastest of the three.

### Memory floor

A plain `float4` copy of the forward's operands on the same GPUs reaches
922 GB/s on the 4090 and 581 GB/s on the R9700. The compiled forward at
`nsys=2048`, chunk 64, 128 columns moves 168 MB in 0.181 ms (928 GB/s) and
0.299 ms (562 GB/s), so the forward is at the copy bandwidth and the remaining
gap is the backward GEMM.
