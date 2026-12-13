<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# CUDA and HIP triangular solve for CPTC YAQA

`block_feedback` solves a batch of small triangular systems from an FP64
Cholesky factor. Each system is a diagonal tile and its right-hand sides are
views of the same Cholesky storage. The CUDA/HIP kernel reads those views
using their strides and retains each FP64 solution column in registers. It
reads the requested triangle and uses a direct division when the reciprocal
would overflow or become subnormal.

| Step | Previous CUDA/HIP path | YAQA CUDA/HIP path |
| --- | --- | --- |
| Dispatch | `gptqmodel.utils.triangular.solve_triangular` tries the general native solver | `solve_triangular` first checks `_gpu_solve_triangular.solve_triangular_supported` |
| Operands | `unit_lower_solve_cuda.triangular_solve` makes both operands contiguous | `solve_tile` loads the factor by stride and reads RHS directly |
| Output | The general solver returns a contiguous `[batch, rows, width]` tensor | The result preserves RHS strides, so YAQA's permutation is a view when the Cholesky factor is row-major |

```mermaid
flowchart TD
    A["block_feedback creates diagonal and RHS views"] --> B["gptqmodel.utils.triangular.solve_triangular"]
    B --> C{"FP64 CUDA or HIP and eager forward?"}
    C -->|Yes| D{"solve_triangular_supported accepts input?"}
    D -->|Yes| E["_gpu_solve_triangular.solve_triangular"]
    E -->|Kernel loads| F["solve_tile reads the factor and RHS by stride"]
    E -->|Build fails| G["Existing general CUDA/HIP, Metal, and Torch dispatch"]
    C -->|No| G
    D -->|No| G
    F --> H["block_feedback permutes the result to width × width"]
    G --> H
```

The new path accepts FP64 left-hand solves on RTX 4090 and Radeon AI PRO
R9700. A factor has 8 or 16 rows, and the RHS width is between 512 and 4096
with `batch * rows == width`. The operands share a device and batch shape.
The RHS can be contiguous in `[batch, rows, width]` order or a view of
contiguous `[width, batch, rows]` storage. The existing standalone native
solver continues to handle the more general small FP32/FP64 systems in the
quantizer. Qwen's differentiable native unit-lower solver has its own entry
point.

## Measurements

The benchmark generated Cholesky-shaped operands and timed median wall
microseconds per warmed call with device synchronization after each batch of
calls. `Torch` is `torch.linalg.solve_triangular`. `General` is the existing
`gptqmodel_torch.unit_lower_solve_cuda.triangular_solve`. `YAQA` is the new
kernel, and these rows use the contiguous RHS layout seen with the on-device
Torch Cholesky result.

| Device | Width × rows | Torch (µs) | General (µs) | YAQA (µs) | Torch / YAQA |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX 4090 | 768 × 16 | 156.77 | 22.88 | 16.27 | 9.63× |
| RTX 4090 | 2048 × 16 | 873.53 | 83.68 | 79.61 | 10.97× |
| Radeon AI PRO R9700 | 768 × 16 | 65.17 | 34.16 | 20.93 | 3.11× |
| Radeon AI PRO R9700 | 2048 × 16 | 335.32 | 166.47 | 111.06 | 3.02× |

Across the 16 measured sizes in both storage layouts, the minimum speedups
were 8.56× on RTX 4090 with Torch 2.15.0+cu132 and 2.34× on R9700 with Torch
2.16.0.dev20261119+rocm10.1. The solve results matched the FP64 Torch oracle to
`rtol=1e-13` and `atol=1e-14` in every timed case.

```bash
PYTHONPATH=. python scripts/benchmark_gpu_triangular_solve.py
PYTHONPATH=. python scripts/benchmark_gpu_triangular_solve.py --interleaved
PYTHONPATH=. python scripts/benchmark_gpu_triangular_solve.py --yaqa-output
```
