<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# JIT Metal linear algebra

`gptqmodel_torch.linalg` provides torch-shaped `torch.linalg` replacements for
Apple Silicon. Each op owns its Metal source, its validated envelope, and its
`*_supported` predicate. Callers that cannot use the Metal path get the
identical `torch.linalg` call.

## Why JIT

Every kernel is an `mx.fast.metal_kernel` built from a Python string on first
use. MLX compiles it at runtime, so **GPT-QModel** ships no `.metal` files, no
build step, and no install-time compilation. The standalone `gptqmodel-torch`
source wheel therefore contains only `.py` files. `_bridge.mx` is imported
lazily, so a host without MLX can still import the package and fall back to
torch. The Cholesky path uses MLX's CPU stream (Accelerate/LAPACK), which is
still JIT and still ships no binary.

## Module map

| Op | File | Validated envelope | Measured speedup |
| --- | --- | --- | --- |
| `cholesky`, `cholesky_ex` | `cholesky.py` | FP32, square, MPS, `64 <= n <= 1024`, `n % 32 == 0` | 4.78x at n=128 |
| `cholesky_inverse` | `cholesky_inverse.py` | FP32, square, CPU/MPS, `n >= 1024`, `n % 64 == 0` | 1.34x at n=2048 MPS; 3.37x CPU |
| `inverse_cholesky_factor` | `cholesky_inverse.py` | FP32, exactly symmetric, CPU/MPS, `n >= 512`, `n % 64 == 0` | 2.07x at n=2048 MPS |
| `solve_triangular` | `solve_triangular.py` | FP32, contiguous MPS, `256 <= n <= 512`, `n % 64 == 0`, `batch * rhs >= 1024` | 5.22x at n=256, k=1024, b=8 |
| `vector_norm` | `vector_norm.py` | Generic p-norm, contiguous MPS fp16/bf16/fp32, `numel >= 64 Mi` | 5.31x at 8192x8192, ord=3 |
| `qr` | `qr.py` | FP32 MPS, `m >= n`, `n` multiple of 32 in `[64, 256]`, `m >= 2048` (`4096` for `n=256`), reduced | 4.24x at 4096x128 |
| `svd` | `svd.py` | FP32 MPS, `n == 64`, `m in {64, 96, 128}`, `full_matrices=False` | 1.19x at 64x64 |
| `inv` | `inv.py` | FP32, square side 64, any leading batch, CPU/MPS | 2.39x at 64x64, b=1 |
| `inv_ex` | `inv_ex.py` | FP32 MPS, 64x64, any leading batch | 1.32x at 64x64 |
| `solve_ex` | `solve_ex.py` | FP32, contiguous MPS, `n == 64`, `1 <= k <= 8`, `batch <= 16` | 1.30x at 64x64, k=8 |
| `pinv` | `pinv.py` | FP32 MPS, measured shapes in `SUPPORTED_SHAPES`, min side 64, max side 512 | 1.21x at 128x64 |
| `solve` | `solve.py` | Opted out (`solve_supported` is always `False`) | 0.48-0.83x (typical 0.35x) |
| `eigh` | `eigh.py` | Opted out (`eigh_supported` is always `False`) | 0.02-0.06x on 128-256 |

## Measured speedups

Best-of-N after warmup with `torch.mps.synchronize()` around the timed region,
as reported by the op owners. These are host-specific; rerun
`scripts/bench_metal_linalg.py` on the target machine.

| Op | Primary shape | Metal vs torch |
| --- | --- | --- |
| `cholesky` | n=128 | 4.78x (3.74x at n=64, 3.46x at n=512, 1.75x at n=1024) |
| `cholesky_inverse` | n=2048, MPS | 1.34x (CPU 3.37x) |
| `inverse_cholesky_factor` | n=2048, MPS | 2.07x (1.42x CPU at n=512) |
| `solve_triangular` | n=256, k=1024, b=8 | 5.22x |
| `vector_norm` | 8192x8192, ord=3, dim=-1 | 5.31x |
| `qr` | 4096x128 | 4.24x |
| `svd` | 64x64 | 1.19x |
| `inv` | 64x64, b=1 | 2.39x |
| `inv_ex` | 64x64 | 1.32x (median range 1.15-2.04x) |
| `solve_ex` | 64x64, k=8, b=1 | 1.30x |
| `pinv` | 128x64 | 1.21x (1.21-1.54x across measured shapes) |
| `solve` | n=128, k=8, b=4 | opt-out: 0.35x measured |
| `eigh` | n=128-256 | opt-out: 0.02-0.06x measured |

## Hard >=1.0x rule

An op is exposed only where it measured at least 1.0x native torch on the
advertised envelope. An op that cannot clear that gate opts out by returning
`False` from its predicate for every input:

- `solve`: correct, but measured 0.48-0.83x (typical 0.35x); the kernel stays
  reachable through the private `_solve_metal` for tests.
- `vector_norm`: only the generic p-norm regime is exposed. The specialized
  `ord in {0, 1, 2, inf, -inf}` paths and tensors below 64 Mi elements stay on
  torch, where they are faster on this host.
- `eigh`: the cyclic-Jacobi kernel is correct but 0.02-0.06x on the shapes
  measured, so it stays as a reference implementation behind a `False`
  predicate.

## Fallback semantics

- Each public op has a cheap `<op>_supported(*operands, **options) -> bool`.
  It performs shape, dtype, device, and layout checks only: no compilation,
  allocation, `.item()`, or GPU synchronization.
- The public `<op>()` raises `ValueError` outside its envelope. Callers should
  test the predicate first or use the dispatcher.
- `gptqmodel.utils.metal_linalg` is the torch-facing dispatcher. It tries the
  Metal op only when the predicate accepts the operands, catches
  `RuntimeError`/`ValueError` from a failed JIT compile or launch, and falls
  back to the matching `torch.linalg` call. It also bypasses Metal while
  `torch.compile` is tracing.
- `gptqmodel_torch.linalg.metal_available()` reports whether MLX and MPS are
  present; `metal_enabled()` also honors `GPTQMODEL_DISABLE_METAL_LINALG` and
  the legacy `GPTQMODEL_DISABLE_MLX_LINALG`.

## Dispatch flow

```mermaid
flowchart TD
    A[torch.linalg call site] --> B{gptqmodel.utils.metal_linalg.available?}
    B -- no --> T[torch.linalg fallback]
    B -- yes --> C{torch.compiler.is_compiling?}
    C -- yes --> T
    C -- no --> D{<op>_supported?}
    D -- no --> T
    D -- yes --> E[JIT Metal op]
    E -- success --> F[torch tensor on caller device/dtype]
    E -- RuntimeError or ValueError --> T
    T --> F
```

The Cholesky op follows the same flow but its winning implementation is
`mx.linalg.cholesky` on MLX's CPU stream; that avoids the ~0.2 ms GPU
evaluation floor that makes a custom GPU kernel lose at these sizes.
