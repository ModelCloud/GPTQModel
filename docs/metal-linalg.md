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

| Op | File | Validated envelope |
| --- | --- | --- |
| `cholesky`, `cholesky_ex` | `cholesky.py` | FP32, square, MPS, `64 <= n <= 1024`, `n % 32 == 0` |
| `cholesky_inverse` | `cholesky_inverse.py` | FP32, square, CPU/MPS, `n >= 1024`, `n % 64 == 0` |
| `inverse_cholesky_factor` | `cholesky_inverse.py` | FP32, exactly symmetric, CPU/MPS, `n >= 512`, `n % 64 == 0` |
| `solve_triangular` | `solve_triangular.py` | FP32, contiguous MPS, `256 <= n <= 512`, `n % 64 == 0`, `batch * rhs >= 1024` |
| `vector_norm` | `vector_norm.py` | Generic p-norm, contiguous MPS fp16/bf16/fp32, `numel >= 64 Mi` |
| `qr` | `qr.py` | FP32 MPS, `m >= n`, `n` multiple of 32 in `[64, 256]`, `m >= 2048` (`4096` for `n=256`), reduced |
| `svd` | `svd.py` | FP32 MPS, `n == 64`, `m in {64, 96, 128}`, `full_matrices=False` |
| `inv` | `inv.py` | FP32, square side 64, any leading batch, CPU/MPS |
| `inv_ex` | `inv_ex.py` | FP32 MPS, 64x64, any leading batch |
| `solve_ex` | `solve_ex.py` | FP32, contiguous MPS, `n == 64`, `1 <= k <= 8`, `batch <= 16` |
| `solve` | `solve.py` | Delegates to the fused `solve_ex` kernel on the `n == 64` envelope |
| `pinv` | `pinv.py` | FP32 MPS, measured shapes in `SUPPORTED_SHAPES`, min side 64, max side 512 |
| `eigh` | `eigh.py` | Opted out (`eigh_supported` is always `False`) |

## Measured speedups

Best-of-N after warmup with `torch.mps.synchronize()` around the timed region,
from `scripts/bench_metal_linalg.py --warmup 8 --repeats 30`, best of three runs
on an M5 Ultra. These are host-specific; rerun the benchmark on the target.

| Op | Primary shape | Metal vs torch |
| --- | --- | --- |
| `cholesky` | 512x512 | 5.3-5.9x |
| `cholesky_inverse` | 2048x2048 | 2.4-2.5x |
| `inverse_cholesky_factor` | 2048x2048 | 2.4x |
| `solve_triangular` | b=8, n=256, k=1024 | 7.0-7.2x |
| `vector_norm` | 8192x8192, ord=3, dim=-1 | 3.6-3.8x |
| `qr` | 4096x128 | 8.2-9.2x |
| `svd` | 64x64 | 1.7-1.9x |
| `inv` | 64x64 | 1.3-1.8x |
| `inv_ex` | 64x64 | 1.3-1.8x |
| `solve_ex` | 64x64, k=8 | 1.6-1.9x |
| `solve` | 64x64, k=8 | 1.7-1.9x |
| `pinv` | 128x64 | 1.8-2.0x |
| `eigh` | n=128-256 | opt-out: 0.02-0.06x |

## The 25% optimization pass

Every kernel was then optimized toward a 25% latency reduction against its
first merged version. Measured on an M5 Ultra, best-of-three benchmark runs:

| Op | Before (ms) | After (ms) | Gain | 25%? |
| --- | ---: | ---: | ---: | --- |
| `cholesky` 512 | 0.200 | 0.135 | 32% | yes |
| `cholesky_inverse` 2048 | 2.301 | 1.402 | 39% | yes |
| `solve_triangular` | 0.447 | 0.312 | 30% | yes |
| `qr` 4096x128 | 1.248 | 0.559 | 55% | yes |
| `svd` 64x64 | 0.958 | 0.667 | 30% | yes |
| `inv_ex` 64x64 | 0.423 | 0.285 | 33% | yes |
| `solve_ex` 64x64, k=8 | 0.362 | 0.253 | 30% | yes |
| `pinv` 128x64 | 1.332 | 0.803 | 40% | yes |
| `inv` 64x64 | 0.364 | 0.262 | 28% | yes |
| `inverse_cholesky_factor` 2048 | 3.941 | 3.280 | 17% | no |
| `vector_norm` 8192x8192 | 0.409 | 0.397 | 3% | no |

What changed, per op:

- **cholesky**: `cholesky()` skips the `info` probe entirely; `cholesky_ex()`
  reduces the diagonal with NumPy on the zero-copy CPU view instead of a
  Python `tolist()` loop; removed a redundant `eval`+`synchronize`.
- **inverse_cholesky_factor**: blocked 2x2 Cholesky (two 1024-row
  CPU-stream factors plus a Schur-complement GEMM) instead of one 2048-row
  MPS factor; the blockwise upper inverse is assembled from the two triangular
  inverses. Correct and faster, but the two 1024 factors, two triangular
  inverses and the required stream barriers consume most of the saving, so it
  lands at 17% rather than 25%.
- **cholesky_inverse**: a fused symmetric Gram kernel (`X^T X`) that walks only
  the lower tile grid and writes both triangles, removing the separate
  symmetrization kernels and the `aminmax` scan; `BASE_BLOCK` 64 -> 32 and
  `BATCH_SWITCH` 512 -> 1024.
- **solve_triangular**: diagonal block width 64 -> 16 (the serial substitution
  dominates), `float4` staging and four accumulators, and the full-RHS seed
  pass removed.
- **qr**: the Gram Cholesky and `L^-1` now run on MLX's CPU stream (~0.02 ms)
  instead of a serial GPU kernel; two redundant transposes removed.
- **svd**: `Vh` recovery fused into the Jacobi kernel (`Vh = S^-2 B^T A`),
  parallel rank sort instead of a serial selection sort, and convergence-based
  early exit for tall inputs.
- **inv / inv_ex**: one shared pivoted-LU core, warp-0 pivot search and row
  interchange, 512-thread tiled trailing update, `NEED_INFO` compiled out of
  the default kernel, and the dead forward-substitution store removed.
- **solve_ex / solve**: 512-thread 8x64 tiled rank-1 update, single `mx.eval`,
  direct DLPack export; `solve` now uses the fused kernel on the `n == 64`
  envelope.
- **pinv**: fused tall-matrix Jacobi kernel that stages `B = A V`, folds
  `S^-4` into the right factor, and computes `A+ = L B^T` in the same launch.
- **vector_norm**: `float4` loads, `simd_sum` warp reduction, `ord=3` compiled
  as `|x|*x*x`. The data movement already runs at ~1.35 TB/s, so the residual
  is fixed per-dispatch latency (~0.2 ms) that both arms pay.

## NFX fused kernels

`gptqmodel_nfx` stores FP32 as NF28 (28 bits/value) and BF16 as NF12
(12 bits/value), losslessly, and FP64 as NF57. Three modules decode the packed
bytes **inside** the Metal kernel so the dense matrix is never materialized:

| Module | API | Formats |
| --- | --- | --- |
| `gptqmodel_nfx.fused_norm` | `vector_norm(packed, escapes, exp_base, dtype, *, ord, dim, keepdim)` | NF28, NF12; NF57 falls back |
| `gptqmodel_nfx.fused_cholesky` | `cholesky(...)`, `cholesky_inverse(...)` | NF28, NF12; NF57 falls back |
| `gptqmodel_nfx.fused_solve` | `solve(packed, escapes, exp_base, rhs, *, left)`, `inv(..., dtype)` | NF28, NF12; NF57 falls back |

Measured on 4096x4096 packed inputs, fused versus `decode(packed) -> torch`:

| Case | Packed MB | Dense MB | Fused | Dense | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| NF28 norm | 56.0 | 64.0 | 19.7 ms | 503.9 ms | 25.6x |
| NF12 norm | 24.0 | 32.0 | 2.5 ms | 16.4 ms | 6.5x |

The fused path reads 12.5% fewer bytes for NF28 and 25% fewer for NF12, and
avoids the dense decode allocation entirely. The absolute rate is decode-bound
(bit unpacking), not bandwidth-bound, so the byte reduction pays off in memory
footprint more than in wall time. At the 64-128 row sizes used by
`fused_cholesky` / `fused_solve` the matrices are only a few KB and the kernels
are launch-bound, so they are not faster than decoding a tiny matrix and
calling torch; they are provided for the packed-weight path where the dense
decode would be the dominant cost.

## Hard >=1.0x rule

An op is exposed only where it measured at least 1.0x native torch on the
advertised envelope. An op that cannot clear that gate opts out by returning
`False` from its predicate for every input:

- `solve`: now delegates to the fused `solve_ex` kernel on the narrow
  `n == 64`, `k <= 8`, `batch <= 16` envelope (1.7-1.9x). Larger shapes keep
  the torch path.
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
