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
| `fp64_cholesky` | `fp64_cholesky.py` | host FP64 square, `n >= 2048` |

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

## Host FP64 triangular solve scratch

The host FP64 `solve_triangular` envelope used by CPTC YAQA keeps only one
full-size MLX plane and one full-size torch plane live at a time. The old path
retained the contiguous torch right-hand side through the solve and exported
the MLX solution through a Python bytearray while both MLX operands were still
live. The staged torch copy is now released once MLX owns it, the MLX operands
are released before the output allocation, and the solution is copied straight
into the preallocated torch output. See
[Host FP64 triangular solve scratch](kernel-scratch-lifecycle.md#host-fp64-triangular-solve-scratch)
for the diagrams, measured peaks and regression test.

## NFX fused kernels

`gptqmodel_nfx` stores FP32 as NF28 (28 bits/value) and BF16 as NF12
(12 bits/value), losslessly, and FP64 as NF57. Three modules decode the packed
bytes **inside** the Metal kernel so the dense matrix is never materialized:

| Module | API | Formats |
| --- | --- | --- |
| `gptqmodel_nfx.fused_norm` | `vector_norm(packed, escapes, exp_base, dtype, *, ord, dim, keepdim)` | NF28, NF12; NF57 falls back |
| `gptqmodel_nfx.fused_cholesky` | `cholesky(...)`, `cholesky_inverse(...)` | NF28, NF12; NF57 falls back |
| `gptqmodel_nfx.fused_solve` | `solve(packed, escapes, exp_base, rhs, *, left)`, `inv(..., dtype)` | NF28, NF12; NF57 falls back |

### What the packed path is worth

NF28 reads 12.5% fewer bytes than FP32 and NF12 reads 25% fewer than BF16, so
the fused path can only win by that much, and only once the op is bandwidth
bound. Below roughly 64 MiB the fixed dispatch cost dominates and the packed
path is *slower*: it pays the same launch latency and then spends ALU
unpacking bits. Measured with `scripts/bench_metal_linalg.py --include-nfx`
on an M5 Ultra, best-of-N with `torch.mps.synchronize()`:

| Shape | Dense MB | Packed MB | Dense torch | Fused NF28 | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2048x2048 | 16 | 14 | 0.209 ms | 0.211 ms | 0.99x |
| 4096x4096 | 64 | 56 | 0.235 ms | 0.268 ms | 0.88x |
| 8192x8192 | 256 | 224 | 0.394 ms | 0.398 ms | 0.99x |
| 16384x16384 | 1024 | 896 | 1.101 ms | 0.998 ms | **1.10x** |

The crossover sits near 512 MiB dense on this host: below it the packed path
loses, above it the win tracks the 12.5% byte reduction. Interleaved
best-of-N over four rounds; a single pair swings by more than the effect at
256 MiB, which is why the autotuner measures instead of predicting. **The comparison that matters is fused
packed against dense `torch.linalg`, not against `decode(packed) -> torch`.**
The latter is dominated by the Python codec's decode and exaggerates the
fused kernel's advantage; it is not a baseline a caller would choose.

### Why it was slow, and the fix

The first version read the bit stream one bit at a time: 28 byte probes per
value, 224 per eight-value group. At 8192x8192 that took **89.6 ms**, roughly
200x the dense op, and no byte saving can pay for that.

NF28 groups are 28 bytes, so every group is 4-byte aligned. The decoder now
loads seven aligned `uint32` words and extracts each field with two shifts and
one `reverse_bits` (a single `rbit`), because fields are stored MSB-first:

```
field = reverse_bits((stream >> offset) & mask) >> (32 - width)
```

That is bit exact against the scalar reference on random groups, escaped
groups included (`gptqmodel_nfx/_metal_nf28.py`). The same helper now backs
`fused_norm`, `fused_cholesky`, `fused_solve` and the MLX `NF28Linear` decode
in `gptqmodel_nfx/mlx.py`.

Two transfers had to be fixed for the win to appear at all:

- The wrapper copied the packed matrix to the host and back on every call
  (`packed.cpu().numpy()` -> `mx.array`). At 8192 rows that is 235 MB twice,
  which alone cost ~80 ms. `gptqmodel_nfx/_mlx_bridge.py` hands MLX a DLPack
  view of the same unified-memory buffer instead.
- Escape-index validation scanned the whole buffer on every call with 128
  chunked device syncs, costing **101 ms**. It is now one vectorized pass
  (~3 ms) memoized per live packed tensor, keyed on address, size, dtype and
  the tensor's mutation counter, with a weakref proving the entry still
  belongs to the same object.

### Owned torch <-> MLX conversion

`gptqmodel_nfx/_mlx_bridge.py` is the only place a tensor crosses between
torch and MLX. It exists because MLX *infers* a dtype on import and that
inference cannot be trusted.

Measured on MLX 0.32.2 (Apple M5 Ultra), fresh process each time:

| Call | Result |
| --- | --- |
| `mx.array(np.float64_array)` | `float32` — value already truncated, no warning |
| `mx.from_dlpack(torch.float64_tensor)` | `float32` — value already truncated, no warning |
| `mx.array(x, dtype=mx.float64)` | `float64` array, but any evaluation raises `ValueError: float64 is not supported on the GPU` |
| `mx.view(uint8_array, dtype=mx.float64)` | raises the same error, even inside a CPU stream |

So MLX has no usable FP64 on this device, and the two import paths disagree
about it: the explicit-dtype path preserves the dtype and then fails at
evaluation, while the inferred path silently narrows and succeeds. That
silent narrowing is the hazard: it corrupts FP64 numerics with no signal. It
is a limitation of the dependency, not a GPT-QModel bug, but we must not
depend on either behavior.

Every conversion therefore:

1. resolves the target dtype from an explicit table (`_TORCH_TO_MLX`), so MLX
   is never asked to infer one;
2. transfers through DLPack for bulk data, where zero-copy matters;
3. **verifies** the resulting dtype and, on any mismatch, rebuilds the array
   through the buffer protocol at the dtype we chose;
4. keeps `float64` on the CPU stream, constructed with an explicit dtype,
   because it has no GPU representation at all.

The controlled path is NumPy-free: `bytes(tensor.untyped_storage())` →
`mx.array(..., dtype=uint8)` → `mx.view(..., dtype=...)` inbound, and
`torch.frombuffer` / `torch.tensor(values, dtype=...)` outbound. There is no
NumPy left in the Metal kernel paths, the transfer layer, or
`gptqmodel_torch.linalg`.

Callers that convert several operands at once use `to_mx_many`. It flushes the
MPS queue once, shares one conversion for repeated operands (the GPTQ block
weight is also the fit origin), and returns the contiguous torch tensors the
DLPack views alias, which the caller keeps in scope until the MLX work is
synchronized. The reverse helpers skip a `.to()` when the destination already
matches the array's device and dtype: on M5 Ultra this removed ~3.2k redundant
casts across the 16-module GPTQ fixture (bit-identical state dict) and cut
SealKV's MPS encode+replay pair from 2.97 ms to 0.76 ms.

`tests/test_nfx_mlx_transfer.py` pins the contract: bit-exact round-trip for
every supported dtype, float64 preserved rather than narrowed, empty tensors,
an unknown dtype rejected instead of guessed, and no NumPy reference in the
module.

### Remaining NumPy

The Metal kernel paths, the transfer layer, `gptqmodel_torch.linalg` and
`gptqmodel/utils/mlx_linalg.py` contain no NumPy. What is left is outside the
conversion path:

- **Codec lookup tables** (`mlx_llvq.py`, `mlx_tetra.py`): small constant
  tables built with `np.astype` and handed to MLX constructors. They are
  built once and are not on any per-call path.
- **Constructor arguments** (`mlx_paro_optimize.py`, `utils/mlx.py`): the
  MLX module constructors are typed to accept NumPy arrays, so those call
  sites pass NumPy. Converting them means changing the MLX module APIs, which
  is a separate change.

### Dynamic selection

`gptqmodel_nfx.autotune` picks the path per shape. It does not guess from a
formula: the first time it sees a shape it times both paths, records the
winner, and follows that record on every later call.

- `MIN_AUTOTUNE_BYTES` (64 MiB) is the floor below which the op cannot reach
  the roofline, so those shapes always take the dense path without measuring.
- `MARGIN` (0.5%) is the smallest recorded win worth taking. The decision is
  made once per shape, so the gate only has to exceed timing noise; a genuine
  sub-1% win is kept.
- `auto_vector_norm(tensor, packed=(packed, escapes, exp_base))` is the
  entry point. It never encodes a dense tensor on its own: packing costs a
  full pass, more than the op saves, so the caller must already hold the
  packed stream (a checkpoint weight, a cached Hessian).

### Honest limits

- `fused_cholesky` and `fused_solve` are **not** faster than dense torch at
  any size measured here: 0.23x at 128x128, 0.15x at 256x256, 0.14x at
  512x512 for `cholesky`. They decode one tile per launch, so the launch
  count grows with the matrix while the dense LAPACK call stays one dispatch.
  They exist for the case where a dense matrix must not be materialized at
  all (memory ceiling, packed-only weights), not as a speed path. Only
  `fused_norm` has a measured crossover.
- NF57 has no Metal FP64 arithmetic and falls back to the exact CPU path.
- The win is bounded by the compression ratio: 12.5% for NF28, 25% for NF12.
  NFX is a memory-footprint and bandwidth tool, not an algorithmic speedup.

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
  present; `metal_enabled()` also honors `KernelConfig.metal_linalg` (applied
  through `gptqmodel_torch.linalg.set_metal_linalg_enabled`).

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
