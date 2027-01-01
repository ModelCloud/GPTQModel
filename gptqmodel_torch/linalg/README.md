<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# `gptqmodel_torch.linalg` JIT linear algebra

One module per `torch.linalg` operation the quantization pipeline or the
inference path calls. Each module owns its Metal source, its validated
envelope, and its tests. `mlx.core` compiles each `mx.fast.metal_kernel` from a
Python string on first use. The standalone wheel also ships the CUDA/HIP
sources compiled on demand by the [GPU dispatcher](../../docs/gpu-linalg.md).

## Hard rules

- **Standalone.** `gptqmodel_torch` must never `import gptqmodel`. Use
  `gptqmodel_torch.linalg._bridge` and sibling modules only.
- **Lazy MLX.** Import `mlx` through `_bridge.mx`; a host without MLX must
  still import the package and fall back to torch.
- **JIT only.** Place CUDA/HIP sources in `csrc/`. Embed Metal source in the module as a string and register it
  with `_bridge.kernel(name, inputs, outputs, source)`. Do not add `.metal`
  files, build steps, or setup-time compilation.
- **Torch-shaped.** Accept and return torch tensors with the caller's dtype
  and device. Never mutate inputs and never return MLX arrays from a public
  op.
- **Validated envelope.** Expose `<op>_supported(*operands, ...) -> bool` and
  return `False` outside the shapes/dtypes the kernel was verified on.
  Public `<op>()` raises `ValueError` when called outside that envelope.
- **Fallback is the caller's job.** The dispatcher tries a native op only
  when `*_supported` is true and otherwise calls torch.

## Bounded GPU fallbacks

`_gpu_dispatch.linalg_dispatch` calls `try_gpu` first. For `vector_norm`, when
no measured native envelope matches, `_gpu_vector_norm.vector_norm_fallback`
avoids full-plane temporaries for large non-last-axis inputs and FP64 outputs:
low-precision FP16/BF16 feature-axis inputs with `dtype=None` or `float32` use
the native `feature_norm` kernel for every valid order (the non-L2 orders trade
a small fixed latency increase for removing the full FP32 widening plane); for
an explicit low-precision output dtype equal to the input dtype uses the same
native path and casts the result. For `dtype=torch.float64`, the native
`feature_norm` reads FP16/BF16/FP32 inputs for every order with an FP64
accumulator, and the base one-million-element column tile remains only when
the native kernel is unavailable on a low-precision input. Last-axis FP64
output uses native `vector_norm` for ord 2/+inf (row tiles when alignment
fails) and 4 Mi-element row tiles for ord 0/1/-inf; global FP64 output uses
native `vector_norm` for ord 2/+inf and 4 Mi-element chunks for ord 0/1/3.
Global `ord=0` counts in INT32 and the `ord=1`/`3` chunk loops release each FP64
plane before allocating the next. Non-contiguous 2-D inputs use the contiguous
parent when one exists and 4 Mi-element row/column tiles or chunks otherwise:
transposed last-axis views route through native `feature_norm` on the parent
(or row tiles for FP64 output), transposed FP64 feature-axis views use native
row norms or 4 Mi-element row chunks, low-precision transposed global FP64
reductions use native or chunked global reductions, and row-sliced views use
the bounded tiles. Other orders, FP64-input feature axes, N-D feature axes,
middle axes, row-strided non-FP64 last-axis calls and small inputs stay on
Torch, as do `out`, autograd, autocast, compiled and functorch calls. CPU
`range_safe_vector_norm_rows` chunks exceptional FP64 recomputation at one
million elements. The blocked FP64 QR kernel keeps one `n * kPanelColumns` WY
scratch panel and recomputes it during Q replay.
The native LU shared-LU path stages each RHS substitution in the output column
instead of a per-thread local stack array; the register path keeps its local
array. See
[native LU and vector-norm scratch](../../docs/kernel-scratch-lifecycle.md#native-lu-and-vector-norm-scratch).
The compact CUDA/HIP QR path writes packed reflectors into the R storage for
wide and complete tall shapes, or into the Q buffer for square and tall
reduced shapes whose in-place Q formation fits the cooperative grid; tall
reduced inputs keep the workspace when the eliminated buffer is below 1 MiB,
the grid exceeds 256 blocks, batch exceeds 16, or the backend is HIP. See
[compact QR reflector workspace](../../docs/kernel-scratch-lifecycle.md#compact-qr-reflector-workspace).
The CUDA Jacobi SVD and pseudoinverse fill opt-in shared memory with the work
buffer first and then whole right-vector columns, keeping only the remaining
columns in the resident-wave global workspace; see
[Jacobi SVD shared-column workspace](../../docs/kernel-scratch-lifecycle.md#jacobi-svd-shared-column-workspace).
The blocked CUDA/HIP Cholesky inverse reuses the output buffer as its inverse
workspace for orders from 2048, writing the Gram result into the free upper
triangle and mirroring it in a second launch; the `n²` workspace remains only
for smaller orders and aliased non-lower-row-major layouts. See
[GPU linear algebra](../../docs/gpu-linalg.md#bounded-norm-fallbacks-and-blocked-qr-scratch),
[general vector-norm fallbacks](../../docs/kernel-scratch-lifecycle.md#general-vector-norm-fallbacks-and-fp64-output)
[non-contiguous vector-norm fallback scratch](../../docs/kernel-scratch-lifecycle.md#non-contiguous-vector-norm-fallback-scratch)
and [kernel scratch lifecycle](../../docs/kernel-scratch-lifecycle.md#cholesky-inverse-in-place-output-workspace).

## Module contract

```python
def <op>_supported(*operands, **options) -> bool: ...
def <op>(*operands, **options) -> torch.Tensor: ...
```

The `_supported` predicate must be cheap: shape/dtype/device checks only, no
compilation, no `.item()`, no GPU synchronisation.

## Shared primitives

- `_bridge.py`: `kernel()` cache, dtype/device predicates,
  `metal_available()` / `metal_enabled()`. The torch <-> MLX transfer is
  re-exported from `gptqmodel_torch.mlx_bridge`, which `gptqmodel_nfx` also
  uses; see [package layering](../../docs/package-layering.md).
- `gemm.py`: exact-FP32 `fp32_gemm`, batched GEMM, block assembly, and
  `inverse_diagonal_blocks`.
- `tri_inv.py`: divide-and-conquer `inverse_lower`.

## Measured Metal envelopes

Only the shapes below are advertised; everything else returns `False` from
`<op>_supported` and stays on torch. See
[`docs/metal-linalg.md`](../../docs/metal-linalg.md) for the full dispatch
design, the per-op optimization notes, and the NFX fused kernels.

| Op | Measured envelope | Speedup |
| --- | --- | --- |
| `cholesky` | FP32 MPS square, `64 <= n <= 1024`, `n % 32 == 0` | 5.3x at n=512 |
| `cholesky_inverse` | FP32 CPU/MPS square, `n >= 1024`, `n % 64 == 0` | 2.4x MPS at n=2048 |
| `inverse_cholesky_factor` | FP32 symmetric CPU/MPS, `n >= 512`, `n % 64 == 0` | 2.4x at n=2048 |
| `solve_triangular` | FP32 contiguous MPS, `256 <= n <= 512`, `batch * rhs >= 1024` | 7.0x at n=256, k=1024, b=8 |
| `solve_triangular` | host FP64, `n` in `[8, 16]`, `rhs >= 640`, `batch >= 16`, `batch*n*rhs >= 98304` | 1.3-1.7x on the CPTC YAQA shapes |
| `vector_norm` | Generic p-norm, MPS, `numel >= 64 Mi` | 3.7x at 8192x8192 |
| `qr` | FP32 MPS tall-skinny, `n` in `[64, 256]`, `m >= 2048` | 8.5x at 4096x128 |
| `svd` | FP32 MPS, `n == 64`, `m in {64, 96, 128}`, thin only | 1.8x at 64x64 |
| `inv` / `inv_ex` | FP32, 64x64, any leading batch | 1.5-1.8x |
| `solve_ex` / `solve` | FP32 contiguous MPS, 64x64, `k <= 8`, `batch <= 16` | 1.7-1.9x |
| `pinv` | FP32 MPS, measured shapes in `SUPPORTED_SHAPES` | 1.8x at 128x64 |

Most `vector_norm` orders (`0`, `1`, `2`, `+inf`, `-inf`) stay on torch, where
they are faster. `eigh` is correct but opted out on every shape measured.

## What stays on torch, and why

The CPTC YAQA audit (a `torch.linalg` call counter around one Qwen3-MoE
quantize: 2048 hidden, 768 expert width, 4 experts, CPU device) counts every
`torch.linalg` call the pipeline makes. After the host
FP64 triangular solve above, the calls that remain are all measured losers or
trivial warmup, and none of them gets a path:

| Remaining call | Shapes | MLX vs torch | Verdict |
| --- | --- | --- | --- |
| `cholesky` | 12x 768x768, 2x 512x512, FP64 host | 0.97-1.06x at 768, 1.02-1.21x at 512 | wash |
| `cholesky` | 13x 4x4 | — | `linalg_warmup` only |
| `vector_norm` | 16x FP32 host, 512-2048 wide | 0.11-0.22x | MLX loses badly |
| `svd` | 13x 4x3 | — | `linalg_warmup` only |
| `eigh` / `qr` | 4x 4x4 | — | `linalg_warmup` only |
| `solve_triangular` | 2x 64 groups, n=8, k=512 | 1.04-1.09x | inside the noise band |

The FP64 Cholesky is a wash at 768 rows for a structural reason: torch's
host path already calls the same Accelerate LAPACK, so the only difference is
two buffer copies. MLX only wins above ~1536 rows, where a blocked
factorization amortises (see `fp64_cholesky.py`). `vector_norm` at these
sizes is bandwidth-bound at ~120 GB/s in torch; MLX's CPU reduction is 5-9x
slower. The 4x4 calls all come from `run_torch_linalg_warmup`, which exists
to pay one-time library init, not to do work.

`fp64_cholesky` walks the trailing submatrix iteratively and copies each
diagonal block and panel straight into the torch output, so it keeps one
shrinking MLX workspace instead of a recursive tree of assembled factors. See
[Host FP64 Cholesky scratch](../../docs/kernel-scratch-lifecycle.md#host-fp64-cholesky-scratch).

The host FP64 `solve_triangular` path releases its contiguous torch staging
operand once MLX owns it, releases both MLX operands before allocating the
output, and copies the solution straight into the preallocated torch output.
See [Host FP64 triangular solve scratch](../../docs/kernel-scratch-lifecycle.md#host-fp64-triangular-solve-scratch).

## Testing

Use `tests/metal_linalg_helpers.py` (`requires_metal`, `spd`, `rel`). Compare
against a float64 torch oracle *and*, where the op replaces a torch call,
against the torch call itself. Measure speed only after parity passes, with
warmup and `torch.mps.synchronize()` around the timed region.

Consult arXiv and public GitHub implementations for the algorithm, cite the
paper in the module docstring, and write the Metal kernel from the described
math. Do not copy code from a repository whose license is incompatible with
Apache-2.0.
