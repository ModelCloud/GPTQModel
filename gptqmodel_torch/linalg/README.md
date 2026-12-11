<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# `gptqmodel_torch.linalg` — JIT Metal linear algebra

One module per `torch.linalg` operation the quantization pipeline or the
inference path calls. Each module owns its Metal source, its validated
envelope, and its tests. There are no binary artifacts: `mlx.core` compiles
each `mx.fast.metal_kernel` from a Python string on first use, so the
standalone `gptqmodel-torch` source wheel ships `.py` files only.

## Hard rules

- **Standalone.** `gptqmodel_torch` must never `import gptqmodel`. Use
  `gptqmodel_torch.linalg._bridge` and sibling modules only.
- **Lazy MLX.** Import `mlx` through `_bridge.mx`; a host without MLX must
  still import the package and fall back to torch.
- **JIT only.** Embed Metal source in the module as a string and register it
  with `_bridge.kernel(name, inputs, outputs, source)`. Do not add `.metal`
  files, build steps, or setup-time compilation.
- **Torch-shaped.** Accept and return torch tensors with the caller's dtype
  and device. Never mutate inputs and never return MLX arrays from a public
  op.
- **Validated envelope.** Expose `<op>_supported(*operands, ...) -> bool` and
  return `False` outside the shapes/dtypes the kernel was verified on.
  Public `<op>()` raises `ValueError` when called outside that envelope.
- **Fallback is the caller's job.** The `gptqmodel.utils` dispatcher tries
  the Metal op only when `*_supported` is true and otherwise calls torch.

## Module contract

```python
def <op>_supported(*operands, **options) -> bool: ...
def <op>(*operands, **options) -> torch.Tensor: ...
```

The `_supported` predicate must be cheap: shape/dtype/device checks only, no
compilation, no `.item()`, no GPU synchronisation.

## Shared primitives

- `_bridge.py`: DLPack transfer, `kernel()` cache, dtype/device predicates,
  `metal_available()` / `metal_enabled()`.
- `gemm.py`: exact-FP32 `fp32_gemm`, batched GEMM, block assembly, and
  `inverse_diagonal_blocks`.
- `tri_inv.py`: divide-and-conquer `inverse_lower`.

## Measured envelopes

Only the shapes below are advertised; everything else returns `False` from
`<op>_supported` and stays on torch. See
[`docs/metal-linalg.md`](../../docs/metal-linalg.md) for the full dispatch
design and per-op notes.

| Op | Measured envelope | Speedup |
| --- | --- | --- |
| `cholesky` | FP32 MPS square, `64 <= n <= 1024`, `n % 32 == 0` | 4.78x at n=128 |
| `cholesky_inverse` | FP32 CPU/MPS square, `n >= 1024`, `n % 64 == 0` | 1.34x MPS at n=2048 |
| `solve_triangular` | FP32 contiguous MPS, `256 <= n <= 512`, `batch * rhs >= 1024` | 5.22x at n=256, k=1024, b=8 |
| `vector_norm` | Generic p-norm, MPS, `numel >= 64 Mi` | 5.31x at 8192x8192 |
| `qr` | FP32 MPS tall-skinny, `n` in `[64, 256]`, `m >= 2048` | 4.24x at 4096x128 |
| `svd` | FP32 MPS, `n == 64`, `m in {64, 96, 128}`, thin only | 1.19x at 64x64 |
| `inv` / `inv_ex` | FP32, 64x64, any leading batch | 2.39x / 1.32x |
| `solve_ex` | FP32 contiguous MPS, 64x64, `k <= 8`, `batch <= 16` | 1.30x |
| `pinv` | FP32 MPS, measured shapes in `SUPPORTED_SHAPES` | 1.21x at 128x64 |

`solve` is opted out (correct but 0.48-0.83x); most `vector_norm` orders
(`0`, `1`, `2`, `+inf`, `-inf`) also stay on torch. `eigh` is experimental and
has no finalized measured envelope.

## Testing

Use `tests/metal_linalg_helpers.py` (`requires_metal`, `spd`, `rel`). Compare
against a float64 torch oracle *and*, where the op replaces a torch call,
against the torch call itself. Measure speed only after parity passes, with
warmup and `torch.mps.synchronize()` around the timed region.

Consult arXiv and public GitHub implementations for the algorithm, cite the
paper in the module docstring, and write the Metal kernel from the described
math. Do not copy code from a repository whose license is incompatible with
Apache-2.0.
