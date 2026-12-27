# GPTQ grid fit on Metal

`Quantizer.find_params` fits one `(scale, zero, code_lo, code_hi)` per row from
a group of weights. On MPS that is about twenty small kernel launches over a few
thousand elements, and a 4096-wide module pays it 32 times.

Every one of those ops is elementwise or a row reduction, so the whole fit is
one thread per row in `gptqmodel/quantization/mlx_grid_fit.py`.

## What the kernel replaces

| Eager step | Kernel |
| --- | --- |
| `torch.aminmax(x, dim=1)` | one row reduction |
| `minimum(xmin, 0)` / `maximum(xmax, 0)` | folded into the reduction |
| symmetric mirror (`xmax = max(|xmin|, xmax)`, `xmin = -xmax`) | same |
| `both_zero` sentinel (`±1`) | same |
| `_affine_scale`, including the overflowing-span guard | same |
| `_floor_scale_for_storage` | same |
| `zero`: fixed midpoint (symmetric) or `round(-xmin / scale)` | same |
| `_finite_code_bounds` | same, or `None` when no `value_limit` |

Two details decide bit-exactness:

* **NaN.** `torch.aminmax` propagates NaN while `metal::min`/`max` drop it, so
  the reduction records a NaN and writes it back into both endpoints before any
  arithmetic. `metal::clamp` also drops NaN where `torch.clamp` keeps it, so the
  code bounds use ternary comparisons instead.
* **Order.** Folding `min(x, 0)` into the reduction is exact because min and max
  do not round; every other op keeps the eager expression and its order.

`tests/test_mlx_grid_fit.py` checks the four outputs against the eager path for
bits 2/3/4/8, symmetric and asymmetric grids, group widths 64 and 128, and
magnitudes from `1e-30` to `6e4`, plus zero rows, all-negative rows, a NaN row,
an `inf` row, BF16's `±2**127` extremes, subnormal inputs and a per-row
`value_limit`. A whole GPTQ layer is then checked for bit-identical weights and
`avg_loss`.

## Measured

One 4096x128 group fit on M5 Ultra:

| Path | Median |
| --- | ---: |
| eager torch | 0.760 ms |
| fused kernel | **0.251 ms** |

**3.0x** in isolation. On a whole layer the surrounding pipeline hides most of
it, because the eager fit's kernels overlap with the block pass while the fused
fit is one dispatch the caller waits on:

| Layer | Eager fit | Fused fit | Speedup |
| --- | ---: | ---: | ---: |
| 2048x2048 | 29.8 ms | **24.8 ms** | **1.21x** |
| 4096x4096 | 64.4 ms | **60.6 ms** | **1.06x** |

The gain is larger on smaller layers, where the fit is a bigger share of the
pass. Reproduce with:

```bash
.venv/bin/python -m tests.benchmark_gptq_layer_mps --size 2048 --kernels
```

with `KernelConfig(mlx_grid_fit=False)` and `KernelConfig(mlx_grid_fit=True)`.

## Where it runs

Only the weight fit is fused. Activation fits transpose the input and reshape
the result differently, and they are not the dispatch-bound case this exists
for. The kernel also needs a contiguous FP32 rank-2 group on MPS with at least
256 Ki elements and at most 1024 columns.

Set `KernelConfig(mlx_grid_fit=False)` to force the torch sequence.

One implementation note worth keeping: `torch.as_tensor(1e-8, device="mps")`
costs about 0.2 ms on its own -- more than the kernel -- because it is a
host-to-device scalar transfer. The bound and the floor are constant per module,
so their row vectors are built once with `torch.full` and cached; without that
the fused path measured *slower* than the torch sequence it replaces.

## The block kernel fits the grid itself

A group's grid is now fitted inside the GPTQ block kernel rather than
by a separate dispatch, because the fit was 30% of a 4096x4096 layer and both
of its paths were dominated by dispatch and hand-off rather than arithmetic.
The kernel already has each lane's column weight, so the group's `aminmax` is a
threadgroup reduction and the grid arithmetic is the same `mlx_grid_fit` code.
See [GPTQ Metal block update](gptq-metal-block-update.md#fitting-the-group-grid-inside-the-block-kernel).
The standalone `fit_grid_mlx` remains the entry point for every fit the block
kernel does not own: activations, static groups, the MSE shrink, and a group
that straddles a block boundary.

## Configurations that keep the torch fit

The fused fit runs before `find_params` reaches its MSE shrink, so a config with
`mse > 0` never takes it. That guard is what keeps the shrink from being
silently skipped: without it the MPS grid ignores the configured objective and
disagrees with the CPU grid.
