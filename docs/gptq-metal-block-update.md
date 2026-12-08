# GPTQ Metal block update

GPTQ's column loop is sequential in the column direction: column `i` is
quantized, its error is divided by `Hinv[i, i]`, and that error updates every
remaining column of the block. On MPS the loop is dispatch-bound rather than
compute-bound — roughly thirteen small kernel launches per column, about
353 ms for a 4096x4096 layer.

Every row's update, however, only needs that row's error and the shared
`Hinv` row. Rows are independent, so the whole block fits in one dispatch.

## Kernel

`gptqmodel/quantization/mlx_gptq_block.py` gives one threadgroup to each row:

* the row's block of weights sits in threadgroup memory;
* the loop over the segment's columns runs inside the kernel, with one lane
  owning the current column and all lanes applying the rank-1 update;
* `Hinv[i, i:]` is read from device memory, where every threadgroup hits the
  same cache line;
* two barriers per column order the quantize step before the update.

A block can be launched in segments (`start`/`stop`) so a group boundary that
falls inside a block can refit the grid between launches. Columns at or after
`start` receive the in-block propagation; columns before it are preserved, so
successive segments chain.

## Bit-exactness

The kernel reproduces the eager loop operation for operation in FP32:

| Step | Eager | Kernel |
| --- | --- | --- |
| rounding | `torch.round` (half to even) | `metal::rint` (half to even) |
| code | `clamp(round(x / scale) + zero, 0, maxq)` | same, same order |
| dequant | `scale * (code - zero)` | same |
| error | `(x - q) / Hinv[i, i]` | same |
| update | `w -= delta * Hinv[i, j]` | `step = delta * Hinv[i, j]` then `w - step` |

The last row matters: a contracted FMA would round once instead of twice and
change the low bit of the weight, so the product is materialized first.

`tests/test_mlx_gptq_block.py` checks the codes, the updated block, the raw and
scaled errors against the eager loop for block widths 64/128/256, bit widths
2/3/4/8 and partial segments, then checks a whole layer — including
`desc_act`, asymmetric grids and group sizes that are smaller or larger than
the block — for bit-identical weights **and** an identical `avg_loss`.

The loss is reduced on the caller's side over the same `[rows, block]` shape
as the eager loop, because a kernel-side accumulation would sum in a different
order and perturb the reported value.

## Measured

One square layer, 64 calibration rows, group 128, block 128, median of 3 runs
on M5 Ultra:

| Layer | Metal block update | Eager column loop | Speedup |
| --- | ---: | ---: | ---: |
| 1024x1024, 4-bit | **21.6 ms** | 77.9 ms | **3.61x** |
| 2048x2048, 4-bit | **34.8 ms** | 163.7 ms | **4.71x** |
| 4096x4096, 4-bit | **70.1 ms** | 353.1 ms | **5.04x** |
| 4096x4096, 2-bit | **72.4 ms** | 340.3 ms | **4.70x** |
| 4096x4096, 3-bit | **70.4 ms** | 341.8 ms | **4.86x** |
| 4096x4096, 8-bit | **74.1 ms** | 351.4 ms | **4.74x** |

Every row of that table is bit-identical to the eager path in both the stored
weights and `avg_loss`. Reproduce with:

```bash
.venv/bin/python -m tests.benchmark_gptq_layer_mps --size 4096 --kernels
```

## Where it runs

The kernel is used when the weight is FP32 on MPS, the quantizer is the plain
affine `Quantizer`, the code range is unbounded, and the group size aligns with
the block size (equal, or one divides the other). Static groups, QQQ's
groupwise grid, bounded grids and the mock-quantization retry keep the eager
loop, as does CUDA, which has its own fused kernel.

Set `GPTQMODEL_DISABLE_MLX_GPTQ_BLOCK=1` to force the eager loop. The switch is
checked per layer, so a run can mix both paths without changing results.
