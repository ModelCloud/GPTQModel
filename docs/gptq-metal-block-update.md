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

* lane `j` owns column `j` of the row's block in a **register**. The in-block
  propagation only ever writes column `j` from lane `j`, so the updated value
  is already local to the lane that will quantize it;
* the loop over the segment's columns runs inside the kernel, with one lane
  owning the current column and all lanes applying the rank-1 update;
* `Hinv[i, i:]` is read from device memory, where every threadgroup hits the
  same cache line;
* a double-buffered shared scalar broadcasts the current column's error, so
  **one** barrier per column orders the quantize step before the update. Two
  columns apart, a slot is only rewritten after a barrier every lane has
  passed since its read.

Keeping the weights in registers instead of threadgroup memory removes both
the round-trip and the second barrier; the two together are worth about 1.3x on
the kernel.

### The barrier-free variant

A block up to 128 wide also has a second kernel that gives **four contiguous
columns to each of 32 lanes**, which keeps the whole block inside one warp:

* the per-column error broadcast becomes `simd_shuffle`, so the loop issues no
  barriers at all;
* `weight`, `hinv` and `updated` load and store as 16-byte `float4` vectors;
* the fused grid fit reduces over 32 lanes instead of 128.

The arithmetic is unchanged, including the materialized `delta * hinv` product
that keeps the compiler from contracting the subtraction into an FMA, so the
result is bit-identical. On a 4096x4096 layer it takes the block kernel from
0.36 to 0.31 ms per dispatch and the layer from 45.6 to 42.8 ms (1.07x). Blocks
wider than 128 keep the barrier kernel; 64 and 32 are launch-bound and see no
change.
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
| loss term | `raw**2 / diag**2`, then `div_(2)` | `((raw * raw) / (d * d)) * 0.5` |

The last row matters: a contracted FMA would round once instead of twice and
change the low bit of the weight, so the product is materialized first. The
loss row is exact because halving is an exponent decrement: `(a / b) * 0.5`
and `(a / b) / 2` agree bit for bit, which
`test_halving_after_the_division_is_exact` checks across the full FP32 range
including subnormals. Folding the term into the kernel removes two passes over
the block per group.

`tests/test_mlx_gptq_block.py` checks the codes, the updated block, the loss
terms and the scaled errors against the eager loop for block widths 64/128/256, bit widths
2/3/4/8 and partial segments, then checks a whole layer — including
`desc_act`, asymmetric grids and group sizes that are smaller or larger than
the block — for bit-identical weights **and** an identical `avg_loss`.

The loss is still *summed* on the caller's side over the same `[rows, block]`
shape as the eager loop, because a kernel-side reduction would sum in a
different order and perturb the reported value. Only the elementwise term
moved into the kernel.

The results alias MLX storage, which the DLPack capsule keeps alive;
`test_returned_tensors_survive_later_launches` pins that down. The one ordering
rule the hand-off has is that the MPS flush must come *after* any
`contiguous()` copy, since `from_dlpack` reads the raw buffer.

## Measured

One square layer, 64 calibration rows, group 128, block 128, median of 5 runs
on M5 Ultra:

| Layer | Metal block update | Eager column loop | Speedup |
| --- | ---: | ---: | ---: |
| 1024x1024, 4-bit | **18.8 ms** | 74.6 ms | **3.97x** |
| 2048x2048, 4-bit | **29.9 ms** | 171.0 ms | **5.72x** |
| 4096x4096, 4-bit | **65.2 ms** | 355.3 ms | **5.45x** |
| 4096x4096, 2-bit | **64.5 ms** | 340.2 ms | **5.28x** |
| 4096x4096, 3-bit | **67.5 ms** | 339.2 ms | **5.02x** |
| 4096x4096, 8-bit | **63.6 ms** | 339.0 ms | **5.33x** |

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

Set `KernelConfig(mlx_gptq_block=False)` to force the eager loop. The switch is
checked per layer, so a run can mix both paths without changing results.

Reaching it at all needs `device="mps"` to survive the device thread pool. The
pool keyed devices by their raw spelling, and `torch.device("mps")` and
`torch.device("mps", 0)` are not equal, so a pool discovered as `mps` rejected
every `mps:0` submit from the forward executor ("Device not in pool: mps:0").
That made MPS quantization fail before the first module and left this kernel
unreachable, so Apple silicon fell back to the CPU column loop. CPU and MPS are
single-device families now: their ordinals collapse in the pool key and the
indexless spelling canonicalises to `:0`, the same rule CUDA already used.

On the q3-MoE fixture (hidden 2048, `moe_intermediate_size` 768, 4 experts,
3 interleaved runs on M5 Ultra) model-level GPTQ quantization measures 4.190 s
on CPU against 0.960 s on MPS, 4.36x, with the block kernel taking all 16
modules. The checkpoint is bit-identical to the eager MPS loop (88/88 tensors),
and the dequantized-weight error is the same on both devices to five decimals
(mean relative error 0.27876 CPU, 0.27875 MPS).

## GPTAQ

GPTAQ adds one term to the same loop: the update becomes

```
w -= delta * Hinv[i, j] - value * correction[i, j]
```

with `value` the column's pre-update working weight and `correction` the
activation-correction block. The kernel takes both through a `HAS_CORRECTION`
template flag, broadcasts `value` alongside `delta` in a second double-buffered
scalar, and emits `pre_update` (the eager loop's `W1_pre`) so the trailing
propagation can apply the matching `W1_pre @ correction` term.

The production GPTAQ path uses the row-parallel Metal block update for
eligible layers and keeps cross-group propagation in Torch for bit-identical
results. The standalone `mlx_gptaq` implementation is used for reference tests
and benchmarks. It propagates between groups in MLX and produces a small
numerical difference in multi-group weights.
[Reference GPTAQ implementation](../gptqmodel/quantization/mlx_gptaq.py)

GPTAQ shares the tail with the eager path, so the `desc_act` /
`act_group_aware` permutation restore, `g_idx` construction, narrowing and
packing are unchanged. Only static groups, the MSE shrink grid, TP padding and
a block size that differs from the group keep the eager loop.

| Layer | Metal block update | Eager column loop | Speedup |
| --- | ---: | ---: | ---: |
| 1024x1024 | **17.9 ms** | 138.0 ms | **7.71x** |
| 2048x2048 | **39.6 ms** | 273.0 ms | **6.90x** |
| 4096x4096 | **83.9 ms** | 559.3 ms | **6.67x** |

Square layers, 64 calibration rows, 4-bit group 128, alpha 0.25, median of 3
runs. Weights and `avg_loss` are bit-identical in every row.

## Fitting the group grid inside the block kernel

The block kernel owned every step of the column loop except the grid fit, and
the fit was the largest remaining one: a 4096x4096 layer spent about 30% of its
time there (18.2 ms of 60.5 ms). Both ways of fitting it cost the same, because
neither is compute-bound — `find_params` issues fifteen to twenty small
dispatches per group on the torch path, and the fused `fit_grid_mlx` replaces
them with one dispatch plus the two device synchronizations its torch/MLX
hand-off needs.

The kernel already holds each lane's column weight in a register, so the group's
`aminmax` is a threadgroup reduction over values it has anyway. `FIT` turns that
into the whole grid: the reduction plus the `_affine_scale` /
`_floor_scale_for_storage` / `_finite_code_bounds` arithmetic of
`mlx_grid_fit`, copied operation for operation, which makes the merged grid
bit-identical to the caller's fit rather than merely close. The kernel then
clamps codes to the fitted bounds instead of the raw `[0, maxq]` range, so a
bounded grid is now honoured here as well.

Two details decide correctness:

* The fit reads the block as it **entered** the loop, not the in-block updates.
  `_propagate_block_error` only writes columns after the block, so `W[:, i1:i2]`
  is constant across the block, and the kernel takes that original block as a
  separate `origin` operand. When a block holds one group — the usual
  `group=128, block=128` — the two operands are the same buffer.
* A segment must be a whole group. A group straddling a block boundary is fitted
  from columns that are not all in this block, so the caller falls back to
  `find_params` for it (and for the truncated last block of a layer whose width
  is not a multiple of the group).

Only the plain per-channel affine weight fit is fused: `static_groups`, an `mse`
shrink, a non-`Quantizer` subclass and a block that is not a whole number of
groups all keep the caller's fit.

| Layer | Caller fit | Fused fit | Speedup |
| --- | ---: | ---: | ---: |
| 1024x1024 | 12.6 ms | **9.4 ms** | **1.33x** |
| 2048x2048 | 23.3 ms | **16.5 ms** | **1.42x** |
| 4096x4096 | 65.8 ms | **47.8 ms** | **1.38x** |

Square layers, 128 calibration rows, 4-bit group 128, median of 7 alternating
runs. Weights and `avg_loss` are bit-identical in every row, and peak MPS
allocation is unchanged (1283 -> 1285 MiB at 4096 rows, within run noise).

GPTAQ's block pass takes the same path: 55.3 ms to 44.0 ms at 4096 rows
(1.26x), also bit-identical. Its end-to-end gain is smaller than GPTQ's because
the Hessian and native-delta stages outside the block pass dominate its total.

The fused fit also removes the synchronization jitter the hand-off caused: the
caller-fit timings above spread over 57-75 ms at 4096 rows while the fused ones
stay within 45-52 ms.

## The trailing propagation accumulates in place

After a block, the error the kernel produced has to reach every later column:
`W[:, i2:] -= scaled @ Hinv[i1:i2, i2:]`. Written that way the product becomes a
second full-width buffer, and on a 4096-wide layer the first block's product is
65 MB — written once and read again by the subtraction.

`torch.addmm(..., alpha=-1, beta=1, out=trailing)` accumulates straight into the
trailing weight, so no product buffer exists at all. It is also faster than
materializing and subtracting, because the temporary costs a full write plus a
full read:

| Step | Materialize + subtract | `addmm` in place |
| --- | ---: | ---: |
| 4096x128 @ 128x3968, M5 Ultra | 0.521 ms | **0.346 ms** |

The result is bit-identical: `-1 * (A @ B) + W` and `W - A @ B` round the same
way, and negation is exact. The row tiling this used to do existed only to
bound that temporary, and rows are independent, so removing it changes nothing.

GPTAQ's propagation has a second term (`- pre_update @ correction`). It now
builds the scaled-error product and folds the correction into it with
`addmm(out=...)`, which removes one of the two full-width temporaries. Its
`A - B` rounding is unchanged.

| Layer | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| GPTQ 4096x4096 | 42.4 ms | **40.4 ms** | 1.05x |
| GPTAQ 4096x4096 | 65.9 ms | **62.1 ms** | 1.06x |

Best of 10-12 alternating runs; median moves the same way. Weights and
`avg_loss` are bit-identical, and peak allocation is unchanged at 1285 MiB.
