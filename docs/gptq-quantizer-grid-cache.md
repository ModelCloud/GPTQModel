# GPTQ quantizer grid cache

`Quantizer.quantize()` rounds one weight column at a time, but the grid it
rounds onto is refitted once per group. Before this change every column paid
`_replace_zero_scale` — seven tiny elementwise ops — to rebuild the same two
sanitized tensors. On a dispatch-bound device that is a large, repeated cost:
a 4096x4096 layer took 481 ms, and removing just those ops brings it to
355 ms.

`Quantizer` now caches the sanitized grid and rounds through
`quantize_prepared()`.

## What is cached

| Value | Source | Refreshed when |
| --- | --- | --- |
| Sanitized scale and zero | `_replace_zero_scale` | First use, refit, state load, or a change in either buffer's identity or version |
| Finite code bounds | Fitted grid and replay magnitude limit | Refit, state load, or the next `quantize()` after a grid change |

An in-place edit bumps the source buffer's version counter. Refreshing the
bounds along with the sanitized grid keeps a valid code on the old grid from
overflowing the replay dtype on the new one. Deep copies start with an empty
prepared cache so copied version counters cannot validate an older grid.

`find_params()` copies inference tensors once outside inference mode to keep
the per-column cache usable. `load_state_dict(assign=True)` preserves the
supplied tensors. When loading a bounded affine grid, the quantizer repairs
zero scales and their undefined zero points before deriving the bounds.
Otherwise a NaN zero point would propagate through the clamp even after
the grid was repaired. If either tensor lacks a version counter, each call
prepares the grid and refreshes any finite code bounds.

```mermaid
flowchart TD
    A["Quantizer.quantize()"] --> B["_prepared_grid() checks both buffers"]
    B --> C{"Same identities and versions?"}
    C -->|Yes| D["Reuse bounds and lazily sanitize the grid"]
    C -->|No or versionless| E["Sanitize and refresh finite code bounds"]
    D --> F["quantize_prepared()"]
    E --> F
```

## Equivalence

`quantize()` and `quantize(x, scale, zero, maxq, groupwise, code_lo=...,
code_hi=...)` remain bit-identical for every supported bit width, including
after a zero scale is injected into the fitted grid and after repeated refits
(`tests/test_quantizer_prepared_grid.py`). The ternary path (`maxq < 0`) still
goes through `quantize()` unchanged.

`quantize_prepared()` also performs its division, rounding, clamp and affine
reconstruction in one FP32 work plane instead of holding separate rounded and
scaled planes. The result is bit-identical for tensor or scalar grids and
tensor code bounds; grad-requiring inputs keep the out-of-place path. See
[quantization helper scratch](kernel-scratch-lifecycle.md#quantization-helper-scratch).

## Measured

Square layers, 64 calibration rows, 4-bit group 128, median of 3 runs on M5
Ultra. Only the grid rebuild differs between the two columns.

| Layer | Cached grid | Per-column rebuild | Speedup |
| --- | ---: | ---: | ---: |
| 1024x1024, MPS | **93.4 ms** | 118.5 ms | **1.27x** |
| 2048x2048, MPS | **166.7 ms** | 237.8 ms | **1.43x** |
| 4096x4096, MPS | **354.6 ms** | 481.1 ms | **1.36x** |
| 1024x1024, CPU | 91 ms | 95 ms | 1.05x |
| 2048x2048, CPU | 223 ms | 234 ms | 1.05x |

The gain scales with how dispatch-bound the device is, which is why MPS gains
far more than the CPU. Reproduce with
`.venv/bin/python -m tests.benchmark_gptq_layer_mps`, which monkeypatches the
cache back to the per-column call for the baseline and forces the eager column
loop, so both runs execute the same quantization path.

## Accuracy

The change is bit-identical, so there is nothing to trade. `GPTQ.quantize()`
produces the same weight tensor and the same `avg_loss` with the cache and
without it, for 2-, 3-, 4- and 8-bit group-32 solves
(`test_gptq_layer_is_bit_identical_without_the_cache`).

On Apple silicon the GPTQ column loop itself is now replaced by a
single-dispatch Metal kernel that bypasses `Quantizer.quantize()`. The cache
serves the eager GPTQ loop on CPU and in CUDA configurations that use eager
updates, along with the G²PTQ, FOEM and GPTAQ loops. See
[GPTQ Metal block update](gptq-metal-block-update.md).
