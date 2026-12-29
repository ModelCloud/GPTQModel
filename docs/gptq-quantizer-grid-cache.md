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

| Value | Source | Invalidated by |
| --- | --- | --- |
| `safe_scale`, `safe_zero` | `_replace_zero_scale(scale, zero)` | any `find_params()` call, a `load_state_dict()` copy, an in-place edit of `scale`/`zero`, or a device/dtype move (new buffers) |

The cache key is the pair of buffer identities plus their PyTorch version
counters. An in-place edit bumps those counters even though the identities
stay the same, so the sanitized grid is rebuilt. `find_params()` also clears
the cache on entry, which covers the shrink path that rewrites `scale`/`zero`
in place. A device move replaces the buffers, so the identities change again.

Weight fits run inside `torch.inference_mode()` (the GPTQ solver's decorator),
and inference tensors do not track version counters. `find_params()` copies
those buffers once per fit outside inference mode, so later in-place edits are
observable while the per-column cache remains effective. Buffers that still
lack a version counter are rebuilt on every call rather than reusing a
possibly stale grid.

## Equivalence

`quantize()` and `quantize(x, scale, zero, maxq, groupwise, code_lo=...,
code_hi=...)` remain bit-identical for every supported bit width, including
after a zero scale is injected into the fitted grid and after repeated refits
(`tests/test_quantizer_prepared_grid.py`). The ternary path (`maxq < 0`) still
goes through `quantize()` unchanged.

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
single-dispatch Metal kernel, which bypasses `Quantizer.quantize()`; the cache
still serves the eager loop that CUDA configurations without the fused kernel,
the CPU, and the QQQ, G²PTQ, FOEM and GPTAQ loops run. See
[GPTQ Metal block update](gptq-metal-block-update.md).
