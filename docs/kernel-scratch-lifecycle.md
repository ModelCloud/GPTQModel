<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Kernel scratch lifecycle

Quantized inference kernels may keep their packed weights, scales, zero points,
and indexing metadata.  They may **not** keep dense or expanded weight copies,
and they should not keep per-layer scratch that is only needed for the duration
of one kernel call.  This page documents the scratch ownership introduced for
[issue #4387](https://github.com/ModelCloud/GPTQModel/issues/4387), the
per-call QQQ reduce scratch that replaced its stream-keyed cache in
[issue #4621](https://github.com/ModelCloud/GPTQModel/issues/4621), and the
per-call EXL3 kernel scratch introduced for
[issue #4619](https://github.com/ModelCloud/GPTQModel/issues/4619).

## Inkling eager attention

Inkling's eager `_attend` releases each intermediate after its last use.
For grouped-query attention, it expands key heads for the score product and
value heads for the final probability product. The score path applies bias,
masking and optional sinks before FP32 softmax. The cropped probabilities
return to the query dtype before dropout and the final matrix product.
[Implementation](../gptqmodel/models/ports/inkling2_loop/modeling.py#L175)

| Scratch | Previous lifetime | Current lifetime |
| --- | --- | --- |
| Repeated keys | Held through the full attention call | Released after the score product |
| Repeated values | Allocated before the score product | Allocated immediately before the final product |
| Scores with and without sink columns | The local variables could pin both allocations during softmax | Each stage replaces the score reference when its consumer has finished |

```mermaid
flowchart LR
    A["_attend repeats key heads"] --> B["Score matmul drops the repeated key"]
    B --> C["Apply scaling, bias and mask"]
    C --> D{"Sink column supplied?"}
    D -- Yes --> E["Append sink and release prior scores"]
    D -- No --> F["Cast current scores to FP32 and run softmax"]
    E --> F
    F --> G["Slice the optional sink and cast to the query dtype"]
    G --> H["Apply dropout, expand value heads and multiply"]
    F -. Allocation failure .-> X["Propagate the Torch error"]
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class X failure
```

The eager regression checks the score and key references at the softmax
boundary. A separate Torch reference compares forward and backward bit
patterns across BF16, FP16 and FP32, with sink, grouped-head and dropout
variants. [CPU regression](../tests/test_inkling2_loop_attention.py)

## QQQ reduce scratch

`qqq_gemm` writes its INT32 global reduction into the `C` argument.  Nothing in
`C` survives the call, and `global_reduce` writes each column slice before it
reads that slice, so the kernel never consumes a previous call's contents.

The lifetime of `C` has been wrong twice in opposite directions:

| Design | Problem |
| --- | --- |
| One `reduce_buffer` per `QQQLinear` | 5.25 GiB of zeroed scratch on Llama-3-8B ([#4387](https://github.com/ModelCloud/GPTQModel/issues/4387)) |
| One lazily grown buffer per device | Concurrent streams aliased one writable buffer ([#4488](https://github.com/ModelCloud/GPTQModel/issues/4488)) |
| One buffer per `(device, stream handle)` | The cache was never pruned: 32 pooled streams pinned 1.75 GiB on 8B and `del model` freed none of it ([#4621](https://github.com/ModelCloud/GPTQModel/issues/4621)) |

```mermaid
flowchart LR
    subgraph OLD["Old: process-wide cache keyed by device + stream handle"]
        L1["QQQLinear on stream s1"] -->|"get-or-grow"| R1["_REDUCE_SCRATCH[(cuda:0, s1)]<br/>int32[1024 * N]"]
        L2["QQQLinear on stream s2"] -->|"get-or-grow"| R2["_REDUCE_SCRATCH[(cuda:0, s2)]<br/>int32[1024 * N]"]
        R1 -.->|"never pruned"| LEAK["held after del model<br/>32 streams x 56 MiB"]
        R2 -.-> LEAK
    end
```

```mermaid
flowchart LR
    subgraph NEW["New: one allocation per kernel call"]
        L1["QQQLinear.forward"] -->|"_reduce_scratch(device, rows=M)"| A1["_allocate_reduce_scratch<br/>torch.empty(reduce_rows, N) int32"]
        A1 --> K1["qqq_gemm C"]
        K1 -->|"forward returns"| FREE["block returned to the<br/>caching allocator"]
        S1["stream s1"] --> A1
        S2["stream s2"] --> A2["independent allocation"]
        A2 --> K2["qqq_gemm C"]
    end
```

`QQQLinear._reduce_scratch()` calls `_allocate_reduce_scratch`, which returns a
fresh contiguous `(reduce_rows, out_features)` INT32 tensor sized to the rows
the kernel indexes for that batch.  The native kernel predicates every `C`
access against the live batch row, so a batch up to 64 rows needs exactly
`M` rows of `C`; a larger batch launches
`min(max_par, M // 64)` parallel 64-row problems and needs
`64 * min(max_par, M // 64)` rows.  `qqq_gemm.cu` validates the same bound.
Each call owns its buffer, so cross-stream aliasing is impossible without a key
or a lock, and the buffer is freed when the forward drops it.  The caching
allocator only hands a freed block to work on the same stream, so same-stream
reuse stays ordered and cheap.  `QQQTorchLinear` never allocates it: the
portable kernel does not take a `C` argument.  The compiled and eager paths now
share one implementation, since a per-call allocation cannot be captured as a
graph constant.

| Before | After |
| --- | --- |
| Cache key: `(device, stream handle)` | No cache; one allocation per call |
| Entries kept for the life of the process | Freed when the forward returns |
| One max-width buffer per stream, 56 MiB on 8B | At most `1024 x N x 4` bytes, live for one call; `M x N x 4` for `M <= 64` (one row for a one-row decode) |
| Stream exclusivity via the cache key | Exclusivity by construction |
| Two paths: cache (eager) and `torch.zeros` (compiled) | One path: `torch.empty` for both |

Measured on Llama-3-8B shapes (`N = 14336`, 4096x14336 layers), with a
three-layer mixed-width stack in separate processes:

| Streams seen | Cached design: live / after `del model` | Per-call: live / after `del model` |
| --- | --- | --- |
| 1 | 112.0 MiB / 281.9 MiB | 0.0 MiB / 57.9 MiB |
| 8 | 896.0 MiB / 1065.9 MiB | 0.0 MiB / 57.9 MiB |
| 32 | 3584.0 MiB / 3753.9 MiB | 0.0 MiB / 57.9 MiB |

The per-call column's flat 57.9 MiB residual is the harness's allocation
baseline, not scratch: it does not depend on how many streams ran.  A dedicated
probe that loaded one layer and ran eight streams returned to `allocated 0.0
MiB, reserved 0.0 MiB` after `del` plus `empty_cache`.  Per-call allocation cost
measured 0.0-0.3 us on the
4096x14336 shapes, where one kernel call is 13.9 us; the allocator's
reservation, not the live set, absorbs the churn.  The regression tests assert
that `C`'s initial contents do not change the output (0, -1 and `INT32_MAX`
fills give bitwise-equal results), that no module-level cache symbol remains,
that two calls never share storage, and that eight streams retain less than
2 MiB after their forwards return.

### QQQ small-batch reduce scratch

The first per-call reduce buffer rounded the batch up to the 16-row tensor-core
tile pitch.  `global_reduce` already predicates every `C` load and store with
`8 * (i / 2) + row < prob_m`, so rows above the live batch are never read or
written.  Rounding `M` up to 16 therefore allocated up to 15 unused rows of
INT32 scratch per call: on a 4096 x 14336 layer, one-row decode allocated 0.88
MiB (16 rows) instead of 56 KiB (one row).

```mermaid
flowchart LR
    subgraph OLD["Old: round C rows to the 16-row tile pitch"]
        M1["M = 1 decode"] --> R1["16 rows of C<br/>0.88 MiB at N = 14336"]
        M17["M = 17 decode"] --> R17["32 rows of C<br/>1.75 MiB at N = 14336"]
        R1 --> K1["global_reduce"]
        R17 --> K1
        K1 -.->|"rows 1..15 or 17..31<br/>never touched"| W["unused rows still allocated"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["New: allocate exactly the live batch rows"]
        M1["M = 1 decode"] --> R1["1 row of C<br/>56 KiB at N = 14336"]
        M17["M = 17 decode"] --> R17["17 rows of C<br/>0.93 MiB at N = 14336"]
        R1 --> K1["qqq_gemm global_reduce<br/>same row predicate"]
        R17 --> K1
        K1 --> W["C = M x N int32 for M <= 64"]
    end
```

| Mechanism | Before | After |
| --- | --- | --- |
| C rows for `M <= 64` | `16 * ceil(M / 16)` | `M` |
| `M = 1`, `N = 14336` | 16 x 14336 INT32 = 0.88 MiB | 1 x 14336 INT32 = 56 KiB |
| `M = 17`, `N = 14336` | 32 x 14336 INT32 = 1.75 MiB | 17 x 14336 INT32 = 0.93 MiB |
| C rows for `M > 64` | `64 * min(max_par, M // 64)` | unchanged |
| Native validator | required rounded rows | required live rows |
| Kernel access | predicated `global_reduce` | unchanged; same predicate |

Measured with `scripts/bench_qqq_gemm_native_scratch.py` on an idle RTX 4090
(GPU 3, SM89, torch 2.15.0+cu132), a 4096 x 14336 grouped g128 BF16 layer, and
`--rounds 6 --iters 20`.  The baseline arm emulates the old row rounding; the
candidate arm uses the shipped bound.  Both arms run in one process with
alternating order through `scripts/bench_ab.py`.  Peak is the
`torch.cuda.max_memory_allocated` delta around one forward; latency is the
round median.  The measured noise floor was 3.0-4.0%, and every row was
bitwise equal across arms.

| M | C rows before -> after | Peak before (MiB) | Peak after (MiB) | Saved (MiB) | Median before (ms) | Median after (ms) | Verdict |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 16 -> 1 | 0.920 | 0.100 | 0.820 | 0.0524 | 0.0522 | within noise |
| 4 | 16 -> 4 | 1.014 | 0.358 | 0.656 | 0.0537 | 0.0537 | within noise |
| 16 | 16 -> 16 | 1.389 | 1.389 | 0.000 | 0.0534 | 0.0538 | within noise |
| 512 | 512 -> 512 | 44.016 | 44.016 | 0.000 | 0.2009 | 0.2007 | within noise |
| 2048 | 1024 -> 1024 | 120.021 | 120.021 | 0.000 | 0.6765 | 0.6751 | within noise |

The larger-batch rows keep their existing `C` row count, so their peak and
latency are unchanged within the noise floor.  `tests/test_qqq_kernel_memory_4387.py`
pins the exact row count and fresh per-call allocation,
`tests/kernels/test_qqq_gemm_shape_safety.py` pins the validator boundary, and
`tests/kernels/test_qqq_native_bf16.py` compares minimal `C` with the portable
oracle and with a full-capacity `C` bitwise.

## QQQ split-K lock array

`qqq_gemm` also uses its `workspace` argument as a split-K barrier: each CTA
increments a per-tile counter and resets it in `barrier_release`.  One array per
`QQQLinear` therefore let two streams serving the same module increment and
reset each other's counters and deadlock the device
([#4665](https://github.com/ModelCloud/GPTQModel/issues/4665)); the per-call
reduce scratch above did not cover this second writable buffer.

`QQQLinear._split_k_locks(device)` now allocates a zeroed
`ceil(out_features / 64) * max_par` INT32 array for each forward.  The
per-module `workspace` buffer is kept only so existing checkpoints keep
loading; it is no longer passed to the kernel.  EXL3's `exl3_gemm` takes the
same approach.

| Before | After |
| --- | --- |
| One lock array per `QQQLinear` | One zeroed array per call |
| Two streams on one module corrupt each other's counters (deadlock) | Streams cannot alias |
| Reused for every stream on every device | Allocated on the call's device |

## AllSpark CUDA scratch

`AllSparkLinear.forward` and `AllSparkAwqLinear.forward` reach one native
`allspark_w8a16_gemm` call.  Two per-call workspaces are allocated there: the
split-K partial buffer used by the fused MMA kernel, and the dequantized RHS
used by the unbiased cuBLAS fallback for large batches.  The cuBLAS fallback
previously allocated the whole `K * N * 2` byte RHS (86 MiB for a 4096 x 11008
FP16 layer), and the split-K selector asked for a partial buffer even when the
tile grid already covered five waves of SMs.

```mermaid
flowchart LR
    subgraph OLD["Old: full-RHS dequant and wave-blind split-K sizing"]
        X1["A: M x K"] --> K1["allspark_w8a16_gemm"]
        K1 --> C1{"M > cuBLAS threshold?"}
        C1 -- Yes --> R1["dequantize full RHS: K x N x 2 bytes<br/>86 MiB at 4096 x 11008"]
        R1 --> G1["one cuBLAS GEMM"]
        C1 -- No --> S1["split-K selector: n_slice >= 1"]
        S1 --> W1["fused C_tmp = padded M x N x 4 bytes<br/>43 MiB at M=1024"]
        W1 --> M1["MMA launch"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["New: bounded column tiles and grid-aware split-K"]
        X2["A: M x K"] --> K2["allspark_w8a16_gemm"]
        K2 --> C2{"M > cuBLAS threshold?"}
        C2 -- Yes --> T2["tile_cols from max_scratch_bytes<br/>default 32 MiB, rounded to 32 columns"]
        T2 --> R2["dequantize one tile: K x tile_cols x 2"]
        R2 --> G2["cuBLAS GEMM into C columns col0..col0+cols"]
        G2 -->|"next tile"| R2
        C2 -- No --> S2{"tiles >= 5 x SM?"}
        S2 -- Yes --> M2["k_slice = K, grid_z = 1<br/>workspace = 0 bytes"]
        S2 -- No --> W2["split-K C_tmp only when grid_z > 1"]
        W2 --> M2
    end
```

| Mechanism | Before | After |
| --- | --- | --- |
| cuBLAS RHS scratch, 4096 x 11008 FP16 | full `K * N * 2` = 86 MiB | 32 MiB budget tile = 28.8 MiB (3 x 3680 columns) |
| cuBLAS GEMM calls | one | one per output-column tile |
| Split-K at M=1024, 4096 x 11008 (SM89/SM120) | split-K selected, padded `M x N` FP32 `C_tmp` = 43 MiB | `grid_z=1`, 0 bytes |
| Split-K at M<=64 | unchanged | unchanged |
| Persistent storage | none; one `torch::empty` workspace per call | same; freed with the call |
| Public API | `allspark_gemm(...)` | optional `max_scratch_bytes` (default 32 MiB) |

`allspark_cublas_tile_cols` splits `N` into balanced multiples of the 32-column
dequant block that fit `max_scratch_bytes`; `allspark_cublas_workspace_bytes`
calls the same function, so the `torch::empty` size and the per-tile launches
cannot diverge.  `restore_N32_K16_dequantize_rhs_w8a16` now takes the tile's
starting column block, block count and row stride, so one kernel fills each
slice.  Output columns are independent, so the tile order does not change the
per-column arithmetic; for BF16, the cuBLAS call temporarily sets
`CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION` and restores the previous
math mode after the tiles, keeping FP32 accumulation identical to the
single-call path.  A caller can restore the single-call path with
`max_scratch_bytes=1 << 40`.  The forward dtype contract is unchanged: the
output keeps the activation dtype, the packed weights and scales are never
rewritten, and no dequantized weight survives the call.

Measured with `scripts/bench_allspark_native_scratch.py` on a shared host whose
selected GPUs were idle during each run: RTX 4090 (SM89, CUDA index 3) and RTX
5090 (SM120, CUDA index 4), torch 2.15.0+cu132, FP16, median of eight
CUDA-event batches.  The harness pinned each child process to the parent GPU's
UUID and gave the baseline tree a private JIT build root so a shared extension
cache could not mix architectures.

| GPU | K x N | M | Group | Scratch before (MiB) | Scratch after (MiB) | Before (ms) | After (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 4090 | 4096 x 11008 | 1024 | -1 | 43.0 | 0.0 | 0.423 | 0.400 |
| RTX 4090 | 4096 x 11008 | 2048 | -1 | 0.0 | 0.0 | 0.739 | 0.752 |
| RTX 4090 | 4096 x 11008 | 16385 | -1 | 86.0 | 28.8 | 9.013 | 8.271 |
| RTX 4090 | 4096 x 4096 | 16385 | -1 | 32.0 | 32.0 | 3.101 | 2.991 |
| RTX 4090 | 4096 x 11008 | 2048 | 128 | 0.0 | 0.0 | 0.914 | 0.912 |
| RTX 5090 | 4096 x 11008 | 1024 | -1 | 43.0 | 0.0 | 0.437 | 0.436 |
| RTX 5090 | 4096 x 11008 | 2048 | -1 | 86.0 | 28.8 | 0.935 | 0.945 |
| RTX 5090 | 4096 x 11008 | 16385 | -1 | 86.0 | 28.8 | 7.279 | 7.359 |
| RTX 5090 | 4096 x 4096 | 16385 | -1 | 32.0 | 32.0 | 2.737 | 2.748 |
| RTX 5090 | 4096 x 11008 | 2048 | 128 | 86.0 | 28.8 | 0.975 | 0.970 |

The RTX 4090 cuBLAS path only runs above M=16384 (its Ada threshold), where
the tiled kernel is also faster because the smaller RHS stays closer to L2.
On RTX 5090 the default matrix is within the 3% noise floor; cuBLAS chooses a
different internal kernel for narrower N, so some non-default shapes (for
example K=8192/N=4096 or K=14336/N=4096) measure up to 7% slower at
M=2048..12000.  The `max_scratch_bytes` argument restores the full-RHS path
when a caller prefers that trade-off.  The regression is
`tests/test_allspark_scratch_memory.py`; on `origin/main` its two memory nodes
fail at 86.0 MiB and 43.0 MiB, while the bounded build reports 28.8 MiB and
0.0 MiB.

## AllSpark HIP scratch

`AllSparkLinear.forward` and `AllSparkAwqLinear.forward` reach
`allspark_hip_gemm` on AMD RDNA4 (`gfx1200`/`gfx1201`).  Small batches and
narrow outputs run the native fused WMMA kernel.  Large prefills
(`M > 256`, `N > 8192`) fall back to rocBLAS, which previously unpacked the
whole `K x N` weight into a dense activation-dtype tensor before one GEMM.
For a 4096 x 11008 FP16 layer that was 86 MiB of transient weight scratch,
plus a fixed ~80 MiB ROCm BLAS workspace.  A bias stored wider than the
activation dtype also widened both operands to FP32 for the GEMM, reaching
347-1462 MiB of scratch on the same shapes.

```mermaid
flowchart LR
    subgraph OLD["Old: full-RHS unpack and FP32 wide-bias product"]
        X1["A: M x K"] --> G1["allspark_hip_gemm"]
        G1 --> C1{"M > 256 and N > 8192?"}
        C1 -- No --> K1["native allspark_w8a16_gemm"]
        C1 -- Yes --> R1["allspark_hip_unpack full RHS<br/>K x N activation dtype<br/>86 MiB at 4096 x 11008 FP16"]
        R1 --> B1{"bias dtype differs from A?"}
        B1 -- No --> M1["torch.matmul or torch.addmm"]
        B1 -- Yes --> F1["cast A and RHS to FP32<br/>347-1462 MiB scratch"]
        F1 --> F2["FP32 matmul + FP32 bias, cast to A dtype"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["New: bounded output-column tiles and native wide-bias epilogue"]
        X2["A: M x K"] --> G2["allspark_hip_gemm"]
        G2 --> V2{"valid budget, N and activation?"}
        V2 -- No --> E2["TypeError / ValueError<br/>reject invalid arguments"]
        V2 -- Yes --> C2{"M > 256 and N > 8192?"}
        C2 -- No --> K2["native allspark_w8a16_gemm"]
        C2 -- Yes --> W2{"bias dtype differs from A?"}
        W2 -- Yes --> K2
        W2 -- No --> P2["_fallback_tile_widths<br/>minimum-count DP within max_scratch_bytes<br/>default 48 MiB"]
        P2 --> T2["allspark_hip_unpack with n_start, n_cols<br/>tile: K x cols activation dtype"]
        T2 --> M2["torch.mm or torch.addmm into out columns"]
        M2 --> D2{"more tiles?"}
        D2 -- Yes --> T2
        D2 -- No --> Y2["out: M x N activation dtype"]
    end
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class E2 failure
```

| Mechanism | Before | After |
| --- | --- | --- |
| Fallback dense weight | full `K * N * 2` = 86 MiB at 4096 x 11008 FP16 | one tile at a time, capped by `max_scratch_bytes` (default 48 MiB; 43 MiB at 4096 x 11008 FP16) |
| GEMM calls | one `matmul`/`addmm` over all columns | one `mm`/`addmm` per output-column tile |
| Bias wider than activation | `a.float()`, `w.float()`, FP32 matmul and FP32 add (347-1462 MiB scratch) | routed to the native fused MMA epilogue; no dense FP32 weight copy |
| Unpack native API | `allspark_hip_unpack(..., group_size)` unpacked all `N` columns | optional `n_start`, `n_cols` unpack a 32-column-aligned slice; existing 5/6-argument callers still unpack all columns |
| Persistent storage | none; full RHS freed after the call | none; one bounded tile freed each iteration, no dense cache |
| Public API | `allspark_hip_gemm(...)` | optional `max_scratch_bytes` (default 48 MiB); `1 << 40` restores the single full-RHS tile |

`allspark_hip_gemm` rejects a non-positive or non-multiple-of-16 `N`, a
non-positive budget, and non-integer budgets before dispatch.  The tile plan
is a minimum-count decomposition of `N` over rocBLAS-friendly widths
(5504-column tiles for small and large batches, 3712-column tiles for mid
batches), with any 16-column remainder placed last so every other tile starts
at a multiple of 32.  The plan is cached only as a small tuple of integers.
`cutlass_unpack_kernel` now takes a pair range and destination column range
and writes a `K x n_cols` tile with stride `n_cols`; its `cutlass_` prefix and
existing full-unpack behavior are unchanged.  `torch.mm`/`torch.addmm` writes
directly into the output's column slice, so the tile stays alive only for one
iteration.  A bias in the activation dtype still uses `torch.addmm`, which
adds the bias inside the FP32 GEMM epilogue before the single output cast; a
wide FP32 bias takes the native fused epilogue instead.

Measured with `scripts/bench_allspark_hip_native_scratch.py` on an idle
selected GPU on a shared host: AMD Radeon AI PRO R9700 (RDNA4, `gfx1201`),
ROCm 7.16, torch 2.16.0.dev20261119+rocm10.1, FP16, K=4096, N=11008, median
of three independent baseline/candidate process pairs, each the median of
eight synchronized HIP-event batches of four calls.  Peak scratch is
`torch.cuda.max_memory_allocated` minus the returned output.  ROCm `torch.mm`
allocates a fixed ~80 MiB BLAS workspace independent of tile width, so the
bounded rows include that workspace; the dequantized tile itself is at most
43 MiB for the default budget at K=4096.

| M | Bias | Scratch before (MiB) | Scratch after (MiB) | Before (ms) | After (ms) | Verdict |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 257 | none | 166.00 | 124.00 | 0.507 | 0.466 | bounded tile; faster |
| 257 | fp16 | 166.00 | 124.00 | 0.470 | 0.489 | bounded tile; ~4% slower |
| 257 | fp32 | 347.41 | 0.00 | 2.608 | 0.484 | native epilogue; 5.4x faster |
| 1025 | none | 166.48 | 124.48 | 1.217 | 1.117 | bounded tile; faster |
| 1025 | fp16 | 166.48 | 124.48 | 1.214 | 1.144 | bounded tile; faster |
| 1025 | fp32 | 376.49 | 0.48 | 6.283 | 1.444 | native epilogue; 4.3x faster |
| 4096 | none | 166.00 | 124.00 | 3.218 | 3.238 | bounded tile; ~1% slower |
| 4096 | fp16 | 166.00 | 124.00 | 3.225 | 3.304 | bounded tile; ~2% slower |
| 4096 | fp32 | 488.00 | 0.00 | 26.283 | 6.604 | native epilogue; 4.0x faster |
| 16385 | none | 166.00 | 124.00 | 12.560 | 12.816 | bounded tile; ~2% slower |
| 16385 | fp16 | 166.00 | 124.00 | 12.545 | 13.714 | bounded tile; ~9% slower |
| 16385 | fp32 | 1462.08 | 0.00 | 80.612 | 32.120 | native epilogue; 2.5x faster |

The two-tile no-bias and activation-dtype-bias paths reread `A` and issue two
rocBLAS calls, which explains the small-batch and `M=16385` fp16-bias
regressions above; the wide FP32 bias path is both much smaller and much
faster because it avoids casting the activation and weight to FP32.  The
`max_scratch_bytes=1 << 40` option restores the single full-RHS GEMM for
callers that prefer the old latency profile.  The 80 MiB ROCm workspace is
fixed by rocBLAS and does not shrink with narrower tiles.  The default
48 MiB budget is the measured trade-off that keeps the 4096 x 11008 tile at
43 MiB while allowing rocBLAS-friendly widths.  The regression is
`tests/test_allspark_hip_scratch_memory.py`; on `origin/main` its two memory
checks fail at 166.5 MiB (fallback) and 376.5 MiB (wide bias), while the
bounded build reports 124.5 MiB and 0.5 MiB.  Hardware coverage here is
`gfx1201` only; `gfx1200` is compiled but was not run, and CUDA AllSpark is
covered separately by the CUDA section above.

## EXL3 kernel scratch

`LinearEXL3.forward` reaches three writable buffers, and all three are consumed
by exactly one call: the split-K lock array of the tensor-core GEMM (`bc.run` ->
`exl3_gemm`, taken when `M <= 32`), the cuBLAS workspace of `hgemm` (taken when
`M > 32`), and the Hadamard-rotated input (`A_had`/`xh`) of the `bsz == 1`
decode path.  All three used to be process-wide state, so two streams could run
two kernels into the same memory.

```mermaid
flowchart LR
    subgraph OLD["Old: writable scratch shared per device or per shape"]
        L1["LinearEXL3 on stream s1"] -->|"bc.run"| K1["exl3_gemm"]
        L2["LinearEXL3 on stream s2"] -->|"bc.run"| K1
        K1 --> LK["DevCtx::get_locks(device)<br/>int[MAX_TILES_C], 4 MiB<br/>one array per device"]
        H1["hgemm on s1"] --> WS["DevCtx::get_ws(device)<br/>4 MiB, one buffer per device"]
        H2["hgemm on s2"] --> WS
        X1["bsz == 1 module A"] --> XH["g_tensor_cache<br/>device, shape (1, in_features), dtype"]
        X2["bsz == 1 module B"] --> XH
    end
```

```mermaid
flowchart LR
    subgraph NEW["New: one allocation per kernel call"]
        L1["LinearEXL3 on stream s1"] -->|"bc.run"| A1["at::zeros<br/>tiles_m x (size_n / 16) int32"]
        L2["LinearEXL3 on stream s2"] -->|"bc.run"| A2["independent at::zeros"]
        A1 --> K1["exl3_gemm on s1"]
        A2 --> K2["exl3_gemm on s2"]
        H1["hgemm on s1"] --> W1["at::empty 4 MiB<br/>cublasSetWorkspace"]
        H2["hgemm on s2"] --> W2["independent at::empty"]
        B1["bc_linear_exl3_run"] --> X1["at::empty_like(x)"]
        K1 -->|"launch enqueued"| FREE1["block returned to the<br/>caching allocator"]
        W1 -->|"launch enqueued"| FREE1
    end
```

| Scratch | Before | After |
| --- | --- | --- |
| Split-K lock array | `DevCtx::get_locks(device)` returned one `cudaMalloc`ed `MAX_TILES_C` array per device (`exl3_devctx.cu:65`), shared by every stream | `exl3_gemm` allocates zeroed `tiles_m * (size_n / 16)` INT32 for the call (`exl3_gemm.cu`) |
| hgemm workspace | `DevCtx::get_ws(device)` returned one 4 MiB `cudaMalloc` per device and `hgemm` installed it on the caller's handle (`hgemm.cu:56`, `exl3_devctx.cu:52`) | `hgemm` allocates 4 MiB per call, installs it on the per-thread cuBLAS handle, and restores the handle's default workspace before the allocation is released (`hgemm.cu`) |
| bsz == 1 Hadamard input | `g_tensor_cache.get(device, (1, in_features), dtype)` shared one buffer by every module of that width (`exl3.py:80`, `linear.cpp:30`) | `bc_linear_exl3_run` allocates `at::empty_like(x)` for every batch size (`linear.cpp`) |

The split-K lock array is a barrier, not a cache: the kernel increments and
resets those counters while it runs and leaves them zeroed, and
`barrier_acquire`/`barrier_release` spin on the values.  Two co-resident
launches that share the array therefore either read a stage they never reached
(wrong output) or wait for a release that already happened (deadlock).  A
zeroed per-call allocation gives each launch its own counters, and the kernel's
own reset is no longer load-bearing.

The hgemm workspace is state on the cuBLAS handle while the GEMM runs on the
caller's stream.  ATen's cuBLAS handle is per thread, so a per-call workspace
is not observed by another thread, and setting the handle back to its default
before the tensor is released keeps a later Torch BLAS call on that thread from
inheriting a freed pointer.  `at::empty` is enough: cuBLAS does not read the
workspace's previous contents.

Every buffer is allocated and released on the stream that runs the kernel, so
the caching allocator only reuses a freed block for ordered work on that
stream.  Nothing is retained per device, per stream, or per module, so no
cleanup step is needed; `LinearEXL3.unload()` no longer has a shared buffer to
drop.

The grouped EXL3 routed-expert kernels also store their rounded down-projection
rows in BF16 rather than FP32 (`ypair` in decode, `yslot` in prefill).  The
reference projection rounds those rows to BF16 before the routed sum, so the
BF16 staging tensor carries the same values in half the VRAM; the operator
probe still requests unrounded FP32 rows.

Measured on RTX 4090 (SM89) with torch 2.16.0.dev+cu130, two to four threads
each forwarding on its own stream, 2000 calls per thread, compared bitwise with
the serial output:

| Case (M, N, K) | Before | After |
| --- | --- | --- |
| 8, 512, 2048 (locks) | GPU deadlock, process killed; another run of the same case gave 0 mismatches | 0 mismatches, max rel err 0.000 |
| 4, 512, 2048 (locks) | 329-881 mismatches of 2000, max rel err 0.549; another run gave 0 | 0 mismatches, max rel err 0.000 |
| 1, 8192, 2048 (bsz-1 `xh`) | 1-25 mismatches of 2000, max rel err 1.204 | 0 mismatches, max rel err 0.000 |
| 256, 512, 2048 (hgemm) | 387-788 mismatches of 2000, max rel err 1.683 | 0 mismatches, max rel err 0.000 |

The lock-array failure is nondeterministic: whether two launches overlap
depends on whether the first one has already filled the SMs, so the same case
can deadlock, corrupt a few outputs, or pass.

Single-stream runs were bitwise identical to the serial reference in both
builds.

### EXL3 prefill row tiles and reconstruct release

`LinearEXL3.forward` reaches two prefill paths.  The native `bc.run` path
(Q4NX on CUDA, or an explicit `reconstruct=False`) used to allocate one
rotated input `[rows, K]` FP16 and one FP32 accumulation buffer `[rows, N]`
for the whole batch.  The reconstruct path (`torch_mode`) allocated the full
`[K, N]` FP16 weight and `[rows, K]` rotated input, then kept both alive while
casting the `[rows, N]` FP32 result to the output dtype.

```mermaid
flowchart LR
    subgraph OLD["Before: whole-batch native scratch"]
        X0["x: M x K"] --> XH0["xh: M x K fp16"]
        X0 --> ACC0["accum: M x N fp32"]
        XH0 --> K0["exl3_gemm"]
        ACC0 --> K0
        K0 --> Y0["y: M x N"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: row-tiled native scratch"]
        X1["x: M x K"] --> T1["row tiles 64..1024 rows"]
        T1 --> XH1["xh: tile x K fp16"]
        T1 --> ACC1["accum: tile x N fp32"]
        XH1 --> K1["exl3_gemm"]
        ACC1 --> K1
        K1 --> Y1["y row slice"]
    end
```

`bc_linear_exl3_run_configured` now splits CUDA rows above the tile budget
into balanced tiles.  The tile size caps the FP32 accumulation buffer at
16 MiB, clamped to 64-1024 rows and rounded down to the 16-row kernel
granularity; one rotated input and one accumulation buffer are reused across
the tiles.  The output stays the caller's full `y` tensor.  The Ampere Q4NX
expanded-weight branch (4-24 Mi elements, which reconstructs one full weight
per call) keeps the single full-batch call so it does not reconstruct the
weight once per tile.  The ROCm path is unchanged.

In the reconstruct path, `w` and `xh` are dropped immediately after
`hgemm` and before the output Hadamard, bias and dtype cast:

```mermaid
flowchart LR
    subgraph OLD2["Before: weight and xh alive through cast"]
        X2["x"] --> XH2["xh fp16"]
        W2["w fp16"] --> G2["hgemm"]
        XH2 --> G2
        G2 --> Y2["y fp32"]
        Y2 --> H2["had_r_128 + bias"]
        H2 --> O2["to result dtype"]
        W2 -.-> O2
        XH2 -.-> O2
    end
```

```mermaid
flowchart LR
    subgraph NEW2["After: scratch released before cast"]
        X3["x"] --> XH3["xh fp16"]
        W3["w fp16"] --> G3["hgemm"]
        XH3 --> G3
        G3 --> Y3["y fp32"]
        G3 --> R3["release w and xh"]
        Y3 --> H3["had_r_128 + bias"]
        H3 --> O3["to result dtype"]
    end
```

Measured with [`scripts/bench_exl3_scratch.py`](../scripts/bench_exl3_scratch.py)
on synthetic 4096x4096 projections (`torch 2.15.0+cu132`, median of five rounds
of five calls, `torch.cuda.max_memory_allocated` delta including the required
output tensor):

| Device / path | Rows | Before peak | After peak | Before median | After median |
| --- | --- | --- | --- | --- | --- |
| RTX 4090 Q4NX native | 2048 | 64.0 MiB | 40.0 MiB | 1.134 ms | 1.121 ms |
| RTX 4090 Q4NX native | 4096 | 128.0 MiB | 56.0 MiB | 2.305 ms | 2.264 ms |
| RTX 4090 reconstruct | 2048 | 96.0 MiB | 84.0 MiB | 0.622 ms | 0.615 ms |
| RTX 4090 reconstruct | 4096 | 160.0 MiB | 132.0 MiB | 0.998 ms | 0.982 ms |
| RTX 5090 Q4NX native | 2048 | 64.0 MiB | 40.0 MiB | 1.402 ms | 1.410 ms |
| RTX 5090 Q4NX native | 4096 | 128.0 MiB | 56.0 MiB | 2.822 ms | 2.822 ms |
| RTX 5090 reconstruct | 2048 | 96.0 MiB | 84.0 MiB | 0.521 ms | 0.520 ms |
| RTX 5090 reconstruct | 4096 | 160.0 MiB | 132.0 MiB | 0.958 ms | 0.959 ms |

Rows 512 and below are unchanged because they stay under the native tile
budget: 16.0 MiB Q4NX and 48.0 MiB reconstruct on both devices, with 0.287 /
0.155 ms (RTX 4090) and 0.358 / 0.158 ms (RTX 5090).

Outputs stayed bitwise identical to the pre-change tree across 36 cases
spanning Q4NX and 3.0 bpw projections, `K x N` in `(2048, 8192)`,
`(8192, 2048)` and `(4096, 4096)`, rows 16 through 2049, FP16/FP32 output
and `include_bias=False`.  The regression is
[`tests/kernels/test_exl3_row_tile_memory.py`](../tests/kernels/test_exl3_row_tile_memory.py).

### EXL3 guarded prefill row tiles

The folded FP16/BF16 input-range guard (#5942) writes the final-dtype result
and keeps its FP32 accumulation buffer. Before this change,
`bc_linear_exl3_run_guarded` allocated one rotated input `[rows, K]`, one FP32
accumulation buffer `[rows, N]` and one per-row bound `[rows]` for the whole
batch, even when `bc_linear_exl3_run_configured` already tiled the unguarded
path. A guarded Q4NX prefill at `rows=2048`, `K=N=4096` therefore peaked at
64 MiB; at 4096 rows it peaked at 128 MiB.

`bc_linear_exl3_run_guarded` now reuses the unguarded CUDA row-tile budget.
When `rows` exceeds the 16 MiB accumulation cap and is at least 128, it
computes a 64-1024 row tile budget rounded down to the kernel's 16-row
granularity and balances that budget across the batch. The call allocates one
rotated-input buffer, one FP32 accumulation buffer and one `row_amax` buffer
sized to the balanced tile; each tile uses a contiguous slice of them and
writes its final-dtype result into its slice of `y`. The per-tile
`Exl3Guard` copies `mode`, `bound` and the validated bias pointer, then
replaces `out` and `row_amax` with the tile slices. Rows below the budget or
threshold stay on the single-call path; the ROCm build keeps its existing
path. Every row is independent, so the output is bitwise identical to
splitting the batch into separate calls.

```mermaid
flowchart LR
    subgraph OLD_G["Before: whole-batch guarded scratch"]
        XG0["x: M x K"] --> XHG0["xh: M x K fp16"]
        XG0 --> ACCG0["accum: M x N fp32"]
        XG0 --> AMG0["row_amax: M fp64"]
        XHG0 --> KG0["exl3_gemm + folded guard"]
        ACCG0 --> KG0
        AMG0 --> KG0
        KG0 --> YG0["y: M x N fp16 or bf16"]
    end
```

```mermaid
flowchart LR
    subgraph NEW_G["After: guarded row tiles"]
        XG1["x: M x K"] --> TG1["row tiles 64..1024 rows"]
        TG1 --> XHG1["xh: tile x K fp16"]
        TG1 --> ACCG1["accum: tile x N fp32"]
        TG1 --> AMG1["row_amax: tile fp64"]
        XHG1 --> KG1["exl3_gemm + folded guard"]
        ACCG1 --> KG1
        AMG1 --> KG1
        KG1 --> YG1["y row slice"]
    end
```

Measured with [`scripts/bench_exl3_scratch.py`](../scripts/bench_exl3_scratch.py)
on synthetic 4096x4096 Q4NX projections with
`KernelConfig(exl3_fused_gemm=True)` on an RTX 4090 (SM89, shared host),
`torch 2.15.0+cu132`, median of five rounds of five calls,
`torch.cuda.max_memory_allocated` delta including the required output tensor:

| Path | Rows | Before peak | After peak | Before median | After median |
| --- | ---: | ---: | ---: | ---: | ---: |
| Guarded Q4NX | 1 | 0.0 MiB | 0.0 MiB | 0.036 ms | 0.036 ms |
| Guarded Q4NX | 32 | 1.0 MiB | 1.0 MiB | 0.037 ms | 0.038 ms |
| Guarded Q4NX | 2048 | 64.0 MiB | 40.0 MiB | 1.119 ms | 1.117 ms |
| Guarded Q4NX | 4096 | 128.0 MiB | 56.0 MiB | 2.230 ms | 2.242 ms |

Rows 1 and 32 stay on the single-call path and are unchanged. The unguarded
Q4NX and reconstruct paths were not changed by this work. Three alternating
base/candidate runs put both tiled shapes inside the `scripts/bench_ab.py`
3.0% A/A noise floor measured on this shared host.

[`tests/kernels/test_exl3_row_tile_memory.py`](../tests/kernels/test_exl3_row_tile_memory.py)
adds `test_native_guarded_q4nx_row_tiles_bound_prefill_scratch`, which asserts
the 48 MiB peak bound, bitwise parity against 1024-row slice calls, and CUDA
Graph capture/replay with changed input for FP16 and BF16, with and without
bias. On the pre-change tree the same cases fail at 64.0 MiB.

### EXL3 grouped routed-expert prefill chunks

`exl3_moe_grouped` sorts routed `(token, expert)` pairs by expert and packs
them into groups of at most 64 slots. Its prefill path previously allocated
three rotated activation planes for every routed pair: `xg` and `xu` of shape
`[P, H]` FP16 and `xr` of shape `[P, I]` FP16. It also kept a full `[P, H]`
BF16 `yslot` for the down outputs, and the operator probe allocated a second
full `[P, H]` FP32 staging tensor before `index_copy_` into `y_probe`.

`grouped_impl` now launches rotate, gate/up and down over wave-aligned expert
group chunks. The chunk size is aligned to the least common multiple of the
SM-wave steps of the gate/up and down grids, so the total wave count matches
the unchunked launch; the target is roughly three chunks. `xg`, `xu` and `xr`
are sized for one chunk plus one carried group and reused across chunks. When
a chunk boundary falls inside an expert's adjacent group pair,
`prefill_chunk_end` includes the odd partner in the chunk so the down
projection pairing is bit-identical to the unchunked launch; the partner's
own chunk skips its down pair through the global group parity. The full BF16
`yslot` stays because the final combine adds each token's slots in route
order. The probe path writes its unrounded FP32 down rows directly into the
caller's `y_probe`, removing the second full-size staging tensor and
`index_copy_`.

```mermaid
flowchart TD
    subgraph OLD_M["Before: full routed-pair scratch"]
        P0["T tokens x topk routes"] --> G0["expert groups of at most 64 slots"]
        G0 --> X0["xg, xu: P x H fp16<br/>xr: P x I fp16"]
        X0 --> W130["rotate and gate/up"]
        W130 --> W20["down projection"]
        W20 --> Y0["yslot: P x H bf16"]
        Y0 --> C0["combine slots in route order"]
        G0 -.-> PR0["probe yslot: P x H fp32<br/>then index_copy_ into y_probe"]
    end
```

```mermaid
flowchart TD
    subgraph NEW_M["After: wave-aligned group chunks"]
        P1["T tokens x topk routes"] --> G1["expert groups of at most 64 slots"]
        G1 --> CH1["chunks aligned to w13 and w2 SM waves"]
        CH1 --> X1["xg, xu: chunk slots x H fp16<br/>xr: chunk slots x I fp16"]
        X1 --> W131["rotate and gate/up per chunk"]
        W131 --> W21["down projection per chunk"]
        W21 --> Y1["yslot: P x H bf16"]
        Y1 --> C1["combine slots in route order"]
        W21 -->|"probe"| YP1["y_probe: P x H fp32 written directly"]
    end
```

Measured with the same script and host, for 2.0 bpw `mul1` grouped experts
with `E=8`, `topk=8`, `H=I=4096`:

| Path | Tokens | Before peak | After peak | Before median | After median |
| --- | ---: | ---: | ---: | ---: | ---: |
| Grouped EXL3 | 8 | 53.2 MiB | 53.2 MiB | 0.408 ms | 0.408 ms |
| Grouped EXL3 | 2048 | 560.9 MiB | 310.4 MiB | 9.907 ms | 9.301 ms |

Small-token decode stays on the unchanged decode path and keeps its peak.
The prefill chunking also measured faster than the unchunked launch at the
2048-token shape, beyond the 3.0% A/A noise floor; the decode latency stayed
within noise.

[`tests/test_exl3_moe_grouped.py`](../tests/test_exl3_moe_grouped.py) adds
`test_grouped_prefill_bounds_rotated_scratch`, which asserts a 200 MiB peak
bound at `H=I=2048`, `T=2048`, `topk=8`, deterministic output, bitwise parity
with a 128-token slice, and CUDA Graph capture/replay with changed input. On
the pre-change tree the same test fails at 280.9 MiB.

## MDBF forward scratch

`MDBFLinear.forward` and `MDBFTritonLinear.forward` keep only the packed sign
masks and FP16 envelopes resident. Each forward decodes local factors and
accumulates the projection in FP32 before rounding once to the activation
dtype. The pre-change paths duplicated both the factor-decode sign masks and
the FP32 output-sized products.

The Torch reference called `decode_factor` for both factors at once. Each call
materialized a full `[rows, rank]` uint8 sign mask, its float copy, a second
FP32 broadcast result, and the signed amplitude, while the forward also held a
full FP32 activation, a full FP32 output, an out-of-place per-path
`torch.addmm`, and an out-of-place bias add.

```mermaid
flowchart TD
    subgraph OLD["Before: MDBFLinear.forward"]
        X0["x"] --> ROWS0["rows = x.float()"]
        ROWS0 --> OUT0["FP32 output"]
        ROWS0 --> LEFT0["decode_factor u"]
        ROWS0 --> RIGHT0["decode_factor v"]
        RIGHT0 --> PROJ0["rows @ right"]
        LEFT0 --> ADD0["torch.addmm out-of-place"]
        PROJ0 --> ADD0
        OUT0 --> ADD0
        ADD0 --> BIAS0["output + bias out-of-place"]
        BIAS0 --> CAST0["cast to x.dtype"]
    end
```

`_decode_factor` now computes the amplitude once in its final buffer and
unpacks sign bits in bounded row chunks (at most 16 MiB of sign scratch and
1024 rows). The forward decodes the right factor, projects, releases it,
decodes the left factor, and accumulates with `output.addmm_`; the bias is
added in place. The result is bitwise identical to the pre-change Torch path.

```mermaid
flowchart TD
    subgraph NEW["After: MDBFLinear.forward"]
        X1["x"] --> ROWS1["rows = x.float()"]
        ROWS1 --> OUT1["FP32 output"]
        ROWS1 --> RIGHT1["_decode_factor v"]
        RIGHT1 --> PROJ1["rows @ right"]
        PROJ1 --> RELEASE1["release right"]
        ROWS1 --> LEFT1["_decode_factor u"]
        LEFT1 --> ADD1["output.addmm_ in place"]
        PROJ1 --> ADD1
        OUT1 --> ADD1
        ADD1 --> BIAS1["output.add_ bias"]
        BIAS1 --> CAST1["cast to x.dtype"]
        SIGN1["bounded row chunks"] -.-> RIGHT1
        SIGN1 -.-> LEFT1
    end
```

The Triton FP16 path previously called `torch.mm` for each factor product,
allocating a full FP32 `[M, N]` product beside the full FP32 output and adding
it with `add_`. It now uses `torch.addmm(..., out=output, out_dtype=torch.float32)`
for the three reconstruction terms and `out=projected` for the second
projection term, so no full-sized product tensor is materialized. The omitted
`low x low` term and FP32 accumulation order are unchanged.

```mermaid
flowchart LR
    subgraph OLD2["Before: Triton FP16 product"]
        A0["projected_hi / lo"] --> MM0["torch.mm full FP32 result"]
        B0["left pair"] --> MM0
        MM0 --> ADD0["output.add_"]
        OUT0["FP32 output"] --> ADD0
        ADD0 --> CAST0["cast to x.dtype"]
    end
```

```mermaid
flowchart LR
    subgraph NEW2["After: Triton in-place accumulation"]
        A1["projected_hi / lo"] --> ACC1["torch.addmm out=output"]
        B1["left pair"] --> ACC1
        OUT1["FP32 output"] --> ACC1
        ACC1 --> CAST1["cast to x.dtype"]
    end
```

Measured with [`scripts/bench_mdbf_scratch.py`](../scripts/bench_mdbf_scratch.py)
on synthetic `N = K = 4096`, target `1.5` BPW, one path, rank `3016`, bias,
FP16 activations, `torch 2.15.0+cu132`, median of ten calls, peak
`torch.cuda.max_memory_allocated` delta. The same script ran on base
`4de17d186` and this tree.

| Device | Backend | M | Peak before | Peak after | Saved | Median before | Median after |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 4090 | Torch | 1 | 200.31 MiB | 73.68 MiB | 126.63 MiB | 1.1806 ms | 0.7481 ms |
| RTX 4090 | Torch | 16 | 200.78 MiB | 74.32 MiB | 126.46 MiB | 1.2006 ms | 0.7096 ms |
| RTX 4090 | Torch | 512 | 216.28 MiB | 95.52 MiB | 120.76 MiB | 1.7007 ms | 1.2701 ms |
| RTX 4090 | Torch | 2048 | 264.28 MiB | 161.20 MiB | 103.08 MiB | 3.3202 ms | 2.9473 ms |
| RTX 4090 | Triton | 512 | 77.14 MiB | 69.14 MiB | 8.00 MiB | 0.6348 ms | 0.6061 ms |
| RTX 4090 | Triton | 2048 | 142.81 MiB | 114.47 MiB | 28.34 MiB | 2.0075 ms | 1.7290 ms |
| RTX 5090 | Torch | 1 | 200.31 MiB | 79.22 MiB | 121.09 MiB | 0.5712 ms | 0.4517 ms |
| RTX 5090 | Torch | 16 | 200.78 MiB | 79.86 MiB | 120.92 MiB | 0.6157 ms | 0.5188 ms |
| RTX 5090 | Torch | 512 | 216.28 MiB | 101.07 MiB | 115.21 MiB | 1.0244 ms | 0.9649 ms |
| RTX 5090 | Torch | 2048 | 264.28 MiB | 166.74 MiB | 97.54 MiB | 2.3063 ms | 2.2093 ms |
| RTX 5090 | Triton | 512 | 101.02 MiB | 93.02 MiB | 8.00 MiB | 0.6373 ms | 0.6215 ms |
| RTX 5090 | Triton | 2048 | 166.69 MiB | 134.69 MiB | 32.00 MiB | 1.8255 ms | 1.7735 ms |

At `M = 1` and `M = 16`, Triton FP16 peaks stay near `55` MiB on RTX 4090
(`55.28` / `55.68` MiB) and `79` MiB on RTX 5090 (`79.15` / `79.56` MiB)
because the FP32 output and decoded factors dominate. At `M = 2048`, Torch BF16 improves from
`264.28` to `161.20` MiB on RTX 4090 and to `166.74` MiB on RTX 5090; Torch
FP32 improves from `232.28` to `129.20` / `134.74` MiB. Triton BF16 and FP32
take the unchanged FP32 decode path and keep their previous peaks
(`142.81` / `110.81` MiB on RTX 4090 and `166.69` / `134.69` MiB on RTX 5090
at `M = 2048`).

An interleaved same-process A/B check with `scripts/bench_ab.py` (eight
rounds, alternating arm order, self-check noise floor `3.8%` on RTX 4090 and
`3.0%` on RTX 5090) found no regression: Torch FP16 improved by `1.12x` to
`1.77x` on RTX 4090 and `1.04x` to `1.26x` on RTX 5090, while Triton FP16 was
`1.16x` faster at `M = 2048` on RTX 4090, `1.06x` at `M = 512`, and within the
noise floor at every RTX 5090 shape and at decode batches. Triton BF16 and
FP32, whose code path is unchanged, stayed within the noise floor. Triton
FP16 independent FP64-oracle error remained under `0.20` of the `2e-3`
tolerance ratio at `M = 512` and `M = 2048`.

`tests/kernels/test_mdbf_forward_scratch.py` pins the bounded live-storage
peak on CPU and CUDA, bitwise Torch parity against the pre-change algorithm,
the bounded decode against `decode_factor`, Triton determinism, and the
pre-change failures at the intended memory assertions.

## GGUF CUDA plan scratch

`GGUFCudaKernel` builds a ggml graph per batch size.  The graph's input,
output, and intermediate tensors are scratch; `run_quantized_matmul_cuda_plan`
copies the activation in and the result out.  The old code allocated a ggml
backend buffer per plan, outside the Torch allocator.

```mermaid
flowchart TD
    subgraph OLD["Old"]
        P1["plan M=512<br/>own ggml buffer"] --> G1["ggml graph"]
        P2["plan M=2048<br/>own ggml buffer"] --> G2["ggml graph"]
        P3["plan M=300<br/>own ggml buffer"] --> G3["ggml graph"]
    end
```

```mermaid
flowchart TD
    subgraph NEW["New"]
        A["_GGMLCudaScratch<br/>one buffer per device<br/>grown to largest plan"]
        P1["plan M=512<br/>graph metadata only"] -->|"tensor_alloc offsets"| A
        P2["plan M=2048<br/>graph metadata only"] -->|"tensor_alloc offsets"| A
        P3["plan M=300<br/>graph metadata only"] -->|"tensor_alloc offsets"| A
        A --> C["ggml_backend_graph_compute"]
    end
```

`ggml_backend_tensor_alloc` only accepts unbound tensors, so a plan cannot be
moved to a larger arena.  `_GGMLCudaScratch.ensure` frees the old buffer and
increments `generation`; `GGUFCudaKernel.forward` compares the generation with
`_ggml_cuda_plan_generation` and closes stale plans before they are used again.
The weight itself is uploaded once per device by `_GGMLSharedWeight`, and that
upload is the layer's only device copy (next section).

Measured with the CPU ggml backend as a buffer-layout stand-in for the CUDA
backend (Q8_0, `in_features=896`, `out_features=4864`, four layers, M in
1/8/32/128/512): old retained 59.85 MiB of plan buffers; new retains one 11.25
MiB arena.  The real GGML CUDA backend was not built in the validation
container, so CUDA graph execution itself was not run.

### Arena reclamation on the last unload

The arena is process-global scratch, not a weight cache, so it must not
outlive its last user.  Before #5811 the bridge kept it allocated for the life
of the process: closing a layer's plans, clearing its weight cache and
deleting the final layer freed the plan contexts and the weight, while
`_GGMLBridge._cuda_scratch` still referenced the buffer
(`gptqmodel/nn_modules/qlinear/gguf_cpp.py:497` on `43763a8e7`).  ggml
allocates that buffer outside the Torch allocator, so
`torch.cuda.empty_cache()` cannot return it.

```mermaid
flowchart TD
    subgraph OLD["Old: arena held by the process singleton"]
        L1["layer forward"] --> P1["_GGMLMatmulPlan<br/>graph metadata"]
        P1 -->|"tensor_alloc offsets"| A["_GGMLCudaScratch<br/>one per device"]
        A --> B["_GGMLBridge._cuda_scratch<br/>process lifetime"]
        L1 -->|"unload: plans closed,<br/>weight freed"| X["layer gone"]
        B -.->|"no owner left,<br/>never freed"| LEAK["288 MiB reserved<br/>after the last unload"]
    end
    classDef fail fill:#ffe5e5,stroke:#b00020,color:#111;
    class LEAK fail;
```

Every plan holds its `_GGMLSharedWeight`, and every weight now registers
itself in a per-device `weakref.WeakSet` on the bridge.  When the last weight
on a device is finalized, the bridge frees that device's arena under the same
process-wide lock that serializes ggml-cuda entry.  A live model keeps its
weights (the zero-copy `qweight` view included), so active inference reuses
the arena; an unloaded model leaves no owner, so the arena is returned to the
driver.  The `_GGMLCudaScratch` object itself stays in `_cuda_scratch` and its
`generation` keeps increasing, so a plan bound to the freed buffer can never
match a later allocation.

```mermaid
flowchart TD
    F["GGUFCudaKernel.forward"] --> W["_cuda_weight<br/>build_cuda_weight"]
    W --> T["_track_cuda_weight<br/>WeakSet per device"]
    W --> P["plan binds offsets<br/>into the arena"]
    P --> A["_GGMLCudaScratch"]
    U["last weight released<br/>_GGMLSharedWeight._close"] --> C["_on_cuda_weight_released<br/>under cuda_backend_lock"]
    C --> E{"live weight left<br/>on the device?"}
    E -- "yes" --> K["keep the arena<br/>active inference reuses it"]
    E -- "no" --> R["scratch.close<br/>free buffer, size 0,<br/>generation plus one"]
    R --> N["next forward: ensure<br/>allocates a fresh arena"]
    N --> S{"plan generation<br/>matches?"}
    S -- "no" --> RB["close stale plans,<br/>rebuild before use"]
    S -- "yes" --> RUN["graph compute"]
    classDef fail fill:#ffe5e5,stroke:#b00020,color:#111;
    class RB fail;
```

The release is fail-closed.  `_on_cuda_weight_released` only frees the arena
when the device's owner set is empty, so a second live layer keeps it
reserved.  Reclamation bumps `generation` before the next allocation; a
surviving plan that still points at the freed buffer is rejected by
`_bind_cuda_plan` ("stale ggml CUDA plan") and rebuilt by
`GGUFCudaKernel.forward`.  A backend swap now reuses the same scratch object
instead of replacing it, so the generation cannot restart at a value a stale
plan already recorded.

| Event | Before (`43763a8e7`) | After |
| --- | --- | --- |
| Arena owner | `_GGMLBridge._cuda_scratch`, process lifetime (`:497`) | Same dict, but reclaimed when its device has no live weight (`:1187`) |
| Release trigger | None; `ensure` only frees on growth (`:337`) | `_GGMLSharedWeight._close` calls the bridge hook (`:289`-`:303`) |
| Generation | Bumped only by growth (`:337`) | Bumped by growth and by reclamation (`:380`) |
| Backend swap | Replaces the scratch object (`:1124`) | Keeps the object and its generation (`:1202`) |
| Layer teardown | Plans and weight freed; arena stays (`:1852`-`:1884`) | Plans and weight freed; last weight frees the arena (`:1933`-`:1965`) |

Measured on an RTX 4090 (SM89, torch 2.15.0+cu132, llama-cpp-python with
ggml-cuda) in one process, Q4_K_M, `M=4096`, `K=14336`, `N=4096`, two full
load/forward/unload cycles.  "Reserved" is `_GGMLCudaScratch.size`; "free" is
`torch.cuda.mem_get_info()` after `torch.cuda.synchronize()` and
`empty_cache()`:

| Metric | Before | After |
| --- | --- | --- |
| Arena reserved after forward | 288.00 MiB | 288.00 MiB |
| Arena reserved after unload | 288.00 MiB | 0.00 MiB |
| Driver free after unload vs with arena | +32.00 MiB (weight only) | +320.00 MiB (arena + weight) |
| Arena reserved after the next load's forward | 288.00 MiB (never freed) | 288.00 MiB (re-allocated) |
| Arena generation across two cycles | 1 | 4 (release and allocation each bump) |

`tests/kernels/test_gguf_cuda_arena_release_5811.py` pins the zero reserved
bytes after the last unload, the re-allocation on the next load, the
multi-owner case, and the stale-plan rejection.  Its CPU half runs on the
repository's recording allocator double; the native half requires the ggml
CUDA backend.

## GGUF CUDA weight storage

The first `GGUFCudaKernel.forward` on a device uploads `qweight` into a ggml
CUDA buffer that every plan's graph reads. On `main` before this change the
Torch `qweight` stayed allocated next to it, so the packed weight was resident
twice (item 2 of #4387, left by #4436):

- `gptqmodel/nn_modules/qlinear/gguf_cpp.py:847` `build_cuda_weight` copied
  `qweight` into `ggml_backend_alloc_ctx_tensors` memory with
  `ggml_backend_tensor_set` (`:888`);
- `:1644` `_cuda_weight` cached that upload under
  `tensor_cache_key(self.qweight)` and left `self.qweight` untouched;
- `:1621` `_release_cuda_weight` closed the upload on every
  `clear_weight_cache()` (`post_init`, `_apply`, `load_state_dict`, `train`).

ggml cannot read the Torch allocation instead: when a row is not a multiple
of 512 columns, ggml-cuda reserves zero-filled padding past `ggml_nbytes`
(`ggml_backend_buft_get_alloc_size`, e.g. 2,101,392 vs 2,101,320 bytes for a
Q4_K 896x4864 weight) for its row over-read. So ownership is inverted: the
ggml buffer becomes the storage of `qweight`.

```mermaid
flowchart TD
    subgraph OLD["Old"]
        Q0["qweight<br/>Torch CUDA allocation"] -->|"ggml_backend_tensor_set"| W0["_GGMLSharedWeight<br/>ggml CUDA buffer"]
        Q0 --> SD0["state_dict / save / exact epilogue"]
        W0 --> P0["plans"]
    end
```

```mermaid
flowchart TD
    F["GGUFCudaKernel.forward"] --> CW["_cuda_weight(x_flat)"]
    CW --> B{"_ggml_cuda_weight on x.device<br/>and backs(qweight)<br/>or cache key unchanged?"}
    B -- "yes" --> USE["reuse weight and plans"]
    B -- "no" --> R["_close_cuda_plans<br/>_release_cuda_weight (drop ref)"]
    R --> U["bridge.build_cuda_weight<br/>ggml_backend_tensor_set"]
    U --> D{"qweight.device == x.device?"}
    D -- "yes" --> A["qweight = weight.as_tensor()<br/>zero-copy view, Torch copy freed"]
    D -- "no (qweight elsewhere)" --> K["keep weight as a keyed cache"]
    A --> USE
    K --> USE
    USE --> PL["plan_key = _cuda_plan_key(x_flat)<br/>(after qweight may change)"]
    classDef fallback fill:#fff4e5,stroke:#b36b00,color:#111;
    class K fallback;
```

Lifetime is reference counted. `_GGMLWeightView` exports the buffer through
`__cuda_array_interface__`; `torch.as_tensor` keeps the exporter, and the
exporter keeps the `_GGMLSharedWeight`, alive while any tensor shares the
memory. Plans hold the weight too. `_release_cuda_weight` only drops the
kernel's reference, and the last reference frees the buffer under the
process-wide ggml-cuda lock (after a device synchronize, since Torch kernels
may still read the view).

| Event | Old | New |
| --- | --- | --- |
| First forward on the device | Torch `qweight` + ggml copy | ggml buffer only; `qweight` is its view |
| `clear_weight_cache()` (`post_init`, `train`, `load_state_dict`) | upload closed, re-uploaded next forward | plans closed; a weight that backs `qweight` is kept |
| `load_state_dict` (copy) | bytes copied into Torch `qweight`, re-upload | bytes copied straight into the ggml buffer, no re-upload |
| `load_state_dict(assign=True)` / new `qweight` | re-upload | re-upload, then adopt |
| `.to("cpu")` | Torch copy moves, ggml copy closed | view copied to CPU, ggml buffer freed when the last view goes |
| `.to("cuda")` again | upload on next forward | upload and adopt on next forward |
| `state_dict()` tensor outlives the model | Torch tensor | keeps the ggml buffer alive, freed with the last tensor |
| `copy.deepcopy` / pickle | copied the raw ggml handles (double free) | `__getstate__` drops them; the copy re-uploads its own |

Measured with per-process counters on an RTX 4090 (`torch.cuda.memory_allocated`
and the process's `nvidia-smi --query-compute-apps` entry after
`empty_cache()`), after prefill of 1/7/128/512 tokens:

| Model (q4_k_m) | Torch-owned `qweight` on CUDA | `memory_allocated` | process VRAM |
| --- | --- | --- | --- |
| Qwen2.5-0.5B, old | 211.4 MiB (+211.4 ggml) | 471.2 MiB | 1328 MiB |
| Qwen2.5-0.5B, new | 0 (211.4 ggml) | 259.9 MiB | 1104 MiB |
| Llama-3.2-1B, old | 522.0 MiB (+522.0 ggml) | 1023.1 MiB | 2218 MiB |
| Llama-3.2-1B, new | 0 (522.0 ggml) | 501.1 MiB | 1702 MiB |

Logits are bitwise equal to the old path, `state_dict()` qweights equal the
checkpoint, and `save()` writes a byte-identical `model.safetensors`.
`tests/kernels/test_gguf_cuda_weight_storage_4387.py` asserts the released
Torch bytes, the shared pointer, the state-dict round trip, write-through
`load_state_dict`, `.cpu()`/`.cuda()`, view lifetime and `deepcopy`.

## GGUF Torch dequantization scratch

`GGUFTorchLinear.dequantize_weight` materializes one dense weight for the
dense matmul path used by `GGUFTorchLinear` and by the exact/bias fallbacks of
`GGUFCppKernel` and `GGUFCudaKernel`.  The Q4_0/Q8_0/Q4_K/Q5_K/Q6_K decoders
used to build full-size nibble, concatenation, cast and scale intermediates
before the final transpose copy.  The Q4_0 path, for example, held `low`,
`high`, `torch.cat(low, high)`, its int16 conversion and the target-dtype
multiply together, so a 32 MiB FP16 weight peaked at 113 MiB.

Each decoder now allocates one target/compute buffer, fills it in place with
bitwise and scale operations, drops the full-size decoded-code buffer before
the transposed copy, and combines the final dtype conversion with the
transpose when the output dtype differs from the compute dtype.  No
dequantized weight is retained by the module after the call.

```mermaid
flowchart TD
    subgraph OLD["Before: out-of-place intermediates"]
        A["packed blocks"] --> B["nibble / int8 temporaries"]
        B --> C["torch.cat or target-dtype cast"]
        C --> D["int16 subtract / scale / multiply"]
        D --> E["transpose + contiguous copy"]
        E --> F["dense matmul"]
    end
```

```mermaid
flowchart TD
    subgraph NEW["After: one in-place output buffer"]
        G["packed blocks"] --> H["empty target/compute buffer"]
        H --> I["copy codes and bitwise ops in place"]
        I --> J["scale and minimum in place"]
        J --> K["release decoded code buffer, transpose copy"]
        K --> L["dense matmul"]
    end
```

Measured on an RTX 4090 (SM89, torch 2.15.0+cu132) with
`scripts/bench_gguf_torch_dequant_memory.py`, 4096 x 4096, FP16 output,
`torch.cuda.max_memory_allocated` delta around one call and median latency of
10 calls:

| qtype | Peak before (MiB) | Peak after (MiB) | Saved (MiB) | Median before (ms) | Median after (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4_0 | 113.00 | 64.00 | 49.00 | 0.253 | 0.169 |
| Q8_0 | 65.00 | 64.00 | 1.00 | 0.165 | 0.140 |
| Q4_K_M | 83.12 | 64.00 | 19.12 | 0.319 | 0.298 |
| Q5_K_M | 115.12 | 64.00 | 51.12 | 0.390 | 0.358 |
| Q6_K | 131.12 | 67.12 | 64.00 | 0.372 | 0.321 |

The dense `GGUFTorchLinear` forward at M = 64 measured the same peak deltas
(113.00 -> 64.00, 65.00 -> 64.00, 83.12 -> 64.00, 115.12 -> 64.00,
131.12 -> 67.12 MiB) and faster median latency for every qtype.  The fused
path at M = 16 also dropped its chunk scratch: Q4_0 72.75 -> 36.75 MiB,
Q8_0 48.75 -> 32.75 MiB, Q4_K 57.81 -> 41.81 MiB, Q5_K 73.81 -> 41.81 MiB and
Q6_K 81.81 -> 49.81 MiB.  On CPU, peak RSS for the same FP16 output fell from
186.7 -> 109.8 (Q4_0), 140.5 -> 109.1 (Q8_0), 174.3 -> 126.5 (Q4_K),
238.2 -> 111.2 (Q5_K) and 189.7 -> 126.2 MiB (Q6_K).

`tests/kernels/test_gguf_torch_dequant_peak_memory.py` pins the bounded
CUDA peaks, the Q8_0 block peak, padded-width layout and bit-exact parity
against the independent NumPy decoder.  Dense and fused outputs, strides and
all FP16/BF16/FP32 qtypes were compared bitwise against the pre-change tree.

## GGUF exact-bias and BF16 decode scratch

The biased GGUF exact fallback (`_ggml_exact_bias_product` for
`GGUFCudaKernel`, and `GGUFTorchLinear._forward_wide_dequant` for the wide
dense path) keeps the product and bias in FP32 until one final output cast.
Adding the bias out of place allocated a second full FP32 output while the
reconstructed weight and the first output were still live.  For wide
projections (`N > K`) that overlap exceeded the GEMM's own live set.  The
bias addition is now applied in place when autograd does not need the old
value, and the reconstructed weight is released immediately after the GEMM
before the bias add and cast.  Autograd and the CPU non-finite repair path
keep their existing behavior.

```mermaid
flowchart LR
    subgraph OLD["Before: bias result overlaps weight and output"]
        W0["dequantized FP32 weight"] --> G0["FP32 GEMM"]
        X0["FP32 activation"] --> G0
        G0 --> O0["FP32 output"]
        O0 --> B0["new FP32 output plus bias"]
        W0 -. "still referenced" .-> B0
        B0 --> C0["cast to activation dtype"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: in-place add and released weight"]
        W1["dequantized FP32 weight"] --> G1["FP32 GEMM"]
        X1["FP32 activation"] --> G1
        G1 --> O1["FP32 output"]
        G1 --> R1["release weight"]
        O1 --> A1["add bias in place"]
        A1 --> C1["cast to activation dtype"]
    end
```

`GGUFReader` BF16 decoding used `rows.astype(np.uint32)` followed by
`np.left_shift`, then `dequantize_to_torch` copied that FP32 array again.  The
three full-size buffers overlapped.  `_decode_gguf_bf16` now fills one owned
`uint32` buffer in place and `dequantize_to_torch` hands it to Torch without
another copy.

```mermaid
flowchart LR
    subgraph OLD2["Before: three overlapping buffers"]
        D0["packed BF16 bytes"] --> U0["uint32 astype copy"]
        U0 --> L0["left-shift result"]
        L0 --> C0["extra FP32 copy"]
    end
```

```mermaid
flowchart LR
    subgraph NEW2["After: one owned FP32 buffer"]
        D1["packed BF16 bytes"] --> U1["empty uint32 buffer"]
        U1 --> L1["left shift into the same buffer"]
        L1 --> T1["Torch FP32 tensor"]
    end
```

Measured on an idle RTX 4090 (SM89, torch 2.15.0+cu132) with
`scripts/bench_gguf_cpp_scratch.py`, `torch.cuda.max_memory_allocated` deltas,
Q8_0 packed weights, BF16 activations, `bias=True`, and a `2048 x 8192`
projection (`K x N`).  Median latency is from CUDA events over repeated calls.
Output SHA-256 hashes matched the pre-change tree bitwise at every point.

| Path | Rows | Peak before (MiB) | Peak after (MiB) | Median before (ms) | Median after (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `GGUFTorchLinear` wide bias | 2048 | 192.00 | 152.125 | 1.833 | 1.749 |
| `GGUFCudaKernel` exact bias | 2048 | 192.00 | 152.125 | 1.841 | 1.744 |
| `GGUFTorchLinear` wide bias | 4096 | 320.00 | 232.125 | 3.154 | 3.153 |
| `GGUFCudaKernel` exact bias | 4096 | 320.00 | 232.125 | 3.157 | 3.139 |

The same script's `internal-bf16` mode measured `dequantize_to_torch` on
4096 x 4096 BF16 storage to FP32 on CPU with `tracemalloc`: peak scratch fell
from 128.00 MiB to 64.03 MiB and median decode latency from 17.224 ms to
5.909 ms, with an identical output hash.  The GPU regression is
[`tests/kernels/test_gguf_cpp_scratch_memory.py`](../tests/kernels/test_gguf_cpp_scratch_memory.py);
the CPU decode bound is pinned by
[`tests/test_internal_gguf.py`](../tests/test_internal_gguf.py).

## Torch QQQ unpack temporaries

`QQQTorchLinear` used to widen the packed INT32 weights to INT64 and divide by
eight INT64 divisors on every forward.  `_unpack_uint4` now extracts each nibble
with INT32 shift/mask operations and writes a UINT8 plane.  The INT8 weight is
still built per forward and released; it is not cached, because an INT4-to-INT8
expansion is an expanded weight cache under `AGENTS.md`.

Measured on a synthetic 896x4864 BF16 layer at M=1 with
`torch.cuda.max_memory_allocated`: 108.06 MiB transient before, 52.82 MiB
after.  The CUDA QQQ extension itself was unavailable in the validation
container (`CUDA_HOME` unset), so the native `QQQLinear` kernel path was
exercised only through mocked `qqq_gemm` dispatch.

## QQQ activation quantization scratch

`qqq_activation_quantize` widens the activation to FP32 before taking each
row's scale.  It used to allocate that FP32 plane for the whole activation and
then hold two full-size FP32 intermediates while dividing, rounding and
clamping.  A 4096 x 4096 BF16 prefill therefore held 192 MiB of scratch on both
CPU and the non-contiguous CUDA fallback.

The deployed grid is row-local.  Activations whose FP32 plane would exceed
4,194,304 elements (16 MiB) are processed in row chunks of that size: one
reusable FP32 work plane is filled from the next row slice, normalized in
place, and copied into the preallocated INT8 output.  Smaller activations use
the same single work plane for the whole activation, and larger
non-contiguous N-D activations first take one input-dtype contiguous copy so
the FP32 plane stays bounded.  The threshold is independent of the caller's
dtype or device, and the output codes and scales are bitwise equal to the
full-plane formula.

```mermaid
flowchart TD
    subgraph OLD["Before: full-plane FP32 intermediates"]
        A["activation x"] --> B["wide = x.float()<br/>full FP32 plane"]
        B --> C["wide.abs() + amax<br/>full FP32 temporary"]
        C --> D["divide, round, clamp<br/>full FP32 temporary"]
        D --> E["cast to INT8 codes"]
    end
```

```mermaid
flowchart TD
    subgraph NEW["After: one bounded FP32 work plane"]
        F["activation x"] --> G["slice next row chunk"]
        G --> H["copy chunk into reusable FP32 plane"]
        H --> I["per-row max magnitude without abs plane"]
        I --> J["div_, round_, clamp_ in place"]
        J --> K["copy codes and scale into outputs"]
        K --> L{"more rows?"}
        L -- Yes --> G
        L -- No --> M["return INT8 codes and FP32 scales"]
    end
```

Measured with `scripts/bench_qqq_activation_scratch.py` on an RTX 4090 (SM89,
torch 2.15.0+cu132) and the host CPU (AMD sample, 640 logical CPUs).  CUDA
peaks are `torch.cuda.max_memory_allocated` deltas around one helper call;
CPU peaks are `TorchDispatchMode` live-storage maxima.  Latency is the median
of 20 calls after warmup.

| Device | Shape (rows x width) | Dtype | Peak before (MiB) | Peak after (MiB) | Saved (MiB) | Median before (ms) | Median after (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| CUDA | 4096 x 4096 | BF16 | 192.02 | 32.04 | 159.98 | 0.774 | 0.326 |
| CUDA | 8192 x 4096 | BF16 | 384.03 | 48.05 | 335.98 | 1.688 | 0.645 |
| CPU | 4096 x 4096 | BF16 | 192.02 | 32.04 | 159.98 | 55.641 | 4.603 |

The module-level non-contiguous prefill path (`QQQTorchLinear`, 8192 x 4096
BF16, `out_features=128`) routes its strided 2-D input to the native quantizer
(see below).  Its peak delta fell from 384.03 MiB before the portable chunking
round, and 96.04 MiB after it, to 34.03 MiB; median latency fell from 1.875 ms
to 0.619 ms.  At 4096 rows the same layer went from 224.02 MiB / 0.900 ms to
17.02 MiB / 0.324 ms.
The small 512 x 4096 BF16 fallback (`out_features=14336`) stays at 16.00 MiB
and 0.778 ms versus 16.00 MiB and 0.779 ms before.  The helper was also faster
at every measured size (for example 4.603 ms vs 55.641 ms on CPU).
`tests/test_qqq_activation_scratch.py` pins the bounded CPU and CUDA peaks,
bitwise equality with the full-plane formula, non-mutation of a FP32 input and
empty-row/zero-width handling.

## QQQ native activation quantization scratch

`qqq_cuda.dynamic_quant` used to call `x.contiguous()` before launching
`cutlass_qqq_quantize`.  Any strided 2-D activation view therefore allocated an
input-sized copy beside the INT8 codes: 24 MiB for a 2048 x 4096 BF16 padded
row view (16 MiB copy plus 8 MiB codes), or 40 MiB for FP32.  The kernel now
reads the caller's row and column strides for 1-D and 2-D views and writes
contiguous INT8 codes; only higher-rank non-contiguous views take one
input-dtype copy.  `QQQLinear.dynamic_quant` routes supported strided CUDA
views to this native path, and the compiled custom-op fake advertises the
contiguous codes the real op returns.

`w4a_cuda.fp8_pack` is the other consumer of `activation.cu`; it launches the
shared kernel with contiguous row strides (`row_stride = width`, `col_stride =
1`), so the W4A path keeps its existing layout while the source stays shared.

The portable `qqq_activation_quantize` fallback is also bounded on non-contiguous
N-D inputs: after the chunking change above it takes one input-dtype contiguous
copy instead of materializing several full-size FP32 planes.  The row maximum
uses `vector_norm(..., inf)` on CUDA and two native reductions elsewhere; both
forms are bitwise equal to `abs().amax()` without allocating an absolute-value
plane.

```mermaid
flowchart TD
    subgraph OLD["Before: full input copy and full FP32 planes"]
        A["strided 2-D input"] --> B["x.contiguous()<br/>input-sized copy"]
        B --> C["cutlass_qqq_quantize<br/>contiguous rows"]
        C --> D["contiguous INT8 codes + scales"]
        E["non-contiguous N-D input"] --> F["x.float()<br/>full FP32 plane"]
        F --> G["wide.abs() + amax<br/>full FP32 temporary"]
        G --> H["divide, round, clamp<br/>more full FP32 planes"]
        H --> I["INT8 codes + FP32 scales"]
    end
```

```mermaid
flowchart TD
    subgraph NEW["After: direct strides and one bounded work plane"]
        A["strided 1-D or 2-D input"] --> B{"rows have uniform stride?"}
        B -- "Yes: 1-D or 2-D" --> C["cutlass_qqq_quantize reads<br/>row_stride and col_stride"]
        B -- "No: higher-rank view" --> D["one input-dtype contiguous copy"]
        D --> E["cutlass_qqq_quantize reads contiguous rows"]
        C --> F["contiguous INT8 codes + FP32 scales"]
        E --> F
        G["portable input x"] --> H{"rows x width <= 4M?"}
        H -- Yes --> I["one contiguous FP32 work plane"]
        H -- No --> J{"ND and non-contiguous?"}
        J -- Yes --> K["one input-dtype contiguous copy"]
        J -- No --> L["row view of x"]
        K --> M["reusable 16 MiB FP32 work chunk"]
        L --> M
        M --> N["per-row max, divide, round, clamp in place"]
        I --> N
        N --> O["INT8 codes + FP32 scales"]
    end
```

Measured with `scripts/bench_qqq_native_activation_scratch.py` on an idle RTX
4090 (SM89, torch 2.15.0+cu132) and the host CPU with 8 threads.  CUDA peaks are
`torch.cuda.max_memory_allocated` deltas around one call; CPU peaks are
`TorchDispatchMode` live-storage maxima.  Latency is the median of 60 GPU calls
(CUDA events) or 20 CPU calls after five warmups, BF16 input.  Native scenarios
use `qqq_cuda.dynamic_quant`; portable scenarios use
`qqq_activation_quantize`.

| Path | Shape | Layout | Device | Peak before (MiB) | Peak after (MiB) | Median before (ms) | Median after (ms) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| native decode M=1 | 1 x 4096 | contiguous | CUDA | 0.00 | 0.00 | 0.017 | 0.018 |
| native decode M=16 | 16 x 4096 | contiguous | CUDA | 0.06 | 0.06 | 0.017 | 0.018 |
| native prefill M=512 | 512 x 4096 | contiguous | CUDA | 2.00 | 2.00 | 0.017 | 0.018 |
| native prefill M=2048 | 2048 x 4096 | contiguous | CUDA | 8.01 | 8.01 | 0.020 | 0.022 |
| native padded rows | 2048 x 4096 | row stride | CUDA | 24.01 | 8.01 | 0.028 | 0.022 |
| native column stride | 2048 x 4096 | column stride | CUDA | 24.01 | 8.01 | 0.027 | 0.026 |
| portable direct | 1024 x 4096 | contiguous | CUDA | 48.00 | 20.01 | 0.096 | 0.092 |
| portable prefill | 4096 x 4096 | contiguous | CUDA | 48.02 | 32.04 | 0.366 | 0.324 |
| portable strided N-D | 2 x 2048 x 4096 | permuted | CUDA | 192.02 | 64.04 | 0.812 | 0.379 |
| portable direct | 1024 x 4096 | contiguous | CPU | 48.00 | 20.01 | 8.406 | 0.284 |
| portable prefill | 4096 x 4096 | contiguous | CPU | 48.02 | 32.04 | 12.431 | 4.337 |
| portable strided N-D | 2 x 2048 x 4096 | permuted | CPU | 192.02 | 64.04 | 53.907 | 11.191 |

The 2048 x 4096 padded-row and column-stride peaks drop from the 16 MiB input
copy plus 8 MiB codes to the 8 MiB codes alone; contiguous layouts were already
output-only and keep their peaks.  The portable N-D path removes two full-size
FP32 planes and keeps the same bitwise codes and scales.  The regression tests
are [`tests/kernels/test_qqq_native_activation_scratch.py`](../tests/kernels/test_qqq_native_activation_scratch.py)
and the added cases in [`tests/test_qqq_activation_scratch.py`](../tests/test_qqq_activation_scratch.py).

## QQQ Torch fallback weight plane

`QQQTorchLinear._int8_weight_for_forward` builds the transient INT8 weight plane
for the CPU integer fallback (the packed AVX512 kernel and the fused GPU GEMM
do not use it).  The grouped path used to unpack the full checkpoint word
matrix into UINT8 codes, widen all of it to FP32, scale, round and clamp it,
and then cast the whole plane to INT8 while the FP32 plane was still live.
That held six bytes per weight at once: a 4096 x 4096 layer peaked at 96.5 MiB
of transient scratch.

The weight plane is now filled in contiguous input-row chunks of up to
2,097,152 output elements (8 MiB in FP32).  Each chunk unpacks, scales, rounds
and casts one bounded slice into the preallocated INT8 plane; the next chunk
reuses that scratch.  Small layers (under four chunks, 8,388,608 weights) keep
the single-pass path so their allocation profile and latency are unchanged.
The per-channel path shares the same chunking for large layers, and every
slice produces the same bits as the full-plane formula.

```mermaid
flowchart TD
    subgraph OLD["Before: full-weight intermediates"]
        A["packed checkpoint words"] --> B["_unpack_uint4<br/>full UINT8 code plane"]
        B --> C["codes.float()<br/>full FP32 plane"]
        C --> D["subtract 8, scale, round, clamp"]
        D --> E["cast to INT8 while FP32 stays live"]
    end
```

```mermaid
flowchart TD
    subgraph NEW["After: row-chunked INT8 plane"]
        F["packed checkpoint words"] --> G["allocate INT8 output plane"]
        G --> H["slice next input-row chunk"]
        H --> I["_unpack_uint4 on the slice"]
        I --> J["scale, round, clamp, cast INT8"]
        J --> K["copy slice into the output plane"]
        K --> L{"more rows?"}
        L -- Yes --> H
        L -- No --> M["one INT8 plane reaches _int8_matmul"]
    end
```

Measured with `scripts/bench_qqq_weight_scratch.py --in-features 4096
--out-features 4096 --rows 4 --threads 8` on the host CPU with the packed
AVX512 kernel disabled; peak is `TorchDispatchMode` live-storage maximum and
latency is the median of seven calls.

| Mode | Group | Peak before (MiB) | Peak after (MiB) | Saved (MiB) | Median before (ms) | Median after (ms) |
| --- | --- | ---: | ---: | ---: | ----: | ---: |
| weight only | 128 | 96.51 | 28.51 | 68.00 | 29.849 | 12.136 |
| weight only | per-channel | 32.01 | 20.01 | 12.00 | 14.787 | 14.801 |
| fallback forward | 128 | 96.52 | 28.52 | 68.00 | 28.822 | 14.757 |
| fallback forward | per-channel | 32.02 | 20.02 | 12.00 | 21.973 | 13.722 |

The 4096 x 4096 grouped fallback forward therefore uses 70% less transient
memory and runs about twice as fast; the per-channel path is unchanged at
small sizes and no slower at the measured size.  `tests/test_qqq_weight_scratch.py`
pins the chunked/full-plane bitwise equality, the small-layer single pass, the
bounded grouped peak and the absence of a retained expanded plane.

### Non-integer fallback GEMM

The default QQQ Torch portable GEMM decodes a full INT8 weight plane and widens
it to FP32 for `torch.matmul`. To reduce transient weight memory, pass
`kernel=KernelConfig(qqq_chunked_fallback=True)` to `GPTQModel.load`. This
option leaves the fused GPU and packed CPU GEMMs ahead of the portable
fallback. An eligible CPU `torch._int_mm` still gets first use of the INT8
plane. If it fails, the plane is released and the failure memo skips that
attempt for subsequent calls of the same shape.

| Field | Portable QQQ fallback |
| --- | --- |
| Operation | Quantize each activation row to INT8. Unpack grouped INT4 into rounded and clamped INT8 values or rescale signed channelwise INT4 by 16. Apply row and channel scales and any bias in FP32 before casting to the input dtype. |
| Regimes | Decode and prefill at any positive token count. The portable layer requires K and N divisible by 64. Grouped checkpoints require K divisible by 128. |
| Dispatch and layout | `QQQ_TORCH` handles 4-bit QQQ on CPU, CUDA, ROCm, XPU, NPU and MPS. The fallback reads checkpoint INT32 words and FP16 group / FP32 channel scales. It is selected when the fused GPU, packed CPU and CPU integer GEMMs decline the shape. |
| Accumulation | Each FP32 dot product in the chunked path consumes at most 1,024 products of magnitude at most 16,384. Longer reductions accumulate those exact partials in INT32 or, beyond 131,071 input features, INT64. The completed integer result is converted to FP32 for the epilogue. |
| Resources | The weight slice targets at most 1,048,576 elements (4 MiB in FP32), with a minimum of one 16-row packing tile. Wide grouped layers can split a scale group across slices. The slice is released before decoding the next one. Activation, output, unpack and GEMM workspace are additional. |
| Runtime | The chunked path reduces input rows in order and keeps decoded weights call-local. Explicit graph capture is unsupported. CPU, CUDA and ROCm were exercised. |
| Selection | The default portable path uses a full-plane FP32 GEMM. `KernelConfig(qqq_chunked_fallback=True)` opts in to the bounded path. |

```mermaid
flowchart TD
    A["QQQTorchLinear.forward"] --> B{"_can_use_gpu_qqq_gemm?"}
    B -- Yes --> C["_gpu_qqq_forward"]
    B -- No --> Q{"_packed_cpu_matmul returns a result?"}
    Q -- Yes --> K["scaled_accumulation and bias"]
    Q -- No --> P{"qqq_chunked_fallback?"}
    P -- No --> D["_int8_weight_for_forward"]
    D --> E["_int8_matmul or full-plane torch.matmul"]
    P -- Yes --> F{"_can_use_int8_matmul?"}
    F -- Yes --> G["_int8_matmul"]
    G -- Success --> K["scaled_accumulation and bias"]
    G -- Failure --> H["release INT8 plane"]
    H --> I["_int8_chunked_matmul"]
    F -- No --> I
    I --> J["_weight_chunk_fp32 and matmul per slice"]
    J --> K
    C --> R["output and optional adapter"]
    E --> K
    K --> R
```

The bounded path can reduce the portable GEMM's peak tensor scratch at the
cost of added decode and matmul launches. Use
`scripts/bench_qqq_weight_scratch.py --mode fallback` with and without
`--chunked-fallback` to compare the two paths. The CPU and GPU tests pin
fallback selection, peak scratch, scale offsets across group slices and an
integer cancellation case.

## TorchLinear non-contiguous decode scratch

`TorchLinear.dequantize_weight` uses the canonical group-broadcast path when
`g_idx` is `arange(in_features) // group_size`.  A permuted `g_idx` (including
`desc_act` checkpoints) must gather one scale and zero point per input row.
That gather path used to unpack the entire packed weight, gather full
`[in_features, out_features]` zero-point and scale planes, and then promote and
cast full planes beside the decoded weight.  A 4096 x 4096 BF16 decode peaked
at 208.5 MiB for a 32 MiB result, and 4096 x 11008 peaked at 560.3 MiB for an
86 MiB result.

`_decode_248_gather_chunks` now allocates the decoded weight once and fills it
in input-row chunks bounded by a 32 MiB scratch budget (rounded down to the
pack factor).  Each chunk unpacks only its packed words, gathers only that
chunk's affine metadata, applies the same arithmetic and writes into the
output slice.  The temporary unpack, promotion and gather planes are released
before the next chunk.  A differentiable decode keeps the out-of-place chunk
products for `torch.cat`; the non-grad path writes directly into the visible
output.

```mermaid
flowchart TD
    subgraph OLD["Before: full-layer gather"]
        Q0["packed qweight, zeros, scales, g_idx"] --> U0["unpack full INT8/INT16 codes"]
        U0 --> Z0["gather full zero-point plane"]
        U0 --> S0["gather full scale plane"]
        Z0 --> D0["subtract full plane"]
        S0 --> M0["multiply and promote full plane"]
        D0 --> M0
        M0 --> O0["cast full decoded weight"]
    end
```

```mermaid
flowchart TD
    Q1["packed qweight, zeros, scales, g_idx"] --> A1["allocate decoded weight once"]
    A1 --> C1["next input-row chunk"]
    C1 --> U1["unpack packed words for the chunk"]
    U1 --> G1["gather chunk zeros and scales"]
    G1 --> M1["same affine math, one chunk"]
    M1 --> Q2{"requires grad?"}
    Q2 -- No --> W1["write chunk into output slice"]
    Q2 -- Yes --> P1["append output chunk for cat"]
    W1 --> E1{"more rows?"}
    P1 --> E1
    E1 -- Yes --> C1
    E1 -- No --> R1{"grad path?"}
    R1 -- No --> O1["return preallocated output"]
    R1 -- Yes --> O2["cat chunks and return"]
```

Measured with `scripts/bench_torch_linear_decode_memory.py` on the branch
against the pre-change gather formula in the same process.  Peak is the
`TorchDispatchMode` live-storage maximum on CPU or the
`torch.cuda.max_memory_allocated` delta on an idle GPU; latency is the median
of 10 calls on GPU and 5 on CPU.

| Device | Shape | Decode dtype | Peak before (MiB) | Peak after (MiB) | Median before (ms) | Median after (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| RTX 4090 | 4096 x 4096 | BF16 | 208.50 | 64.78 | 0.711 | 0.397 |
| RTX 4090 | 4096 x 4096 | FP16 | 96.00 | 63.88 | 0.306 | 0.201 |
| RTX 4090 | 4096 x 11008 | BF16 | 560.34 | 120.43 | 2.231 | 1.039 |
| RTX 4090 | 11008 x 4096 | BF16 | 560.34 | 120.47 | 2.234 | 1.053 |
| RTX 4090 | 4096 x 11008 | FP16 | 258.00 | 117.91 | 1.064 | 0.539 |
| RTX 5090 | 4096 x 4096 | BF16 | 208.50 | 64.78 | 0.374 | 0.294 |
| RTX 5090 | 4096 x 4096 | FP16 | 96.00 | 63.88 | 0.170 | 0.164 |
| RTX 5090 | 4096 x 11008 | BF16 | 560.34 | 120.43 | 1.314 | 0.768 |
| RTX 5090 | 11008 x 4096 | BF16 | 560.34 | 120.47 | 1.318 | 0.771 |
| RTX 5090 | 4096 x 11008 | FP16 | 258.00 | 117.91 | 0.614 | 0.425 |
| CPU | 4096 x 4096 | BF16 | 208.50 | 64.78 | 95.040 | 11.794 |
| CPU | 4096 x 4096 | FP16 | 96.00 | 63.88 | 32.298 | 10.835 |
| CPU | 4096 x 11008 | BF16 | 560.34 | 120.43 | 220.316 | 93.573 |
| CPU | 11008 x 4096 | BF16 | 560.34 | 120.47 | 262.443 | 134.080 |

The decoded weight is bitwise identical to the full-plane formula on every
tested layout; CUDA-graph capture and replay with a changed activation is
also bitwise identical for FP16 and BF16.  The regression is
[`tests/kernels/test_torch_linear_decode_scratch_memory.py`](../tests/kernels/test_torch_linear_decode_scratch_memory.py);
it also pins 2/4/8-bit, padded-word, partial-group, FP16/BF16/FP32/FP64 and
scales-gradient parity and the CUDA-graph replay.  The canonical contiguous
broadcast path and the `num_itr > 1` multi-iteration decode retain their
existing layouts; those paths were not part of this change.

## EXL3 quantization stream and tile scratch

EXL3 quantizes each projection as a serial chain of small tile launches, and it
runs that chain on a stream of its own so it can be ordered against the caller
without leaving a wait event on the device-shared default stream. That stream
used to be thread-local: every worker in the device pool got its own, and the
tile scratch was keyed by stream.

A stream is an allocator pool. A block freed on worker A's stream is never
handed to an allocation on worker B's stream, so the per-worker design stranded
one free-block cache per worker. The tile scratch pair
(`_allocate_temp_buffers`, 512 MiB at `K=4`, 2 GiB at `K=2`, with the default
tile batch) was copied once per worker as well. The device quantize lock
already serialized the kernels, so those extra streams bought no overlap.

```mermaid
flowchart LR
    subgraph OLD["Old: stream per worker thread"]
        T1["DPWorker-cuda:0#0<br/>stream s1"] --> S1["scratch 512 MiB<br/>allocator pool s1"]
        T2["DPWorker-cuda:0#1<br/>stream s2"] --> S2["scratch 512 MiB<br/>allocator pool s2"]
        T3["DPWorker-cuda:0#2<br/>stream s3"] --> S3["scratch 512 MiB<br/>allocator pool s3"]
        T4["DPWorker-cuda:0#3<br/>stream s4"] --> S4["scratch 512 MiB<br/>allocator pool s4"]
        L["per-device quantize lock"] -.->|"serializes the kernels<br/>so no overlap is gained"| T1
        L -.-> T2
        L -.-> T3
        L -.-> T4
    end
```

```mermaid
flowchart LR
    subgraph NEW["New: one stream per device"]
        W1["DPWorker-cuda:0#0"] --> S["get_quant_stream(cuda:0)<br/>one stream, one allocator pool"]
        W2["DPWorker-cuda:0#1"] --> S
        W3["DPWorker-cuda:0#2"] --> S
        W4["DPWorker-cuda:0#3"] --> S
        S --> C["_stream_temp_buffers(device, K, stream)<br/>one scratch pair per device"]
        S --> A["allocator free blocks<br/>reused across workers"]
    end
```

`get_quant_stream` keeps one stream per `torch.device` behind a lock; the light
read path takes no lock. Work enqueued to one stream from several host threads
is still ordered by the device, and every launch that reads the scratch runs on
that stream, so two callers cannot observe each other's scratch. The device
quantize lock stays where it was; it is no longer needed to protect the scratch,
but it still keeps the kernels serialized per device.

| Before | After |
| --- | --- |
| Cache key `(device, K, stream, batch)` with one stream per thread | Same key shape, one stream per device |
| Scratch: 512 MiB x worker count per device at `K=4` | Scratch: 512 MiB per device at `K=4` |
| Allocator pool per worker thread | Allocator pool per device |
| `_quant_stream_tls = threading.local()` | `_quant_streams` dict plus `_quant_streams_lock` |

Measured on Qwen2.5-0.5B-Instruct, `EXL3Config(bits=4)`, with the default device
pool. `streams` and `scratch sets` count what one quantization run allocated:

| Streams | Scope | Peak allocated | Peak reserved | Reserved after run | Scratch sets | Wall |
| --- | --- | --- | --- | --- | --- | --- |
| per worker (4 per device) | first 4 layers | 2.95 GiB | 4.23 GiB | 4.23 GiB | 8 | 31.6 s |
| one per device | first 4 layers | 1.44 GiB | 1.77 GiB | 1.77 GiB | 2 | 29.3 s |
| per worker (4 per device) | all 24 layers | 2.95 GiB | 5.74 GiB | 2.38 GiB | 8 | 125.2 s |
| one per device | all 24 layers | 1.44 GiB | 1.77 GiB | 0.85 GiB | 2 | 122.0 s |

Reserved grows layer over layer on the old code until every worker stream has
reached its own peak; the new code plateaus at the first layer's high-water
mark. The quantized `state_dict()` is bit-identical between the two full runs
(795 tensors, same SHA-256). `tests/test_exl3_workspace.py` pins the
one-stream/one-scratch allocation count and the concurrent packed-result
parity.

### Caller-stream tensors read on the quantization stream

`quantize_exl3` receives the weight and the captured Hessian from the caller's
stream and reads them on the quantization stream. `finalize_capture_H` reuses
H's storage for the LDL factor `L` (`block_ldl` copies `L` into `H` to avoid a
second `k x k` buffer), and the body drops `weight`, `H` and `L` while
quantization-stream kernels can still read them. The caching allocator returns a
freed block to the pool of the stream that allocated it, so without
`record_stream` another worker allocating on the caller's stream could reuse
those blocks before the quantization stream finished with them.

```mermaid
flowchart TD
    C["caller stream: weight, H_data['H']"] --> E["quantize_exl3<br/>quant_stream.wait_stream(outer_stream)"]
    E --> R["weight.record_stream(quant_stream)<br/>H.record_stream(quant_stream)"]
    R --> F["finalize_capture_H<br/>block_ldl: L reuses H storage"]
    F --> Q["ldlq(weight_r, L)<br/>records weight and L when called from another stream"]
    Q --> D["L.record_stream(current) then del L"]
    D --> O["outer_stream.wait_stream(quant_stream)"]
    F -. "old: no record_stream, del L / weight" .-> X["block returned to the caller stream's pool<br/>while quant-stream kernels still read it"]
    style X fill:#fee,stroke:#b22
```

`ldlq`, `fallback_quant` and `g_scale_gss` record their caller-stream inputs the
same way when they are called from a stream other than the quantization stream.
Nested calls from `quantize_exl3` already run on that stream, so those records
are skipped.

`quantize_tiles_multigpu` stages tiles through pinned host buffers. Those
buffers were module globals, so two projection workers splitting tiles at the
same time (including under `PYTHON_GIL=0`) could reallocate or overwrite each
other's in-flight DMA staging. They are now owned per thread (`_pinned_tls`),
and each device's slice is enqueued under `torch.cuda.device(device)`.

| Before | After |
| --- | --- |
| `pinned_tiles`/`pinned_q_tiles`/`pinned_q_idx` module globals (`quantize.py`, `get_pinned`) | `_pinned_tls = threading.local()` per worker thread |
| Multi-GPU slice loop entered only `torch.cuda.stream(stream)` | `torch.cuda.device(device), torch.cuda.stream(stream)` |
| `weight`, `H`/`L`, GSS `tiles` freed without `record_stream` | Recorded on the quantization stream before release |

`tests/kernels/test_exl3_quant_stream_lifetime.py` checks the per-thread
pinned buffers, the quantization-stream records and bit-exact results from
concurrent `quantize_exl3` calls.

### Integer-rate Viterbi launch and edge history

The integer-rate tile encoder (`quantize_tiles` in
`gptqmodel_ext/exllamav3/quant/quantize.cu`, `K = 1..8`) used one CTA per tile
and an `int16` edge history of `256 x (65536 >> K)` entries per scratch slot.
`_quantize_tiles_with_workspace` split any tile set larger than the slot count
into several launches. The half-rate (`quantize_tiles_frac`), Q4NX and R4NX
encoders are unchanged.

```mermaid
flowchart TD
    subgraph OLD["Before"]
        O1["_quantize_tiles_with_workspace"] --> O2["_stream_temp_buffers(device, K, stream, batch)<br/>int16 history, 65536 >> K per step"]
        O2 --> O3["for each batch of <= slots tiles:<br/>quantize_tiles_kernel<<<tiles, 1024>>>"]
    end
    subgraph NEW["After"]
        N1["_quantize_tiles_with_workspace"] --> N2["_stream_temp_buffers(..., compact_edges=True)<br/>uint8 history: K-bit symbol per edge"]
        N2 --> N3{"KernelConfig.exl3_tile_batch set?"}
        N3 -- "No" --> N4["one launch<br/>grid = min(tiles, slots, SMs), CTAs loop over tiles"]
        N3 -- "Yes" --> N5["split into exl3_tile_batch launches"]
        N4 --> N6["quantize_tiles_rescaled_kernel<<<1, 1024>>><br/>exits at once when the stream status flag is 0"]
        N5 --> N6
        N6 -. "flag: NONFINITE" .-> P["affected tiles poisoned: NaN weights, zero indices<br/>Python raises RuntimeError"]
        P -. "flag: SATURATED as well" .-> R
        N6 -. "flag: SATURATED" .-> R["re-solve flagged tiles with a bounded<br/>rescaled cost, then clear the flag"]
        style P fill:#fee,stroke:#b22
        style R fill:#fff4e5,stroke:#c77700
    end
```

- The history stores only the winning `K`-bit symbol per edge (two per byte for
  `K <= 4`), and the first pass skips history steps the backward walk never
  reads. The previous edge is rebuilt as `((k << (16 - K)) | edge) >> K`. The
  kernel still accepts the legacy `int16` history.
- A persistent grid of `min(tiles, scratch_slots, SMs)` CTAs keeps the active
  history L2-resident and removes tail waves. `KernelConfig.exl3_tile_batch`
  still forces host-side splitting.
- On SM80+ CUDA, transition costs accumulate in native `half2`; ROCm and older
  CUDA keep FP32 accumulation. The anchor argmin breaks ties by a fixed edge key,
  so results are deterministic for a given device class but are not bit-identical
  to the previous kernel.
- The status flag and the launch-pair mutex are per `(device, stream)`, so
  threads sharing the quantization stream cannot interleave a fast launch with
  another thread's fallback launch. Launch attributes are cached per device and
  kernel with atomic publication. The 4-byte flag is a tensor from PyTorch's
  caching allocator, allocated on its own stream and kept for the life of the
  process, so a first launch on a new stream reuses cached blocks when the
  driver reports no free memory instead of failing in `cudaMalloc`.
- `quantize_tiles`, `ldlq` and `g_scale_gss` raise `RuntimeError` when a NaN/Inf
  input poisons a tile, instead of returning a silently wrong encoding.
- The two flags are independent. When one launch sets both, the fallback first
  poisons the non-finite tiles and then still re-solves the saturated finite
  tiles, so their encoding matches a launch without the non-finite tile.

On the single-device path `ldlq` permutes each 16-row span straight into a
reusable tile buffer and writes indices into the `encoded` slice, `block_ldl`
applies the diagonal-block inverses with batched GEMMs bounded to 64 MiB of
temporaries, and the `prod_cache` update only touches rows that a later span
still reads.

`tests/kernels/test_exl3_trellis_opt.py` and
`tests/kernels/test_exllamav3_quantize_tiles.py` cover compact vs legacy
history parity, persistent wrap-around, the Torch oracle for `K = 1..8`,
poisoning, concurrent first use and the LDLQ/`block_ldl` rewrites.

### Concurrent single_use Hessian finalization

`prepare_capture_H` and `finalize_capture_H` used to hold the process-wide
`finalize_capture_H_mutex` for every module, so per-device quantization workers
finalized their Hessians one at a time. A `single_use` `H_data` belongs to one
module and one worker, so only shared `H_data` still needs the mutex.

```mermaid
flowchart TD
    subgraph OLD["Before"]
        O1["prepare_capture_H / finalize_capture_H"] --> O2["finalize_capture_H_mutex<br/>(every H_data)"]
        O2 --> O3["block_ldl: cholesky, then free_mem() on OOM"]
        O3 --> O4["get_hadamard_dt: lru_cache, tensor published<br/>before its H2D copy finished"]
    end
    subgraph NEW["After"]
        N1["prepare_capture_H / finalize_capture_H"] --> N2{"H_data single_use?"}
        N2 -- "No (shared)" --> N3["finalize_capture_H_mutex"]
        N2 -- "Yes" --> N4["no lock: runs on the worker's stream"]
        N3 --> N5
        N4 --> N5["block_ldl: one-time CUDA linalg init under a lock,<br/>inside the OOM try-block"]
        N5 -- "OOM" --> N6["CPU cholesky and CPU diagonal-block inverse<br/>no gc.collect / empty_cache"]
        N5 --> N7["get_hadamard_dt: locked cache keyed by<br/>(n, device with index, dtype, scale);<br/>creating stream synchronized before publish"]
        N6 --> N7
        style N6 fill:#fff4e5,stroke:#c77700
    end
```

- PyTorch loads its CUDA linalg library lazily, and two threads making the
  first linalg call at the same time fail with `lazy wrapper should be called
  at most once`. A 1x1 `cholesky_ex`/`inv_ex` probe runs once under a lock.
  If the probe itself hits OOM the flag stays unset, `block_ldl` takes the CPU
  path, and the next call retries the probe.
- The CPU OOM path no longer calls `free_mem()`. PyTorch's caching allocator
  already frees cached blocks and retries before it raises OOM, while a global
  `gc.collect()` or `empty_cache()` from one worker stalls the other workers'
  streams.
- Hadamard matrices are read-only and shared by every worker stream, so the
  cache never evicts: an evicted tensor could still be in use by a kernel on
  another stream. It holds one entry per Hadamard size, device, dtype and scale.
- `DevCtx::get_num_sms` is called on every kernel launch; after the first query
  per device it reads an atomic instead of taking the `DevCtx` mutex.

## EXL3 Python codebook scratch

The portable Q4NX/R4NX codebook helpers in `gptqmodel/exllamav3/q4nx.py` and
`r4nx.py` are used by `ExllamaV3TorchLinear`, `reconstruct_*_inner` replay and
the CPU/ROCm fallback R4NX encoder.  They used to materialize whole-tensor
state, nibble and bitstream planes for every call.  The native CUDA/HIP kernels
and their `cutlass_` entries are unchanged; only the Python intermediate
lifetimes changed, and every helper returns the same shape, dtype and bitwise
values as before.

```mermaid
flowchart LR
    subgraph OLD["Old: whole-tensor intermediate planes"]
        P0["packed trellis"] --> U0["unpack<br/>halves + words + previous + window"]
        U0 --> S0["states<br/>tiles x 64 int64"]
        S0 --> D0["decode<br/>product + octets + levels<br/>tiles x 64 x 4 int64"]
        D0 --> W0["weights<br/>tiles x 256 fp32"]
        E0["R4NX encode tiles"] --> V0["Viterbi chunk 32<br/>beam x suffix x tiles<br/>int64 states + cost planes"]
        V0 --> O0["values, suffixes"]
        F0["state suffixes"] --> K0["pack<br/>bits + words x 32 weights"]
        K0 --> P1["packed int16 words"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["New: bounded chunk planes"]
        P1["packed trellis"] --> U1["unpack slice <= 1,048,576 states<br/>in-place shifts, one slice at a time"]
        U1 --> S1["states"]
        S1 --> D1["decode slice <= 1,048,576 states<br/>int64 levels written into output"]
        D1 --> W1["weights"]
        E1["R4NX encode tiles"] --> V1["Viterbi slice <= 4,000,000 candidates<br/>int32 product, in-place fp32 cost"]
        V1 --> O1["values, suffixes"]
        F1["state suffixes"] --> K1["pack slice 512 tiles<br/>in-place word weights"]
        K1 --> P2["packed int16 words"]
        F1 -.->|"invalid shape or rate"| X1["ValueError"]
        style X1 fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    end
```

| Scratch | Before | After |
| --- | --- | --- |
| `unpack_q4nx_states` / `unpack_r4nx_states` | Four whole-tensor planes beside the output: `halves`, `words`, `previous`, `window` | One leading-row slice at a time, at most 1,048,576 states; shift/or/and reuse the slice in place |
| `decode_q4nx_states` / `decode_r4nx_states` | Whole `(tiles, 64, 4)` int64 octet and level planes, plus an FP32 copy | Same arithmetic over at most 1,048,576 states; octets are updated in place and copied directly into the FP32 output slice |
| `pack_r4nx_states` | Whole-tensor bit and 32-weight word planes for every tile | 512-tile row slices; bit planes are reused in place before the int16 output copy |
| `encode_r4nx_states` | Every tile in the caller's chunk shared live `beam x suffix` candidate planes | At most 4,000,000 live candidate states per slice; the wrapped int32 product and in-place FP32 cost replace the wider planes |
| Persistent state | None | None: chunk constants only; no cache, module buffer or closure retains scratch |

The chunk sizes are fixed constants in `q4nx.py` and `r4nx.py`; there is no
environment switch or public option.  Chunking splits independent leading rows
and tiles, so the per-tile Viterbi order, tie breaks and `torch.topk` selection
are identical to the unchunked code.  No dense or dequantized weight cache is
created: the returned states and weights are the only tensors that outlive the
call, and the existing output dtypes (int64 states, int16 packed words, FP32
weights) are preserved.

Measured on an RTX 4090 (SM89) with PyTorch 2.15.0+cu132 and
`CUDA_VISIBLE_DEVICES=0`, on a shared host.  The GPU was idle during the timed
runs; other agents used the host CPU.  The helper shapes are a 4096 x 4096
layer (4096 pack tiles, 32 encode tiles), and `ExllamaV3TorchLinear` forward
uses a 1024 x 1024 projection.  CPU rows use a 1024 x 1024 layer with 1024
pack tiles and 4 encode tiles.  Latency is the median of the configured
repeats (5 on GPU, 3 on CPU); peak is the extra live allocation
(`torch.cuda.max_memory_allocated` for CUDA, profiler memory timeline for CPU).
Reproduce with
`scripts/bench_exl3_python_scratch.py` on the base and change checkouts:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
    scripts/bench_exl3_python_scratch.py --device cuda:0 --label after
PYTHONPATH=. /root/venv/bin/python scripts/bench_exl3_python_scratch.py \
    --device cpu --dim 1024 --pack-tiles 1024 --encode-tiles 4 \
    --mode functions --threads 8 --label after
```

| Case | GPU peak before -> after (MiB) | GPU latency before -> after (ms) | CPU peak before -> after (MiB) | CPU latency before -> after (ms) |
| --- | --- | --- | --- | --- |
| `q4nx` unpack | 170.0 -> 51.5 | 0.421 -> 0.377 | 10.6 -> 4.9 | 0.528 -> 0.465 |
| `q4nx` decode | 544.0 -> 128.0 | 2.182 -> 0.726 | 34.0 -> 20.0 | 4.502 -> 2.227 |
| `r4nx` unpack | 170.0 -> 51.5 | 0.419 -> 0.371 | 10.6 -> 4.9 | 0.541 -> 0.471 |
| `r4nx` decode | 464.0 -> 104.0 | 1.851 -> 0.404 | 29.0 -> 14.0 | 0.902 -> 0.202 |
| `r4nx` pack | 67.0 -> 8.7 | 0.119 -> 0.456 | 16.8 -> 8.3 | 0.274 -> 0.320 |
| `r4nx` encode kv=10 | 313.0 -> 83.5 | 102.1 -> 58.0 | 39.1 -> 11.1 | 268.6 -> 63.9 |
| `r4nx` encode kv=12 | 1236.1 -> 74.5 | 753.5 -> 219.5 | 154.5 -> 42.5 | 1621.8 -> 555.9 |
| `r4nx` encode kv=14 | 616.7 -> 79.2 | 473.9 -> 304.6 | 77.2 -> 21.1 | 157.6 -> 87.8 |
| `r4nx` encode kv=16 | 154.6 -> 42.4 | 161.3 -> 142.9 | 19.8 -> 5.5 | 81.2 -> 66.4 |
| `ExllamaV3TorchLinear` q4nx M=1 | 20.0 -> 13.0 | 0.643 -> 0.632 | n/a | n/a |
| `ExllamaV3TorchLinear` q4nx M=512 | 27.0 -> 20.0 | 0.626 -> 0.597 | n/a | n/a |
| `ExllamaV3TorchLinear` r4nx M=1 | 17.5 -> 10.2 | 0.644 -> 0.606 | n/a | n/a |
| `ExllamaV3TorchLinear` r4nx M=512 | 24.5 -> 19.1 | 0.640 -> 0.583 | n/a | n/a |

`r4nx` packing trades about 0.3 ms for its 8x smaller temporary plane; the
encode path, which dominates quantization time, is faster at every rate.
`tests/test_exl3_python_scratch.py` pins the peak bounds, forced multi-chunk
parity with the whole-tensor formulas, non-contiguous slices, empty shapes and
Viterbi chunk invariance.  Existing codebook/encoder suites
(`tests/test_exl3_r4nx_codebook.py`, `tests/kernels/test_exl3_r4nx_quant.py`
and `tests/kernels/test_exl3_q4nx_encode_reference.py`) keep the native and
oracle bit-exact checks.

## CPTC and FITQ encoder scratch

CPTC and FITQ encode independent blocks or rings and write only the final
packed payload. Their Viterbi/beam backpointers and cost tables are per-unit
scratch, so allocating them for every block or ring in one call made peak
memory scale with the whole matrix instead of a bounded working set.

```mermaid
flowchart TD
    subgraph OLD["Before"]
        O1["CPTC encode / cptc_cpu::encode / fitq_encode"] --> O2["allocate back/cost scratch for every unit"]
        O2 --> O3["one kernel launch over all units"]
    end
    subgraph NEW["After"]
        N1["CPTC encode / cptc_cpu::encode / fitq_encode"] --> N2["size chunk from scratch budget"]
        N2 --> N3["allocate back/cost scratch for chunk"]
        N3 --> N4["launch kernel with offset input/output pointers"]
        N4 --> N5{"more units?"}
        N5 -- "yes" --> N3
        N5 -- "no" --> N6["return packed payload"]
    end
```

| Encoder | Before | After |
| --- | --- | --- |
| CPTC CUDA | `back[blocks, length, prefixes]` and optional `global_cost[blocks, 2, cost_stride]` for every block | Block chunks sized to a 128 MiB scratch budget (at least one block); `back` and `global_cost` sized for the current chunk |
| CPTC CPU | `back[rows, length, prefixes]` and `costs[rows, 2, prefixes]` for every row | Row chunks sized to a 256 MiB scratch budget (at least one row) |
| FITQ CUDA | `backptr[rings * steps * keep]` int32 for every ring | Ring chunks sized to a 64 MiB backpointer budget (at least one ring) |

Each chunk launches the same kernel with offset input/output pointers and a
reused scratch allocation on the same stream. Blocks and rings are independent,
so the concatenated output is bit-identical to a single unchunked launch; the
regression compares the full call with chunk-boundary calls.

Measured on an RTX 4090 (`torch.cuda.max_memory_allocated` delta):

| Encoder call | Before | After |
| --- | --- | --- |
| CPTC CUDA, 512 blocks x 128 values, 4 bits, depth 16 | 256.5 MiB | 128.5 MiB |
| CPTC CPU, 192 rows x 128 values, 1 bit, depth 16 | 816.1 MiB | 255.1 MiB |
| FITQ CUDA, 512 rings x 256 values, t4 keep=1024 | 128.2 MiB | 64.2 MiB |

Encoder kernels are unchanged by that change.
[Tests](../tests/kernels/test_cptc_fitq_scratch.py)

## CPTC and FITQ CPU and Python residual scratch

The CPU and portable Python paths still held whole-call transients that were
independent of the output payload. The native FITQ CPU beam workspace stored a
complete per-step error table for every step in the ring even though the beam
consumes one step at a time. The Torch reference encoder evaluated every ring
at once, the FITQ rotations cloned an owned plane before their butterflies,
the CPTC no-carry argmin path ignored the encoder batch budget, and the CPTC
YAQA CPU Hadamard cloned an owned activation or output plane before the
ping-pong butterfly.

```mermaid
flowchart TD
    subgraph OLD["Before"]
        O1["FITQ CPU worker: StepCtx per ring step"] --> O2["reference encoder: all rings at once"]
        O2 --> O3["FITQ rotation: clone before butterfly"]
        O3 --> O4["CPTC argmin: all blocks in one FP32 plane"]
        O4 --> O5["CPTC YAQA: clone owned activation and output"]
    end
    subgraph NEW["After"]
        N1["FITQ CPU worker: one reusable StepCtx"] --> N2["reference encoder: 128 MiB ring chunks"]
        N2 --> N3["FITQ rotation: in-place owned butterfly"]
        N3 --> N4["CPTC argmin: 128 MiB block batches"]
        N4 --> N5["CPTC YAQA: owned Hadamard consumes the plane"]
    end
```

Each optimization is local and preserves the arithmetic order. The native
FITQ workspace builds one `StepCtx` per beam step and reuses it for the second
pass and path replay; the Torch reference encoder splits rings into independent
chunks under a 128 MiB budget and concatenates their outputs; `rotate` and
`unrotate` consume an owned contiguous plane in place; the CPTC no-carry
argmin path sizes its batch from the FP32 error plane instead of the
backpointer table; and the CPU YAQA Hadamard consumes the owned activation and
output buffers without a clone. All outputs remain bit-identical.

Measured on a shared x86-64 host (AMD Eng Sample 100-000001458-01, 320
logical CPUs; 64 Torch threads unless noted). Peak is live Torch storage from
a `TorchDispatchMode` probe, except the native FITQ workspace, which is the
`VmHWM` delta. Latency is the median of same-process alternating runs unless
noted; the host was shared with other jobs.

| Path | Peak MiB before | Peak MiB after | Median ms before | Median ms after |
| --- | ---: | ---: | ---: | ---: |
| FITQ CPU encoder workspace, 128 rings, t4 keep=1024, 64 threads | 28.9 | 23.3 | 43.3 | 38.1 |
| FITQ CPU encoder workspace, same shape, 206 threads | 55.9 | 44.9 | — | — |
| FITQ Torch reference encoder, 16 rings, t4 keep=256 | 160.6 | 100.4 | 1959.5 | 1570.1 |
| FITQ rotation, 1024 x 1024 | 14.1 | 10.1 | 6.09 | 4.32 |
| CPTC argmin encoder, 4096 blocks x 256, depth 6 | 268.0 | 136.0 | 33.75 | 33.34 |
| CPTC YAQA CPU Hadamard, 2048 x 2048 FP32 | 32.0 | 16.0 | 7.27 | 3.36 |
| CPTC YAQA CPU forward, 2048 x 2048, M=2048 | 66.1 | 50.1 | within host noise | within host noise |

The full-layer forward latency varied by more than 20% between identical
shared-host runs, so the stable latency evidence is the isolated Hadamard row.
Decode (M=1) and prefill (M=512) peaks at 2048 x 2048 are unchanged at 11.4
MiB and 19.4 MiB; the M=2048 output rotation is where the clone copy previously
set the 66.1 MiB peak. Reproduce with
`CUDA_VISIBLE_DEVICES='' PYTHONPATH=. python scripts/benchmark_cptc_fitq_cpu_scratch.py`
on the baseline and candidate trees.
[Tests](../tests/kernels/test_cptc_fitq_cpu_scratch.py)

## CPTC and FITQ inference scratch

The portable FITQ decoder materialized every tile's int64 bit windows, gather
and weighted product at once, and both FITQ and YAQA CPTC allocated full-size
FP32 activation, sign-product, butterfly and output-rotation copies. Those
transients grew with the whole layer or prefill batch even though the packed
weights are the only persistent representation.

The bit-window decoder now narrows the stream bits and gathered windows to
int32, folds the weighted sums in place, and decodes rings in chunks under a
256 MiB scratch budget. FITQ rotation consumes one owned FP32 activation copy
and runs its butterfly in place; tile outputs are written into one visible
output buffer when the output is larger than a decoded weight tile. CPTC YAQA
uses the same in-place activation/sign path, stages the FP32 output only when
the visible output exceeds one weight tile, and its CPU Hadamard uses a
ping-pong buffer instead of the three full-size intermediates of the portable
matrix multiply. Non-YAQA CPTC keeps its original tiled list because its tile
dtype already equals the visible output.

```mermaid
flowchart TD
    subgraph OLD["Before"]
        O1["x.float() * signs"] --> O2["Hadamard allocates another FP32 tensor"]
        O2 --> O3["decode_rings: full int64 bits + gather + product"]
        O3 --> O4["retain every tile and torch.cat a full copy"]
        O4 --> O5["output rotation allocates again"]
    end
    subgraph NEW["After"]
        N1["owned FP32 activation: copy, then mul_(signs) in place"] --> N2["Hadamard butterfly mutates owned tensor"]
        N2 --> N3{"decode rings in 256 MiB chunks?"}
        N3 -- yes --> N4["int32 bit windows and in-place weighted sums"]
        N3 -- no --> N4
        N4 --> N5{"output larger than one weight tile?"}
        N5 -- yes --> N6["write each tile into one visible output buffer"]
        N5 -- no --> N7["retain tiles only for small outputs"]
        N6 --> N8["in-place unrotate, bias and one final cast"]
        N7 --> N8
    end
```

Measured on an RTX 4090 with BF16 activations and synthetic packed buffers
(`torch.cuda.max_memory_allocated` delta above the pre-call baseline; median of
10 latency samples). The host CPU was shared with other jobs; both arms used
the same idle GPU and script.

| Path (4096 x 4096, M tokens) | Peak MiB before | Peak MiB after | Median ms before | Median ms after |
| --- | ---: | ---: | ---: | ---: |
| FITQ Torch, M=64 | 620.8 | 209.0 | 8.79 | 4.88 |
| FITQ Torch, M=512 | 633.0 | 223.0 | 9.31 | 5.37 |
| FITQ Torch, M=2048 | 675.0 | 271.0 | 11.82 | 7.14 |
| FITQ native CUDA, M=512 | 60.4 | 60.4 | 0.186 | 0.187 |
| CPTC fallback, M=512 | 37.1 | 37.1 | 0.738 | 0.727 |
| CPTC YAQA, M=512 | 40.1 | 40.1 | 0.800 | 0.797 |
| CPTC YAQA, M=2048 | 160.0 | 96.1 | 2.119 | 2.106 |

Portable CPU peaks (live storage bytes from a `TorchDispatchMode` probe):

| Path | Before | After |
| --- | ---: | ---: |
| FITQ Torch, 1024 x 1024, M=64 | 155.4 MiB | 52.4 MiB |
| FITQ tiled, 1024 x 512, M=2048 | 28.2 MiB | 13.8 MiB |
| CPTC YAQA, 2048 x 2048, M=2048 | 90.1 MiB | 66.1 MiB |

Outputs are bitwise identical to the baseline on the tested FITQ Torch and
CPTC paths; the native FITQ and non-YAQA CPTC paths are untouched. Reproduce
the GPU table with `PYTHONPATH=. python scripts/benchmark_cptc_fitq_forward_memory.py`.
[Tests](../tests/kernels/test_cptc_fitq_forward_scratch.py)

### CPTC native MMA split-K partial

The native CPTC MMA kernel writes one FP32 partial per K-block split into a
`[splits, rows, N]` tensor and reduces it with `output.sum(0)`. The split count
was fixed at 16 for every shape, so the partial grew with `N`: at 11008
outputs and 16 rows it held 11.4 MiB before the sum result. The split count is
now bounded by an 8 MiB partial budget, with at least one and at most 16
splits; the number of K-block groups per split is rounded up from the groups
actually present.

```mermaid
flowchart TD
    subgraph OLD["Before"]
        O1["CPTCLinear.forward rows 1..17"] --> O2["cptc_mma"]
        O2 --> O3["always 16 splits"]
        O3 --> O4["partial: splits x rows x N FP32"]
        O4 --> O5["output.sum(0)"]
    end
```

```mermaid
flowchart TD
    subgraph NEW["After"]
        N1["CPTCLinear.forward rows 1..17"] --> N2["cptc_mma"]
        N2 --> N3["max_splits = max(1, 8 MiB / rows*N*4)"]
        N3 --> N4["splits = min(16, max_splits)"]
        N4 --> N5["partial: splits x rows x N FP32"]
        N5 --> N6["output.sum(0)"]
    end
```

The kernel, launch geometry, scale application and accumulation inside a split
are unchanged. Only the partition of K-block groups into splits changes, and
the FP32 split reduction still runs on the same stream before the output is
returned. Repeated calls for one shape are deterministic.

| Path (RTX 4090, BF16) | Peak before | Peak after | Median before | Median after |
| --- | ---: | ---: | ---: | ---: |
| CPTC native 11008 x 4096, 16 rows | 11.42 MiB | 8.06 MiB | 0.296 ms | 0.292 ms |
| CPTC native 11008 x 4096, 17 rows | 12.14 MiB | 8.57 MiB | 0.412 ms | 0.411 ms |
| CPTC YAQA 11008 x 4096, 16 rows | 11.55 MiB | 10.38 MiB | 0.492 ms | 0.488 ms |
| CPTC native 4096 x 4096, 16 rows (unchanged) | 4.25 MiB | 4.25 MiB | 0.124 ms | 0.124 ms |

The 4096-wide rows keep 16 splits because their partial is already below the
budget, so they exercise the unchanged control. Latency for the two direct
rows is the interleaved 100-call median across the baseline and candidate
extensions; the YAQA row is the 15-call script median. The measured differences
are within run-to-run noise and no cell regresses. Peak is
`torch.cuda.max_memory_allocated()` above the pre-call baseline.
Reproduce with `scripts/benchmark_cptc_fitq_native_scratch.py` on each tree.
[Tests](../tests/kernels/test_cptc_fitq_native_scratch.py)

FITQ's residual native workspace was audited and left unchanged: above 64
tokens `fitq_forward` decodes the `N x K` weight operand for the vendor GEMM
and holds one `[M, N]` FP32 partial. Output-column tiling of that operand
measured 0.19 -> 0.27 ms at 4096 x 4096, M=512, and capping the small-M split
partial regressed M=64 from 0.070 to 0.086 ms on the same GPU. No bounded
change without a latency regression was accepted for that path.

## FP8 W8A8 activation quantization scratch

`TorchFP8Linear._quantize_input_for_scaled_mm` turns each activation row into
one E4M3 code and one FP32 inverse scale. The old eager path cast the whole
batch to FP32 and then allocated full-size absolute-value, product and clamp
temporaries before the final FP8 cast, so peak scratch grew with the prefill
token count. Rows are independent, so the eager path now works inside a bounded
FP32 row buffer and reuses it across chunks. The traced/compiled expression is
left unchanged.

```mermaid
flowchart TD
    subgraph OLD["Before: whole-batch FP32 temporaries"]
        O1["x_flat.to float32"] --> O2["abs().amax row scale"]
        O2 --> O3["x_work * scale_inv"]
        O3 --> O4["clamp to FP8 range"]
        O4 --> O5["cast to FP8 codes"]
    end
    subgraph NEW["After: bounded eager row chunks"]
        N1["_quantize_input_for_scaled_mm"] --> N2{"compiling?"}
        N2 -- "yes" --> N3["keep original traced expression"]
        N2 -- "no" --> N4{"elements <= 4M?"}
        N4 -- "yes" --> N5["copy to FP32 and apply in place"]
        N4 -- "no" --> N6["size chunk_rows from 32 MiB budget"]
        N6 --> N7{"rows <= chunk_rows?"}
        N7 -- "yes" --> N8["single FP32 chunk, amax/amin, in-place scale"]
        N7 -- "no" --> N9["allocate FP8 codes, scales and one FP32 chunk"]
        N9 --> N10["copy rows into chunk, amax/amin, in-place scale"]
        N10 --> N11["copy chunk into FP8 codes and scale slots"]
        N11 --> N12{"more rows?"}
        N12 -- "yes" --> N10
        N12 -- "no" --> N13["return codes and scales"]
    end
```

| Path | Before | After |
| --- | --- | --- |
| Small batch (`rows * cols <= 4 Mi elements`) | FP32 copy plus full-size abs, product and clamp temporaries | FP32 copy scaled and clamped in place; one abs-max pass |
| Long prefill | Full-size FP32 copy, abs, product and clamp temporaries for every row | One reusable FP32 row buffer capped at 32 MiB; one FP8 output and one FP32 scale vector |
| `torch.compile` / `torch.export` trace | Original expression | Original expression, unchanged |

The row max uses `max(amax, -amin)` instead of materializing `abs()` for the
chunked path, which is identical for finite, infinite, signed-zero and NaN
rows. Each chunk writes its own disjoint output rows, so codes and scales stay
bit-identical to the unchunked call.

Measured on an RTX 4090 (`torch.cuda.max_memory_allocated` delta around the
call; alternating A/B timing, 3.0% noise floor):

| Workload | Before | After |
| --- | --- | --- |
| `_quantize_input_for_scaled_mm`, 4096 x 4096 BF16 | 192.0 MiB / 621 us | 48.1 MiB / 224 us |
| `_quantize_input_for_scaled_mm`, 8192 x 4096 BF16 | 384.0 MiB / 1394 us | 64.1 MiB / 444 us |
| `TorchFP8Linear` forward, 4096 x 4096 x 4096 BF16 | 192.0 MiB / 2236 us | 48.2 MiB / 1859 us |
| Four-layer 4096 x 4096 stack, 2048 tokens BF16 | 112.0 MiB / 3833 us | 56.0 MiB / 3712 us |

On an RTX 5090 (SM 12.0), the 4096 x 4096 quantizer peak drops from 192.0 MiB to
48.1 MiB (266.7 us to 185.8 us) and the full 4096 x 4096 forward drops from
192.0 MiB to 48.1 MiB (644.4 us to 592.2 us). Inference outputs are bit-identical.
[Tests](../tests/kernels/test_fp8_w8a8_quantize_scratch.py)

## FP8 decode, wide-fallback and lean-prescale scratch

`TorchFP8Linear` decodes packed FP8 codes per forward. Three paths used to
materialise a whole-layer plane beside the visible output:

* `_dequantize_native` / `_dequantize_cpu` widened the entire `N x K` weight to
  FP32, applied an expanded block-scale plane, and made a second contiguous
  `[in, out]` copy for `dequantize_weight`.
* `_forward_wide_matmul` held a full FP32 intermediate and a full FP64 weight
  plane; the W8A8 block fallback in `_forward_quantized_wide_matmul` held a full
  FP64 weight plane.
* `_prescale_lean_activations` held a full magnitude plane, mask plane, two full
  part planes, and the concatenated two-part operand.

The weight rows, output columns and activation rows are independent, so each
path now decodes or scales bounded slices and fills the caller-visible output
directly. The budgets are module constants, not environment switches:
`_FP8_DECODE_SCRATCH_BYTES` (8 MiB), `_FP8_WIDE_SCRATCH_BYTES` (24 MiB),
`_FP8_W8A8_BLOCK_SCRATCH_BYTES` (64 MiB) and `_FP8_PRESCALE_SCRATCH_BYTES`
(8 MiB). No decoded weight or scratch tensor is retained on the module.

```mermaid
flowchart LR
    subgraph DEC["Before: full weight and scale planes"]
        A["dequantize_weight"] --> B["_dequantize_native<br/>FP32 full N x K plane"]
        B --> C["expanded N x K block scale"]
        C --> D["transpose().contiguous()<br/>second full plane"]
        A --> E["_dequantize_cpu"]
        E --> F["full FP32 result"]
        F --> G["expanded N x K block scale"]
        G --> H["transpose().contiguous()<br/>second full plane"]
    end
    subgraph WIDE["Before: full FP64 wide fallback"]
        I["_forward_wide_matmul"] --> J["FP32 full plane"]
        J --> K["FP64 full N x K plane"]
        K --> L["FP64 matmul"]
        M["_forward_quantized_wide_matmul<br/>block FP64 fallback"] --> K
    end
    subgraph PRE["Before: full prescale parts"]
        N["_prescale_lean_activations"] --> O["magnitude M x K"]
        O --> P["mask M x K"]
        P --> Q["large_part and small_part"]
        Q --> R["torch.cat 2M x K"]
    end
```

```mermaid
flowchart LR
    subgraph DEC["After: bounded decode"]
        A["TorchFP8Linear.dequantize_weight"] --> B["_dequantize_native / _dequantize_cpu"]
        B --> C["row chunks sized by _FP8_DECODE_SCRATCH_BYTES"]
        C --> D["_decode_weight_chunk<br/>FP32 or FP64 chunk"]
        C --> E["_expanded_scale_chunk<br/>compact block grid per chunk"]
        D --> F["fill the [in, out] output directly"]
    end
    subgraph WIDE["After: bounded wide fallback"]
        G["_forward_wide_matmul"] --> H["output-column chunks<br/>budget _FP8_WIDE_SCRATCH_BYTES"]
        H --> I["_decode_weight_chunk FP64"]
        I --> J["per-chunk matmul, scale, bias and cast"]
        K["_forward_quantized_wide_matmul<br/>block FP64"] --> L["output-column chunks<br/>budget _FP8_W8A8_BLOCK_SCRATCH_BYTES"]
        L --> I
    end
    subgraph PRE["After: bounded prescale"]
        M["_prescale_lean_activations"] --> N["one 2M x K combined output"]
        N --> O["row chunks sized by _FP8_PRESCALE_SCRATCH_BYTES"]
        O --> P["magnitude and mask per chunk"]
        P --> Q["fill large and small halves in place"]
    end
```

The two-part lean operand is still a single contiguous `2M x K` tensor in
`[large; small]` order, and the per-row restore vector is still FP32 `(M, 1)`.
Chunked decode and prescale are bit-identical to the previous formulas. The
FP64 wide fallback keeps each output column's full reduction in FP64 and casts
once into the activation dtype; changing the output-column tile can move the
last FP64 bits of a GEMM (measured maximum `1.1e-13` on a 4096-wide product),
while the activation-dtype output is unchanged on the tested shapes. Allocation
failure propagates as before; no fallback retains a larger scratch tensor.

| Path | Before | After |
| --- | --- | --- |
| `_dequantize_native`, `_dequantize_cpu` | Full FP32 decode, full expanded block scale, then a second transposed contiguous plane | Row chunks fill the `[in, out]` output directly; compact block scales expand only for the chunk |
| `_forward_wide_matmul` | Full FP32 plane then full FP64 `N x K` plane | Output-column chunks decoded in FP64 under the 24 MiB budget |
| `_forward_quantized_wide_matmul` block FP64 | Full FP64 `N x K` plane | Output-column chunks under the 64 MiB budget |
| `_prescale_lean_activations` | Magnitude, mask, two part planes, then `torch.cat` | One `2M x K` combined allocation filled from bounded row chunks |

Measured on an RTX 5090 (torch 2.15.0+cu132, Triton 3.9.0). Peak is
`torch.cuda.max_memory_allocated` delta (CUDA) or sampled `VmRSS` delta (CPU);
latency is synchronized repeated median. CPU rows use `OMP_NUM_THREADS=1
MKL_NUM_THREADS=1`. Command:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. \
  /root/venv/bin/python scripts/bench_fp8_forward_scratch.py --rounds 5
```

| Workload | Before | After |
| --- | --- | --- |
| CUDA wide FP64 fallback, 4096 x 4096, M=1 FP16 | 192.0 MiB / 0.458 ms | 24.2 MiB / 0.308 ms |
| CUDA wide FP64 fallback, 4096 x 4096, M=2048 FP16 | 264.2 MiB / 56.39 ms | 110.2 MiB / 56.38 ms |
| CUDA W8A8 block FP64 fallback, 4096 x 4096, M=128 BF16 | 256.5 MiB / 4.14 ms | 79.1 MiB / 3.98 ms |
| CUDA non-divisible block forward, 4097 x 4097, M=1 BF16 | 196.1 MiB / 0.531 ms | 56.2 MiB / 0.396 ms |
| CUDA non-divisible block forward, 4097 x 4097, M=1 FP32 | 196.1 MiB / 0.558 ms | 88.3 MiB / 0.312 ms |
| CUDA row FP32 forward, 4096 x 4096, M=1 | 128.0 MiB / 0.346 ms | 80.0 MiB / 0.214 ms |
| CPU lean prescale, 4096 x 4096 BF16 | 207.9 MiB / 141.8 ms | 64.0 MiB / 78.5 ms |
| CPU non-divisible block dequant, 4097 x 4097 FP32 | 196.1 MiB / 158.8 ms | 64.0 MiB / 96.1 ms |
| CPU non-divisible block forward, 4097 x 4097, M=1 BF16 | 196.1 MiB / 149.7 ms | 64.0 MiB / 93.4 ms |
| CPU row dequant, 4096 x 4096 FP32 | 128.0 MiB / 130.1 ms | 64.0 MiB / 115.0 ms |
| CPU row dequant, 4096 x 4096 BF16 | 128.0 MiB / 135.9 ms | 32.0 MiB / 106.1 ms |

Controls on the same command are unchanged: the W8A8 block single-pass path
(76.6 MiB / 0.310 ms), the lean row BF16 path (88.1 MiB / 0.455 ms) and the
block single-pass decode (44.1 MiB / 0.069 ms) keep their before numbers.

The [forward dtype contract](../contracts/kernel/forward-dtype.md) is unchanged:
chunking is internal to one call, output dtype equals the activation dtype, and
no dtype-keyed cache or post-forward cast is introduced. The
[deterministic ordering contract](../contracts/quantization/deterministic-ordering.md)
is unaffected because these paths perform no sorting or top-k selection. Every
decoded chunk is local to its call; no decoded or expanded weight survives the
forward.

For the current CUDA launch and historical Triton spill measurements, see
[BitBLAS conversion module lifetime and FP8 lean-prescale launch scratch](#bitblas-conversion-module-lifetime-and-fp8-lean-prescale-launch-scratch).

The native lean epilogue's whole-layer code cast and FP32 product are now
bounded by output-column tiles; see
[FP8 lean output-column tiling](#fp8-lean-output-column-tiling).

[Tests](../tests/kernels/test_fp8_forward_scratch_bounds.py)

## FP8 lean output-column tiling

The native BF16 FP8 lean W8A16 path in
[`_forward_lean_scaled_matmul`](../gptqmodel/nn_modules/qlinear/fp8.py)
cast the whole `[N, K]` FP8 weight into the activation dtype and held one
`[M, N]` FP32 GEMM product before the
[`cutlass_fp8_lean_epilogue`](../gptqmodel_ext/fp8/epilogue.cu) scale/bias
pass.  On a 14336 x 4096 layer the cast alone was 112 MiB on every decode
call, and a 2048-row prefill held the 112 MiB cast, a 112 MiB product and a
56 MiB output together.

Output columns are independent in the reduction `y[m, n] = sum_k x[m, k] *
code[n, k]`.  `_lean_tile_columns` now selects a power-of-two output-column
width (`4096`, `2048`, `1024`, ...) under two per-call budgets:
48 MiB total / 32 MiB code panel for `rows <= 256`, and 64 MiB total / 64 MiB
code panel above that.  `fp8_lean_epilogue_tiled` casts, GEMMs and epilogues
one panel at a time and writes into the strided output view
`out[:, start:stop]`.  The epilogue kernel takes an explicit output row stride
`os`, so no copy or second output allocation is needed.  The prescaled
activation operand and the returned output stay whole; the tiled code panel
and FP32 product are the bounded scratch.

```mermaid
flowchart LR
    subgraph OLD["Before: whole-layer cast and product"]
        W0["weight FP8 N x K"] --> C0["codes = weight.to(activation dtype)<br/>N x K BF16, 2 B per weight"]
        X0["x_flat M x K"] --> P0["fp8_lean_prescale<br/>scaled M x K BF16 + restore M FP32"]
        P0 --> MM0["torch.mm full M x N FP32 product"]
        C0 --> MM0
        MM0 --> E0["fp8_lean_epilogue<br/>BF16 output M x N"]
        C0 --> E0
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: bounded output-column panels"]
        X1["x_flat M x K"] --> P1["fp8_lean_prescale once<br/>scaled M x K + restore M"]
        W1["weight FP8 N x K"] --> T1{"_lean_tile_columns<br/>full panel fits budget?"}
        P1 --> T1
        T1 -- "yes" --> F1["full cast + one GEMM + epilogue"]
        T1 -- "no: power-of-two width" --> L1["fp8_lean_epilogue_tiled"]
        L1 --> C1["per tile: weight[start:stop].to(dtype)<br/>codes C x K BF16"]
        C1 --> MM1["torch.mm activations x codes.T<br/>FP32 M x C product"]
        MM1 --> E1["cutlass_fp8_lean_epilogue<br/>out[:, start:stop], row stride os"]
        E1 --> MORE1{"more tiles?"}
        MORE1 -- "yes" --> C1
        MORE1 -- "no" --> OUT1["returned contiguous BF16 M x N out"]
        F1 --> OUT1
        BAD1["unsupported device/width or bad stride"] -.->|"raise"| ERR1["RuntimeError / ValueError"]
    end
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class BAD1,ERR1 failure
```

Unsupported device/width still fails closed inside the native helper (the
caller's gate keeps it on the Torch prescale path).  The tile width depends
only on `(rows, out_features, in_features)`, never on tensor values, so the
launch pattern is deterministic and CUDA-graph capturable.  Splitting output
columns leaves each dot product's reduction independent, but the GEMM tile
shape can select a different cuBLAS reduction order; measured BF16 outputs
differ from the full-width path by at most one BF16 ULP on random fixtures
(0.027% of elements on 8192 x 4096 x 2048), and FP64-oracle error is
unchanged.  No tile or cast tensor is retained after the call.

Measured on an idle RTX 4090 (SM 89, `torch 2.15.0+cu132`, Triton 3.9.0,
CUDA 13.2) with `CUDA_VISIBLE_DEVICES=0` on a shared host; the other GPUs were
idle when checked, and no exclusive GPU lock was taken.  Peak is the
`torch.cuda.max_memory_allocated` delta over the resident module and input,
including the required output tensor; latency is the interleaved
`scripts/bench_ab.py` median (6-8 rounds, 20 iterations).  Command:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
  scripts/bench_fp8_lean_scratch.py --rounds 8 --iters 20
```

| Layer N x K | M | Peak before | Peak after | Median before | Median after | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 14336 x 4096 | 1 | 120.19 MiB | 40.18 MiB | 0.3296 ms | 0.2779 ms | 1.19x faster |
| 14336 x 4096 | 2048 | 280.01 MiB | 112.13 MiB | 1.7337 ms | 1.3910 ms | 1.25x faster |
| 11008 x 4096 | 1 | 94.18 MiB | 40.17 MiB | 0.2537 ms | 0.2091 ms | 1.21x faster |
| 11008 x 4096 | 2048 | 215.01 MiB | 99.13 MiB | 1.3477 ms | 1.0936 ms | 1.23x faster |
| 4096 x 14336 | 1 | 120.17 MiB | 36.16 MiB | 0.3324 ms | 0.2776 ms | 1.20x faster |
| 4096 x 14336 | 2048 | 208.13 MiB | 116.13 MiB | 1.7067 ms | 1.7401 ms | within noise |
| 4096 x 11008 | 1 | 94.16 MiB | 29.66 MiB | 0.2540 ms | 0.2151 ms | 1.18x faster |
| 4096 x 11008 | 2048 | 169.13 MiB | 126.13 MiB | 1.3268 ms | 1.3380 ms | within noise |
| 4096 x 4096 | 1 | 40.15 MiB | 40.15 MiB | 0.0904 ms | 0.0904 ms | unchanged (under budget) |
| 4096 x 4096 | 2048 | 88.13 MiB | 72.13 MiB | 0.5049 ms | 0.4280 ms | 1.18x faster |

No measured cell regressed beyond the 3-6% noise floor.  The 4096 x 4096
decode layer stays on the single-panel path because its 32 MiB code panel is
already inside the 48 MiB small-row budget; wider layers and long prefills
split.  The prescaled activation operand is still `M x K`; it is reused by
every output-column tile and is not duplicated per tile.

[Tests](../tests/kernels/test_fp8_lean_tile_scratch.py),
[Benchmark](../scripts/bench_fp8_lean_scratch.py)

## FP8 block-scale decode output-column tiling

The block-scale single-pass decode in
[`_forward_block_decode`](../gptqmodel/nn_modules/qlinear/fp8.py) used to
materialise the whole `[N, K]` decoded weight in the activation dtype and hold
its whole `[M, N]` FP32 GEMM product beside it.  On a 14336 x 4096 layer that
was a 112 MiB decoded weight and a 112 MiB FP32 product at M = 2048; the FP32
product was then cast to the activation dtype.  Output columns are independent
in the reduction `y[m, n] = sum_k x[m, k] * code[n, k] / scale[n // 128,
k // 128]`, so the decode now works in output-column panels.

`_block_decode_tile_columns` selects a block-row-aligned panel width under one
80 MiB combined budget for the decoded panel and its FP32 product.  It prefers
the measured widths (`5120`, `4096`, `2048` down to `128`) and falls back to a
block-aligned width for unusual block rows.  When the full weight already fits
the budget, the original single-GEMM path runs unchanged; when it does not,
each panel's decoded weight and product are released before the next panel is
allocated.  The output stays whole and contiguous, and a non-tileable bias
(more than one leading axis) keeps the full-width path.

```mermaid
flowchart LR
    subgraph OLD["Before: whole-weight single-pass decode"]
        W0["weight FP8 N x K"] --> D0["fp8_block_decode whole weight<br/>decoded N x K in activation dtype"]
        S0["scale grid"] --> D0
        D0 --> G0["matmul_fp32_reduce<br/>FP32 M x N product"]
        X0["x_flat M x K"] --> G0
        G0 --> R0["BF16 repair / cast<br/>output M x N"]
        D0 --> R0
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: bounded output-column panels"]
        W1["weight FP8 N x K"] --> T1{"_block_decode_tile_columns<br/>full panel fits budget?"}
        T1 -- "yes" --> F1["full decode + one GEMM + repair"]
        T1 -- "no: block-aligned width" --> L1["panel loop start..stop"]
        L1 --> D1["fp8_block_decode weight[start:stop]<br/>scale rows [start/br : stop/br]"]
        S1["scale grid"] --> D1
        D1 --> G1["matmul_fp32_reduce<br/>FP32 M x width product"]
        X1["x_flat M x K"] --> G1
        G1 --> R1["per-panel BF16 repair when needed"]
        R1 --> O1["out[:, start:stop].copy_"]
        O1 --> MORE1{"more panels?"}
        MORE1 -- "yes" --> L1
        MORE1 -- "no" --> OUT1["return contiguous M x N out"]
        F1 --> OUT1
        BAD1["non-tileable bias"] -.->|"keep full-width path"| F1
    end
```

The tile width depends only on `(rows, out_features, in_features, dtype,
block_rows)`, never on tensor values, so the launch pattern is deterministic
and CUDA-graph capturable.  Each panel's dot product has its own reduction, so
the GEMM tile shape can select a different cuBLAS reduction order; measured
BF16 outputs differ from the full-width path by at most one BF16 ULP on random
fixtures, and FP64-oracle error is unchanged.  No decoded panel or FP32
product is retained after the call, and the differentiable path concatenates
the panel outputs so autograd still differentiates through every panel.

Measured on idle RTX 4090 (SM 89) and RTX 5090 (SM 120) devices
(`torch 2.15.0+cu132`, Triton 3.9.0, CUDA 13.2) on a shared host; no exclusive
GPU lock was taken.  Peak is the `torch.cuda.max_memory_allocated` delta over
the resident module and input, including the required output tensor; latency
is the interleaved `scripts/bench_ab.py` median (5 rounds, 10 iterations,
3.0% measured noise floor).  Command:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
  scripts/bench_fp8_block_scratch.py --rounds 5 --iters 10
```

| Device | Layer N x K | M | Peak before | Peak after | Median before | Median after | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ----------- |
| RTX 4090 | 4096 x 4096 | 1 | 0.01 MiB | 0.01 MiB | 0.0292 ms | 0.0293 ms | unchanged (fused GEMV) |
| RTX 4090 | 4096 x 4096 | 16 | 0.12 MiB | 0.12 MiB | 0.0306 ms | 0.0306 ms | within noise |
| RTX 4090 | 4096 x 4096 | 512 | 48.12 MiB | 48.12 MiB | 0.1280 ms | 0.1287 ms | unchanged (fits budget) |
| RTX 4090 | 4096 x 4096 | 2048 | 80.00 MiB | 80.00 MiB | 0.4716 ms | 0.4696 ms | within noise |
| RTX 4090 | 14336 x 4096 | 512 | 154.00 MiB | 72.12 MiB | 0.5775 ms | 0.5496 ms | 1.05x faster |
| RTX 4090 | 14336 x 4096 | 2048 | 280.00 MiB | 156.00 MiB | 1.6706 ms | 1.6861 ms | within noise |
| RTX 5090 | 4096 x 4096 | 1 | 0.01 MiB | 0.01 MiB | 0.0280 ms | 0.0281 ms | unchanged (fused GEMV) |
| RTX 5090 | 4096 x 4096 | 16 | 0.12 MiB | 0.12 MiB | 0.0288 ms | 0.0287 ms | within noise |
| RTX 5090 | 4096 x 4096 | 512 | 72.00 MiB | 72.00 MiB | 0.1448 ms | 0.1453 ms | within noise |
| RTX 5090 | 4096 x 4096 | 2048 | 96.00 MiB | 96.00 MiB | 0.4094 ms | 0.4101 ms | within noise |
| RTX 5090 | 14336 x 4096 | 1 | 0.03 MiB | 0.03 MiB | 0.0399 ms | 0.0400 ms | unchanged (fused GEMV) |
| RTX 5090 | 14336 x 4096 | 16 | 0.44 MiB | 0.44 MiB | 0.0402 ms | 0.0400 ms | within noise |
| RTX 5090 | 14336 x 4096 | 512 | 172.00 MiB | 96.00 MiB | 0.4467 ms | 0.4187 ms | 1.07x faster |
| RTX 5090 | 14336 x 4096 | 2048 | 280.00 MiB | 168.00 MiB | 1.2922 ms | 1.3208 ms | within noise |

Small-M decode still takes the fused W8A16 GEMV, so its peak and latency are
unchanged.  The 4096 x 4096 layer at M = 512 and 2048 fits its 80 MiB panel
budget and stays on the single-GEMM path; wider layers and long prefills split.

[Tests](../tests/kernels/test_fp8_block_decode_tile_scratch.py),
[Benchmark](../scripts/bench_fp8_block_scratch.py)

## FP8 W8A8 per-token epilogue and wide-fallback row tiling

`TorchFP8Linear._forward_quantized_wide_matmul` serves the explicit per-token
W8A8 payloads.  Two full-plane FP64 temporaries remained beside the bounded
weight panels:

* The block-scale fast branch computed its FP32 GEMM product, then allocated a
  full `[M, N]` FP64 plane (`output.double()`), multiplied by `scale_a`, added
  the bias and rounded once.  The FP32 activation plane also stayed referenced
  through that epilogue.
* The block-scale FP64 wide fallback, taken when the decoded-weight bound
  cannot prove an FP32 product range, materialised the full `[M, K]` FP64
  activation plane, one `[M, chunk_cols]` FP64 product per output-column
  chunk, and accumulated every cast chunk in `parts` before `torch.cat`
  created a second `[M, N]` output plane.

Rows are independent in the per-token scale, bias and output rounding, so
`_scale_per_token_output` now converts one bounded row slice of the FP32
product to FP64 (`_FP8_W8A8_EPILOGUE_SCRATCH_BYTES`, 24 MiB), applies
`scale_a`, any row/tensor weight scale and the bias, and copies the rounded
result into the activation-dtype output.  The wide fallback keeps its original
whole-batch path when the FP64 activation plane fits
`_FP8_W8A8_WIDE_ROW_BYTES` (128 MiB).  Above that it slices rows into
1024-row-aligned chunks sized under the same budget, decodes each FP64 weight
column chunk once, and writes every row slice straight into a preallocated
activation-dtype output, avoiding both the full FP64 activation plane and the
`parts`/`torch.cat` copy.  The weight chunk budget
(`_FP8_W8A8_BLOCK_SCRATCH_BYTES`, 64 MiB) is unchanged.

```mermaid
flowchart LR
    subgraph FAST_OLD["Before: full FP64 epilogue plane"]
        X0["x_q M x K FP8"] --> A0["x_q.float()<br/>M x K FP32"]
        A0 --> D0["_forward_block_decode<br/>M x N FP32 output"]
        D0 --> E0["output.double()<br/>M x N FP64 plane"]
        E0 --> S0["mul scale_a and add bias"]
        S0 --> C0["round to activation dtype"]
    end
    subgraph WIDE_OLD["Before: full FP64 activation plane and cat"]
        W0["x_q M x K FP8"] --> XW0["x_q.double()<br/>M x K FP64 plane"]
        XW0 --> M0["per column chunk: mm<br/>M x chunk_cols FP64"]
        M0 --> P0["cast chunk to activation dtype<br/>append to parts"]
        P0 --> C0W["torch.cat parts<br/>second M x N output plane"]
    end
```

```mermaid
flowchart LR
    subgraph FAST_NEW["After: bounded epilogue rows"]
        X1["x_q M x K FP8"] --> A1["x_q.float()<br/>M x K FP32"]
        A1 --> D1["_forward_block_decode<br/>M x N FP32 output"]
        D1 --> E1["_scale_per_token_output<br/>row slice under 24 MiB"]
        E1 --> S1["FP64 scale_a, weight scale and bias"]
        S1 --> C1["copy into activation-dtype out"]
    end
    subgraph WIDE_NEW["After: bounded wide rows"]
        W1["x_q M x K FP8"] --> T1{"M x K x 8 exceeds 128 MiB?"}
        T1 -- "no" --> OLD1["original single FP64 plane<br/>per-column parts + cat"]
        T1 -- "yes" --> R1["1024-row aligned slices"]
        R1 --> XW1["x_q row slice double<br/>bounded FP64 activation"]
        W1 --> WCOL["per column chunk: decode FP64 weight once"]
        WCOL --> MM1["mm row slice by weight chunk"]
        XW1 --> MM1
        MM1 --> SC1["scale_a, bias and cast<br/>into out row slice"]
    end
```

| Path | Before | After |
| --- | --- | --- |
| Block W8A8 fast-branch epilogue | Full `[M, N]` FP64 plane beside the FP32 product, activation and output planes | FP64 plane bounded to a row slice under 24 MiB; `copy_` casts straight into the activation-dtype output |
| Block W8A8 wide fallback, `M x K x 8 > 128 MiB` | Full `[M, K]` FP64 activation plane, full-`M` FP64 product per column chunk, and `parts` plus `torch.cat` output copy | 1024-row-aligned FP64 slices under 128 MiB, one decoded weight chunk reused across rows, and direct writes into the preallocated output |
| Block W8A8 wide fallback, smaller activation plane | Full FP64 activation plane and `parts` + `torch.cat` | Unchanged (kept to preserve small-M decode latency) |

The FP64 scale, bias and rounding order is unchanged, so the fast-branch
epilogue is bitwise identical across row slice sizes.  The wide fallback's row
slicing can change the FP64 GEMM tile shape; on the measured shapes the final
activation-dtype output remained bitwise identical.  The tile width depends
only on shape, dtype and block rows, never on tensor values, so the path stays
deterministic and CUDA-graph capturable.  No transient tensor is retained on
the module, and the
[forward dtype contract](../contracts/kernel/forward-dtype.md) is unchanged.

Measured on RTX 4090 (SM 89, `CUDA_VISIBLE_DEVICES=3`) and RTX 5090 (SM 120,
`CUDA_VISIBLE_DEVICES=2`), `torch 2.15.0+cu132`, Triton 3.9.0, CUDA 13.2, on a
shared host.  The selected GPUs were idle at the start of each run; no
exclusive GPU lock was taken.  Peak is the `torch.cuda.max_memory_allocated`
delta over the resident module and input, including the required output.  Peak
before is measured on the base commit worktree; peak after is the candidate
run.  Latency is the interleaved `scripts/bench_ab.py` median (5 rounds, 8
iterations for M <= 128, 4 iterations above; 3.0% measured noise floor from
`scripts/bench_ab.py --self-check --rounds 6 --iters 20`).  The benchmark's
baseline arm restores the old row budgets only, so it can report a lower fast
4096 x 4096 peak than the base commit because the candidate also releases the
FP32 activation plane before the epilogue.  Command:

```bash
CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. /root/venv/bin/python \
  scripts/bench_fp8_block_w8a8_scratch.py --rounds 5 --iters 8
```

| Device | Layer N x K | M | Peak before | Peak after | Median before | Median after | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| RTX 4090 | 4096 x 4096 | 1 | 72.16 MiB | 72.16 MiB | 0.2103 ms | 0.2100 ms | within noise |
| RTX 4090 | 4096 x 4096 | 16 | 72.69 MiB | 72.69 MiB | 0.2456 ms | 0.2461 ms | within noise |
| RTX 4090 | 4096 x 4096 | 128 | 76.63 MiB | 76.63 MiB | 0.3800 ms | 0.3795 ms | within noise |
| RTX 4090 | 4096 x 4096 | 2048 | 136.01 MiB | 128.13 MiB | 2.1655 ms | 2.0470 ms | 1.058x faster |
| RTX 4090 | 8192 x 4096 | 2048 | 232.01 MiB | 160.13 MiB | 4.3998 ms | 4.0440 ms | 1.088x faster |
| RTX 4090 | 4096 x 14336 | 1/16/128 | unchanged | unchanged | unchanged | unchanged | within noise |
| RTX 4090 | 4096 x 14336 | 2048 | 244.13 MiB | 244.13 MiB | 6.4957 ms | 6.4975 ms | within noise |
| RTX 4090 (wide) | 4096 x 4096 | 1/128 | 72.18/79.13 MiB | 72.18/79.13 MiB | unchanged | unchanged | within noise |
| RTX 4090 (wide) | 4096 x 4096 | 2048 | 184.13 MiB | 184.13 MiB | 56.8875 ms | 56.8737 ms | within noise |
| RTX 4090 (wide) | 4096 x 4096 | 8192 | 520.16 MiB | 264.16 MiB | 225.1840 ms | 224.8851 ms | within noise |
| RTX 4090 (wide) | 4096 x 14336 | 2048 | 338.13 MiB | 228.13 MiB | 198.8792 ms | 200.5624 ms | within noise (1% slower) |
| RTX 4090 (wide) | 8192 x 4096 | 2048 | 200.13 MiB | 200.13 MiB | 113.6070 ms | 113.6313 ms | within noise |
| RTX 5090 | 4096 x 4096 | 2048 | 136.01 MiB | 128.13 MiB | 2.1986 ms | 2.0890 ms | 1.052x faster |
| RTX 5090 | 8192 x 4096 | 2048 | 232.01 MiB | 160.13 MiB | 4.4707 ms | 4.0419 ms | 1.106x faster |
| RTX 5090 | 4096 x 14336 | 2048 | 244.13 MiB | 244.13 MiB | 6.4990 ms | 6.3926 ms | within noise |
| RTX 5090 (wide) | 4096 x 4096 | 128/2048 | 79.13/184.13 MiB | 79.13/184.13 MiB | unchanged | unchanged | within noise |
| RTX 5090 (wide) | 4096 x 14336 | 2048 | 338.13 MiB | 228.13 MiB | 197.4356 ms | 199.1552 ms | within noise (0.9% slower) |
| RTX 5090 (wide) | 8192 x 4096 | 2048 | 200.13 MiB | 200.13 MiB | 112.8692 ms | 112.8672 ms | within noise |

The wide 4096 x 4096 M = 8192 row was measured separately with
`--shapes 4096x4096 --wide-rows 8192 --rounds 4 --iters 2` (3.0% noise floor).
Small-M decode cells keep their original peaks and latency; only the row-slice
thresholds change.

The peak bounds, row-slice bitwise parity, FP64 oracle, and CUDA-graph replay
are pinned by `test_fp8_w8a8_block_fast_epilogue_bounds_fp64_plane`,
`test_fp8_w8a8_block_wide_row_chunks_bound_activation_plane`,
`test_fp8_w8a8_epilogue_row_chunks_are_bitwise_identical`,
`test_fp8_w8a8_block_wide_row_chunks_match_unbounded`, and
`test_fp8_w8a8_row_slices_are_cuda_graph_capturable` in
[tests/kernels/test_fp8_forward_scratch_bounds.py](../tests/kernels/test_fp8_forward_scratch_bounds.py).

[Tests](../tests/kernels/test_fp8_forward_scratch_bounds.py),
[Benchmark](../scripts/bench_fp8_block_w8a8_scratch.py)

## FP4 and NVFP4 transient scratch

The portable NVFP4 activation encoder (`nvfp4_input`) cast a whole prefill
batch to FP32 and ran the block-scale search with several full-size FP32 block
temporaries. The wide fallbacks of `TorchFP4Linear` and `NVFP4Linear` decoded
one output-channel tile, retained every FP32 product piece, concatenated them,
and allocated another full-size FP32 output for the bias add.

Rows are independent in the activation encoder and output channels are
independent in the wide fallbacks, so both now work in bounded chunks or tiles.
The encoder keeps one 16 MiB FP32 row chunk and writes packed codes and E4M3
scales into preallocated outputs; small batches stay on the single-pass path.
The wide fallbacks bound both the decoded weight tile and the wide product tile
to 16 MiB, write each product straight into the output, add the bias in place,
and for FP4 round each tile directly into the activation-dtype output.

```mermaid
flowchart LR
    subgraph OLD["Before: whole-batch and concatenated outputs"]
        X0["x: rows x K"] --> B0["x.float() whole batch"]
        B0 --> S0["block-scale search<br/>full-size FP32 temporaries"]
        S0 --> P0["packed codes + scales"]
        W0["packed weights"] --> D0["decode 64 MiB output-channel tile"]
        D0 --> M0["FP32 mm piece"]
        M0 --> C0["retain all pieces, then torch.cat"]
        C0 --> A0["out-of-place bias add"]
        A0 --> R0["cast to activation dtype"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: bounded rows and in-place output tiles"]
        X1["x: rows x K"] --> B1{"rows * K <= 4 Mi elements?"}
        B1 -- "yes" --> S1["single-pass encoder"]
        B1 -- "no" --> C1["row chunks sized to a 16 MiB FP32 working set"]
        C1 --> S2["block-scale search on one chunk"]
        S2 --> P1["write codes and scales into preallocated outputs"]
        W1["packed weights"] --> D1["decode tile bounded by 16 MiB"]
        D1 --> M1["FP32 mm piece"]
        M1 --> A1["add bias in place on the tile"]
        A1 --> O1["write into preallocated activation-dtype output"]
        O1 --> R1["FP4: copy_ rounds once per tile<br/>NVFP4: FP32 output kept for range repair"]
    end
```

| Path | Previous lifetime | Current lifetime |
| --- | --- | --- |
| `nvfp4_input` activation blocks | Whole-batch FP32 `blocks` and block-scale temporaries | One 16 MiB FP32 row chunk; outputs written in place |
| `NVFP4Linear._wide_forward` | 64 MiB decoded tile, all product pieces, concatenated output, bias-add output | 16 MiB decode/product tiles written into one output; in-place bias |
| `TorchFP4Linear._wide_forward` | Same retained pieces plus a final activation-dtype cast | 16 MiB decode/product tiles cast directly into the activation-dtype output |

Chunking rows or output channels does not change per-block or per-channel
arithmetic, so both paths stay bit-identical to the unbounded implementation.
The chunked encoder matches the single-pass output byte for byte across every
recipe, strided inputs and chunk boundaries; the tiled wide fallbacks match the
pre-change implementation bitwise and an independent dense oracle within the
`2e-3` inference limit.

Measured on an idle RTX 4090 (SM89, torch 2.15.0+cu132, Triton 3.9.0) with
`torch.cuda.max_memory_allocated` deltas and the alternating
`scripts/bench_ab.py` protocol (A/A noise floor 3.0%):

| Workload | Before peak | After peak | Before median | After median | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| `nvfp4_input`, 4096 x 4096 BF16 | 693.0 MiB | 184.5 MiB | 20.44 ms | 11.59 ms | 1.76x faster |
| `NVFP4Linear._wide_forward`, 2048 x 4096 to 14336 BF16 | 368.0 MiB | 224.0 MiB | 9.80 ms | 8.33 ms | 1.18x faster |
| `TorchFP4Linear._wide_forward`, 2048 x 4096 to 14336 BF16 | 576.0 MiB | 232.0 MiB | 12.31 ms | 8.92 ms | 1.38x faster |

The benchmark is reproducible with
`python -m scripts.bench_fp4_nvfp4_scratch`. The compiled Triton fused
`nvfp4_w4a16_linear` path is unchanged and still decodes weights inside the K
loop; it never materializes a dense weight.
[Tests](../tests/kernels/test_fp4_nvfp4_scratch_memory.py)

## NVFP4 and MXFP8 reference decoder scratch

`dequant_nvfp4` and `dequant_mxfp8` in `nvfp4_triton.py` return a full FP32
dense matrix by contract, so the output itself is unavoidable. Their old
implementations also allocated full-matrix scratch beside that output:
`dequant_nvfp4` built an int64 code plane with `torch.stack`, then separate
magnitude, sign, repeated block-scale and product planes; `dequant_mxfp8`
built a full FP32 weight cast, an expanded E8M0 factor plane and their
product. Both decoders now fill the returned matrix one bounded row chunk at
a time, with the scale factors applied in place inside each chunk.

```mermaid
flowchart LR
    subgraph OLD["Before: full-matrix intermediates beside the FP32 output"]
        P0["packed bytes"] --> S0["torch.stack low/high nibbles"]
        S0 --> C0["int64 code plane"]
        C0 --> M0["FP32 magnitude and sign planes"]
        SC0["E4M3 block scales"] --> B0["repeated block-scale plane"]
        M0 --> V0["FP32 product plane"]
        B0 --> V0
        V0 --> G0["global-scale plane = returned output"]
        W0["FP8 weight"] --> C1["full FP32 cast"]
        E0["E8M0 scales"] --> F0["expanded FP32 factor plane"]
        C1 --> M1["FP32 product = returned output"]
        F0 --> M1
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: bounded row chunks written into the returned output"]
        O1["allocate FP32 output"] --> L1{"rows remain?"}
        L1 -- "yes" --> R1["next row chunk"]
        R1 --> D1["byte lookup table writes interleaved pairs<br/>into output slice"]
        D1 --> S1["in-place block-scale multiply"]
        S1 --> G1["in-place global-scale multiply"]
        G1 --> L1
        L1 -- "no" --> DONE["return FP32 output"]
        O2["allocate FP32 output"] --> L2{"rows remain?"}
        L2 -- "yes" --> R2["next row chunk"]
        R2 --> W2["copy FP8 codes to FP32 output slice"]
        W2 --> F2["compute E8M0 factors for chunk"]
        F2 --> M2["in-place per-32-column multiply"]
        M2 --> L2
        L2 -- "no" --> DONE2["return FP32 output"]
    end
```

| Decoder | Previous lifetime | Current lifetime |
| --- | --- | --- |
| `dequant_nvfp4` | Int64 code plane, FP32 magnitude/sign planes, repeated block-scale plane and product plane all live beside the output | One 16 MiB row chunk of int32 byte indices plus in-place scale/global-scale multiplies on the output slice |
| `dequant_mxfp8` | Full FP32 weight cast, expanded factor plane and product plane all live beside the output | One row chunk copied to FP32, one chunk-sized factor plane, in-place multiply |

Both decoders keep the same FP32 multiply order, so the returned values stay
bit-identical to the pre-change implementation, including signed zero, every
E2M1 nibble, NaN block scales, and NaN E4M3 codes. The parity tests compare
against an independent plain-Torch formula on CPU and CUDA and force one row
per chunk to pin the chunk boundaries.

Measured on an idle RTX 4090 (SM89, torch 2.15.0+cu132, Triton 3.9.0) with
`torch.cuda.max_memory_allocated` deltas and the alternating
`scripts/bench_ab.py` protocol (A/A noise floor 3.0%):

| Workload | Before peak | After peak | Before median | After median | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| `dequant_nvfp4`, 4096 x 4096 | 452.0 MiB | 84.0 MiB | 1.907 ms | 0.214 ms | 8.93x faster |
| `dequant_mxfp8`, 4096 x 4096 | 194.0 MiB | 66.6 MiB | 0.396 ms | 0.173 ms | 2.28x faster |
| `dequant_nvfp4`, 2304 x 2304 | 143.0 MiB | 31.6 MiB | 0.340 ms | 0.109 ms | 3.13x faster |
| `dequant_mxfp8`, 2304 x 2304 | 61.4 MiB | 22.4 MiB | 0.085 ms | 0.086 ms | within noise |

On an RTX 5090 (SM 12.0) the same 4096 x 4096 cases peak at 84.0 MiB and
66.6 MiB and move from 1.907 ms to 0.212 ms (NVFP4) and 0.397 ms to 0.175 ms
(MXFP8).

The returned FP32 matrix itself is 64 MiB at 4096 x 4096 and 21.1 MiB at
2304 x 2304; the remaining peak is the bounded chunk index/factor scratch.
The benchmark is reproducible with
`python -m scripts.bench_nvfp4_dequant_scratch`. Neither decoder retains
scratch after returning; the returned dense tensor is owned by the caller.
[Tests](../tests/kernels/test_nvfp4_dequant_scratch_memory.py)

## W4A encoded activation stream scratch

The W4A activation stream keeps the compute-precision residual on the carrier's
`reference` field and rebuilds the hardware operand at each boundary. The
pre-fix boundaries materialized extra full-size FP32 planes around that
reference: `_norm_forward` kept the norm-weight product separate from the
inverse-RMS product, `_add_stream` cast a model-dtype branch to FP32 before the
addition, FP8 decode kept the cast and scaled product separate, and
`rescale_tokens`, the dynamic NVFP4 global maximum, and `fp8_token_qdq`
materialized full-tensor abs, cast, and product planes.

```mermaid
flowchart LR
    subgraph OLD["Before: separate full-size FP32 planes"]
        O1["_norm_forward: x * inv_rms"] --> O2["(x * inv_rms) * weight"]
        O3["_add_stream: branch.float()"] --> O4["residual + branch"]
        O5["decode: codes.float()"] --> O6["cast * scales"]
        O7["pack_activation / fp8_token_qdq: x.abs()"] --> O8["amax + full-size isfinite"]
        O9["fp8_token_qdq: x / scale"] --> O10["clamp and dequant products"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: one reused FP32 plane per consumer"]
        N1["_norm_forward: x * inv_rms"] --> N2["mul_(weight) in place"]
        N3["_add_stream: promotion during add"] --> N4["residual + branch"]
        N5["decode: codes.float()"] --> N6["mul_(scales) in place"]
        N7["vector_norm(ord=inf)"] --> N8["amax without an abs plane"]
        N9["fp8_token_qdq: one work buffer"] --> N10["div, clamp, fp8, copy back, mul_"]
    end
```

| Site | Previous lifetime | Current lifetime |
| --- | --- | --- |
| `_norm_forward` | `x * inv_rms` stayed live while the norm-weight product allocated a second FP32 plane | The product buffer is multiplied by the weight in place |
| `_add_stream` | A model-dtype branch was cast to a full FP32 copy before the addition | Type promotion casts while adding; only the sum plane is allocated |
| `W4AActivation.decode` | `codes.float()` and the broadcast product were separate FP32 planes | One FP32 plane is multiplied in place (FP8 and NVFP4 token scale) |
| `W4AActivation.rescale_tokens` | A model-dtype reference was cast and multiplied into a second FP32 plane | The cast plane is multiplied in place before the model-dtype round trip |
| `pack_activation` dynamic NVFP4 scale | `x.abs()` materialized a full plane before `amax()` | `torch.linalg.vector_norm(..., ord=inf)` computes the maximum absolute value without a plane |
| `fp8_token_qdq` | `isfinite`, `abs`, division, clamp, and dequantization kept separate full planes | One FP32 work buffer is reused for scale, clamp, and dequantization; the infinity norm also detects non-finite rows |

Measured on an RTX 4090 (SM 89, torch 2.15.0+cu132, CUDA 13) with
`torch.cuda.max_memory_allocated` deltas at `2048 x 4096` stream operands.
One FP32 plane at that shape is 32.0 MiB. Latencies are medians of three
alternating base/candidate rounds, each five timing rounds of 20 iterations:

| Operation | Before peak | After peak | Before median | After median |
| --- | ---: | ---: | ---: | ---: |
| `_norm_forward` | 64.03 MiB | 40.02 MiB | 135.5 us | 89.7 us |
| `_add_stream` | 64.00 MiB | 40.01 MiB | 130.6 us | 89.8 us |
| `W4AActivation.decode` (FP8) | 64.00 MiB | 32.00 MiB | 59.6 us | 40.9 us |
| `rescale_tokens` | 64.00 MiB | 48.00 MiB | 104.4 us | 69.7 us |
| dynamic NVFP4 `pack_activation` | 32.00 MiB | 4.50 MiB | 134.5 us | 134.2 us |
| `fp8_token_qdq` | 72.02 MiB | 40.02 MiB | 339.8 us | 146.1 us |

At the decode-shaped `8 x 4096` input the same operations drop their peaks
(for example `_add_stream` 0.25 to 0.16 MiB and dynamic NVFP4 pack 0.13 to
0.05 MiB) and their median latencies stay equal or lower. The decoded codes,
scales, residuals, and packed NVFP4 payloads are bitwise equal to the
independent Torch formulas, including NaN and infinity handling for the
infinity norm. [Tests](../tests/kernels/test_w4a_stream_scratch.py) and the
[measurement script](../scripts/bench_w4a_scratch_memory.py) reproduce the
numbers.

## W4A nibble decode and NVFP4 weight packing

`W4AFP8Linear` reads native GPTQ INT4 words for its per-forward E4M3 staging,
and `W4ANVFP4Linear.post_init` builds two packed E2M1 planes from the same
words. The nibble decode used to materialize stacked and transposed full-size
uint8 planes, the centered decode widened and subtracted into two separate
int16 planes, `post_init` converted the whole layer through full FP32 and
INT64 planes, and `fp8_weight_operand` copied a non-contiguous packed view
before unpacking. The native CUDA unpacker accepts input and output strides.

```mermaid
flowchart LR
    subgraph OLD["Before: whole-layer and stacked planes"]
        P0["packed qweight"] --> U0["uint8 stack<br/>2 B/weight"]
        U0 --> C0["centered int16<br/>widened copy"]
        C0 --> F0["FP32 high and low"]
        F0 --> I0["INT64 code map"]
        I0 --> T0["cat and transpose<br/>whole layer"]
        T0 --> W0["weight_both"]
        Q0["strided qweight"] --> Q1["contiguous int32 copy"]
        Q1 --> E0["E4M3 staging"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: bounded tiles and direct fill"]
        P1["packed qweight"] --> U1["direct byte fill<br/>1 B/weight"]
        U1 --> C1["centered int16<br/>in-place subtract"]
        C1 --> T1["output-column tile<br/>4M weights"]
        T1 --> F1["balanced E2M1 codes<br/>no INT64 plane"]
        F1 --> W1["write into transposed plane"]
        W1 --> L{"more columns?"}
        L -- Yes --> T1
        L -- No --> B1["weight_both"]
        Q1["strided qweight"] --> K1["fused unpack with strides"]
        K1 --> E1["E4M3 staging"]
    end
```

| Site | Previous lifetime | Current lifetime |
| --- | --- | --- |
| `unpack_int4_codes` | `torch.stack` kept both nibble planes live, then `permute`/`reshape` copied a third full uint8 plane | Two strided bitwise writes fill the returned uint8 plane directly (1 B/weight) |
| `_centered_int4_codes` | uint8 codes plus a widened int16 copy and a second int16 subtraction result | Widen once and subtract 8 in place on the int16 plane |
| `W4ANVFP4Linear.post_init` | Whole-layer centered codes, FP32 high/low, INT64 code lookup, and `cat`/`transpose` copies | Output-column tiles of 4M weights fill the transposed byte planes; integer floor division and small balanced codes avoid FP32/INT64 planes |
| `W4AFP8Linear.fp8_weight_operand` | A non-contiguous packed qweight was copied contiguous before unpacking | The kernel consumes the packed tensor's native strides; only the E4M3 operand is allocated |

Measured with
[`scripts/bench_w4a_packing_memory.py`](../scripts/bench_w4a_packing_memory.py)
on an idle RTX 4090 (SM 89) and RTX 5090 (SM 120), torch 2.15.0+cu132,
Triton 3.9.0, at `4096 x 4096` weights. Peak is the
`torch.cuda.max_memory_allocated` delta around one call; latency is the median
of five rounds of ten synchronized calls. Baseline is `32584ab09`.

| Device | Case | Before peak | After peak | Before median | After median |
| --- | --- | ---: | ---: | ---: | ---: |
| RTX 4090 | `unpack_int4_codes` | 32.00 MiB | 16.00 MiB | 0.0812 ms | 0.0315 ms |
| RTX 4090 | `W4ANVFP4Linear.post_init` | 360.00 MiB | 64.00 MiB | 2.6419 ms | 1.1861 ms |
| RTX 4090 | strided `fp8_weight_operand` | 24.00 MiB | 16.00 MiB | 0.0285 ms | 0.0232 ms |
| RTX 5090 | `unpack_int4_codes` | 32.00 MiB | 16.00 MiB | 0.0609 ms | 0.0282 ms |
| RTX 5090 | `W4ANVFP4Linear.post_init` | 360.00 MiB | 64.00 MiB | 1.4078 ms | 1.1387 ms |
| RTX 5090 | strided `fp8_weight_operand` | 24.00 MiB | 16.00 MiB | 0.0291 ms | 0.0231 ms |

The nibble decode and both E2M1 planes are bitwise identical to independent
Torch shift and E2M1-table oracles on contiguous and column-strided inputs.
The NVFP4 `post_init` packing path is pure Torch and was measured on SM 89 and
SM 120; the NVFP4 forward GEMM remains gated to GB10 / SM 12.1 hardware.
[Tests](../tests/kernels/test_w4a_packing_memory.py).

## W4A NVFP4 portable fallback scratch

The native W4A NVFP4 decode and group-accumulation kernels
([`nvfp4.cu`](../gptqmodel_ext/fp8/nvfp4.cu)) keep no output-sized FP32
scratch.  Their Torch fallbacks in
[`w4a_nvfp4_cuda.py`](../gptqmodel/nn_modules/qlinear/w4a_nvfp4_cuda.py)
are selected whenever the NVRTC driver is unavailable or a launch dimension
exceeds the native grid (`width // 128 > 65535` for decode,
`columns > 65535 * 256` for accumulation).  Those fallbacks used to build
full-size FP32 planes beside the caller-owned output:

- `nvfp4_decode` stacked low/high nibbles, materialized an int32 magnitude
  plane, then multiplied separate FP32 value, block-scale and global-scale
  planes for the whole `[rows, width]` operand.
- `nvfp4_accumulate_group` materialized a full `[rows, columns]` FP32 total
  plus an equally sized product plane before adding the accumulator, token
  scale, bias and output cast.

Rows are independent in both operations.  `_decode_portable` now fills one
16 MiB-bounded, 128-row-aligned chunk at a time (budgeting ten bytes per
element for the nibble, index, local-scale and optional decoded planes): it
expands each packed byte through the same signed E2M1 lookup values as the
native decoder, applies
the block scale and global scale in place, and copies the rounded chunk into
the preallocated output.  `_accumulate_portable` keeps its original
single-pass formula while the whole FP32 total fits in 16 MiB; above that it
processes row chunks, reusing the accumulator directly for the first group
and one FP32 work plane for subsequent groups.  No chunk tensor, device lookup
table or work plane survives the call; the only retained constant is the
16-entry E2M1 format codebook in 64 bytes of pinned host memory, never a
device tensor or weight data.  Neither helper adds a host sync or a persistent
device cache.

```mermaid
flowchart LR
    subgraph OLD["Before: full-size FP32 fallback planes"]
        C0["packed codes + swizzled scales"] --> S0["stack low/high nibbles"]
        S0 --> M0["int32 magnitude plane"]
        M0 --> V0["FP32 value, local-scale and global-scale planes"]
        B0["FP32 low/high plane products"] --> T0["full rows x columns total"]
        T0 --> P0["separate product, token-scale and bias planes"]
        P0 --> O0["copy to output"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: bounded row chunks, same arithmetic"]
        C1["packed codes + swizzled scales"] --> Q1{"rows x width x 4 <= 16 MiB?"}
        Q1 -- "yes" --> L1["one chunk"]
        Q1 -- "no" --> R1["128-row-aligned row chunk"]
        R1 --> D1["nibble lookup, local scale, global scale in place"]
        L1 --> D1
        D1 --> O1["copy into preallocated output"]
        B1["FP32 low/high planes"] --> Q2{"rows x columns x 4 <= 16 MiB?"}
        Q2 -- "yes" --> A1["single FP32 pass"]
        Q2 -- "no" --> R2["row chunk"]
        R2 --> A2["first group reuses accumulator<br/>later groups reuse one FP32 work plane"]
        A2 --> O2["copy into output or accumulator"]
        A1 --> O2
    end
```

| Site | Previous transient | Current transient |
| --- | --- | --- |
| `nvfp4_decode` fallback | Full `[rows, width]` int32 nibble/magnitude planes and separate FP32 value, local-scale and global-scale planes | One 16 MiB-bounded row chunk: two uint8 nibble planes, one int32 lookup index plane, one chunked local-scale plane and, for FP16/BF16 outputs, one FP32 decoded plane |
| `nvfp4_accumulate_group` fallback | Full `[rows, columns]` FP32 total plus a full product plane for every group | Original single pass while the full FP32 plane fits in 16 MiB; otherwise one chunk-sized FP32 work plane, with the first group writing into the accumulator |

The decode table keeps signed zero and every E2M1 code, and multiplies in
the same `value * local_scale * global_scale` order as the native kernel.
The accumulation chunk path keeps the native per-element order
`(low + 4 * high) * scale`, then adds the accumulator, global scale, token
scale and bias.  Both paths are bitwise identical to the native kernels on
every supported dtype and to an independent FP64 decode oracle and FP32
accumulation oracle.  `nvfp4_pack_and_swizzle` already bounds activation
encoding through `nvfp4_input`; its scale swizzle operates only on the small
scale payload.

Measured on a shared-host RTX 4090 (SM 89, GPU 1, torch 2.15.0+cu132,
CUDA 13.2, Triton 3.9.0); GPU 0 carried another process and GPU 1 was idle at
run time.  Peak is the `torch.cuda.max_memory_allocated` delta above
preallocated operands; decode includes its returned output, while
accumulation excludes the caller-owned accumulator and output.  Latency is
the interleaved `scripts/bench_ab.py` median (8 rounds, 20 iterations; A/A
noise floor 3%).  Command:

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. /root/venv/bin/python \
  scripts/bench_w4a_nvfp4_fallback_scratch.py --rounds 8 --iters 20
```

| Operation | Rows x columns / width | Before peak | After peak | Before median | After median | Change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `nvfp4_decode` fallback | 8 x 4096 | 0.66 MiB | 0.41 MiB | 0.0959 ms | 0.0634 ms | 1.51x faster |
| `nvfp4_decode` fallback | 2048 x 4096 | 138.00 MiB | 39.88 MiB | 0.3740 ms | 0.3090 ms | 1.21x faster |
| `nvfp4_decode` fallback | 2048 x 8192 | 276.00 MiB | 69.25 MiB | 1.4681 ms | 0.7979 ms | 1.84x faster |
| `nvfp4_accumulate_group` fallback | 8 x 14336 | 0.88 MiB | 0.88 MiB | 0.0392 ms | 0.0393 ms | unchanged |
| `nvfp4_accumulate_group` fallback | 2048 x 4096 | 64.00 MiB | 16.00 MiB | 0.2916 ms | 0.2514 ms | 1.16x faster |
| `nvfp4_accumulate_group` fallback | 2048 x 14336 | 224.00 MiB | 15.97 MiB | 2.1762 ms | 0.8672 ms | 2.51x faster |

The small decode row keeps its output-sized working set inside one chunk;
the large prefill rows drop the extra planes that scaled with the full
output.  [Tests](../tests/kernels/test_w4a_nvfp4_fallback_scratch.py),
[Benchmark](../scripts/bench_w4a_nvfp4_fallback_scratch.py)

## AWQ transient buffers and historical GPTQ measurements

The GPTQ TritonV2 results below predate its removal.

Two Triton-backed linear paths kept an extra full-sized tensor alive while
rounding a wide product to the activation dtype. Both tensors are
operation-local; neither is retained by the module or reused by a later call.

```mermaid
flowchart LR
    subgraph V2["TritonV2 dense fallback"]
        D["dequant temporary weight"] --> M["FP32 torch.mm result"]
        M --> R["drop dequantized weight"]
        R --> C["cast FP32 result to activation dtype"]
    end
    subgraph AWQ["AWQ fused bias epilogue"]
        G["wide product buffer"] --> A["in-place bias add"]
        A --> O["cast to activation dtype"]
    end
```

| Path | Previous lifetime | Current lifetime |
| --- | --- | --- |
| TritonV2 dense prefill | The dequantized weight stayed live through the FP32 product and the output cast | The weight is released after the FP32 `torch.mm`; only the product and output overlap |
| AWQ fused bias | A second FP32/FP64 product-sized tensor was allocated for `out + bias` | `out.add_(bias)` updates the existing product buffer; an FP64 bias on an FP32 product keeps the out-of-place promotion |

Measured on an RTX 4090 (`torch 2.15.0+cu132`, Triton 3.9.0) with
`torch.cuda.max_memory_allocated` deltas, excluding persistent packed weights:

| Case | Before | After |
| --- | ---: | ---: |
| TritonV2 2048x4096x4096 FP16 prefill | 80.00 MiB | 72.12 MiB |
| TritonV2 4096x4096x4096 FP16 prefill | 128.00 MiB | 104.12 MiB |
| AWQ 128x4096x4096 BF16, FP16 scales, BF16 bias | 8.00 MiB | 5.00 MiB |

Median latency was unchanged within measurement noise. The AWQ result is
bitwise identical to the pre-change out-of-place formula across FP16/BF16
activations, FP16/FP32 scales and FP16/BF16/FP32/FP64 biases.
[AWQ tests](../tests/kernels/test_awq_triton_bias_inplace_memory.py).

## AWQ quantization scale folding and Triton GEMM scratch

AWQ quantization writes its searched channel scale back into the live
parameter and then clamps each projection group. The Triton GEMM used by
`AwqGEMMTritonLinear` also runs during validation and benchmarking. Both paths
used to allocate a full-weight plane beside the tensor they were transforming.

```mermaid
flowchart TD
    subgraph OLD["Before: full-size temporaries"]
        W0["live weight [out, in]"] --> R0["reshape view"]
        R0 --> C0["torch.clamp result<br/>second full weight plane"]
        C0 --> A0["assign back to .data"]
        S0["scales"] --> F0["FP32 copy of every scale"]
        F0 --> K0["awq_gemm_kernel"]
        K0 --> O0["FP32/FP64 result [M, N]"]
        O0 --> D0["cast plane [M, N] to output dtype"]
        C0 --> G0["shared capture clone before first division"]
    end
```

```mermaid
flowchart TD
    subgraph NEW["After: in-place and single-plane"]
        W1["live weight [out, in]"] --> V1["cutlass_awq_clip_kernel<br/>native CUDA in place"]
        V1 --> C1["torch clamp_ fallback<br/>CPU, small, or strided"]
        S1["scales as stored"] --> K1["awq_gemm_kernel<br/>wide-scale path chosen in kernel"]
        K1 --> O1["single result [M, N] in requested output dtype"]
        W2["shared capture"] --> P1["apply last group scale once<br/>no pristine clone"]
        P2["finite fold check"] --> T1["4 Mi element row tiles"]
    end
```

| Mechanism | Before | After |
| --- | --- | --- |
| `apply_clip` | `torch.clamp` allocated a second `[out, in]` weight plane, then replaced `.data` storage | `cutlass_awq_clip_kernel` clamps in place on NVIDIA CUDA. Torch `clamp_` handles ROCm, CPU, small or strided weights |
| `apply_scale` shared capture | Cloned the full captured activation before dividing it for a second scale group | Records the last applied group's scale and divides once after all groups |
| `_require_finite_fold` | `torch.isfinite(parameter).all()` promoted the whole half-precision weight to FP32 plus a bool mask | Scans dim-0 tiles of at most 4 Mi elements on the parameter's device |
| `awq_gemm_triton` single-split result | Allocated an FP32/FP64 result plane and cast a second full output plane | Kernel writes the requested output dtype directly from its wider accumulator |
| `awq_gemm_triton` BF16/wide scales | Copied the entire scale table to FP32 before launch | Kernel selects the FP64 wide-scale path from operand dtypes; no host scale copy |

Measured on an RTX 4090 (SM89, `torch 2.15.0+cu132`, Triton 3.9.0) with
`torch.cuda.max_memory_allocated` deltas, synchronized, median of 15 runs after
2 warm-ups; GEMM and clip latency use an interleaved same-process A/B. The
GEMM parity matrix in `tests/kernels/test_awq_triton_gemm_scratch.py` is
bit-identical to the pre-change host allocation path.

| Case | Before peak | After peak | Before median | After median |
| --- | ---: | ---: | ---: | ---: |
| `apply_clip` 11008x4096 FP16 | 86.67 MiB | <0.01 MiB | 0.221 ms | 0.206 ms |
| `scale_fc_fc` 11008x4096 FP16 each | 215.00 MiB | 20.00 MiB | 1.726 ms | 1.192 ms |
| AWQ GEMM 2048x4096x4096 FP16 act, FP16 scale, FP16 out | 48.00 MiB | 16.00 MiB | 1.042 ms | 1.037 ms |
| AWQ GEMM 2048x4096x4096 FP16 act, FP32 scale, FP16 out | 80.00 MiB | 16.00 MiB | 4.359 ms | 4.242 ms |
| AWQ GEMM 2048x4096x4096 BF16 act, FP16 scale, BF16 out | 80.50 MiB | 16.00 MiB | 4.670 ms | 4.729 ms |
| AWQ GEMM 2048x4096x4096 FP16 act, FP16 scale, FP32 out | 32.00 MiB | 32.00 MiB | 1.005 ms | 1.012 ms |
| Finite fold check 11008x4096 FP16 | 215.00 MiB | 20.00 MiB | 0.601 ms | 0.353 ms |

The last row is the control: its accumulator and output dtype already matched,
so it has no extra cast plane to remove.

### Kernel contract

`cutlass_awq_clip_kernel` (`gptqmodel_ext/awq/nvrtc/clip.cu`)
clamps contiguous FP16/BF16/FP32 AWQ weights in place against
`[rows, groups, 1]` bounds. The CUDA kernel uses aligned 16-byte accesses
where each group permits them, scalar accesses otherwise and 64-bit indexing
on the current stream. Comparisons preserve NaN and signed zero. The native
path requires NVIDIA CUDA, NVRTC, CUDA Python bindings and at least 1,048,576
weights. ROCm and other fallback paths use Torch with row chunks to limit
temporary storage for negative bounds.

On NVIDIA GB10, an alternating A/B of the clipping helpers with group size
128 measured 1.03–1.30× speedup over Triton across FP16, BF16 and FP32 for
1024×1024, 4096×4096 and 11008×4096. Eight rounds of 12 calls after warmup
gave an A/A control of 33.9 µs in both arms. The widest FP16 and BF16 wins
were near the 3% noise floor. This measures clipping alone. ROCm timings
remain unverified.

| Field | Value |
| --- | --- |
| Operation | 4-bit AWQ dequantize-and-GEMM with FP16/BF16 activations, FP16/BF16/FP32 scales, optional FP64 wide-scale accumulation, and fused bias epilogue |
| Regimes | Small-M decode (M <= 128) and large-M prefill (M > 128); group sizes 32/64/128 or full K; N multiple of 8; `split_k_iters` in {1,2,4,8,16,32} |
| Dispatch domain | `AwqGEMMTritonLinear` selects fused vs dense via `select_awq_triton_plan`; `awq_gemm_triton` validates shapes, dtypes, contiguity and tile/split bounds; wide-scale path is chosen inside the kernel from `a_ptr` and `scales_ptr` element types |
| Layouts | `qweight [K, N/8]` int32, `qzeros [K/G, N/8]` int32, `scales [K/G, N]` FP16/BF16/FP32, contiguous; output `[M, N]` in requested dtype |
| Numerics | Input FP16/BF16; accumulator FP32 for narrow scales, FP64 for wide scales or BF16 activations; one store cast to the requested output dtype; validated within 4 output ULPs of an independent FP64 Torch oracle |
| Determinism | Single-split path has no atomics; split-K uses `tl.atomic_add` and is restricted to `split_k_iters == 1` under deterministic algorithms |
| Arch coverage | NVIDIA SM89 (RTX 4090) run for this change; ROCm not run here (existing portable GEMV tests cover ROCm) |
| Resources | No persistent scratch; single output plane only for `split_k_iters == 1`; split-K keeps a zeroed accumulation plane |
| Runtime contract | No host sync or data-dependent branch; `SUPPORTS_GRAPH_CAPTURE` behavior unchanged; wide-scale decision is constexpr on operand dtypes |
| Selectability | `backend=awq_gemm_triton` selects the Triton class; `scheduler.AwqTritonPlan(path="fused"|"dense")` and `split_k_iters` control the plan |

Regression tests:
`tests/test_awq_quant_scale_scratch.py` and
`tests/kernels/test_awq_triton_gemm_scratch.py`. The allocation assertions fail
on base commit `9b473d5e6` (16 failures, 10 controls pass) and pass after the
change.

## AWQ Triton dense fallback scratch

The non-fused AWQ Triton plan (`AwqTritonPlan(path="dense")`, and the default
for prefill rows above 128) decodes packed weights in Torch. The old dense
fallback chunked decoded weights along the input axis, but still allocated the
full FP32/FP64 `[M, N]` product plane plus a second `[M, N]` activation-dtype
output while casting. Wide layers therefore peaked with the full output plane
and a 32 MiB weight chunk co-resident. The FP16-scale full-weight path also
held its decoded `[K, N]` weight through the output cast, even though the
output cast only needs the FP32 product.

```mermaid
flowchart TD
    subgraph OLD["Before: full output plane and full-weight cast"]
        Q0["packed qweight / qzeros / scales"] --> W0["decode K chunks<br/>[chunk_K, N]"]
        X0["x [M, K]"] --> M0["torch.mm / addmm<br/>FP32 or FP64 [M, N]"]
        W0 --> M0
        M0 --> B0["bias add and cast<br/>second [M, N] plane"]
        Q1["packed buffers"] --> W1["fast FP16: decode full [K, N] weight"]
        W1 --> M1["full FP32 product [M, N]"]
        M1 --> C1["cast while decoded weight stays live"]
    end
```

The tiled path now preallocates the activation-dtype output once, decodes one
bounded output-column panel, and reduces bounded input-row chunks into that
output. The wide epilogue keeps bias before the single output rounding; the
range-repair path is invoked per bounded tile with the same packed slices.
When the fast FP16 full-weight path applies, the decoded weight is released
before the product is cast to the activation dtype.

```mermaid
flowchart TD
    subgraph NEW["After: bounded panels and row chunks"]
        P1{"dense plan, tiled domain?"} -- "no" --> U1["legacy K-chunk or full-weight path"]
        P1 -- "yes" --> O1["torch.empty output [M, N]<br/>activation dtype"]
        O1 --> L1["for output-column panel:<br/>decode [K, panel] and keep packed slices"]
        L1 --> R1["for input-row chunk:<br/>wide GEMM [chunk, panel]"]
        R1 --> E1{"range repair needed?"}
        E1 -- "unsafe FP32 range" --> F1["repair_awq_dense_output<br/>FP64 kernel on this tile"]
        E1 -- "safe" --> B1["wide bias epilogue"]
        F1 --> C1["copy into output slice<br/>release product"]
        B1 --> C1
        C1 --> R1
        R1 --> L1
        Q2["fast FP16 full-weight bias"] --> A2["torch.addmm FP32 product"]
        A2 --> D2["release decoded weight before cast"]
    end
```

Measured with `torch.cuda.max_memory_allocated` deltas after warm-up and the
interleaved A/B protocol in `scripts/bench_ab.py`, using
`scripts/bench_awq_triton_dense_scratch.py`. The A/A self-check was 13.2 µs on
RTX 4090 and 14.5 µs on RTX 5090, both 1.00x within the 3% noise floor.

RTX 4090 (SM89, `torch 2.15.0+cu132`, Triton 3.9.0):

| Case | Before peak | After peak | Before median | After median | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Decode FP16 scales, 1x4096x11008 | 37.77 MiB | 37.77 MiB | 0.227 ms | 0.216 ms | 1.05x (noise) |
| Fast narrow 2048x4096x8192 | 168.12 MiB | 96.31 MiB | 1.457 ms | 1.130 ms | 1.29x |
| Fast wide 2048x4096x11008 | 209.69 MiB | 75.16 MiB | 2.553 ms | 1.303 ms | 1.96x |
| Fast wide 4096x4096x11008 | 381.69 MiB | 118.16 MiB | 4.613 ms | 2.492 ms | 1.85x |
| Full-weight biased 2048x4096x4096 | 80.00 MiB | 65.00 MiB | 0.490 ms | 0.482 ms | 1.02x (noise) |
| FP32-scale 2048x4096x11008 | 129.00 MiB | 111.41 MiB | 4.546 ms | 3.999 ms | 1.14x |
| FP32-scale 4096x4096x11008 | 258.00 MiB | 154.41 MiB | 8.373 ms | 7.963 ms | 1.05x |

RTX 5090 (SM120, `torch 2.15.0+cu132`, Triton 3.9.0):

| Case | Before peak | After peak | Before median | After median | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Decode FP16 scales, 1x4096x11008 | 61.65 MiB | 61.65 MiB | 0.112 ms | 0.112 ms | 1.00x |
| Fast narrow 2048x4096x8192 | 192.00 MiB | 96.31 MiB | 0.998 ms | 0.888 ms | 1.12x |
| Fast wide 2048x4096x11008 | 233.56 MiB | 75.16 MiB | 1.696 ms | 1.324 ms | 1.28x |
| Fast wide 4096x4096x11008 | 405.56 MiB | 118.16 MiB | 3.358 ms | 2.511 ms | 1.34x |
| Full-weight biased 2048x4096x4096 | 80.00 MiB | 65.00 MiB | 0.415 ms | 0.415 ms | 1.00x |
| FP32-scale 2048x4096x11008 | 149.88 MiB | 135.28 MiB | 3.641 ms | 3.197 ms | 1.14x |
| FP32-scale 4096x4096x11008 | 258.00 MiB | 178.28 MiB | 7.187 ms | 6.418 ms | 1.12x |

The RTX 4090 decode row showed 19.2% per-round spread on the shared host, so
its 1.05x latency ratio is within noise; the decode path is unchanged.

Decode rows stay on the legacy path; the prefill cases above tile from 1024
rows for FP16 scales and from 2048 rows for FP32 scales. The largest sampled
peaks dropped from 381.69 to 118.16 MiB on RTX 4090 and from 405.56 to
118.16 MiB on RTX 5090.

### Dense fallback contract

| Field | Value |
| --- | --- |
| Operation | Non-fused AWQ dequantize-and-GEMM fallback, with optional bias and FP32-range repair |
| Regimes | FP16-scale tiling from `M >= 1024` when the full weight exceeds 32 MiB; wide panels (16/8 MiB) above `N > 8192`, narrow panels (32/16 MiB) otherwise. FP32/FP64-scale tiling from `M >= 2048` and `N > 8192` (32/16 MiB). Decode rows, narrow FP32/FP64 widths and non-tileable biases retain the legacy path |
| Dispatch domain | `_dense_awq_forward` selects a bounded output-column panel and input-row chunk only when the bias broadcasts per output column; per-row, batched or non-broadcastable biases keep the legacy path |
| Layouts | Packed `qweight [K, N/8]`, `qzeros [K/G, N/8]` and `scales [K/G, N]` are sliced per panel; only the panel's packed slices are kept for range repair |
| Numerics | One full-K wide GEMM per panel/row chunk replaces K-chunk accumulation; bias is added in FP32/FP64 before the single output rounding. Range-unsafe FP32 inputs use the existing FP64 repair kernel per tile. Validated against an independent FP64 Torch oracle and bitwise against untiled repair |
| Determinism | Fixed output-column then input-row traversal, no atomics, and identical results across repeated calls; no dense weight cache is retained |
| Arch coverage | NVIDIA SM89 (RTX 4090) and SM120 (RTX 5090) run; ROCm and SM90 were not run here |
| Resources | No persistent scratch; one decoded weight panel plus one product tile overlap the preallocated activation-dtype output. Fast full-weight biased calls release the decoded weight before casting |
| Runtime contract | No host sync or data-dependent branch; CUDA graph capture/replay verified with a changed input. Autocast and FP64-bias paths retain their existing wide rounding behavior |
| Selectability | `AwqTritonPlan(path="dense")` and the auto/legacy scheduler select the dense fallback; no new backend or environment switch |

Regression tests:
`tests/kernels/test_awq_triton_dense_scratch.py` and
`tests/kernels/test_awq_triton_gemm_scratch.py`. The new peak-memory ceilings
fail on the pre-change dense path and pass after this change.
[Benchmark](../scripts/bench_awq_triton_dense_scratch.py) ·
[Tests](../tests/kernels/test_awq_triton_dense_scratch.py)

## Portable AWQ GEMV and GEMV_FAST decode scratch

The portable readers decode packed weights on every call. The old GEMV reader
materialized a full dense FP32 `[out, in]` weight (and full INT32 code and
zero planes) before its matmul; the old GEMV_FAST helper materialized full
INT32 nibble, code, and scatter-index planes before writing the FP32 weight.
The packed buffers remain the only resident state.

```mermaid
flowchart LR
    subgraph OLD["Before: full-weight decode"]
        Q0["packed qweight / qzeros"] --> C0["full INT32 codes and zeros"]
        C0 --> W0["full FP32 weight"]
        W0 --> M0["torch.matmul FP32 product"]
        M0 --> B0["out-of-place bias add"]
        B0 --> R0["cast to activation dtype"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: bounded decode and in-place epilogue"]
        Q1["packed qweight / qzeros"] --> T1["row tile: codes, zeros, scale"]
        T1 --> W1["FP32 tile weight"]
        W1 --> M1["torch.matmul FP32 tile product"]
        M1 --> B1{"FP64 bias?"}
        B1 -- "no" --> I1["product.add_(bias)"]
        B1 -- "yes" --> P1["out-of-place FP64 promotion"]
        I1 --> R1["copy_ into activation-dtype output"]
        P1 --> R1
        R1 --> L1{"more rows?"}
        L1 -- "yes" --> T1
    end
```

The portable `AwqGEMVTorchLinear` reader tiles output rows to
`_AWQ_GEMV_TILE_BYTES` (4 MiB per plane); `_dequantize_weight_rows` decodes
only those rows and `forward` accumulates each FP32 product tile into the
activation-dtype output. The compatibility `_dequantize_weight()` helper still
returns a full dense tensor when called directly, but `forward` no longer calls
it.

`AwqGEMVFastTorchLinear.forward` now also bounds the per-forward weight instead
of materializing a full FP32 `[out, in]` tensor. On Ada (SM 8.9) and CPU it
tiles output rows under a 32 MiB weight budget and input rows under 16 MiB
activation and 8 MiB product budgets, reuses one 64-entry decode permutation
across panels, and pre-widens the activation once when a single row chunk
covers the call. The output is allocated in the activation dtype and filled
tile by tile. The legacy full-weight path remains for rows above 128,
non-tileable bias shapes, output widths not divisible by four, and CUDA
families other than Ada (the split measured 0.76-0.84x of the full path on
RTX 5090). Both readers add biases in place except when an FP64 bias must
widen the FP32 product.

```mermaid
flowchart LR
    subgraph OLDG["Before: full GEMV_FAST forward"]
        QG0["packed qweight / scales / offsets"] --> WG0["full FP32 weight"]
        XG0["x [M, K]"] --> MG0["torch.matmul FP32"]
        WG0 --> MG0
        MG0 --> BG0["bias add"]
        BG0 --> CG0["cast to activation dtype"]
    end
```

```mermaid
flowchart LR
    subgraph NEWG["After: bounded GEMV_FAST forward"]
        XG1["x [M, K]"] --> DG1{"tile path: Ada or CPU,<br/>M at most 128, aligned bias,<br/>N divisible by 4"}
        DG1 -- "no" --> LG1["legacy full-weight path"]
        DG1 -- "yes" --> TG1["output-row tile at most 32 MiB"]
        TG1 --> WG1["FP32 weight tile"]
        WG1 --> MG1["input-row tile matmul"]
        XG1 --> MG1
        MG1 --> BG1["bias tile add in place"]
        BG1 --> CG1["copy_ into activation-dtype output"]
        CG1 --> MORE1{"more output tiles?"}
        MORE1 -- "yes" --> TG1
    end
    classDef fallback fill:#fff4ce,stroke:#986800,color:#111
    class LG1 fallback
```

The decode-bounded change was measured on an idle RTX 4090
(`torch 2.15.0+cu132`, Triton 3.9.0) with `torch.cuda.max_memory_allocated`
deltas on GPU and a CPU tensor-storage profile, excluding persistent packed
weights:

| Case | Before | After | Median latency before | Median latency after |
| --- | ---: | ---: | ---: | ---: |
| GEMV_FAST dequant 4096x4096 | 402.14 MiB | 144.00 MiB | 1.795 ms | 0.801 ms |
| GEMV_FAST forward 4096x4096, M=1 | 402.14 MiB | 144.00 MiB | 1.811 ms | 0.785 ms |
| Portable GEMV CPU forward 4096x4096, M=4 | 352.03 MiB | 18.13 MiB | 241.817 ms | 186.577 ms |

Forward tiling is measured against base `a162dd4f8` with
[`scripts/bench_awq_qlinear_scratch.py`](../scripts/bench_awq_qlinear_scratch.py)
(interleaved arms, RTX 4090, shared host, noise floor 3.0%):

| GEMV_FAST forward 4096x4096 | Before peak | After peak | Before latency | After latency | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| M=1 | 144.00 MiB | 72.02 MiB | 797.7 us | 818.6 us | 0.97x, within noise, bitwise |
| M=128 | 144.00 MiB | 75.00 MiB | 963.4 us | 924.2 us | 1.04x faster, rel 1.52e-5 |
| M=512 (legacy dispatch) | 144.00 MiB | 144.00 MiB (legacy) | 1213.7 us | 1216.9 us | within noise, bitwise |
| CPU M=4 | 144.00 MiB live | 72.09 MiB live | 76.7-77.3 ms | 78.0-79.5 ms | 0.97-0.98x, within 3.3% noise, bitwise |

The decoded weights and forward outputs match independent packed-layout
oracles; see [tests](../tests/kernels/test_awq_gemv_memory_scratch.py) and the
[measurement script](../scripts/bench_awq_gemv_memory.py).

## AWQ Triton GEMV and scaled activation scratch

The remaining AWQ Triton scope (`gptqmodel/quantization/awq/modules/triton/gemv.py`,
`scheduler.py`, and `modules/act.py`) allocates no full-size weight or activation
scratch except the activation division in `ScaledActivation.forward`.
`awq_gemv_triton` reads the packed `qweight`, `qzeros`, and `scales` buffers
directly into bounded `BLOCK_N`/`BLOCK_K` register tiles and allocates only its
`[M, N]` output; `scheduler.py` caches only bounded `AwqTritonPlan` metadata and
no tensors. Before this change, `ScaledActivation` computed `self.act(x)` and
then divided it out-of-place, keeping a second full activation plane alive
beside the activation output. It now divides the fresh activation output in
place when the result keeps the output dtype and broadcast shape and does not
require grad; dtype promotion, 2-D broadcasts, identity/view-returning
activations, and training keep the out-of-place formula.

### Before

```mermaid
flowchart LR
    subgraph OLD["Before: out-of-place division"]
        X0["x [B, S, H]"] --> A0["self.act(x)<br/>activation plane"]
        A0 --> D0["out / scales<br/>second full activation plane"]
        S0["scales [H]"] --> D0
        D0 --> Y0["return out"]
    end
```

### After

```mermaid
flowchart LR
    subgraph NEW["After: in-place division on the activation output"]
        X1["x [B, S, H]"] --> A1["self.act(x)<br/>activation plane"]
        A1 --> G1{"fresh 3-D output<br/>same dtype<br/>no grad?"}
        S1["scales [H]"] --> G1
        G1 -- yes --> I1["out.div_(scales)"]
        I1 --> Y1["return out"]
        G1 -- no --> O1["out / scales<br/>out-of-place fallback"]
        S1 --> O1
        O1 --> Y1
    end
    classDef fallback fill:#fff4ce,stroke:#986800,color:#111
    class O1 fallback
```

The packed GEMV path adds no dense plane:

```mermaid
flowchart LR
    Q["packed qweight / qzeros / scales"] --> K["_awq_gemv_kernel<br/>BLOCK_N x BLOCK_K register tiles"]
    X["x [M, K]"] --> K
    K --> O["output [M, N]"]
    K -. "no full-size scratch" .-> N["allocator sees only the output"]
```

### Measurement and contract

Measured on an NVIDIA GeForce RTX 5090 (GPU 2, 32 GiB, shared host) and the
shared 640-thread AMD CPU host, `torch 2.15.0+cu132`, Triton 3.9.0, FP16, shape
`(2, 1024, 4096)` (16.00 MiB activation plane). Each arm ran in a fresh process
on the same checkout; 3 warm-ups, 11 rounds x 20 repetitions, median latency.
CPU peak is the `torch.profiler` `profile_memory=True` live peak; CUDA peak is
the `torch.cuda.max_memory_allocated` delta. The host was shared (load average
55-106); GPU 2 had about 1.2 GiB resident from other workers and 0% utilization
during the runs. Two CPU runs gave:

| Case | Before peak | After peak | Before median | After median |
| --- | ---: | ---: | ---: | ---: |
| CPU `ScaledActivation`, 2x1024x4096 FP16, 8 threads | 32.00 MiB | 16.00 MiB | 7.45-8.11 ms | 0.70-0.96 ms |
| CUDA `ScaledActivation`, 2x1024x4096 FP16 | 32.00 MiB | 16.00 MiB | 0.023 ms | 0.023 ms |
| CUDA `awq_gemv_triton`, 4x1024x1024 FP16, group 128 | 0.008 MiB | 0.008 MiB | 0.029 ms | 0.028 ms |

The CPU latency drop comes from removing the 16 MiB allocation and its
page-fault cost; the arithmetic is unchanged and a warmed allocator measures
the same compute. The CUDA median is within measurement noise. The GEMV row is
unchanged and shows only the 8 KiB output allocation.

| Field | Value |
| --- | --- |
| Operation | `ScaledActivation.forward` divides a GELU-family activation output by per-channel AWQ scales; `awq_gemv_triton` computes packed 4-bit AWQ GEMV with FP32 accumulation |
| Regimes | Activation scaling: any decode or prefill `[B, S, H]`; GEMV: `M <= 8` decode and wider rows, group sizes 64/128/full-K; scheduler: plan lookup for `M, N, K, G` |
| Dispatch domain | No dispatch change: `ScaledActivation` wraps `_is_fold_activation` sources, `AWQ_GEMV_TRITON` remains explicit-only, and scheduler auto/legacy rules are unchanged |
| Layouts | Scales `[H]`; GEMV `qweight [N, K/8]` int32, `qzeros [N, ceil(groups/8)]` int32, `scales [N, padded_groups]` FP16; output `[M, N]` in input or requested dtype |
| Numerics | Eager output bitwise equal to the out-of-place formula for FP16/BF16/FP32; mixed-dtype promotion and 2-D broadcasts keep the old result; GEMV accumulation and output dtype unchanged |
| Determinism | In-place division is elementwise and deterministic; GEMV and scheduler behavior unchanged |
| Arch coverage | CPU and NVIDIA RTX 5090 (SM120) run; ROCm not run here because no kernel changed |
| Resources | One activation plane instead of two; GEMV allocates only its output (8 KiB at 4x1024x1024); scheduler holds no tensors |
| Runtime contract | No host sync or data-dependent branch added; `torch.compile(fullgraph=True)` traces without a graph break; compiled fusion can differ by at most one ULP, as the old formula did |
| Selectability | No API or dispatch change; AWQ activation folding and explicit `AWQ_GEMV_TRITON` selection are unchanged |

The regression is
[tests/test_awq_triton_rest_memory.py](../tests/test_awq_triton_rest_memory.py).
On base commit `13c98f46c` it fails the CPU peak bound (`8,388,608` bytes for a
`4,194,304`-byte plane) and the CUDA peak bound (`32.00 MiB` for a `16.00 MiB`
plane), while the 14 parity, alias, gradient, and GEMV controls pass. After the
change all 16 tests pass. The measurement script is
[scripts/bench_awq_triton_rest_memory.py](../scripts/bench_awq_triton_rest_memory.py).

## Legacy AWQ GEMM dequantize-then-GEMM scratch

`AwqGEMMLinear` (`BACKEND.AWQ_GEMM`) keeps its packed `qweight`, `qzeros`,
`scales` and optional `bias` resident. Rows below 640 (or 1024 without FP32
accumulation) use the native split-K kernel. Above that threshold
`AwqGemmFn` reconstructs the dense weight with `awq_dequantize_weights` and
runs an FP32-accumulating GEMM. On Ada (SM 8.9) the large-M path now
reconstructs one bounded output-column panel at a time. The legacy full-weight
path remains above 4096 rows, for more than 2048 rows without bias, and on
CUDA families where column splitting measured slower (Blackwell measured
0.78-0.83x). The `wide_scale` fallback (FP32 checkpoint scales with a bias
wider than the activation dtype) reconstructs an FP32 weight through
`dequantize_gemm` and adds the bias in a wide epilogue. On Ada and Blackwell
it tiles output columns when `out_features > 4096` or `2048 < rows <= 4096`;
other shapes keep the row-chunked full-weight path. The backward pass
reconstructs the weight again to multiply `grad_output @ weight.T`; above
64 MiB it splits the reconstruction along the input dimension when each
half-tile remains at least as wide as the output dimension.

Before the earlier scratch change every path kept all full-width planes alive
at once (`gemm_awq.py:141-147`, `201-207`, `431-438` at `9b473d5e6`). The
bias add allocated a second FP32 plane, and the wide-scale fallback kept the
FP32 weight, the FP32 activation copy, the FP32 product, the second FP32 bias
plane and the cast output concurrently. This change bounds the reconstructed
weight and product planes on the forward and wide-scale paths.

### Forward tensor lifecycle

```mermaid
flowchart LR
    subgraph OLD["Before: full reconstructed weight"]
        X0["x_2d"] --> D0["awq_dequantize_weights"]
        D0 --> W0["full reconstructed weight"]
        W0 --> P0["_awq_fp32_output_mm<br/>full-row product"]
        P0 --> B0["out.add_(bias_addend) in place"]
        B0 --> C0["out.to(x.dtype)"]
        W0 -. "live through product and cast" .-> C0
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: AwqGemmFn forward tiling on Ada"]
        X1["x_2d"] --> G1{"Ada and rows/out/bias<br/>allow tiling?"}
        G1 -- "yes" --> T1["output-column tile<br/>8 MiB weight budget"]
        T1 --> W1["awq_dequantize_weights panel"]
        W1 --> R1["row chunk<br/>32 MiB FP32 product budget"]
        R1 --> B1["add bias tile in place"]
        B1 --> C1["copy_ into activation-dtype output"]
        C1 --> M1{"more column tiles?"}
        M1 -- "yes" --> T1
        G1 -- "no" --> L1["legacy full weight and full-row product"]
    end
    classDef fallback fill:#fff4ce,stroke:#986800,color:#111
    class L1 fallback
```

An FP64 bias still promotes the FP32 product before the in-place add so its
low bits survive cancellation; only a bias wider than FP32 allocates that
promoted plane. The FP32 product is the only wide plane for FP16/BF16/FP32
biases. Non-tileable broadcast biases and the legacy shapes above keep the
full-weight path. On Blackwell and other CUDA families the legacy path is kept
because splitting the columns measured slower than one full-width GEMM.

### Wide-scale tensor lifecycle

The wide-scale path cannot use the half-precision native kernel. On Ada and
Blackwell it now tiles the reconstructed FP32 weight into output-column panels
(32 MiB budget) and the FP32 product into row chunks (32 MiB target, at most
four balanced chunks), adds the bias in place and copies into the
activation-dtype output. Shapes outside the predicate and other families keep
`_awq_wide_linear_chunked` with the historical 24 MiB row budget; grad-enabled
calls keep `linear_wide_bias` so autograd remains intact.

```mermaid
flowchart LR
    subgraph OLDW["Before: full-weight wide epilogue"]
        XW0["x"] --> DEQ0["dequantize_gemm"]
        DEQ0 --> WT0["full FP32 weight"]
        XW0 --> XF0["linear_wide_bias"]
        WT0 --> PROD0["full-row FP32 product"]
        XF0 --> PROD0
        PROD0 --> BIAS0["out + bias<br/>second FP32 plane"]
        BIAS0 --> CAST0["cast to activation dtype"]
    end
```

```mermaid
flowchart LR
    subgraph NEWW["After: wide-scale output-column tiling"]
        XW1["x"] --> G2{"Ada or Blackwell and<br/>out above 4096 or<br/>rows above 2048 up to 4096?"}
        G2 -- "yes" --> WT1["FP32 weight panel<br/>32 MiB budget"]
        WT1 --> PROD1["row chunk<br/>32 MiB FP32 product budget"]
        XW1 --> PROD1
        PROD1 --> BIAS1["add bias tile in place"]
        BIAS1 --> COPY1["copy_ into activation-dtype output"]
        COPY1 --> MORE1{"more column panels?"}
        MORE1 -- "yes" --> WT1
        G2 -- "no" --> LEG1["_awq_wide_linear_chunked<br/>full FP32 weight, 24 MiB row chunks"]
    end
    classDef fallback fill:#fff4ce,stroke:#986800,color:#111
    class LEG1 fallback
```

`_awq_chunk_rows` targets the configured FP32 product budget and caps the split
at four balanced chunks; it never changes the per-element dot product. The
legacy row-chunked path keeps its 24 MiB budget. Grad-enabled wide-scale calls
keep `linear_wide_bias` so autograd remains intact.

### Backward tensor lifecycle

```mermaid
flowchart LR
    subgraph OLDB["Before: one full backward weight"]
        G0["grad_output"] --> MM0["matmul"]
        D0["awq_dequantize_weights"] --> WB0["full reconstructed weight"]
        WB0 --> MM0
        MM0 --> GI0["full grad_input"]
    end
```

```mermaid
flowchart LR
    subgraph NEWB["After: _awq_chunked_backward"]
        G1["grad_output"] --> CHECK1{"_awq_backward_weight_tiles<br/>weight over 64 MiB and K >= 2N?"}
        CHECK1 -- "no: single GEMM" --> FULL1["awq_dequantize_weights full"]
        FULL1 --> M1["torch.matmul"]
        M1 --> GI0["grad_input"]
        CHECK1 -- "yes: two group-aligned tiles" --> D1["awq_dequantize_weights slice"]
        D1 --> WT1["weight tile"]
        WT1 --> MM1["torch.mm out=grad_input slice"]
        MM1 --> GI1["preallocated grad_input"]
        MM1 --> MORE1{"more tiles?"}
        MORE1 -- "yes" --> D1
        MORE1 -- "no" --> GI1
    end
```

The full weight is reconstructed in one call below 64 MiB, or when
`in_features < 2 * out_features` would leave each half-tile narrower than the
output dimension. Above 64 MiB with at least two scale groups and
`in_features >= 2 * out_features`, it is split into two balanced whole-group
tiles and each tile product is written directly into its `grad_input` column
slice with `out=`. Every tile spans whole scale groups so the native kernel's
derived group size is unchanged. The shape guard avoids the measured 3-5%
slowdown from two narrow-K GEMMs.

### Before and after

| Mechanism | Before | After |
| --- | --- | --- |
| Large-M forward weight and product | Full reconstructed weight and full-row FP32 product live together; bias add previously allocated a second FP32 plane (`gemm_awq.py`: `AwqGemmFn.forward` at `d80f3ba6c`) | On Ada, output-column weight tiles under an 8 MiB budget and row chunks under a 32 MiB FP32 product budget; bias added in place; legacy full-weight path elsewhere (`_awq_tiled_forward`) |
| Large-M forward cast | Weight and FP32 product both live while casting to the activation dtype | Each tile copies its rounded product into the preallocated activation-dtype output; weight panel is released before the next panel |
| Wide-scale forward epilogue | `linear_wide_bias` kept the full FP32 weight, full-row FP32 activation copy, FP32 product, second FP32 bias plane and cast output live (`gemm_awq.py`: wide-scale branch at `d80f3ba6c`) | On Ada and Blackwell, `_awq_wide_linear_tiled` reconstructs 32 MiB FP32 weight panels and fills 32 MiB FP32 row chunks into the output with an in-place bias add; `_awq_wide_linear_chunked` keeps the 24 MiB row-chunked full-weight path elsewhere |
| Backward weight reconstruction | Always reconstructed the full weight and kept it through the full `grad_output` product (`gemm_awq.py`: `_awq_chunked_backward` at `9b473d5e6`) | Tiles above a 64 MiB weight threshold when `in_features >= 2 * out_features` into two group-aligned tiles and writes each product directly into `grad_input` (`_awq_chunked_backward`) |
| Persistent state | Packed buffers only | Unchanged: no dense weight or scratch is cached on the module |

### Measured impact

Measured on RTX 4090 (SM 8.9), torch `2.15.0+cu132`, shared host, with
interleaved `scripts/bench_ab.py` arms (10 rounds x 20 calls; noise floor
3.0%). Peak is the synchronized `torch.cuda.max_memory_allocated` delta over
the resident packed module and input. The table is reproducible with:

```bash
CUDA_VISIBLE_DEVICES=<free-4090> PYTHONPATH=. /root/venv/bin/python \
  scripts/bench_awq_qlinear_scratch.py \
  --baseline-root <base-a162dd4f8-checkout> --skip-cpu
```

| Path | Shape (M x K -> N) | Peak before | Peak after | Latency before | Latency after | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| forward fp16 | 2048 x 4096 -> 4096, bias | 72.12 MiB | 40.12 MiB | 575.7 us | 562.7 us | 1.02x, within noise, rel 5.65e-5 |
| forward fp16 | 4096 x 4096 -> 4096, bias | 104.12 MiB | 64.12 MiB | 918.0 us | 921.2 us | within noise, rel 2.71e-5 |
| forward fp16 | 2048 x 4096 -> 11008, bias | 180.12 MiB | 67.12 MiB | 1793.8 us | 1489.5 us | 1.20x faster, rel 5.65e-5 |
| forward bf16 | 2048 x 4096 -> 4096, bias | 72.12 MiB | 40.12 MiB | 575.6 us | 479.0 us | 1.20x faster, bitwise |
| forward fp16 | 4096 x 4096 -> 4096, no bias | 104.12 MiB | 104.12 MiB | 830.0 us | 828.9 us | 1.00x legacy, bitwise |
| wide-scale fp16 | 2048 x 4096 -> 4096 | 120.12 MiB | 120.12 MiB | 1588.5 us | 1590.6 us | 1.00x legacy, bitwise |
| wide-scale fp16 | 2048 x 4096 -> 11008 | 252.62 MiB | 131.12 MiB | 4494.0 us | 4234.8 us | 1.06x faster, rel 1.68e-5 |
| wide-scale fp16 | 4096 x 4096 -> 4096 | 146.81 MiB | 128.00 MiB | 3020.8 us | 2990.4 us | 1.01x, within noise, rel 1.72e-5 |

On RTX 5090 (SM 12.0) native forward, GEMV_FAST and Marlin-fallback tiling are
disabled by dispatch. Those rows measured within noise (native forward
`2048 x 4096 -> 4096` stayed at 96.00 MiB and 470.0 -> 471.0 us; Marlin fallback
0.98-1.00x) with unchanged peaks.
Wide-scale tiling remains enabled and measured 276.50 -> 155.00 MiB with
3803.8 -> 3255.3 us (1.17x) at `2048 x 4096 ->11008`, and 170.69 -> 144.00 MiB
with 2507.0 -> 2323.9 us (1.08x) at `4096 x 4096 ->4096`. Blackwell peaks carry
a 24 MiB cuBLAS workspace present in both arms.

The tiled forward results are not bitwise identical to the full-weight path
because the GEMM column width changes the accumulation grouping: measured
relative differences were at most `5.65e-5` for FP16/BF16 forward and
`1.72e-5` for the wide-scale fallback, while staying within FP16 rounding of
the independent FP64 oracle. Legacy rows are bitwise identical. Backward
results from the earlier change are bitwise identical when the weight is
below the tile threshold or the shape guard keeps the single GEMM; when both
thresholds hold, tile width changes the FP32 accumulation grouping and the
measured relative difference is at most `5.3e-4` (bounded by the independent
FP64 oracle).

### Kernel contract

| Field | Value |
| --- | --- |
| Operation | 4-bit AWQ affine decode `(code - zero) * scale`, FP32-accumulating GEMM, one bias add before the single activation-dtype rounding; backward reconstructs the weight and multiplies `grad_output @ W.T` |
| Regimes | Large-M prefill (`rows > 1024`, or `rows >= 640` with `fp32_accum=True`) and the wide-scale fallback at any M; backward at any M |
| Dispatch domain | Forward rows `0` return the empty output. On Ada (SM 8.9), native forward tiles output columns when `out_features > 4096` or `rows <= 4096` with `(rows <= 2048 or bias present)`; rows above 4096, rows above 2048 without bias, non-tileable bias, and non-Ada families keep the full-weight path. Wide-scale tiles when the family is Ada/Blackwell and (`out_features > 4096` or `2048 < rows <= 4096`); other shapes/families use `_awq_wide_linear_chunked`. Backward tiles only when `in_features * out_features * scales.element_size() > 64 MiB`, `in_features >= 2 * out_features`, and there is more than one scale group. FP16/BF16 activations, group sizes `-1/32/64/128`, `out_features` multiple of 64 |
| Layouts | Unchanged `qweight [in, out/8]`, `qzeros [groups, out/8]`, `scales [groups, out]`; no repack, no padding change |
| Numerics | Tiled forward differs by at most `5.65e-5` relative from the full-weight formula (GEMM column width changes the FP32 grouping) and stays within FP16 rounding of the independent FP64 packed-code oracle; wide-scale tiled differs by at most `1.72e-5`; legacy rows are bitwise equal; backward tiled path bounded by `2e-3` relative against the independent FP64 oracle (measured `<= 5.3e-4`). FP64 bias keeps FP64 accumulation |
| Determinism | Fixed balanced chunk sizes; no atomics, no data-dependent ordering, repeated runs identical |
| Arch coverage | NVIDIA RTX 4090 (SM 8.9) and RTX 5090 (SM 12.0) run. Native forward tiling runs on 4090 and falls back to legacy on 5090; wide-scale tiling runs on both. SM80/SM90 not run; native extension is CUDA-only, ROCm not supported |
| Resources | Ada native forward: reconstructed weight panel bounded by an 8 MiB budget (rounded to 8 output columns) and FP32 product row chunks by a 32 MiB target in at most four chunks. Wide-scale tiling: 32 MiB FP32 weight panel and 32 MiB product row budget; legacy wide path keeps 24 MiB row chunks. Backward weight tile is half the full weight above 64 MiB when `in_features >= 2 * out_features`. No retained scratch |
| Runtime contract | `SUPPORTS_GRAPH_CAPTURE` unchanged; chunk count is shape-static and loops have no host sync. No new environment switch or global state |
| Selectability | Unchanged `backend=BACKEND.AWQ_GEMM`; no opt-in switch. Compare against base commit `a162dd4f8` or force `BACKEND.AWQ_TORCH` |

The regression tests live in
[`tests/kernels/test_awq_gemm_memory_scratch.py`](../tests/kernels/test_awq_gemm_memory_scratch.py).
Together with the GEMV and Marlin suites, on unmodified base `a162dd4f8`,
18 of the 80 nodes fail at peak assertions (7 AWQ GEMM, 3 GEMV, 8 Marlin); the
62 correctness, boundary and control nodes pass. After the change all 80 pass
on RTX 4090; on RTX 5090 65 pass and the 15 Ada-only tiling peak nodes skip.

## Native AWQ GEMV and GEMV_FAST bias epilogue

The native AWQ GEMV family (`gemv_forward`, `gemmv2_forward`,
`gemv_fast_forward_decode` and `gemm_fast_forward_prefill`) accumulates in
FP32.  A biased layer used to request an FP32 output plane, add the stored bias
on the host and allocate a second activation-dtype plane for the cast.  The
kernels now take an optional contiguous 1-D FP16/FP32 bias that joins the
complete FP32 reduction before the single output rounding.  BF16 activations
and BF16/FP64 biases keep the historical host path so their rounding and
precision do not change.

```mermaid
flowchart LR
    subgraph OLD["Before: FP32 output plane plus host bias and cast"]
        X0["x: M x K"] --> K0["native GEMV / GEMV_FAST / GEMMV2<br/>fp32_output=True"]
        K0 --> F0["FP32 output M x N"]
        B0["stored bias"] --> A0["host out.add_(bias)"]
        F0 --> A0
        A0 --> C0["out.to(activation dtype)"]
        C0 --> Y0["FP16/BF16 output"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: bias fused into the FP32 reduction"]
        X1["x: M x K"] --> G1{"FP16 activation and<br/>1-D FP16/FP32 bias?"}
        G1 -- "yes" --> K1["native GEMV / GEMV_FAST / GEMMV2<br/>adds bias to FP32 reduction"]
        B1["stored bias"] --> K1
        K1 --> Y1["output in activation dtype<br/>single rounding"]
        G1 -- "no: BF16 input or BF16/FP64 bias" --> K2["native kernel fp32_output=True"]
        B1 --> A2["host add_ and cast"]
        K2 --> A2
        A2 --> Y2["output in activation dtype"]
    end
    classDef fallback fill:#fff4ce,stroke:#986800,color:#111
    class G1,K2,A2,Y2 fallback
```

The kernel entry points live in
[`gemm_cuda.cu`](../gptqmodel_ext/awq/quantization_new/gemm/gemm_cuda.cu),
[`gemv_cuda.cu`](../gptqmodel_ext/awq/quantization_new/gemv/gemv_cuda.cu),
[`gemm_cuda_gen.cu`](../gptqmodel_ext/awq/quantization/gemm_cuda_gen.cu) and
[`gemv_cuda.cu`](../gptqmodel_ext/awq/quantization/gemv_cuda.cu).  The Python
launchers are
[`gemv_fast_awq.py`](../gptqmodel/nn_modules/qlinear/gemv_fast_awq.py) and
[`gemv_awq.py`](../gptqmodel/nn_modules/qlinear/gemv_awq.py); the native GEMM
host epilogue in
[`gemm_awq.py`](../gptqmodel/nn_modules/qlinear/gemm_awq.py) also adds its
split-K bias in place instead of allocating a second FP32 plane.

| Scratch | Before | After |
| --- | --- | --- |
| GEMV_FAST prefill / decode bias epilogue | FP32 output plane plus activation-dtype cast plane live together; host bias add | Bias added to the FP32 reduction inside the kernel; only the visible activation-dtype output plane |
| GEMV / GEMV2 bias epilogue | Same FP32 output plane plus cast plane | Bias added in the GEMV warp reduction or the FP32 split-K reduce kernel; only the visible output plane |
| Native GEMM split-K bias add | `(out + bias).to(dtype)` allocated a second FP32 plane (and kept the FP32 plane through an FP64 promotion) | In-place FP32 add; FP64 bias promotes the FP32 plane once and then casts |
| Persistent state | Packed weights, scales and zeros only | Unchanged; no dense weight or scratch retained |

Measured on an RTX 4090 (SM 8.9, torch 2.15.0+cu132, CUDA 13.2) on a shared
host with GPU 0 idle (4 MiB used, 0% utilization) and no exclusive lock.  Peak
is the synchronized `torch.cuda.max_memory_allocated` delta over the resident
packed module and input; latency is the interleaved `scripts/bench_ab.py`
median (8 rounds x 20 calls, noise floor 3.0%, A/A self-check 1.00x within
noise).  Command:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
  scripts/bench_awq_native_bias_scratch.py --rounds 8 --iters 20
```

| Kernel / shape (M x K -> N) | Bias | Peak before | Peak after | Median before | Median after | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| GEMV_FAST prefill 512 x 4096 -> 11008 | FP16 | 32.25 MiB | 10.75 MiB | 259.9 us | 240.3 us | 1.08x faster, bitwise |
| GEMV_FAST prefill 2048 x 4096 -> 11008 | FP16 | 129.00 MiB | 43.00 MiB | 1143.2 us | 835.0 us | 1.37x faster, bitwise |
| GEMV_FAST prefill 512 x 4096 -> 11008 | FP32 | 32.25 MiB | 10.75 MiB | 254.9 us | 239.0 us | 1.07x faster, bitwise |
| GEMV_FAST prefill 2048 x 4096 -> 11008 | FP32 | 129.00 MiB | 43.00 MiB | 1135.2 us | 828.1 us | 1.37x faster, bitwise |
| GEMV_FAST decode M=4, 4096 -> 11008 | FP16 | 0.25 MiB | 0.08 MiB | 39.3 us | 39.1 us | within noise, bitwise |
| GEMV2 prefill 512 x 4096 -> 11008 | FP16 | 64.50 MiB | 53.75 MiB | 630.2 us | 565.2 us | 1.11x faster, bitwise |
| GEMV2 prefill 2048 x 4096 -> 11008 | FP16 | 129.00 MiB | 86.00 MiB | 2581.0 us | 2227.3 us | 1.16x faster, bitwise |
| GEMV2 prefill 2048 x 4096 -> 11008 (bias FP32) | FP32 | 129.00 MiB | 86.00 MiB | 2618.9 us | 2264.4 us | 1.16x faster, bitwise |
| GEMV decode M=4, 4096 -> 11008 | FP16 | 0.25 MiB | 0.08 MiB | 60.3 us | 56.9 us | 1.06x faster, bitwise |

The fused outputs match the previous host epilogue bit for bit and stay within
`2.85e-4` relative of the independent FP64 oracle, inside the `2e-3` inference
limit.  No cell regressed beyond the noise floor.  The forward dtype contract
is unchanged: the output dtype equals the activation dtype, no dtype-keyed
cache is introduced, and no sorting or top-k selection is involved.

The regression suite is
[`tests/kernels/test_awq_native_bias_scratch.py`](../tests/kernels/test_awq_native_bias_scratch.py):
on unmodified base `4ad2d6fff` 12 of its 30 nodes fail at peak assertions
(GEMV_FAST prefill 32.25 / 129.00 MiB, GEMV 64.50 / 129.00 MiB, decode
0.252 / 0.441 MiB); all 30 pass after the change.  Kernel contracts and the
per-kernel tables are in [native AWQ GEMV bias epilogue](awq-native-gemv-bias-epilogue.md).

## BitBLAS repack and forward staging

BitBLAS consumes its own packed layout, so GPTQ and AWQ checkpoints are
repacked before inference.  The old repacker materialized a full unpacked
weight, ran a CPU NumPy compressor, and returned a packed copy to the device;
`forward` also cast strided activations twice and allocated a second output
tensor for bias.

```mermaid
flowchart LR
    subgraph OLD["Before: full transient unpack and CPU round-trip"]
        A["GPTQ / AWQ packed qweight"] --> B["unpack_gptq_qweight / unpack_awq<br/>full INT8 or INT64 codes"]
        B --> C["remap or reverse AWQ order<br/>second full tensor"]
        C --> D["to_cpu + general_compress<br/>CPU NumPy bytes"]
        D --> E["BitBLAS qweight buffer"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: device-native packing with bounded scratch"]
        G["GPTQ INT32 words"] --> P["_gptq_qweight_to_bitblas<br/>transpose and sign-bit XOR"]
        W["AWQ INT4 words"] --> A["_pack_awq_weight_direct<br/>row-pair chunks"]
        Z["GPTQ / AWQ zero-point words"] --> U["unpack_gptq_qzeros / _unpack_columnwise<br/>bounded INT32 chunk"]
        P --> L["_load_bitblas_quant_state<br/>packed qweight buffer"]
        A --> L
        U --> C["_pack_bitblas_codes<br/>1 MiB row chunks"]
        C --> Q["qzeros buffer"]
    end
```

The direct GPTQ path views transposed INT32 words as BitBLAS bytes and flips
the sign bit in place only for the symmetric remap; the AWQ path pairs input
rows in chunks and writes natural-order output lanes directly.  Zero-point
unpacking runs whole group rows in bounded chunks, then the shared packer
emits the BitBLAS byte layout on the source device.  A non-`None`
`bitblas_matmul.weight_transform` still takes the legacy unpack and transform
fallback.

```mermaid
flowchart LR
    subgraph OLD2["Before: duplicated forward staging"]
        X0["x: bf16 strided"] --> X1["x.to(TORCH_DTYPE)<br/>module dtype cast"]
        X1 --> X2["reshape and cast to fp16"]
        X2 --> X3["BitBLAS matmul output"]
        X3 --> X4["out + bias<br/>second output allocation"]
        X4 --> X5["cast to input dtype"]
    end
```

```mermaid
flowchart LR
    subgraph NEW2["After: one staging cast and in-place bias"]
        Y0["x: bf16 strided"] --> Y1{"adapter present?"}
        Y1 -- "yes" --> Y2["x.to(TORCH_DTYPE)"]
        Y1 -- "no" --> Y3["keep activation dtype"]
        Y2 --> Y4["reshape and contiguous cast to compute dtype"]
        Y3 --> Y4
        Y4 --> Y5["BitBLAS matmul output"]
        Y5 --> Y6["out_2d.add_(bias)<br/>in-place epilogue"]
        Y6 --> Y7["view and optional input-dtype cast"]
    end
```

Adapters still receive `x` in `TORCH_DTYPE` and `out` before the final
input-dtype cast.  Without an adapter, a bf16 module can consume an fp16
activation directly instead of rounding through bf16 first; the returned dtype
still equals the input dtype.  The operand remains contiguous before the
`data_ptr()` handoff, as required by
[kernel input contiguity](kernel-input-contiguity.md#1-activation-packing-before-a-packed-row-kernel).

Measured on an RTX 4090 (SM89, torch 2.15.0+cu132) with
`torch.cuda.max_memory_allocated` delta and 2 warmups / 5 timed calls.  The
forward rows use an identity Torch matmul stand-in to isolate module staging
from the BitBLAS library, which cannot load on this CUDA 13 host.

| Path | Before peak | After peak | Before min / median | After min / median |
| --- | --- | --- | --- | --- |
| GPTQ repack 4096x4096, 4-bit g128 fp16 | 40.00 MiB | 8.88 MiB | 320.241 / 359.076 ms | 0.141 / 0.164 ms |
| AWQ repack 4096x4096, 4-bit g128 fp16 | 273.00 MiB | 10.00 MiB | 227.030 / 254.972 ms | 2.225 / 2.243 ms |
| Forward bf16 strided 2048x4096 to 4096 | 48.00 MiB | 32.00 MiB | 0.060 / 0.063 ms | 0.055 / 0.059 ms |
| Forward fp16 contiguous 2048x4096 to 4096 | 16.00 MiB | 16.00 MiB | 0.020 / 0.024 ms | 0.020 / 0.025 ms |

The same peak deltas were measured on an RTX 5090 (40 -> 8.88, 273 -> 10.00,
48 -> 32.00 MiB).

The repacked qweight, scales, and qzeros are the only retained tensors; the
transposed weight copy becomes the final packed buffer and no unpacked weight
survives `repack_from_gptq` or `repack_from_awq`.  Byte parity against an
independent NumPy/Torch oracle covers bits 2, 4, and 8, symmetric remap,
AWQ direct packing, fallback `weight_transform`, and forward dtype/bias/adapter
behavior.  The BitBLAS operator itself was not executed on this host; the
measurement and regression validate repository staging code only.
The conversion loop's source-module lifetime is covered in
[BitBLAS conversion module lifetime and FP8 lean-prescale launch scratch](#bitblas-conversion-module-lifetime-and-fp8-lean-prescale-launch-scratch).
[Tests](../tests/test_bitblas_repack_memory.py)

## BitBLAS affine pack and weight-transform fallback scratch

Two BitBLAS conversion paths still materialized whole-layer intermediate planes
after the direct repack was bounded.  `AWQBitBlasKernel.pack` computed the
entire AWQ affine code plane in FP32 and then narrowed a second full INT8 copy.
The `weight_transform` fallback of `repack_from_awq` and `repack_from_gptq`
decoded the whole weight into an INT32 or INT8 plane, cloned it again for the
symmetric sign-bit remap, and kept the transposed GPTQ packed copy alive until
the transformed weight was ready.  The transposed scales also took two copies
when the stored dtype differed from the compute dtype.

```mermaid
flowchart LR
    subgraph OLD["Before: full-layer affine and transform scratch"]
        W["dense weight"] --> F["awq_affine_codes<br/>full FP32 code plane"]
        F --> I["to INT8<br/>second full plane"]
        I --> P["_pack_bitblas_codes<br/>packed qweight"]
        Q["AWQ INT32 words"] --> U["_unpack_columnwise<br/>full INT32 code plane"]
        U --> T["transpose copy<br/>INT8 codes"]
        G["GPTQ INT32 words"] --> C["transposed packed copy"]
        C --> V["unpack_gptq_qweight<br/>per-column ops"]
        V --> R["symmetric remap clone"]
        T --> X["weight_transform"]
        R --> X
        S["source scales"] --> SC["transpose copy<br/>then dtype copy"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: bounded row tiles and single copies"]
        W2["dense weight"] --> F2["_awq_affine_codes_tiled<br/>8 MiB FP32 row tiles"]
        F2 --> I2["preallocated INT8 codes"]
        I2 --> P2["_pack_bitblas_codes<br/>1 MiB row chunks"]
        Q2["AWQ INT32 words"] --> U2["_unpack_awq_codes_chunked<br/>8 MiB INT32 row chunks"]
        U2 --> T2["INT8 weight plane"]
        G2["GPTQ INT32 words"] --> C2["transposed packed copy"]
        C2 --> V2["unpack_gptq_qweight<br/>256 KiB row chunks"]
        V2 --> R2["in-place sign-bit remap"]
        R2 --> D2["release packed copy"]
        T2 --> X2["weight_transform"]
        R2 --> X2
        S2["source scales"] --> SC2["single contiguous cast"]
    end
```

| Mechanism | Before | After |
| --- | --- | --- |
| AWQ `pack` affine codes | One full FP32 code plane, then a full INT8 copy | 8 MiB FP32 output-row tiles narrow directly into one preallocated INT8 plane |
| AWQ `pack` zero points | Transposed `round()` copy plus a full INT8 cast | Integer tables narrow in one contiguous copy; floating tables round in bounded group-row tiles |
| AWQ fallback weight decode | Full INT32 `_unpack_columnwise` plane (4 bytes per code) plus an INT8 transpose | 8 MiB INT32 input-row chunks narrow directly into the `(out, in)` INT8 plane |
| AWQ fallback zero decode | Full INT32 zero-point plane | 256 KiB INT32 group-row chunks narrow directly into INT8 |
| GPTQ fallback unpack | One GPU op per output column, then `.contiguous()` | Bounded 256 KiB row chunks with per-lane vectorized unpack |
| GPTQ fallback symmetric remap | Cloned the full INT8 plane | Flips the fresh local INT8 plane in place |
| GPTQ fallback transposed copy | Held alive through unpack and transform | Released immediately after unpack |
| Transposed scales | Contiguous transpose, then dtype cast and another contiguous copy | One `to(device, dtype, memory_format=contiguous)` copy |
| Retained state | Packed qweight, qzeros, scales and bias | Unchanged; no scratch survives the call |

`_awq_affine_codes_tiled` evaluates `awq_affine_codes` over output-row slices
whose FP32 plane is bounded by `BITBLAS_AWQ_CODE_TILE_BYTES` (8 MiB).  The
rounding path is unchanged for every element, so the packed bytes stay bitwise
identical to the untiled call.  `_unpack_awq_codes_chunked` narrows each
`_unpack_columnwise` row chunk before the next, and `unpack_gptq_qweight`
replaces the per-column loop with bounded row chunks.  The fallback transforms
still receive the same INT8 code tensors and the module still retains only the
packed weight, zero points, scales and bias.

Measured on a shared host with an idle RTX 4090 (CUDA index 3, SM89) and torch
2.15.0+cu132; another process occupied GPU 4 during the runs.  BitBLAS itself
cannot load on this CUDA 13 host (`libnvrtc.so.12` is absent), so the
`weight_transform` and forward benchmarks use identity stand-ins that isolate
the repository staging code.  Peak is the `torch.cuda.max_memory_allocated`
delta around one call; latency is the median of 5-7 synchronized rounds.

| Shape | Path | Peak before (MiB) | Peak after (MiB) | Median before (ms) | Median after (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| 4096 x 4096, g128, fp16 | AWQ `pack` | 80.00 | 25.13 | 1.77 | 1.46 |
| 4096 x 4096, g128, fp16 | AWQ fallback repack | 97.00 | 32.25 | 4.66 | 3.68 |
| 4096 x 4096, g128, fp16 | GPTQ fallback repack | 40.50 | 32.25 | 76.09 | 4.02 |
| 4096 x 4096, g128, fp16 | AWQ direct repack | 10.00 | 10.00 | 3.81 | 3.35 |
| 4096 x 4096, g128, fp16 | GPTQ direct repack | 8.88 | 8.88 | 1.07 | 1.01 |
| 4096 x 14336, g128, fp16 | AWQ `pack` | 280.00 | 85.44 | 4.56 | 3.62 |
| 4096 x 14336, g128, fp16 | AWQ fallback repack | 339.50 | 112.88 | 34.34 | 33.05 |
| 4096 x 14336, g128, fp16 | GPTQ fallback repack | 141.75 | 112.88 | 82.64 | 29.37 |
| 4096 x 14336, g32, fp16 | AWQ `pack` | 280.00 | 87.50 | 4.51 | 2.92 |
| 4096 x 14336, g32, fp16 | AWQ fallback repack | 350.00 | 115.50 | 26.42 | 26.67 |
| 4096 x 14336, g32, fp16 | GPTQ fallback repack | 147.00 | 115.50 | 86.22 | 28.38 |
| 4096 -> 4096, M=1, bf16 strided | forward decode | 0.02 | 0.02 | 0.020 | 0.018 |
| 4096 -> 4096, M=2048, bf16 strided | forward prefill | 32.00 | 32.00 | 0.049 | 0.049 |

The remaining 32.25 MiB fallback peak on 4096 x 4096 is the minimum for an
identity `weight_transform`: the 16 MiB decoded INT8 input and the 16 MiB
transformed output coexist during the call.  Direct repack peaks are unchanged
and already bounded by the final packed buffer.  Forward decode and prefill
staging was not changed; the M=1 timings vary within the shared-host noise
floor, while prefill latency and peak are unchanged.

The peak regressions are
`tests/test_bitblas_repack_memory.py::test_bitblas_awq_pack_peak_memory_bounded`
(40 MiB gate; origin/main measured 80.00 MiB, this branch 25.13 MiB),
`test_bitblas_awq_repack_fallback_peak_memory_bounded` (48 MiB gate;
origin/main 97.00 MiB, this branch 32.25 MiB), and
`test_bitblas_gptq_repack_fallback_peak_memory_bounded` (36 MiB gate;
origin/main 40.50 MiB, this branch 32.25 MiB).  The bitwise/oracle tests are
`test_bitblas_awq_pack_matches_oracle_across_tiles`,
`test_bitblas_awq_repack_fallback_matches_oracle`, and
`test_bitblas_gptq_repack_fallback_matches_oracle` (bits 2/4/8, plain and
symmetric remap).
[Tests](../tests/test_bitblas_repack_memory.py)

## BitBLAS conversion module lifetime and FP8 lean-prescale launch scratch

Two utility paths held transient memory longer than the work that needed it:
the BitBLAS conversion loop kept every source quant-linear module alive until
the loop ended, and the BF16 FP8 lean prescale Triton kernel spilled registers
for the widest supported activation rows.

### BitBLAS conversion

`convert_to_bitblas` used `log.pb(list(model.named_modules()))`.  The list held
every source module for the whole loop, so replacing a layer in its parent
could not release the old tensors.  `del module` dropped only the loop local,
and the per-layer `torch_empty_cache()` could not reclaim a layer that the
snapshot still referenced.

```mermaid
flowchart LR
    subgraph OLD["Before: named_modules snapshot pins every source layer"]
        S["list(model.named_modules())<br/>holds every source module"] --> C["repack layer k into BitBLAS"]
        C --> R["replace parent attribute"]
        R --> F["del module drops only the loop local"]
        F --> P["torch_empty_cache()<br/>source layer still referenced"]
        S -. "source tensors stay live" .-> P
    end
```

The replacement first collects only matching layer names, then fetches each
source module by name, installs the BitBLAS module, and drops the source
before clearing the cache.  Module order, names, and dtypes are unchanged.

```mermaid
flowchart LR
    subgraph NEW["After: names only; each source layer is released as replaced"]
        N["quant_linear_names = [name ...]"] --> L["name in log.pb(names)"]
        L --> G["module = model.get_submodule(name)"]
        G --> C["repack layer into BitBLAS"]
        C --> R["setattr(parent, layer, bitblas_module)"]
        R --> D["del module<br/>source layer freed"]
        D --> E["torch_empty_cache() reclaims the layer"]
        E -->|"next name"| L
    end
```

### FP8 lean prescale

On NVIDIA SM80+, `fp8_lean_prescale` launches one CUDA block per BF16 row
with 1–32768 features. It writes a contiguous BF16 operand and one signed
FP32 restore factor per row. Aligned 32768-wide rows use 256 threads with
eight BF16 values per vector. Other layouts use four values or scalar loads.
See [CUDA prescale timings](fp8-lean-decode-epilogue.md#cuda-prescale-timings).

The diagrams and spill measurements below cover two historical Triton versions.
The original prescale launched one Triton program per activation row with
`BLOCK_K = next_power_of_two(in_features)`, up to 32768.  The previous kernel
kept the FP32 activation vector, its magnitude vector, and the small-term mask
live across both reductions, and always launched with four warps.  The 32768
case therefore spilled 60 registers per thread on SM89 and 160 on SM120.

The revised Triton kernel reduced the small-term predicate to one scalar before the
restore factor was known, recomputed `small` from the original vector for the
final scale, and launched eight warps when the block exceeds 4096 elements.
The scaled BF16 output and FP32 restore vector are bitwise unchanged.

```mermaid
flowchart LR
    subgraph OLD["Before: wide row keeps four vectors live"]
        A["load x as FP32"] --> B["magnitude = abs(x)"]
        B --> C["largest = max(magnitude)<br/>small mask stays live"]
        C --> D["restore from largest and small"]
        D --> E["scaled uses magnitude and small"]
        E --> F["store scaled<br/>60-160 register spills"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: one scalar crosses the reduction"]
        A["load x as FP32"] --> B["magnitude = abs(x)"]
        B --> C["largest = max(magnitude)<br/>small_any scalar"]
        C --> D["restore from largest and small_any"]
        D --> E["recompute magnitude and small from x"]
        E --> F["store scaled<br/>zero spills at 8 warps"]
    end
```

| Mechanism | Before | After |
| --- | --- | --- |
| BitBLAS source-module lifetime | `list(model.named_modules())` held every source layer until the loop ended | Names collected first; each source layer fetched, replaced, and dropped before the cache clear |
| BitBLAS conversion peak | Old model plus every new BitBLAS layer | Old model plus the replacement layer being built |
| Prescale live vectors across reduction | FP32 activation, magnitude, and small mask | FP32 activation; small reduced to one scalar and recomputed |
| Prescale launch geometry | `BLOCK_K = next_power_of_two(in_features)`, 4 warps | Same block, 8 warps above 4096 elements |
| Prescale register spills at width 32768 | 60 on SM89, 160 on SM120 | 0 on both |
| Outputs and public API | BF16 scaled activation and FP32 restore vector | Bitwise unchanged; no API change |

Measured on an idle RTX 4090 (SM89) and RTX 5090 (SM120), torch 2.15.0+cu132,
Triton 3.9.0, with `PYTHONPATH=. python scripts/bench_utils_triton_scratch.py
--device cuda:0` on each revision.  The BitBLAS arm uses stand-in modules
because the BitBLAS runtime cannot load on this host; the real
`convert_to_bitblas` loop runs with eight 8 MiB layers, and
`torch_empty_cache` is stubbed to isolate the conversion loop from its
per-layer GC cost.

| Workload | Before | After |
| --- | --- | --- |
| BitBLAS conversion, 8 x 8 MiB, CUDA peak delta | 128.00 MiB | 72.00 MiB |
| BitBLAS conversion, 8 x 8 MiB, CPU RSS peak delta | 136.00 MiB | 80.99 MiB |
| BitBLAS conversion, 16 tiny layers, median latency | 1.957 ms | 1.883 ms |
| Prescale 4096 x 32768, RTX 4090 | 0.6348 ms / 60 spills | 0.5728 ms / 0 spills |
| Prescale 4096 x 32768, RTX 5090 | 0.5406 ms / 160 spills | 0.3539 ms / 0 spills |
| Prescale 1024 x 14336, RTX 4090 | 0.0194 ms / 0 spills | 0.0175 ms / 0 spills |
| Prescale 1024 x 14336, RTX 5090 | 0.0156 ms / 0 spills | 0.0146 ms / 0 spills |
| Prescale 1024 x 4096, RTX 4090 | 0.0142 ms | 0.0139 ms |
| Prescale 1024 x 4096, RTX 5090 | 0.0139 ms | 0.0137 ms |
| Prescale 1 x 14336, RTX 4090 / 5090 | 0.0135 / 0.0138 ms | 0.0139 / 0.0138 ms |

The BitBLAS CUDA peak includes the 64 MiB model construction inside the
measured call; the conversion adds only one 8 MiB replacement layer instead of
all eight.  The prescale output allocation is unchanged; the reduction is the
per-thread local spill memory (`n_spills * 4` bytes per thread: 240 B on SM89
and 640 B on SM120 before, zero after).

[Tests](../tests/test_bitblas_repack_memory.py),
[Tests](../tests/kernels/test_fp8_lean_prescale_scratch.py),
[Benchmark](../scripts/bench_utils_triton_scratch.py)

## KronQ forward scratch

`KronQLinear.forward` used to keep every full-size FP32 intermediate alive at
once: a copied activation, a second scaled product, two full clones plus a
scaled result for each of the two Hadamard passes, one FP32 tensor per output
tile plus a `torch.cat` copy, and full-size output-multiplier and bias copies.
The inference path now owns one FP32 activation buffer and one preallocated
FP32 output buffer.  It scales the activation, both Hadamard passes, the output
multiplier and the bias in place; each butterfly stage reuses one half-size
temporary and the final `1/sqrt(n)` scale runs in place.  Output tiles are
written straight into their slice of the preallocated output through
`F.linear(..., out=...)`, so neither a tile list nor a concatenation copy
exists.

The decode helper no longer materialises `[rows, columns]` FP32 scale and zero
tensors for single-group layouts: it broadcasts the stored `[rows, 1]` grid,
unpacks and masks codes in place, and uses `aminmax` for the code-range check.
The packed payload, FP16 grids, multipliers, group map and FP32 bias are still
the only retained tensors.  When an activation, multiplier or bias requires a
gradient, the original differentiable tiled path is retained unchanged.

```mermaid
flowchart LR
    subgraph OLD["Before: full-size FP32 intermediates overlap"]
        X0["x"] --> F0["flat FP32 copy"]
        F0 --> W0["work_in = flat * input_mul"]
        W0 --> H0["matmul_hadUt<br/>two full clones plus result"]
        H0 --> C0["tile chunks plus torch.cat output"]
        C0 --> H1["matmul_hadU<br/>two full clones plus result"]
        H1 --> E0["out * output_mul<br/>new FP32 tensor"]
        E0 --> B0["out + bias<br/>new FP32 tensor"]
        B0 --> D0["cast to input dtype"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: owned buffers and in-place stages"]
        X1["x"] --> W1["owned FP32 buffer<br/>copy and in-place input_mul"]
        W1 --> H2["_hadamard_owned<br/>half-size temporary per stage"]
        H2 --> L1["F.linear per output-row tile<br/>writes into preallocated buffer"]
        L1 --> O1["one FP32 output buffer"]
        O1 --> H3["_hadamard_owned"]
        H3 --> M1["in-place output_mul"]
        M1 --> B1["in-place bias add"]
        B1 --> D1["cast to input dtype"]
    end
```

| Lifetime | Before | After |
| --- | --- | --- |
| Activation | Full FP32 copy plus a second full FP32 `work_in` tensor | One owned FP32 buffer scaled in place |
| Hadamard input/output | Input plus two full clones and a scaled result per pass | Owned buffer plus one half-size temporary per butterfly stage |
| Output assembly | All tile outputs retained, then `torch.cat` copies into a second full buffer | Tiles write directly into one preallocated FP32 buffer |
| Epilogue | Separate full-size tensors for multiplier and bias | In-place multiplier and bias, then one dtype cast |
| Affine decode | Single-group scale and zero expanded to `[rows, columns]` | Single-group `[rows, 1]` grid broadcast; codes masked in place |
| Gradient path | Tiled checkpoint path | Unchanged; inference-only fast path is not taken when any operand requires grad |

Measured on an idle RTX 4090 (SM89, torch 2.15.0+cu132, bfloat16) with
`torch.cuda.max_memory_allocated` deltas, same-process alternating A/B
timing, and a 3.0% noise floor.  The CPU figures are peak live bytes from a
`TorchDispatchMode` probe because the CUDA allocator is not involved.

| Workload | Before peak | After peak | Before median | After median | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2048 x 4096 -> 4096, Hadamard, group -1 | 208.0 MiB | 76.1 MiB | 8.01 ms | 6.04 ms | 1.33x faster |
| 8192 x 4096 -> 4096, Hadamard, group -1 | 832.0 MiB | 268.1 MiB | 32.19 ms | 27.22 ms | 1.18x faster |
| 1 x 4096 -> 4096, Hadamard, group -1 | 17.0 MiB | 12.2 MiB | 4.55 ms | 3.52 ms | 1.29x faster |
| 2048 x 4096 -> 4096, no rotation, group -1 | 160.0 MiB | 76.1 MiB | 5.77 ms | 5.05 ms | 1.14x faster |
| 2048 x 4096 -> 4096, Hadamard, group 128 | 208.0 MiB | 81.1 MiB | 7.92 ms | 7.15 ms | 1.11x faster |
| 2048 x 4096 -> 4096, Hadamard, CPU live bytes | 208.0 MiB | 73.0 MiB | n/a | n/a | n/a |

The same 2048-row shape measured 208.0 -> 76.1 MiB and 7.99 -> 6.01 ms
(1.33x) on an RTX 5090 (SM120).  Outputs are bit-identical to the previous
tiled path across FP16, BF16 and FP32 activations, grouped and ungrouped
grids, both rotations, and mixed-width Hadamard transforms; an independent
dense Torch oracle also agrees within the `2e-3` inference tolerance.
[Tests](../tests/kernels/test_kronq_forward_scratch.py)

## SqueezeLLM tiled forward scratch

`SqueezeLLMLinear.forward` keeps only the packed codebook, int32 words, CSR
rows/columns/residuals and canonical bias. Each call converts the activation
to one FP32 buffer, allocates one FP32 output buffer, and decodes at most
1,048,576 FP32 decoded-weight values per output-row tile. The tile weight is
released immediately after `F.linear`; no decoded weight or tile survives the
call. The bias is added once in FP32 to the preallocated output before the
single cast back to the input dtype.

When the input or any retained tensor requires a gradient, each output tile is
recomputed under `torch.utils.checkpoint` during backward instead of retaining
a decoded weight across the forward pass. Graph capture and training the
packed weights are unsupported.

[Tests](../tests/test_squeezellm_linear.py)

## SqueezeLLM solver and Fisher calibration scratch

The SqueezeLLM solver and its Fisher calibration used to materialize full
FP32 copies of the weight, Fisher, residual and objective planes, a full
`int64` code matrix, and every layer's detached input and output gradient
until the end of the backward pass. The solver now keeps only the decoded
FP32 result (`quantized_weight`), preallocated packed output and codebook
resident while it works through bounded output-row chunks. Fisher calibration
releases single-call captures as their output hooks fire, while reentrant
checkpoint graphs fall back to the per-sequence sum.

```mermaid
flowchart LR
    subgraph OLD["Before: full-size solver planes"]
        W["weight and fisher"] --> FP["full FP32 weight and fisher copies"]
        FP --> MASK["full outlier masks and magnitude candidates"]
        MASK --> CODES["full int64 codes and torch.where copy"]
        CODES --> RES["full residual, zeros_like and sparse mask"]
        RES --> DEC["decoded plus full squared and weighted planes"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: bounded row chunks"]
        W["weight and fisher"] --> SEL["chunked stable top-k and IQR masks"]
        SEL --> ROW["row chunk: cast, fit, pack and decode"]
        ROW --> CSR["residual values only at outlier positions"]
        ROW --> STAT["per-chunk objective accumulators"]
        ROW --> OUT["preallocated qweight, codebook and decoded"]
    end
```

Fisher calibration previously held every captured input and output gradient
through the full backward pass before forming each projection's squared weight
gradient. Single-call projections now accumulate from the output hook and
drop their captures immediately; multi-call projections and reentrant
checkpoint graphs retain the exact sum-then-square order.

```mermaid
flowchart LR
    subgraph OLD["Before: all captures held through backward"]
        F1["forward captures input"] --> H1["backward stores output gradient"]
        H1 --> ALL["all layer inputs and gradients retained"]
        ALL --> POST["post-backward matmul, square and CPU add"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: release on the output hook"]
        F2["forward captures input"] --> B2["backward output hook"]
        B2 --> ONE{"single capture?"}
        ONE -- "yes" --> NOW["matmul, in-place square, CPU add, release"]
        ONE -- "no" --> KEEP["retain for post-backward sum"]
        KEEP --> MULTI["sum captures, in-place square, CPU add"]
        GRAPH{"loss graph has checkpoint?"} -. "yes: disable eager release" .-> KEEP
    end
```

| Scratch | Before | After | Contract |
| --- | --- | --- | --- |
| Solver source planes | Full FP32 `weight_work` and `fisher_work` copies plus full residual and objective temporaries | Bounded row chunks; FP16/BF16 values widen only inside the active chunk; only the decoded FP32 result stays full-size | Source tensors stay read-only; outputs and codes match the FP32 solver bitwise |
| Outlier selection | Full magnitude candidate and mask planes, full-size abs for IQR | Chunked stable top-k merged in global position order; IQR compares bounded chunks | Ties still resolve by lowest flat position; selected indices and stats match the full selection |
| Codes and residuals | Full `int64` code matrix, full residual/zero masks, then full pack and decode | Fit, outlier substitution, packing and decoding run per output-row chunk; residuals are computed only at outlier positions | Packed words, codebook, CSR columns/values and decoded weights are bitwise identical |
| Objective stats | Full squared-error and weighted planes | Per-chunk FP32 sums and maximums | `mse`, `max_error` and `weighted_loss` may differ in the last FP32 ulps; observed drift is at most `2e-9` absolute |
| Fisher captures | Every layer's detached input and output gradient retained until after backward | Single-call captures released in their output hook; multi-call and checkpoint graphs use the original sum-then-square path | Fisher outputs are bitwise identical; final non-finite validation remains on the returned Fisher |

Measured on 2026-12-29 with `/root/venv/bin/python`, PyTorch `2.15.0+cu132`,
RTX 4090 (`CUDA_VISIBLE_DEVICES=3`), and a shared host (load average 99-122;
GPU 3 reported 0% utilization and 1 MiB used). Each A/B pair ran both arms
alternating in one process with GC disabled; CUDA peaks use
`torch.cuda.max_memory_allocated` after a warmup, and CPU tensor peaks use a
dispatch-mode live-storage probe.

| Workload | Metric | Before | After | Change |
| --- | --- | ---: | ---: | ---: |
| Solver, 2048x2048 BF16 weight, FP32 Fisher, 4-bit percent, 10 iterations | CUDA peak allocated | 216.35 MiB | 80.04 MiB | -63.0% |
| Solver, same shape | CUDA latency, min / median | 0.1055 s / 0.1114 s | 0.1009 s / 0.1065 s | -4.4% / -4.4% |
| Solver, 2048x2048 BF16 weight, FP32 Fisher, 1 iteration | CPU live tensor peak | 268.15 MiB | 116.06 MiB | -56.7% |
| Solver, 1024x1024 BF16 weight, FP32 Fisher, 5 iterations | CPU latency, min / median | 0.8252 s / 2.3610 s | 0.7584 s / 2.1804 s | -8.1% / -7.6% |
| Fisher calibration, 4 layers x 1024 hidden, 1024 tokens, 17 projections | CUDA peak allocated | 94.24 MiB | 70.33 MiB | -25.4% |
| Fisher calibration, same model | CUDA latency, min / median | 0.0744 s / 0.0881 s | 0.0768 s / 0.0929 s | +3.2% / +5.4% |
| Fisher calibration, 2 layers x 512 hidden, 512 tokens, 9 projections | CPU live tensor peak | 17.79 MiB | 16.63 MiB | -6.5% |
| Fisher calibration, same CPU model | CPU latency, min / median | 0.0427 s / 0.0472 s | 0.0218 s / 0.0352 s | -49.0% / -25.4% |

The CPU process `VmHWM` includes roughly 1 GiB of interpreter and framework
baseline, so the table reports the dispatch-mode live tensor peak instead.
The reported solver and Fisher outputs are bitwise identical to the baseline
on the parity fixtures; only the FP32 objective accumulators differ in the
last ulps.

[Tests](../tests/test_squeezellm_memory.py)

## SINQ tiled forward scratch

`SinqLinear._forward_tiled` decodes bounded output-column tiles for 2D tiling
and the NF4/NF3 codebook paths. Each tile product used to be appended to a
Python list and concatenated in the compute dtype before the visible output
was rounded, so one call held two full compute-dtype outputs (the tile list and
the `torch.cat` result) plus the activation-dtype result. The tile decoder also
built separate full-tile intermediates for the gathered zero points, the
difference, the gathered scales and the product.

Inference now allocates only the visible activation-dtype output. Each tile
product is rounded and copied straight into its output columns; the bias slice
is added in the compute dtype before that copy. The autograd path keeps the
concatenation because an in-place copy from a differentiable product would not
track a gradient with respect to the input. The tile decoder folds zero-point
subtraction and scale multiplication in place and uses INT64 indices directly
for the codebook gather; INT32 indexing would widen internally and allocate a
second index copy.

```mermaid
flowchart LR
    subgraph OLD["Before: tile list then concatenation"]
        T1["decode tile 1"] --> P1["wide mm result 1"]
        T2["decode tile 2"] --> P2["wide mm result 2"]
        P1 --> L["pieces list<br/>full compute-dtype output"]
        P2 --> L
        L --> C["torch.cat<br/>second full compute-dtype output"]
        C --> R["round to activation dtype<br/>third full output"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: write the visible output per tile"]
        D["_decode_weight_tile<br/>in-place zero and scale fold"] --> M["wide mm for one tile"]
        M --> B{"stored bias?"}
        B -- "yes" --> A["add bias slice in compute dtype"]
        B -- "no" --> W["copy tile into visible output"]
        A --> W
        W --> N{"more tiles?"}
        N -- "yes" --> D
        N -- "no" --> O["activation-dtype output"]
    end
```

| Path | Before | After |
| --- | --- | --- |
| Tile products | Accumulated in a list, then `torch.cat` | Written into the preallocated visible output |
| Bias and rounding | One full-output add and cast after concatenation | Per-tile slice add and cast before the copy |
| Tile zero/scale fold | Separate gathered zero, difference, gathered scale and product tensors | In-place subtraction and multiplication on the FP32 tile |
| Codebook indices | INT64 conversion, then indexing | INT64 conversion once, with the gather and scale fold in place |
| Autograd | Concatenated products, bias added once, one cast | Unchanged |

Measured with `scripts/bench_sinq_tiled_scratch.py` on an RTX 4090 (SM89) and
an RTX 5090 (SM120), torch 2.15.0+cu132, Triton 3.9.0. Each case is one
4096x4096, 4-bit, group-128, BF16 layer; peak is the
`torch.cuda.max_memory_allocated` delta around the forward and latency is the
median of ten synchronized calls after three warmups.

| Case | Before peak | After peak | Before median | After median |
| --- | ---: | ---: | ---: | ---: |
| 2D uniform, M=2048 (4090) | 112.16 MiB | 62.28 MiB | 3.061 ms | 3.003 ms |
| 2D NF4, M=2048 (4090) | 112.03 MiB | 62.16 MiB | 3.650 ms | 3.610 ms |
| 2D uniform, M=1 (4090) | 16.25 MiB | 12.31 MiB | 1.438 ms | 1.482 ms |
| 2D NF4, M=1 (4090) | 21.09 MiB | 12.18 MiB | 1.705 ms | 1.730 ms |
| 2D uniform, M=2048 (5090) | 112.16 MiB | 62.28 MiB | 3.058 ms | 3.019 ms |
| 2D NF4, M=2048 (5090) | 112.03 MiB | 62.16 MiB | 3.660 ms | 3.654 ms |
| 2D uniform, M=1 (5090) | 16.25 MiB | 12.31 MiB | 1.460 ms | 1.471 ms |
| 2D NF4, M=1 (5090) | 21.09 MiB | 12.18 MiB | 1.739 ms | 1.767 ms |

An in-process alternating A/B run on the RTX 4090 gave 3.279 ms to 3.223 ms
for uniform M=2048 and 3.668 ms to 3.665 ms for NF4 M=2048, inside the
measured 2-4% run-to-run noise. Outputs are bitwise identical to the previous
tiled forward for BF16, FP16, FP32 and FP64 activations, with and without bias
and autograd. The uniform 1D path still delegates its dense fallback to the
shared Torch decoder; that path was not changed here.
[Tests](../tests/kernels/test_sinq_tiled_scratch.py)

## SealKV encode scratch

SealKV's CUDA trellis encoder needs one normalized plane and one backtrace
plane per call. The previous pass shared one flat pair per device, stream, head
width and dtype, but sized both planes by the rows in one batch and rotated
each grouped prefill block group into a contiguous FP32 copy.

The encoder now launches a persistent grid of at most 16 programs per SM,
capped by a 16 MiB backtrace budget. Each program walks rows in a grid-stride
loop and reuses one backtrace slice. The backtrace plane is sized by the
program count instead of the row count; when no least-squares value fit follows
the encode, the normalized plane is also per-program, while fit-scale calls
keep the row-indexed plane. Growing a plane releases the old allocation before
allocating the replacement, and encode pointer caches store only non-scratch
identities plus a global scratch generation, so a layer never pins a replaced
plane. Grouped prefill rotation reads the `[count, batch, head, token, dim]`
view through strides instead of making a contiguous copy, and `_seal` splits a
group only when its FP32 rotation staging would exceed 8 MiB. Dense
materialization fills one preallocated destination instead of concatenating
every decoded chunk.

[Implementation](../gptqmodel/utils/sealkv_cuda.py) ·
[Tests](../tests/test_sealkv.py)

```mermaid
flowchart TD
    subgraph OLD["Before: row-sized scratch and contiguous staging"]
        A["_seal grouped blocks"] --> B["rows.contiguous<br/>two BF16 copies"]
        B --> C["rotate_pair_for_sealing_stacked<br/>FP32 pair staging"]
        C --> D["_encode_scratch<br/>16 MiB backtrace and 2 MiB normalized"]
        D --> E["chunked center_encode launches"]
        F["_materialize dense chunks"] --> G["torch.cat concatenation"]
    end
```

```mermaid
flowchart TD
    subgraph NEW["After: persistent programs and bounded staging"]
        A2["_seal grouped blocks"] --> B2{"Staging over 8 MiB?"}
        B2 -- Yes --> C2["bounded seal chunks"]
        B2 -- No --> D2["strided grouped rotation"]
        C2 --> D2
        D2 --> E2["persistent encoder programs"]
        E2 --> F2["SM and 16 MiB budget"]
        F2 --> G2["per-program normalized plane<br/>unless fit_scale"]
        H2["_materialize_direct"] --> I2["one dense destination"]
    end
```

Measured on an RTX 4090 (SM89), torch 2.15.0+cu132, Triton 3.9.0, over three
alternating runs. Each case is a Qwen3-8B-shaped layer (batch 1, eight KV
heads, head width 128, K4V2) with an 8,192-token prefill; peak is the
`torch.cuda.max_memory_allocated` delta around the call and latency is the
median of nine synchronized calls.

| Measurement | Before | After |
| --- | ---: | ---: |
| Retained encode scratch | 18.00 MiB | 17.00 MiB |
| Initial 8,192-token prefill peak | 38.51 MiB | 30.86 MiB |
| Initial 8,192-token prefill retained | 24.89 MiB | 23.89 MiB |
| 8,192-token chunk after a 384-token prefix, `_stage` peak | 21.29 MiB | 14.63 MiB |
| Prefill stage median | 5.28 ms | 5.10 ms |
| Chunked stage median | 5.51 ms | 5.31 ms |
| 144-step decode loop peak, including periodic seal | 9.53 MiB | 9.53 MiB |
| Decode step median | 0.038 ms | 0.037 ms |
| Eight layers after a 1,024-token prefill, inputs released | 4.27 MiB | 4.27 MiB |
| CPU dense materialize peak, 2,048 blocks | 50.12 MiB | 33.78 MiB |

The CPU row uses a synthetic batch-1, four-head, dim-64 BF16 cache of 2,048
16-token blocks (32,768 tokens) and measures the `/proc/self/status` `VmHWM`
delta after resetting the high-water mark and trimming the glibc heap before
the call; the dense output itself is 32.25 MiB. Decode latency varies by about
0.01 ms between runs on the shared host; the decode path is unchanged and
retains the same peak.

The packed payload, means, steps and scales stay bitwise identical to the
previous per-name encoder; the regression suite compares every block field and
the Torch codec oracle. Reproduce the table with
`python scripts/benchmark_sealkv_memory.py --tokens 8192 --kb 4 --vb 2 --layers 8 --repeats 9`.
See [SealKV encode scratch and chunked staging](turboquant.md#sealkv-encode-scratch-and-chunked-staging)
and [SealKV persistent encode and grouped rotation](turboquant.md#sealkv-persistent-encode-and-grouped-rotation).

## SealKV arena growth and batch transforms

Three residual SealKV scratch peaks survived the bounded encoder work:
`_stage_arena` allocated a complete replacement arena beside the old one,
`_transform_packed_batch` merged all compatible packed groups into a full
staging tensor before reordering or repeating them, and `_seal_block` paired
both FP32 rotation operands even for large prefill groups that could not use
the paired encoder (including unequal-width groups).

Growing an existing arena now resizes one field at a time with
`Tensor.resize_`, preserving the used prefix and replacing only that field's
storage. The new arena mapping shares the same field tensors, so old
`_ArenaBlock` views remain valid and a partial resize cannot corrupt earlier
fields. `reorder_cache` and `batch_repeat_interleave` share one index vector
and write each compatible packed field directly into its final allocation with
`torch.index_select(..., out=...)`; no merged staging tensor is created.
Large `_seal_block` calls outside the paired-encoder limit rotate key and
value rows one operand at a time and release each FP32 rotation buffer after
its encode, while small equal-width groups that use `center_encode_pair`
retain the combined buffer.

[Implementation](../gptqmodel/utils/sealkv.py) ·
[Tests](../tests/test_sealkv.py)

```mermaid
flowchart LR
    subgraph OLD["Before: full arena replacement"]
        A0["_stage_arena"] --> B0["allocate every field<br/>at new capacity"]
        B0 --> C0["copy old prefix"]
        C0 --> D0["drop complete old arena"]
    end
    subgraph NEW["After: per-field resize"]
        A1["_stage_arena"] --> B1{"Arena exists?"}
        B1 -- Yes --> C1["resize_ one field<br/>preserve prefix"]
        C1 --> D1["replace field tensor<br/>old storage freed"]
        D1 --> B1
        B1 -- No --> E1["allocate fresh arena"]
        C1 -. Allocation failure .-> X1["prior fields and prefix stay valid"]
    end
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class X1 failure
```

```mermaid
flowchart LR
    subgraph OLD2["Before: merged staging copy"]
        A2["reorder_cache / batch_repeat_interleave"] --> B2["torch.cat up to 128 packed groups"]
        B2 --> C2["transform merged tensor"]
        C2 --> D2["split transformed blocks"]
    end
    subgraph NEW2["After: direct indexed destination"]
        A3["_index_transform_packed_batch"] --> B3["allocate final field shape"]
        B3 --> C3["index_select each group slice<br/>out=destination slice"]
        C3 --> D3["split destination into blocks"]
        C3 -. Invalid index .-> X3["old cache stays intact"]
    end
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class X3 failure
```

```mermaid
flowchart LR
    subgraph OLD3["Before: paired rotation for every prefill group"]
        A4["_seal_block grouped rows"] --> B4["rotate_pair_for_sealing_stacked<br/>two FP32 operands live"]
        B4 --> C4["mean reduction"]
        C4 --> D4["per-name center_encode"]
    end
    subgraph NEW3["After: sequential rotation outside paired encode"]
        A5["_seal_block grouped rows"] --> B5{"Pair encode eligible?"}
        B5 -- Yes --> C5["rotate_pair_for_sealing_stacked"]
        B5 -- No --> D5["rotate one operand"]
        D5 --> E5["mean and center_encode"]
        E5 --> F5["release rotation buffer"]
        F5 --> D5
    end
```

Measured on an idle NVIDIA GeForce RTX 4090 (GPU 3, SM89), torch
2.15.0+cu132, Triton 3.9.0, over two alternating base/candidate rounds. Each
case is a Qwen3-8B-shaped layer (batch 1, eight KV heads, head width 128,
K4V2). Peaks are `torch.cuda.max_memory_allocated` deltas; stage and decode
latencies are medians of nine synchronized calls.

| Measurement | Before | After | Change |
| --- | ---: | ---: | ---: |
| Initial 8,192-token prefill peak | 30.86 MiB | 26.61 MiB | -4.25 MiB (-13.8%) |
| 8,192-token chunk after a 384-token prefix, `_stage` peak | 14.63 MiB | 10.38 MiB | -4.25 MiB (-29.0%) |
| Arena growth on a capacity crossing, peak | 7.40 MiB | 4.38 MiB | -3.02 MiB (-40.8%) |
| Batch repeat over an 8,192-token packed cache, peak | 22.35 MiB | 15.90 MiB | -6.45 MiB (-28.9%) |
| 144-step decode loop peak, including arena growth | 9.53 MiB | 4.41 MiB | -5.12 MiB (-53.7%) |
| Initial prefill stage median | 5.059 ms | 5.120 ms | +0.061 ms (+1.2%) |
| Chunked prefill stage median | 5.291 ms | 5.306 ms | +0.015 ms (+0.3%) |
| Decode step median | 0.0379 ms | 0.0368 ms | within run noise |
| Retained encode scratch | 17.00 MiB | 17.00 MiB | unchanged |

Isolated prefill-stage medians vary by about 1-2% run to run, consistent with
the extra rotation and mean-reduction launch for the second operand; decode
latency remains within the measured noise. Packed payloads, means, steps and
scales remain bitwise identical to the paired and per-name paths, and the
arena prefix plus appended slot match the pre-growth values bit for bit.
Reproduce with
`python scripts/benchmark_sealkv_memory.py --tokens 8192 --kb 4 --vb 2 --layers 8 --repeats 9`.
See [SealKV arena growth and batch transforms](turboquant.md#sealkv-arena-growth-and-batch-transforms).

## Humming conversion and wider-activation staging

Humming owns the packed layout, so `post_init()` converts a GPTQ, AWQ, FP8 or
MXFP4 checkpoint layer through humming's schema, pads its operands to the
kernel tiles, and repacks the weight. Before this change the module kept the
source checkpoint tensors and the converted-but-unpadded operands alive while
humming allocated the padded and repacked copies. The full-size tensors
overlapped, peaking at four packed-weight copies for GPTQ and three for FP8 and
MXFP4. The unused GPTQ `g_idx` tensor also stayed registered after conversion.

```mermaid
flowchart LR
    subgraph OLD["Before: checkpoint and converted copies stay pinned"]
        S0["module qweight, scales, qzeros"] --> C0["schema.convert_humming"]
        C0 --> T0["converted operands"]
        T0 --> P0["check_and_pad_tensors"]
        P0 --> R0["transform_humming_tensors"]
        S0 -. "module attribute" .-> O0["source live during repack"]
        T0 -. "local mapping" .-> O0
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: release source and converted copies in order"]
        S1["module checkpoint tensors"] --> C1["schema.convert_humming"]
        C1 --> D1["drop module and source references"]
        D1 --> P1["check_and_pad_tensors"]
        P1 --> X1["drop converted operands"]
        X1 --> R1["transform_humming_tensors"]
    end
```

The release callback in `_HummingKernelMixin` empties the module's checkpoint
fields once `schema.convert_humming` returns, and the source mapping is cleared
before padding. `convert_humming(..., allow_inplace=True)` removes the extra
converted-weight copy for symmetric GPTQ, while the padded operands are dropped
before the final repack. GPTQ `g_idx` is unused after conversion and is
released too.

In the forward path, a strided activation whose dtype differs from the compute
dtype now takes one `to(dtype=..., memory_format=contiguous_format)` copy
instead of a contiguous copy followed by a dtype cast. The temporary fp16
input and output references are released before the public result cast, so the
fp16 result does not overlap the fp32 output.

```mermaid
flowchart LR
    X1["x fp32 strided"] --> A1["contiguous fp32 copy"]
    A1 --> B1["cast to fp16 copy"]
    B1 --> K1["humming GEMM"]
    K1 --> O1["fp16 result"]
    O1 --> Z1["cast to fp32 output"]
```

```mermaid
flowchart LR
    X2["x fp32 strided"] --> B2["to fp16, contiguous"]
    B2 --> K2["humming GEMM"]
    K2 --> O2["fp16 result"]
    O2 --> R2["drop input and fp16 result refs"]
    R2 --> Z2["cast to fp32 output"]
```

Measured on an idle RTX 4090 (GPU 3, SM89, torch 2.15.0+cu132,
`humming-kernels` 0.1.20) with `torch.cuda.max_memory_allocated` deltas around
`post_init()` and the first forward, 4096x4096 fp16 layers:

| Workload | Peak delta before | After | Retained before -> after |
| --- | ---: | ---: | ---: |
| GPTQ 4-bit g128 sym | 25.009 MiB | 8.493 MiB | 8.281 -> 8.266 MiB |
| GPTQ 4-bit g128 asym | 25.259 MiB | 8.681 MiB | 8.344 -> 8.328 MiB |
| AWQ 4-bit g128 | 32.000 MiB | 32.000 MiB | 8.328 -> 8.328 MiB |
| FP8 E4M3 row-scale | 32.040 MiB | 16.017 MiB | 16.016 -> 16.016 MiB |
| MXFP4 E2M1 block-32 | 19.500 MiB | 11.500 MiB | 8.508 -> 8.508 MiB |
| Forward fp32 strided 512x4096 | 16.000 MiB | 12.000 MiB | n/a |

At the time of this change the AWQ peak was unchanged because humming's own
AWQ converter allocates a full unpacked and transposed weight before packing;
GPTQModel releases the source tensors once that converter returns, but cannot
shorten the external conversion itself. The follow-up
[Humming AWQ tiled conversion scratch](#humming-awq-tiled-conversion-scratch)
replaces that full-plane conversion with bounded K-row tiles. Forward peak
memory for fp16 contiguous activations was unchanged (for example, 16.000 MiB
for M=2048 output). Median batched forward latency stayed within run-to-run
noise (at most 0.005 ms per call across M in {1, 16, 512, 2048} for every
format; GPTQ sym M=2048 was 0.259 ms both before and after, and AWQ M=2048
moved 0.251 -> 0.254 ms).

Converted operand hashes and batch-invariant forward outputs are byte-identical
to the base commit for GPTQ sym/asym, AWQ, FP8 tensor/row/block, and MXFP4. The
independent dequantized oracle cases in `tests/kernels/test_humming.py` still
pass. [Memory regressions](../tests/kernels/test_humming_memory.py) and
[benchmark](../scripts/bench_humming_memory.py).

## Humming AWQ tiled conversion scratch

`AwqHummingLinear.post_init()` must undo the classic interleaved AWQ layout,
transpose the input rows, and repack the weights into humming's continuous
little-endian words. Humming's `AWQWeightSchema.convert_humming` expands every
packed word into a full `[K, N]` uint8 plane, reorders it into a second full
plane, and then transposes it into a third full plane before packing. On a
4096x4096 layer each plane is 16 MiB; the reorder and transpose copies overlap
the previous plane, so conversion peaks at 32 MiB beside the 8 MiB checkpoint.

```mermaid
flowchart LR
    subgraph OLD["Before - full-plane AWQ conversion"]
        Q0["qweight 8 MiB"] --> U0["unpack_weight<br/>uint8 16 MiB"]
        U0 --> R0["interleave reorder<br/>uint8 16 MiB"]
        R0 --> T0["transpose contiguous<br/>uint8 16 MiB"]
        T0 --> P0["pack_weight<br/>int32 8 MiB"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After - K-row tile"]
        Q1["qweight"] --> C1["tile 256 K rows"]
        C1 --> U1["unpack and reorder"]
        U1 --> T1["transpose tile"]
        T1 --> P1["pack_weight tile"]
        P1 --> W1["copy into final weight"]
        W1 --> N1{"more K rows?"}
        N1 -- "yes" --> C1
        N1 -- "no" --> Z1["pad and repack"]
    end
```

`_convert_awq_humming_tensors()` in `gptqmodel/utils/humming.py` calls
humming's public `unpack_weight` and `pack_weight` ops on 256-row K tiles and
copies each packed tile directly into the final weight. The zero point is
already one small group-row plane, and the scale transpose remains one small
contiguous copy. When the installed humming package does not expose those ops,
`_prepare_humming_tensors()` keeps the original schema conversion path.

Measured on an idle RTX 4090 (GPU 3, SM89, torch 2.15.0+cu132,
`humming-kernels` 0.1.20) with `torch.cuda.max_memory_allocated` deltas around
`post_init()` for 4096x4096 fp16 layers:

| Workload | Peak before | Peak after | Retained before | Retained after |
| --- | ---: | ---: | ---: | ---: |
| AWQ 4-bit g128 | 32.000 MiB | 10.000 MiB | 8.328 MiB | 8.328 MiB |
| GPTQ 4-bit g128 sym | 8.493 MiB | 8.493 MiB | 8.266 MiB | 8.266 MiB |
| FP8 E4M3 row-scale | 16.017 MiB | 16.017 MiB | 16.016 MiB | 16.016 MiB |
| MXFP4 E2M1 block-32 | 11.500 MiB | 11.500 MiB | 8.508 MiB | 8.508 MiB |

The AWQ post-init peak drops 68.7% while retained bytes stay unchanged.
Same-process alternating A/B on the same idle GPU (`rounds=10`, `iters=100`,
`warmup=20`, A/A noise floor 3.0%) uses the schema converter as baseline and
the tiled converter as candidate with bitwise-identical operands:

| M | Regime | Baseline | Candidate | Verdict |
| ---: | --- | ---: | ---: | --- |
| 1 | decode | 29.20 us | 29.10 us | within noise |
| 16 | decode | 30.70 us | 30.73 us | within noise |
| 512 | prefill | 88.03 us | 88.06 us | within noise |
| 2048 | prefill | 262.33 us | 262.20 us | within noise |

The forward path is unchanged; the measurements confirm the conversion change
does not alter inference latency. The one-time `post_init()` conversion
measured 2.22 -> 2.96 ms median over five alternating pairs on the same GPU;
the extra 0.74 ms is the cost of the tiled unpack/pack passes.
[Conversion parity](../tests/kernels/test_humming.py),
[memory regressions](../tests/kernels/test_humming_memory.py), and
[benchmark](../scripts/bench_humming_memory.py) reproduce the evidence.

## MACaQ Torch fallback scratch

The portable `MacaqLinear` Torch fallback decodes the packed weight and, for
W4A4, quantizes the activation on every forward. Both helpers previously
materialized several full-matrix planes: `dequantize_mxfp4` widened packed
nibbles through int64 low/high and code planes before a FP32 magnitude and
sign product, and `macaq_quantize_activations` held full FP32 work, rotation
and a discarded `scale_element` plane. The implementation now processes
bounded row tiles (`_MACAQ_TILE_ELEMENTS` is 4M elements) and decodes each
packed byte through one 256-entry E2M1 pair table. A nibble lookup packs
signed indices directly, and
`mxfp4_rtn_signed_index(..., return_scale_element=False)` lets activation
packing skip the full `[rows, in_features]` FP32 scale plane.

```mermaid
flowchart LR
    subgraph OLD["Before: full-matrix transient planes"]
        D0["packed W"] --> D1["int64 low and high planes"]
        D1 --> D2["int64 code plane"]
        D2 --> D3["FP32 magnitude and sign"]
        D3 --> D4["FP32 values times scale"]
        D4 --> D5["cast to weight dtype"]
        A0["activation x"] --> A1["FP32 work times pre_scale"]
        A1 --> A2["BF16 round and FP32 rotation"]
        A2 --> A3["FP32 work and int32 signed index"]
        A3 --> A4["discarded FP32 scale_element"]
        A3 --> A5["packed and full dequantize"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: row-tiled scratch and lookup decode"]
        D0["packed W"] --> D1["row tile: int32 byte codes"]
        D1 --> D2["256x2 E2M1 pair table to FP32"]
        D2 --> D3["scale multiply in place and copy_ cast"]
        D3 --> D4["weight output"]
        A0["activation x"] --> A1["row tile: owned FP32 work"]
        A1 --> A2["BF16 round, rotation, BF16 round"]
        A2 --> A3["signed index without scale_element"]
        A3 --> A4["packed and tiled dequantize"]
        A4 --> A5["activation output"]
    end
```

Each row tile is independent, so every element follows the same arithmetic
sequence and final dtype cast as before; the downstream GEMM still performs
one reduction over the full weight. No scratch is retained after the forward:
the dense weight and quantized activation are still per-call temporaries, and
the packed `W_packed`/`W_scales` plus transform buffers remain the only
retained layer state.

Measured on an RTX 4090 and RTX 5090 (torch 2.15.0+cu132, Triton 3.9.0).
Peak live bytes are from the regression probe; the forward row is
`torch.cuda.max_memory_allocated` delta with
`scripts/bench_macaq_memory.py`.

| Measurement | Before | After |
| --- | --- | --- |
| `dequantize_mxfp4` 4096x4096 BF16 peak live bytes | 578.0 MiB | 58.0 MiB |
| `macaq_quantize_activations` 2048x4096 BF16 with D1 + BH peak live bytes | 422.2 MiB | 62.0 MiB |
| `MacaqLinear` Torch forward 2048x4096, M=128, BF16 peak | 289.0 MiB | 57.0 MiB |
| Same forward median latency | 1.56 ms | 0.70 ms |
| CPU forward 2048x4096, M=8 peak / median latency | 289.0 MiB / 81.5 ms | 41.0 MiB / 15.3 ms |

On the RTX 5090 the forward peaks were 289.0 -> 57.0 MiB at M=128 and
438.25 -> 96.02 MiB at M=2048; median latency changed from 1.08 to 0.70 ms
and from 2.22 to 1.36 ms. The W4A16 Torch path at M=128 dropped from 0.67 to
0.19 ms. The Triton activation paths are covered below.
[Tests](../tests/kernels/test_macaq_memory_scratch.py)

## MACaQ Triton activation scratch

[Native CUDA packing](macaq.md) now covers eligible NVIDIA activations.
The Triton results below describe the earlier implementation, which still
handles ROCm and selected large rotated inputs.

The Triton W4A4 activation path previously copied the whole activation before
every launch. Untransformed inputs materialized `x2.to(bfloat16)` as a separate
full-size plane, and row-strided inputs such as `base[::2]` materialized a
contiguous copy. The non-32-block fallback (`bh` wider than the 32-element
MXFP4 group) built `x.float()`, a separate pre-scale product, a BF16 round
trip through another FP32 plane, the FP32 block rotation, a second BF16 round
trip and a final contiguous copy before quantizing.

The direct packer now rounds to BF16 inside the kernel, so the caller's
FP16/FP32 activation is read directly. Row-strided inputs with unit column
stride are passed to the kernel by row stride instead of being copied. The
fallback keeps one owned FP32 plane at a time for the pre-scale and rotation
and lets the quantizer apply the final BF16 round in registers. No scratch is
retained after the forward: only packed weights, scales and transform buffers
stay in module state.

```mermaid
flowchart LR
    subgraph OLD["Before: full-tensor activation copies"]
        X0["activation x"] --> X1["contiguous copy for row stride"]
        X1 --> X2["x2.to(bfloat16) full plane"]
        X2 --> X3["direct MXFP4 packer"]
        X0 --> F1["x2.float and pre_scale product"]
        F1 --> F2["BF16 round and FP32 plane"]
        F2 --> F3["FP32 block rotation"]
        F3 --> F4["BF16 round and FP32 plane"]
        F4 --> F5["contiguous copy and MXFP4 packer"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: kernel rounding and row stride"]
        X0["activation x"] --> X1["row stride and unit column stride"]
        X1 -->|yes| X2["direct MXFP4 packer"]
        X1 -->|no| X3["contiguous copy"]
        X3 --> X2
        X2 --> X4["kernel BF16 round in registers"]
        X0 --> F1["x * FP32 pre_scale"]
        F1 --> F2["owned FP32 plane and BF16 round"]
        F2 --> F3["FP32 block rotation"]
        F3 --> F4["kernel BF16 round in registers"]
        F4 --> F5["MXFP4 packer"]
    end
```

Measured on an RTX 4090 and RTX 5090 (torch 2.15.0+cu132, Triton 3.9.0) with
`scripts/bench_macaq_memory.py`, layer 4096x2048, M=2048, and the peak live
tensor probe from [the regression test](../tests/kernels/test_macaq_triton_memory_scratch.py).
The `cuda` rows are the `torch.cuda.max_memory_allocated` delta reported by the
benchmark script. On the RTX 5090 the 32 MiB cuBLAS workspace dominates the
non-32-block rotation row, so the live-tensor probe is reported separately.

| Measurement | GPU | Before | After |
| --- | --- | --- | --- |
| Untransformed W4A4, FP16 input, cuda peak | 4090 | 20.25 MiB | 12.25 MiB |
| Row-strided W4A4, FP32 input, cuda peak | 4090 | 52.25 MiB | 20.25 MiB |
| `bh` 64 block rotation, BF16, live tensor peak | 4090 | 80.0 MiB | 64.03 MiB |
| `bh` 64 block rotation, BF16, cuda peak | 4090 | 80.00 MiB | 72.16 MiB |
| Untransformed W4A4, FP16 input, median latency | 4090 | 0.5606 ms | 0.5618 ms |
| Row-strided W4A4, FP32 input, median latency | 4090 | 0.6215 ms | 0.5654 ms |
| `bh` 64 block rotation, median latency | 4090 | 0.7731 ms | 0.6791 ms |
| Untransformed W4A4, FP16 input, cuda peak | 5090 | 20.25 MiB | 12.25 MiB |
| Row-strided W4A4, FP32 input, cuda peak | 5090 | 52.25 MiB | 20.25 MiB |
| `bh` 64 block rotation, BF16, live tensor peak | 5090 | 80.0 MiB | 64.03 MiB |
| `bh` 64 block rotation, BF16, cuda peak | 5090 | 96.02 MiB | 96.03 MiB |
| Untransformed W4A4, FP16 input, median latency | 5090 | 0.1386 ms | 0.1333 ms |
| Row-strided W4A4, FP32 input, median latency | 5090 | 0.1470 ms | 0.1394 ms |
| `bh` 64 block rotation, median latency | 5090 | 0.2419 ms | 0.2221 ms |
[Tests](../tests/kernels/test_macaq_triton_memory_scratch.py)

## MACaQ W4A16 prefill and fallback scratch

Two MACaQ Triton paths still materialized whole-matrix scratch after the
activation-copy work above. W4A16 decoded the entire packed weight into a
`[out_features, in_features]` BF16/FP32 panel before one GEMM, so every
prefill held the full decoded weight beside the FP32 product and output. The
non-32-block W4A4 fallback also held a full FP32 pre-scale product when no
rotation was configured, and two full FP32 planes when a wider Hadamard
rotation was configured.

For BF16 prefill (`rows >= 2048`, `out_features > 2048`, non-wide weights, and
an absent or 1-D tileable bias), `_mxfp4_w4a16_tiled` now decodes one
1024-output-column weight tile at a time and reduces it into a preallocated
activation-dtype output. The decode and reduction still use the same kernels
and `linear_fp32_reduce` epilogue, so each output column keeps the same FP32
reduction and single output cast. Small decode batches, FP16/FP32 activations,
wide-weight decode, and ROCm stay on the single-call path because splitting
their GEMM measured slower.

For pre-scale-only W4A4 activations, `_quant_mxfp4_kernel` now loads the
column pre-scale and applies it in registers before the BF16 round and MXFP4
packing. Wider rotations walk row chunks sized to a 16 MiB FP32 work-plane
budget, and each chunk packs directly into the final output row slice.

```mermaid
flowchart LR
    subgraph OLD["Before: whole W4A16 and W4A4 fallback matrices"]
        W0["packed W and E8M0 scales"] --> W1["decode full N x K weight"]
        W1 --> W2["single GEMM"]
        X0["activation x"] --> X1["full FP32 pre_scale product"]
        X1 --> X2["BF16 round and MXFP4 packer"]
        X0 --> X3["full FP32 rotation planes"]
        X3 --> X4["MXFP4 packer"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: bounded weight panels and row chunks"]
        W0["packed W and E8M0 scales"] --> Q{"BF16 prefill and<br/>N greater than 2048?"}
        Q -- yes --> T["for each 1024-column tile"]
        T --> D["decode tile weight"]
        D --> M["linear_fp32_reduce tile"]
        M --> O["copy into preallocated output slice"]
        Q -- no --> U["single-call path unchanged"]
        X0["activation x"] --> S{"pre_scale only?"}
        S -- yes --> F["kernel pre-scale, BF16 round and pack in registers"]
        S -- no --> C["for each bounded row chunk"]
        C --> R["FP32 pre-scale, BF16 round and rotation"]
        R --> P["pack directly into output row slice"]
    end
```

Measured on an idle RTX 4090 (SM 89, `CUDA_VISIBLE_DEVICES=0`, torch
2.15.0+cu132, Triton 3.9.0, shared host) with
[`scripts/bench_macaq_triton_scratch.py`](../scripts/bench_macaq_triton_scratch.py).
Peak is the `torch.cuda.max_memory_allocated` delta around one call after
warm-up; latency is the alternating `scripts/bench_ab.py` result. The A/A
self-check noise floor was 3.0%. Inputs are BF16 with 122 E8M0 scales and
random packed weights in both the benchmark fixture and the parity tests.

| Path | Shape (M x K x N) | Peak before (MiB) | Peak after (MiB) | Before median (ms) | After median (ms) | Change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| W4A16 BF16 prefill | 2048 x 4096 x 4096 | 96.00 | 40.12 | 0.4864 | 0.3997 | 1.22x faster |
| W4A16 BF16 prefill | 4096 x 4096 x 4096 | 160.00 | 72.00 | 0.9906 | 0.7502 | 1.32x faster |
| W4A16 BF16 prefill tail | 2048 x 4096 x 3072 | 72.00 | 36.12 | 0.3616 | 0.3088 | 1.17x faster |
| W4A16 BF16 decode | 1 x 4096 x 4096 | 40.14 | 40.14 | 0.0524 | 0.0538 | within noise |
| W4A16 BF16 decode | 16 x 4096 x 4096 | 40.38 | 40.38 | 0.0551 | 0.0564 | within noise |
| W4A4 pre-scale-only fallback | 2048 x 4096 x 2048 | 36.27 | 12.25 | 0.5085 | 0.4968 | within noise |
| W4A4 pre-scale-only fallback | 16 x 4096 x 2048 | 0.30 | 0.10 | 0.0785 | 0.0760 | 1.03x faster |
| W4A4 64-block rotation fallback | 2048 x 4096 x 2048 | 72.16 | 60.41 | 0.6178 | 0.6026 | within noise |
| W4A4 64-block rotation fallback | 4096 x 4096 x 2048 | 136.16 | 64.66 | 1.3821 | 1.1525 | 1.20x faster |

The regression tests use a live-tensor probe instead of the allocator delta:
W4A16 2048 x 4096 x 3073 drops from 72.0 to 36.0 MiB, pre-scale-only W4A4
from 36.27 to 12.25 MiB, and 64-block rotation W4A4 from 64.03 to 52.28 MiB.
Pre-scale packing is bitwise identical to the legacy formula for FP16, BF16
and FP32. The W4A16 tiled output matches an independent FP32 Torch decode
oracle within 2e-3 absolute and one BF16 output ULP; FP16 and FP32 W4A16 are
unchanged by design. CUDA graph capture and replay matched eager output for
the tiled W4A16 module. No decoded weight, activation work plane or packed
activation survives the forward.

[Tests](../tests/kernels/test_macaq_triton_memory_scratch.py),
[Benchmark](../scripts/bench_macaq_triton_scratch.py)

## BitsAndBytes Triton 4-bit GEMM scratch

`matmul_4bit` in
[`gptqmodel/nn_modules/qlinear/bitsandbytes_triton.py`](../gptqmodel/nn_modules/qlinear/bitsandbytes_triton.py)
used to expand compressed `uint8` block scales into a full FP32 vector through
`_absmax_fp32` and copy every strided operand into contiguous storage before
launching the fused kernel.  On a `4096 x 11008` FP16 layer that expansion
alone added 2.71 MiB to decode and 2.69 MiB to prefill, and a stride-2 packed
weight copy could add 8 MiB.  The kernel now reads the nested codebook, nested
scale and offset directly, accepts element strides for the activation, packed
weights, codebooks, block scales and bias, and loads one block scale per
`blocksize` run when the row width and K tile align.  The portable fallback
expands compressed scales in bounded 65,536-element chunks.

```mermaid
flowchart LR
    subgraph OLD["Before: expand and copy per call"]
        X["x"] --> XC["reshape + contiguous copy"]
        Q["packed qweight"] --> QC["reshape + contiguous copy"]
        A["uint8 absmax"] --> E["_absmax_fp32<br/>full FP32 scale vector"]
        C["codebook"] --> CC["FP32 contiguous copy"]
        B["bias"] --> BC["contiguous copy"]
        XC --> K["_bnb_4bit_gemm_kernel"]
        QC --> K
        E --> K
        CC --> K
        BC --> K
        K --> O["output"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: strides and direct nested scales"]
        X2["x view and strides"] --> K2["_bnb_4bit_gemm_kernel"]
        Q2["packed qweight and stride"] --> K2
        A2["uint8 absmax, nested codebook and scale, offset"] --> K2
        C2["codebook and stride"] --> K2
        B2["bias and stride"] --> K2
        K2 --> O2["output"]
        A2 -. "non-standard compressed state" .-> F["_absmax_fp32<br/>portable 65,536-element chunks"]
        F -.-> K2
    end
```

| Scratch or copy | Before | After |
| --- | --- | --- |
| Compressed block scales | Full FP32 `[blocks]` vector on every call | Read `uint8` index, nested codebook, nested scale and offset in the kernel; fallback expands in bounded chunks |
| Strided activation | `reshape(-1, K).contiguous()` copy | `x` row and column strides passed as constexpr |
| Strided packed weight, codebook, scale or bias | `.contiguous()` copy | Uniform flat stride passed to the kernel; non-uniform layouts still copy |
| Scale loads per K tile | One load per element | One load per block when `K` and the K tile are multiples of `blocksize`; per-element otherwise |
| Persistent state | None | None; only packed weights and existing quant-state buffers |

Measured on an idle NVIDIA GeForce RTX 4090 (GPU 0, SM 89), torch
2.15.0+cu132, Triton 3.9.0, bitsandbytes 0.50.2, FP16 activations, shared host.
Peak is the `torch.cuda.max_memory_allocated` delta around one call after
warmup and `empty_cache`; the required output tensor is included.  Latency is
the median of 30 CUDA-event iterations (5 warmups); the compressed
`4096 x 11008` rows were measured in two alternating baseline/candidate
rounds.  Reproduce with
[`scripts/bench_bitsandbytes_triton_scratch.py`](../scripts/bench_bitsandbytes_triton_scratch.py).

| Shape (K x N) | Rows | Input | Peak before | Peak after | Latency before | Latency after |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 4096 x 11008 | 1 | compressed | 2.71 MiB | 0.02 MiB | 0.288 ms | 0.158 ms |
| 4096 x 11008 | 16 | compressed | 3.02 MiB | 0.34 MiB | 0.291 ms | 0.159 ms |
| 4096 x 11008 | 2048 | compressed | 45.69 MiB | 43.00 MiB | 26.81 ms | 13.74 ms |
| 4096 x 4096 | 2048 | compressed, stride-2 activation | 33.00 MiB | 16.00 MiB | 10.70 ms | 5.86 ms |
| 4096 x 4096 | 16 | compressed, stride-2 packed weight | 9.13 MiB | 0.13 MiB | 0.129 ms | 0.071 ms |
| 4096 x 4096 | 2048 | uncompressed | 16.00 MiB | 16.00 MiB | 10.81 ms | 4.94 ms |

The 4096 x 11008 and 4096 x 4096 rows after the change stay at the output
tensor size (43.00 MiB and 16.00 MiB respectively); the uncompressed row
already matched its output size before the change.  The block-scale broadcast
also lowered latency across the measured shapes; it is a side effect of
reading each scale once per block, not a separate dispatch change.

[Tests](../tests/kernels/test_bitsandbytes_triton_scratch.py) cover FP64 oracle
parity across bits, block sizes, compressed and uncompressed statistics,
strided operands, graph replay, the portable chunked fallback, and the four
peak ceilings that fail on the base revision.  NVIDIA SM 89 was measured;
ROCm and other NVIDIA architectures were not run.

## BitsAndBytes CUDA 4-bit decode scratch

The standalone decoder in
[`gptqmodel/nn_modules/qlinear/bitsandbytes_cuda.py`](../gptqmodel/nn_modules/qlinear/bitsandbytes_cuda.py)
used to call `_absmax_fp32` before launching `cutlass_bnb_decode` whenever
`compress_statistics` was set.  That expanded the stored `uint8` block scales
into a full FP32 `[blocks]` vector beside the requested dense output.  The
launcher also ran `qweight.reshape(-1).contiguous()` before the launch, which
copied a non-contiguous packed weight.  The native kernel now reads the
`uint8` scale index, nested codebook, nested scale and offset directly when the
nested state is standard contiguous FP32 metadata, and the launcher passes a
uniform flat byte stride for strided `uint8` packed weights.  Non-standard
compressed state still falls back to `_absmax_fp32`'s native or bounded
portable FP32 expansion, and the decoder keeps the same separately rounded
multiply-then-offset scale math as the portable path.  The requested output
remains full size; only the transient scratch beside it is removed.

```mermaid
flowchart LR
    subgraph OLD["Before: expand scales and copy packed bytes"]
        Q1["packed uint8"] --> QC["reshape + contiguous copy"]
        A1["uint8 absmax"] --> E1["_absmax_fp32<br/>full FP32 scale vector"]
        E1 --> K1["cutlass_bnb_decode<br/>reads scales"]
        QC --> K1
        K1 --> O1["output"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: read scales and packed bytes in place"]
        Q2["packed uint8 and flat stride"] --> K2["cutlass_bnb_decode"]
        A2["uint8 absmax, nested codebook and scale, offset"] --> K2
        K2 --> O2["output"]
        A2 -. "non-standard compressed state" .-> F["_absmax_fp32<br/>FP32 scale expansion"]
        F -.-> K2
    end
```

| Scratch or copy | Before | After |
| --- | --- | --- |
| Compressed block scales | Full FP32 `[blocks]` vector expanded by `cutlass_bnb_absmax` | Decode kernel reads the `uint8` index, nested codebook, nested scale and offset directly |
| Strided packed weight | `reshape(-1).contiguous()` copy | Uniform flat byte stride passed to the kernel |
| Requested output | Full `out_features x in_features` tensor | Unchanged |
| Persistent state | None | None |

Measured on an idle NVIDIA GeForce RTX 4090 (GPU 0, SM 89), torch
2.15.0+cu132, CUDA 13.2, bitsandbytes 0.50.2, FP16, shared host.  Peak is the
`torch.cuda.max_memory_allocated` delta around one call after warmup and
`empty_cache`, and includes the requested output.  Latency is the median of 30
CUDA-event iterations after 5 warmups, taken from two alternating baseline and
candidate rounds.  Reproduce with
[`scripts/bench_bitsandbytes_cuda_scratch.py`](../scripts/bench_bitsandbytes_cuda_scratch.py)
and `--repo` pointing at a baseline worktree.

| Shape (out x in) | Input | Peak before | Peak after | Saved | Latency before | Latency after |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 11008 x 4096 | FP16, compressed | 88.69 MiB | 86.00 MiB | 2.69 MiB | 0.1467 ms | 0.1469 ms |
| 4096 x 4096 | FP16, compressed | 33.00 MiB | 32.00 MiB | 1.00 MiB | 0.0410 ms | 0.0338 ms |
| 4096 x 4096 | FP16, uncompressed | 32.00 MiB | 32.00 MiB | 0.00 MiB | 0.0301 ms | 0.0286 ms |
| 4096 x 4096 | FP16 compressed, stride-2 packed | 41.00 MiB | 32.00 MiB (output only) | 9.00 MiB | 0.0471 ms | 0.0330 ms |

The two compressed rows drop their FP32 scale vector and the uncompressed row
stays at its output size; the stride-2 row removes the 8 MiB packed copy and
the 1 MiB scale vector.  The 11008 x 4096 latency is within run-to-run
variation, while the smaller compressed and strided shapes also lose the extra
expansion kernel launch.

[Tests](../tests/kernels/test_bitsandbytes_cuda_scratch.py) cover independent
FP32 and FP64 oracles across block sizes and output dtypes, compressed and
uncompressed state, strided packed bytes, the forbidden scale-expansion call,
and the peak ceilings that fail on the base revision.
[Standalone decode tests](../tests/kernels/test_bitsandbytes_cuda_decode.py)
continue to cover short buffers, tails, graph replay and re-read scales.
NVIDIA SM 89 was measured; ROCm and other NVIDIA architectures were not run.

## BitsAndBytes INT8 FP32 activation and epilogue scratch

`BitsAndBytesLinear` handles BF16/FP32 activations through a portable INT8
quantizer (`_int8_vectorwise_quant_fp32`) and an FP32 scale epilogue
(`_int8_chunked_fp32_epilogue`). The activation quantizer used to materialize
several full-width FP32 tensors, and the epilogue materialized the INT32 dot
product plus four full-width FP32 output tiles before its single output
rounding. On prefill shapes that scratch exceeded the packed weights.

The quantizer now visits rows in bounded chunks (or takes a small, launch-light
expression for activations at or below 2**22 elements), computes each row
absmax in the source dtype, and scales one FP32 work tile in place. The
epilogue visits bounded row chunks and applies the mantissa and `ldexp`
factors in place on one FP32 tile; outputs at or below 2**22 elements stay in a
single chunk to avoid extra launches. Both paths still perform the exact same
elementwise operations in the same order, so every code, row absmax and output
element is bitwise identical to the unchunked expression. No scratch is
retained after the forward.

```mermaid
flowchart LR
    subgraph OLD["Old: full-width FP32 scratch"]
        X1["x (BF16/FP32)"] --> Q1["_int8_vectorwise_quant_fp32<br/>full FP32 copies: x, abs, div, mul, round"]
        Q1 --> C1["codes + row absmax"]
        C1 --> M1["int8_linear_matmul"]
        M1 --> E1["FP32 epilogue<br/>full scaled, exponent-sum and ldexp tiles"]
        E1 --> O1["output"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["New: bounded row chunks"]
        X2["x (BF16/FP32)"] --> Q2["_int8_vectorwise_quant_fp32<br/>chunk rows, one FP32 work tile in place"]
        Q2 --> C2["codes + row absmax"]
        C2 --> M2["int8_linear_matmul"]
        M2 --> E2["_int8_chunked_fp32_epilogue<br/>chunk rows, in-place mantissa and ldexp"]
        E2 --> O2["output"]
    end
```

Measured on an RTX 4090 (sm_89), bitsandbytes 0.50.2, torch 2.15.0+cu132,
FP16-free INT8 layer (`pack_original`), one warmup and `empty_cache`, median of
30 forwards:

| Shape (M x K x N) | Activation | Peak before | Peak after | Change |
| --- | --- | --- | --- | --- |
| 2048 x 4096 x 4096 | BF16 | 136.1 MiB | 80.0 MiB | -56.1 MiB (-41%) |
| 2048 x 4096 x 4096 | FP32 | 136.1 MiB | 96.0 MiB | -40.1 MiB (-30%) |
| 2048 x 4096 x 11008 | BF16 | 352.1 MiB | 161.0 MiB | -191.1 MiB (-54%) |
| 2048 x 4096 x 11008 | FP32 | 352.1 MiB | 204.0 MiB | -148.1 MiB (-42%) |

The 4096x4096 median latency was 0.583 ms -> 0.519 ms (BF16) and
0.567 ms -> 0.573 ms (FP32, within the run-to-run noise); the 11008-wide layer
was 1.868 ms -> 1.205 ms (BF16) and 1.730 ms -> 1.281 ms (FP32). Decode-sized
rows stay on the original compact quantizer and single-chunk epilogue, with
latency differences within noise. Reproduce with
`scripts/bench_bitsandbytes_int8_memory.py` and
[`tests/test_bitsandbytes_int8_scratch.py`](../tests/test_bitsandbytes_int8_scratch.py).

## Marlin and AWQ-Marlin preparation scratch

`AwqMarlinLinear.post_init` and `MarlinLinear.post_init` rewrite checkpoint
zero points, scales and packed weights into Marlin's runtime layout.  Those
preparations used to materialize full-width intermediates: `unpack_cols`
expanded AWQ `qzeros` into an `[groups, N]` INT32 tensor on the device,
`marlin_zero_points` permuted it twice, and `pack_cols` moved the full result
through CPU.  `marlin_scale_cast_is_exact` also cast the whole FP32 scale
tensor to the activation dtype and back at once.

The zero-point helpers now fold the AWQ interleave undo and Marlin column
permutation into one source-column map and process bounded row chunks.
CUDA inputs gather directly from the packed words on device; CPU inputs use a
NumPy chunk path.  Only the final packed tensor is allocated at full width.
The scale exactness check round-trips bounded row chunks, and `post_init`
releases each padding/permutation staging tensor before allocating the next
one.  The outputs are bitwise unchanged.

```mermaid
flowchart LR
    subgraph OLD["Before: full-width device staging"]
        A0["AWQ qzeros"] --> A1["unpack_cols: INT32 [groups, N] on device"]
        A1 --> A2["undo AWQ interleave + Marlin permute"]
        A2 --> A3["pack_cols: CPU round-trip"]
        A3 --> A4["Marlin qzeros"]
        B0["FP32 scales"] --> B1["cast whole tensor to activation dtype"]
        B1 --> B2["cast whole tensor back to FP32"]
        B2 --> B3["equality check"]
    end
```

```mermaid
flowchart LR
    A0["AWQ qzeros"] --> A1{"shape and pack factor valid?"}
    A1 -- No --> X["AssertionError before allocation"]
    A1 -- Yes --> A2["row chunk <= 256 KiB"]
    A2 --> A3["gather packed words, shift, mask and OR"]
    A3 --> A4["write packed output chunk"]
    A4 --> A5["Marlin qzeros"]
    B0["FP32 scales"] --> B1["row chunk <= 2 MiB"]
    B1 --> B2["cast chunk to activation dtype and back"]
    B2 --> B3{"chunk equal to source?"}
    B3 -- No --> B4["return False"]
    B3 -- Yes --> B5{"more rows?"}
    B5 -- Yes --> B1
    B5 -- No --> B6["return True"]
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class X,B4 failure
```

Measured on an RTX 4090 (sm89) and RTX 5090 (sm120), torch 2.15.0+cu132,
for a `4096 x 11008` 4-bit FP16 AWQ-Marlin layer.  Peak is the
`torch.cuda.max_memory_allocated` delta for one call; times are medians of
three alternating baseline/candidate runs.  The benchmark script is
`scripts/bench_marlin_awq_memory.py`.

| Measurement (RTX 4090, group 128) | Before | After | Change |
| --- | ---: | ---: | ---: |
| `post_init` peak | 27,478,016 B | 22,544,896 B | -4,933,120 B (-4.70 MiB) |
| `post_init` median | 1.503 ms | 1.103 ms | -0.400 ms |
| `awq_to_marlin_zero_points` peak | 4,227,584 B | 1,761,792 B | -2,465,792 B (-2.35 MiB) |
| `awq_to_marlin_zero_points` median | 0.883 ms | 0.331 ms | -0.552 ms |
| `marlin_scale_cast_is_exact` peak | 2,113,536 B | 2,113,536 B | unchanged |
| Decode M=1 median | 0.0260 ms | 0.0264 ms | within noise |
| Prefill M=512 median | 0.1976 ms | 0.1980 ms | within noise |

| Measurement (RTX 4090, group 32) | Before | After | Change |
| --- | ---: | ---: | ---: |
| `post_init` peak | 42,272,768 B | 22,544,896 B | -19,727,872 B (-18.81 MiB) |
| `post_init` median | 4.639 ms | 1.967 ms | -2.672 ms |
| `awq_to_marlin_zero_points` peak | 16,908,800 B | 2,290,176 B | -14,618,624 B (-13.94 MiB) |
| `awq_to_marlin_zero_points` median | 2.225 ms | 1.001 ms | -1.224 ms |
| `marlin_scale_cast_is_exact` peak | 8,454,144 B | 3,104,256 B | -5,349,888 B (-5.10 MiB) |
| `marlin_scale_cast_is_exact` median | 0.0369 ms | 0.1095 ms | +0.0726 ms |
| Decode M=1 median | 0.0278 ms | 0.0276 ms | within noise |
| Prefill M=512 median | 0.6347 ms | 0.6313 ms | within noise |

On the RTX 5090 the same peaks were 27,478,016 -> 22,544,896 B for group 128
and 42,272,768 -> 22,544,896 B for group 32; `post_init` medians were
1.482 -> 1.147 ms and 3.066 -> 1.704 ms.  Base and candidate outputs had
identical SHA-256 digests for both decode and prefill.

The regression is pinned by
[`test_marlin_awq_memory_scratch.py`](../tests/kernels/test_marlin_awq_memory_scratch.py)
and the [benchmark script](../scripts/bench_marlin_awq_memory.py).

## Marlin and AWQ-Marlin forward fallback scratch

`MarlinLinear` and `AwqMarlinLinear` keep packed Marlin weights resident, but
when `marlin_scale_cast_is_exact` fails for the checkpoint's FP32 scales they
set `_marlin_scale_fallback` and reconstruct a dense FP32 weight on every
forward. Previously both paths materialized the full `[K, N]` FP32 weight and
a full-row FP32 product before adding the bias and rounding to the activation
dtype; `MarlinLinear._unpack_checkpoint_weight` also built full unpacked code,
zero-point and scale planes.

Both fallbacks keep the original Ada (SM 8.9) `rows <= 64` 32 MiB FP32
output-column tile. For layers whose full FP32 weight is at least 128 MiB, the
bounded tile is extended only to the measured decode and small-batch cells:

- GPTQ `MarlinLinear`: 48 MiB tile for Ada `rows` 65..128 and Blackwell
  `rows` 1..128.
- AWQ `AwqMarlinLinear`: 64 MiB tile for Blackwell `rows` 1..32.

Rows above those limits, weights below 128 MiB, non-tileable broadcast biases,
grad-enabled calls, and other CUDA families keep the legacy full-weight path.
`linear_wide_bias_tiled` streams row chunks (24 MiB FP32 product target, at most
four chunks) into the activation-dtype output. `AwqMarlinLinear` reconstructs
each panel through `gptqmodel.quantization.awq.modules.dequant.awq_dequantize` for eligible 4-bit inputs or
`dequantize_gemm` for 8-bit and portable execution. `MarlinLinear` decodes
eligible INT4 and INT8 checkpoints with native CUDA. Both the full and tiled
routes read the parent row strides and write only the requested FP32 columns.
Symmetric decoding uses the midpoint code directly. Unsupported layouts retain
the Triton decoder where eligible. Otherwise `_unpack_checkpoint_weight`
reconstructs panels in 16 MiB row chunks. The 8-bit AWQ-Marlin tile alignment
uses `pack_factor = 32 // bits` for the word width and slicing instead of a
hard-coded 8.

```mermaid
flowchart TD
    A0["fallback forward"] --> B0{"Ada and M at most 64?"}
    B0 -- "yes" --> C0["32 MiB output-column tile"]
    B0 -- "no" --> D0["legacy full FP32 weight<br/>and full-row product"]
    C0 --> E0["bias add and one cast to activation dtype"]
    D0 --> E0
    classDef legacy fill:#fff4ce,stroke:#986800,color:#111
    class D0 legacy
```

```mermaid
flowchart TD
    A1["fallback forward"] --> G1{"which Marlin fallback?"}
    G1 -- "GPTQ" --> B1{"_marlin_fallback_tile_budget"}
    B1 -- "Ada, M at most 64" --> C1["32 MiB tile"]
    B1 -- "Ada/Blackwell, M at most 128,<br/>weight at least 128 MiB" --> D1["48 MiB tile"]
    B1 -- "otherwise" --> E1["legacy full weight"]
    G1 -- "AWQ" --> F1{"_awq_marlin_fallback_tile_budget"}
    F1 -- "Ada, M at most 64" --> H1["32 MiB tile"]
    F1 -- "Blackwell, M at most 32,<br/>weight at least 128 MiB" --> I1["64 MiB tile"]
    F1 -- "otherwise" --> E1
    C1 --> J1{"tileable bias, aligned N,<br/>no grad operands?"}
    D1 --> J1
    H1 --> J1
    I1 --> J1
    J1 -- "yes" --> K1["linear_wide_bias_tiled<br/>24 MiB row chunks"]
    J1 -- "no" --> E1
    E1 --> L1["linear_wide_bias full row"]
    classDef fallback fill:#fff4ce,stroke:#986800,color:#111
    class E1,L1 fallback
```

```mermaid
flowchart LR
    subgraph OLDU["Before: full unpacked weight"]
        Q0["qweight words"] --> U0["unpack_rows full codes"]
        Z0["qzeros"] --> ZP0["unpack_cols full zeros"]
        U0 --> A0["full affine weight"]
        ZP0 --> A0
        S0["scales"] --> A0
    end
```

```mermaid
flowchart LR
    subgraph NEWU["After: row-chunked unpack"]
        W0["qweight word chunk"] --> U1["unpack_rows codes"]
        Z1["zeros row gather"] --> A1["affine chunk"]
        S1["scales row gather"] --> A1
        U1 --> A1
        A1 --> O1["write into FP32 weight slice"]
        O1 --> M1{"more word chunks?"}
        M1 -- "yes" --> W0
    end
```

Measured against base `ad1f0f047` with
[`scripts/bench_awq_qlinear_scratch.py`](../scripts/bench_awq_qlinear_scratch.py)
(interleaved arms in one process, `bench_ab.py --self-check` noise floor 3.0%,
shared host, FP16; `--marlin-shapes` and `--marlin-rows` select the cells):

```bash
CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. /root/venv/bin/python \
  scripts/bench_awq_qlinear_scratch.py \
  --baseline-root <base-checkout> --skip-gemm --skip-gemv --skip-cpu \
  --marlin-shapes 4096x11008 --marlin-rows 1,16,32,64,128 \
  --rounds 6 --iters 10
```

| Path | GPU | Shape | M | Peak before | Peak after | Latency before | Latency after | Verdict |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | :--- |
| GPTQ-Marlin fallback | RTX 5090 | 4096x11008 | 1 | 204.06 MiB | 80.05 MiB | 252.1 us | 187.3 us | 1.35x faster, rel 1.93e-5 |
| GPTQ-Marlin fallback | RTX 5090 | 4096x11008 | 64 | 207.69 MiB | 83.09 MiB | 279.2 us | 262.8 us | 1.06x faster, rel 1.54e-5 |
| GPTQ-Marlin fallback | RTX 5090 | 4096x11008 | 128 | 211.38 MiB | 86.19 MiB | 338.3 us | 320.6 us | 1.06x faster, rel 5.55e-6 |
| GPTQ-Marlin fallback | RTX 5090 | 4096x8192 | 512 | 184.00 MiB | 184.00 MiB | 599.3 us | 602.4 us | within noise, bitwise |
| GPTQ-Marlin fallback | RTX 5090 | 4096x8192 | 2048 | 256.00 MiB | 256.00 MiB | 2239.4 us | 2227.1 us | within 4.3% noise, bitwise |
| GPTQ-Marlin fallback (Ada 48 MiB tile) | RTX 4090 | 4096x8192 | 128 | 142.12 MiB | 61.62 MiB | 380.7 us | 376.5 us | 1.01x, within 3.0% noise, rel 1.47e-5 |
| GPTQ-Marlin fallback (Ada legacy) | RTX 4090 | 4096x8192 | 512 | 160.12 MiB | 160.12 MiB | 807.9 us | 808.8 us | within noise, bitwise |
| AWQ-Marlin fallback | RTX 5090 | 4096x11008 | 1 | 204.06 MiB | 96.05 MiB | 248.1 us | 198.6 us | 1.25x faster, rel 1.83e-5 |
| AWQ-Marlin fallback | RTX 5090 | 4096x11008 | 16 | 204.92 MiB | 96.84 MiB | 265.4 us | 246.3 us | 1.08x faster, rel 1.24e-5 |
| AWQ-Marlin fallback | RTX 5090 | 4096x11008 | 32 | 205.84 MiB | 97.67 MiB | 255.8 us | 243.0 us | 1.05x faster, rel 1.69e-5 |
| AWQ-Marlin fallback | RTX 5090 | 4096x11008 | 64 | 207.69 MiB | 207.69 MiB | 276.9 us | 276.7 us | within noise, bitwise |
| AWQ-Marlin fallback (Ada 32 MiB tile) | RTX 4090 | 4096x8192 | 64 | 42.62 MiB | 42.62 MiB | 301.4 us | 295.4 us | 1.02x, within 4.9% noise, bitwise |
| AWQ-Marlin fallback (Ada legacy) | RTX 4090 | 4096x8192 | 128 | 142.12 MiB | 142.12 MiB | 377.3 us | 377.7 us | within noise, bitwise |

The 4096x8192 prefill runs used `--marlin-rows 1,64,128,512,2048` on both GPUs.
Rows above the tiled gate keep the legacy path and match baseline bitwise; the
tiled rows differ only by FP32 GEMM column grouping and remain within the
independent FP64 oracle tolerance.

The regression is pinned by
[`test_marlin_awq_memory_scratch.py`](../tests/kernels/test_marlin_awq_memory_scratch.py).
On unmodified base `ad1f0f047`, the new large-weight GPU tests fail at the peak
assertions for both FP16 and BF16: RTX 4090 GPTQ M=128 peaks at 142.1 MiB
(2 failures, limit 112 MiB), and RTX 5090 GPTQ M=1/64/128 peak at
160/163/166 MiB while AWQ M=1/16/32 peak at 160/160.8/161.5 MiB (12 failures;
limits 112/128 MiB). The 24 pre-existing nodes retain their prior red evidence
against `a162dd4f8` (8 tiling peak failures on RTX 4090). After the change all
67 nodes pass or skip as expected: RTX 4090 55 pass / 12 skip and RTX 5090 53
pass / 14 skip, with the skips limited to architecture-specific families. The
25 policy boundary nodes cover the 128 MiB weight threshold, rows 64/65/128/129
and 32/33, and Ada/Blackwell/Hopper/other families. Repeated runs in the GPU
tests are bitwise identical and remain within `2e-3` of the FP64 oracle.

### Kernel contract

| Field | Value |
| --- | --- |
| Operation | Fallback affine decode `(code - zero) * scale` into FP32, FP32-accumulating GEMM, one bias add before the single activation-dtype rounding; 4-bit and 8-bit GPTQ/AWQ packed layouts |
| Regimes | Any M in the fallback. Ada keeps M at most 64 at 32 MiB for every weight size; Ada M 65..128 and Blackwell M 1..128 use a 48 MiB GPTQ tile when the full FP32 weight is at least 128 MiB; Blackwell AWQ M 1..32 uses a 64 MiB tile under the same weight threshold. Larger M and other families use the legacy full weight. Bits 4/8 for Marlin, 2/4/8 for the shared Triton decoder column tiles, group sizes `-1/32/64/128` |
| Dispatch domain | `_marlin_scale_fallback` true (FP32 scales not exact in the activation dtype). `_marlin_fallback_tile_budget` / `_awq_marlin_fallback_tile_budget` select the budget from `in_features * out_features * 4`, `rows`, and `tuning_family`; a non-`None` budget requires tileable bias (scalar, 1-D `[N]` or 2-D `[1, N]`), `out_features % pack_factor == 0`, and no grad-requiring operands. GPTQ Marlin tries CUDA first for eager INT4/8 packed in 32-bit words. The optional Triton tile fallback requires contiguous 32-bit packed buffers on the same device and `max(K * tile_width, qweight.numel(), scales.numel()) < 2**31`. Otherwise `_unpack_checkpoint_weight` handles the requested columns in row chunks |
| Layouts | Unchanged packed buffers: GPTQ `qweight [K/pack, N]` and `qzeros [groups, N/pack]`; AWQ `qweight [K, N/pack]` and `qzeros [groups, N/pack]`; scales keep FP32 for the fallback; no repack |
| Numerics | Legacy rows are bitwise identical to the pre-change path. Tiled rows differ only by FP32 GEMM column grouping: relative difference is at most `1.93e-5` against base across the measured cells and within `2e-3` of the independent FP64 packed-code oracle for FP16 and BF16. Column-tile decode is bitwise identical to the full decode. FP64 bias promotes the product before the add. Bits 8 uses `pack_factor = 32 // 8 = 4` for tile and word slicing |
| Determinism | Fixed output-column and row chunk sizes; no atomics or data-dependent ordering; repeated runs are bitwise identical in the tests |
| Arch coverage | RTX 4090 (SM 8.9) and RTX 5090 (SM 12.0) run for tiled and legacy FP16/BF16 paths. Hopper and other families are policy-tested to keep the legacy path but not executed. Other architectures not run |
| Resources | Tiled fallback: FP32 weight tile bounded by 32/48/64 MiB by cell, FP32 product row chunks targeting 24 MiB, unpack row chunks of 16 MiB; GPTQ CUDA and Triton tiles read parent strides directly with no contiguous slice copy. Legacy fallback keeps the full FP32 weight but unpacked code/scale planes stay row-chunked. No retained scratch |
| Runtime contract | `SUPPORTS_GRAPH_CAPTURE` unchanged; dispatch is shape/architecture static and has no host sync. No new environment switch or global state |
| Selectability | `backend=BACKEND.MARLIN` with inexact FP32 scales; no opt-in switch. Compare against base commit `ad1f0f047` with `--baseline-root` |

## Marlin activation-order permutation scratch

Activation-order GPTQ Marlin (`has_act_order`, with `g_idx` and `perm`) must
permute the activation columns before the GEMM. The old native path permuted
the whole `M x K` activation into `a_tmp`, then ran the split-M GEMM loop on
that full contiguous copy. `a_tmp` therefore scaled with the batch: 32 MiB at
`M=4096, K=4096` FP16, 64 MiB at `M=8192, K=4096`, and 112 MiB at
`M=4096, K=28672`. Batches at or below the 2048-row cap keep their size.

The permutation now runs inside the existing GEMM launch loop. Each launch
permutes only its own `prob_m_split` rows into `a_tmp`, with `prob_m_split`
capped at `MARLIN_MAX_PERMUTE_ROWS = 2048` while `permute_a` is active. The
launch reads `a_tmp` with `lda = K`; the source `A` pointer still advances by
the caller's original row stride. Every chunk reuses the same bounded buffer
on the same CUDA stream, so stream ordering keeps each permutation and its
GEMM serialized without new synchronization. `marlin_scratch_sizes_checked`
sizes `a_tmp` as `min(M, 2048) * K`. An explicit legacy full-size buffer stays
valid because capacity validation is a lower bound. Non-permuting paths,
`is_k_full` conversion, small-M launch geometry and arithmetic are unchanged.

```mermaid
flowchart LR
    subgraph OLD["Old: full-batch permutation"]
        A1["A (M x K)"] --> P1["cutlass_permute_cols_kernel<br/>all M rows"]
        P1 --> T1["a_tmp (M x K)"]
        T1 --> G1["Marlin GEMM launches<br/>lda = K"]
        G1 --> O1["output"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["New: bounded per-launch permutation"]
        A2["A (M x K, original stride)"] --> L2["split M into launches<br/>prob_m_split at most 2048"]
        L2 --> P2["cutlass_permute_cols_kernel<br/>only this launch's rows"]
        P2 --> T2["a_tmp (min(M, 2048) x K)"]
        T2 --> G2["Marlin GEMM launch<br/>rows = prob_m_split"]
        G2 --> O2["output rows"]
        G2 -.->|"next chunk advances A by original lda"| L2
    end
```

Measured on an idle RTX 4090 (128 SMs, SM 8.9, torch 2.15.0+cu132), 4-bit
GPTQ with activation order, group size 32, FP32 reduction on, FP16. Peak
delta is `torch.cuda.max_memory_allocated` minus baseline for one GEMM call
including the output; scratch subtracts the output. Latency is the median
GPU-event span of 10-call batches across 4 alternating baseline/candidate
process rounds using
[`scripts/bench_marlin_permute_scratch.py`](../scripts/bench_marlin_permute_scratch.py)
against base `66505e16d`. The A/A control noise floor was 3.0%.

| Layer (N x K) | M | Peak before | Peak after | Scratch before | Scratch after | Saved | Latency before | Latency after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 x 4096 | 1 | 1.02 MiB | 1.02 MiB | 1.01 MiB | 1.01 MiB | 0.00 MiB | 0.0130 ms | 0.0131 ms |
| 4096 x 4096 | 8 | 1.12 MiB | 1.12 MiB | 1.06 MiB | 1.06 MiB | 0.00 MiB | 0.0129 ms | 0.0132 ms |
| 4096 x 4096 | 16 | 1.25 MiB | 1.25 MiB | 1.12 MiB | 1.12 MiB | 0.00 MiB | 0.0132 ms | 0.0132 ms |
| 4096 x 4096 | 2048 | 40.00 MiB | 40.00 MiB | 24.00 MiB | 24.00 MiB | 0.00 MiB | 0.9084 ms | 0.9081 ms |
| 4096 x 4096 | 2049 | 40.02 MiB | 40.01 MiB | 24.01 MiB | 24.00 MiB | 0.01 MiB | 0.9157 ms | 0.9174 ms |
| 4096 x 4096 | 4096 | 72.00 MiB | 56.00 MiB | 40.00 MiB | 24.00 MiB | 16.00 MiB | 1.8369 ms | 1.8304 ms |
| 4096 x 4096 | 8192 | 136.00 MiB | 88.00 MiB | 72.00 MiB | 24.00 MiB | 48.00 MiB | 3.4149 ms | 3.4056 ms |
| 11008 x 4096 | 2048 | 67.00 MiB | 67.00 MiB | 24.00 MiB | 24.00 MiB | 0.00 MiB | 2.2624 ms | 2.2533 ms |
| 11008 x 4096 | 8192 | 244.00 MiB | 196.00 MiB | 72.00 MiB | 24.00 MiB | 48.00 MiB | 9.0722 ms | 9.0528 ms |
| 4096 x 14336 | 2048 | 80.00 MiB | 80.00 MiB | 64.00 MiB | 64.00 MiB | 0.00 MiB | 2.9284 ms | 2.9320 ms |
| 4096 x 14336 | 4096 | 152.00 MiB | 96.00 MiB | 120.00 MiB | 64.00 MiB | 56.00 MiB | 5.8800 ms | 5.8672 ms |

Every FP16 row is within its 3.0% to 3.4% noise floor. BF16 repeats the same
memory savings with latency ratios 0.998 to 1.012 inside 3.0% to 4.1% noise.
On an RTX 5090 (SM 12.0, 170 SMs), the same FP16 matrix repeats the savings
with ratios 0.991 to 1.007 inside 3.0% to 3.1% noise. Decode rows `M <= 16`
and batches at or below the `M = 2048` cap keep their previous scratch and
are unchanged.

The regression is pinned by
[`test_marlin_permute_scratch.py`](../tests/kernels/test_marlin_permute_scratch.py)
and the updated shared C++ sizing check in
[`test_marlin_scratch_capacity.py`](../tests/test_marlin_scratch_capacity.py).
On unmodified base `66505e16d`, the peak assertion fails at
`33,560,576 <= 25,170,016` bytes for FP16 `M=4097, K=2048, N=1024` on the RTX
4090, and the capacity assertion reports `524,544 != 524,288` elements at
`M=2049, K=256`; the compiled helper test also fails its capped-capacity
assertion. After the change the new and updated nodes pass (`19 passed`),
and the targeted Marlin family passes (`137 passed` with two visible GPUs).
The tests cover FP16/BF16, 4/8-bit, odd M, `is_k_full=False`, bitwise parity
against legacy full-size scratch, an independent FP64 dense oracle within
`2e-3`, and multi-chunk CUDA graph replay.

Reproduce with:

```bash
CUDA_VISIBLE_DEVICES=0 /root/venv/bin/python \
    scripts/bench_marlin_permute_scratch.py \
    --baseline-root ../marlin_base --dtype fp16
CUDA_VISIBLE_DEVICES=0 /root/venv/bin/python \
    scripts/bench_marlin_permute_scratch.py --self-check
```

### Kernel contract

| Field | Value |
| --- | --- |
| Operation | Activation-order GPTQ Marlin column permutation of `A` before the FP32-accumulating GEMM; no math or epilogue change |
| Regimes | Activation-order 4/8-bit GPTQ. Decode `M <= 16` and prefill up to `M=8192`; tested `N` 4096/11008, `K` 2048/4096/14336; FP16 and BF16 |
| Dispatch domain | `has_act_order` with `g_idx` and `perm`; `permute_a` remains true when `is_k_full` clears the act-order flag; each launch capped at 2048 rows; non-act-order and AWQ-Marlin paths unchanged |
| Layouts | Input `A` keeps its caller row stride; `a_tmp` is contiguous `min(M, 2048) * K` activation dtype; `perm` length `K`; outputs unchanged |
| Numerics | Bitwise identical to the legacy full-`M` permutation and explicit full-size `a_tmp`; within `2e-3` of the independent FP64 dense oracle for FP16/BF16 |
| Determinism | Fixed row chunking and original column permutation; repeated calls are bitwise identical |
| Arch coverage | RTX 4090 (SM 8.9) FP16/BF16 and RTX 5090 (SM 12.0) FP16 run; other supported architectures were not executed here |
| Resources | `a_tmp` bounded by 2048 rows (16 MiB at K=4096 for FP16/BF16); reduction `c_tmp` unchanged; no retained scratch |
| Runtime contract | Same CUDA stream; graph capture/replay over multiple chunks passes; no host sync or environment switch |
| Selectability | Default path; caller-owned full-size `a_tmp` remains accepted for legacy callers. Compare against base `66505e16d` with `--baseline-root` |

## GPU linear algebra scratch

The native CUDA/HIP Cholesky inverse and one-sided Jacobi SVD allocate only
per-call scratch; no buffer is retained per device, stream or module.
`invert_blocked_factor` no longer allocates a separate right-product buffer
for its merge levels.  The right product is staged in the still-unused upper
triangle of the inverse working matrix, the left launch reads that slot, and
for orders below 2048 and layout fallbacks the final symmetric Gram launch
overwrites the whole output; orders of 2048 and above use the in-place output
workspace below.  The right-product buffer previously reached `n² / 4` elements
(`64 MiB` at FP32 order 8192).

`run_jacobi` caps its global workspace at one resident wave.  It queries
`cudaOccupancyMaxActiveBlocksPerMultiprocessor`, allocates
`min(count, resident_blocks) * workspace` doubles, and uses a persistent
atomic work queue when the batch exceeds that wave; batches that fit in one
wave keep the original one-block-per-matrix launch.  Previously the workspace
grew as `count * workspace`, reaching `539 MiB` for 2048 FP32 128×128 matrices.

| Scratch | Previous lifetime | Current lifetime |
| --- | --- | --- |
| Cholesky inverse right-product tiles | Separate `temporary` buffer sized for the largest merge level | Upper triangle of the inverse working matrix until the final Gram overwrites it |
| Jacobi SVD global workspace | `count * workspace` doubles, growing with the batch | One resident wave of slots reused through an atomic queue |

Measured on RTX 4090 and RTX 5090; the full before/after tables, diagrams and
reproduction command are in
[GPU linear algebra](gpu-linalg.md#bounded-cholesky-inverse-and-jacobi-svd-scratch).

### Cholesky inverse in-place output workspace

`invert_blocked_factor` in `cholesky_inverse.cu` previously allocated a full
`n × n` inverse workspace in addition to the caller's output.  The merge levels
used the workspace lower triangle for the evolving inverse and its upper
triangle for the right product, then the final symmetric Gram launch read the
workspace and wrote both triangles of the output.

For FP32 and FP64 orders of 2048 and above, the output buffer now doubles as
the inverse workspace when it does not alias the factor, or when an aliased
factor is a lower-triangular factor in either row-major or column-major layout.
The merge levels stay in place; the final Gram launch writes its results into
the still-free upper triangle and stores the diagonal in an `n`-element vector,
so it never overwrites the lower-triangular inverse it is still reading.  A
second launch, `cutlass_mirror_gram`, mirrors 32×32 upper tiles into the lower
triangle through shared memory and fills the diagonal.  Orders below 2048 keep
the separate workspace so the extra mirror launch does not dominate their
short critical path.  An aliased upper factor keeps the separate workspace and
the direct two-sided Gram write.

A column-major lower factor (the layout returned by Torch's Cholesky) is moved
into row-major storage in place by `cutlass_transpose_lower_inplace` before the
merge levels run.  The factor's lower triangle occupies the upper half of the
row-major address space, so each thread copies one element into the free lower
half; reads and writes are disjoint.  The kernel then updates its strides to
the row-major lower layout and follows the same in-place path as a row-major
factor.  The returned tensor keeps the caller's strides and symmetric data, so
its logical inverse is unchanged and bitwise equal to the separate-workspace
result.

```mermaid
flowchart LR
    subgraph OLD["Before: separate inverse workspace"]
        O1["invert_blocked_factor"] --> O2["at::empty(n, n)<br/>inverse workspace"]
        O2 --> O3["Merge levels write inverse lower<br/>and stage right products upper"]
        O3 --> O4["Gram reads inverse and writes<br/>both output triangles"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: output buffer is the inverse workspace"]
    N1["invert_blocked_factor<br/>order at least 2048"] --> N2{"Output aliases factor?"}
    N2 -- upper factor --> F1["Allocate n x n workspace<br/>direct two-sided Gram"]
    N2 -- no or lower row-major --> N3["Use output as inverse workspace"]
    N2 -- lower column-major --> T1["cutlass_transpose_lower_inplace<br/>move lower triangle in place"]
    T1 --> N3
        N3 --> N4["Merge levels stage right product<br/>in upper triangle"]
        N4 --> N5["Gram writes upper triangle<br/>and n-element diagonal vector"]
        N5 --> N6["cutlass_mirror_gram fills lower triangle<br/>and diagonal"]
        N6 --> N7["Return symmetric output"]
        F1 --> N7
    end
    classDef fallback fill:#fef3c7,stroke:#b45309,color:#78350f
    class F1 fallback
```

| Scratch | Before | After |
| --- | --- | --- |
| Blocked inverse workspace, orders 2048 and above | `at::empty({n, n})`, one full `n²` matrix alongside the output | Output buffer holds the inverse; only an `n`-element diagonal vector remains |
| Gram result staging | Gram wrote both output triangles directly | Gram writes the upper triangle and diagonal vector; `cutlass_mirror_gram` fills the lower triangle and diagonal |
| Aliased column-major lower factor, orders 2048 and above | `n²` workspace beside the caller's factor | Lower triangle moved into row-major storage in place, then reused as the inverse workspace |
| Orders below 2048 and aliased upper factors | `n²` workspace | Unchanged |

Measured on RTX 4090 and RTX 5090 (torch 2.15.0+cu132) with
`scripts/bench_gpu_linalg_memory.py` (`torch.cuda.max_memory_allocated`
deltas; preallocated outputs are excluded from the peak) and an event-timed
alternating A/B against the base extension.  Orders 512 and 1024 are unchanged
because the in-place path starts at 2048.  Alternating A/B rounds against the base extension, with the
documented 3% protocol floor, show no latency regression beyond that floor;
the host is shared, so small differences remain within run-to-run spread.

| GPU | Order | Output | Peak before | Peak after | Latency before | Latency after |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| RTX 4090 | 2048 | allocated | 32.00 MiB | 16.01 MiB | 488.5 µs | 490.4 µs |
| RTX 4090 | 2048 | preallocated | 16.00 MiB | 0.01 MiB | 487.5 µs | 489.6 µs |
| RTX 4090 | 4096 | allocated | 128.00 MiB | 64.02 MiB | 1920.2 µs | 1929.7 µs |
| RTX 4090 | 4096 | preallocated | 64.00 MiB | 0.02 MiB | 1914.3 µs | 1924.7 µs |
| RTX 4090 | 8192 | allocated | 512.00 MiB | 256.03 MiB | 13290.5 µs | 13500.3 µs |
| RTX 4090 | 8192 | preallocated | 256.00 MiB | 0.03 MiB | 13315.4 µs | 13440.3 µs |
| RTX 5090 | 2048 | allocated | 32.00 MiB | 16.01 MiB | 411.7 µs | 414.6 µs |
| RTX 5090 | 2048 | preallocated | 16.00 MiB | 0.01 MiB | 410.7 µs | 414.7 µs |
| RTX 5090 | 4096 | allocated | 128.00 MiB | 64.02 MiB | 1474.6 µs | 1479.0 µs |
| RTX 5090 | 4096 | preallocated | 64.00 MiB | 0.02 MiB | 1474.5 µs | 1474.5 µs |
| RTX 5090 | 8192 | allocated | 512.00 MiB | 256.03 MiB | 10237.7 µs | 10247.4 µs |
| RTX 5090 | 8192 | preallocated | 256.00 MiB | 0.03 MiB | 10271.6 µs | 10468.8 µs |

When the factor is its own output (`out=factor`), the same peak drop applies:
at order 8192 the call goes from a 256 MiB workspace to the 0.03 MiB diagonal
vector.  The in-place path is bitwise identical to the fallback path, and the
base kernel and this revision produced bitwise-identical outputs for orders
144, 176, 256, 1024, and 2048 in the A/B run.

For a column-major lower factor aliased with its output, orders 2048, 4096 and
8192 previously allocated a 16, 64 or 256 MiB workspace in FP32 (32 MiB at
order 2048 for FP64).  After the in-place transpose, the peak temporary is the
same small diagonal vector (under 0.04 MiB), and the inverse is bitwise equal
to the separate-workspace result at every measured order.  The pre-step runs
only when the output aliases a lower factor, so allocated outputs keep their
existing path.

Regression tests in `tests/test_gpu_cholesky_inverse.py` assert the bounded
peak for allocated, preallocated and aliased outputs, and that the in-place
and fallback Gram paths are bitwise equal for lower and upper layouts.

### Feature-axis norm fallbacks and CPU exceptional rows

On CUDA, `torch.linalg.vector_norm` widens the whole operand when the reduced
axis is not the last one.  A `4096 x 8192` FP16 or BF16 matrix therefore adds a
128 MiB FP32 plane, or a 512 MiB FP64 plane when `dtype=torch.float64` is
requested.  `linalg_dispatch("vector_norm", ...)` now asks `try_gpu` first and,
when it returns `None`, calls `_gpu_vector_norm.vector_norm_fallback`.  Large
feature-axis L2 inputs on a supported device run the native `feature_norm`
kernel directly, which reads FP16/BF16 and writes one FP32 scalar per column;
when `dtype=None` the result is cast back to the input dtype.  A large FP64
request tiles columns at `_FEATURE_NORM_TILE_ELEMENTS` (1 Mi-element), calls
Torch on each tile, and concatenates the outputs.  Small tensors, explicit
`out`, autograd, autocast, compiled calls and functorch transforms keep the
original Torch path.

On CPU, `range_safe_vector_norm_rows` still computes native FP32 row norms and
recomputes only out-of-range rows in FP64.  It now processes those exceptional
rows in chunks of at most `_CPU_EXCEPTIONAL_ROW_ELEMENTS` (1 Mi-element)
instead of copying every flagged row at once.

```mermaid
flowchart LR
    subgraph OLD["Before: unbounded widening"]
        A["torch.linalg.vector_norm x, dim=0"] --> B["Widen whole input<br/>FP32: 128 MiB at 4096x8192<br/>FP64: 512 MiB"]
        B --> C["Reduce widened tensor"]
        C --> D["Column norms"]
        E["range_safe_vector_norm_rows CPU"] --> F["index_select all exceptional rows<br/>up to 128 MiB copy"]
        F --> G["Recompute FP64 norms"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: bounded fallbacks"]
        D0["linalg_dispatch vector_norm"] --> T{"try_gpu result?"}
        T -- yes --> N0["Native envelope kernel"]
        T -- no --> FB["vector_norm_fallback"]
        FB --> C1{"Large feature-axis<br/>low-precision L2?"}
        C1 -- yes --> K1["feature_norm reads FP16/BF16<br/>writes one FP32 scalar per column"]
        C1 -- no --> C2{"dtype=float64<br/>large?"}
        C2 -- yes --> K2["Tile columns at 1 Mi-element<br/>call Torch per tile and concatenate"]
        C2 -- no --> T0["Original Torch call"]
        R0["range_safe_vector_norm_rows CPU"] --> R1["Chunk exceptional rows<br/>at most 1 Mi-element"]
        R1 --> R2["Same per-row FP64 reduction"]
    end
```

| Path | Before | After |
| --- | --- | --- |
| CUDA feature-axis L2, `dtype=None` or `float32` | Full FP32 widening of the input | `feature_norm` reads FP16/BF16 directly; output is one value per column |
| CUDA feature-axis `dtype=torch.float64` | Full FP64 widening | Tiled Torch calls over at most 1 Mi-element, concatenated |
| CPU exceptional rows in `range_safe_vector_norm_rows` | One `index_select` copy of every exceptional row | Bounded 1 Mi-element row chunks with the same FP64 reduction |
| Small tensors, `out`, autograd, autocast, compiled calls | Torch | Torch (unchanged) |

Measured on RTX 4090 and RTX 5090 (torch 2.15.0+cu132); peak is the
`torch.cuda.max_memory_allocated` delta for one call and latency is the median
of ten calls.  CPU values use one thread and an all-exceptional `2**-70`
input.

| Workload | Before | After | Change |
| --- | ---: | ---: | ---: |
| RTX 4090, `vector_norm` 4096x8192 BF16 `dim=0`, `dtype=None` | 96.02 MiB / 0.028 ms | 0.05 MiB / 0.056 ms | −96 MiB, +0.028 ms |
| RTX 5090, `vector_norm` 4096x8192 BF16 `dim=0`, `dtype=None` | 128.02 MiB / 0.021 ms | 0.05 MiB / 0.047 ms | −128 MiB, +0.026 ms |
| RTX 4090, same shape, `dtype=float64` | 448.06 MiB / 0.66 ms | 24.06 MiB / 0.58 ms | −424 MiB, −0.08 ms |
| RTX 5090, same shape, `dtype=float64` | 512.06 MiB / 0.39 ms | 24.06 MiB / 0.66 ms | −488 MiB, +0.27 ms |
| CPU 4096x8192 all-exceptional, BF16 | 64.09 MiB / 153.54 ms | 4.06 MiB / 62.28 ms | −60 MiB, −91 ms |
| CPU 4096x8192 all-exceptional, FP32 | 128.09 MiB / 153.95 ms | 8.06 MiB / 23.63 ms | −120 MiB, −130 ms |

The CUDA fallback is memory-first: on the RTX 4090 shape above it takes about
0.028 ms longer than the Torch widening path while removing the 96–512 MiB
plane.  `vector_norm_supported` and the measured speed envelope were left
unchanged.

### Blocked FP64 QR panel scratch

`qr_blocked` previously kept a WY update buffer for every panel, totalling
about `n² / 2` doubles.  Factorization applied one panel immediately to the
trailing columns, and Q replay read each stored panel later.  The kernel now
allocates one `n * kPanelColumns` (8 columns) scratch panel.  Factorization
overwrites it for each panel; replay recomputes each panel's W from the stored
reflectors, `tau` and `Gram` with `cutlass_wy_kernel` before applying it to Q.

```mermaid
flowchart LR
    subgraph OLD["Before: all panel W buffers retained"]
        A["qr_blocked"] --> B["Allocate sum width*(n-offset)<br/>about n²/2 doubles"]
        B --> C["Factor each panel and apply its W"]
        C --> D["Replay Q from stored W panels"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: one panel scratch plus replay recomputation"]
        A["qr_blocked"] --> B["Allocate n * kPanelColumns doubles"]
        B --> C["Factor panel, write W, update trailing columns"]
        C --> D["Replay Q: cutlass_wy_kernel recomputes W<br/>from reflectors, tau and Gram"]
        D --> E["apply_panel updates Q"]
    end
```

| Scratch | Before | After |
| --- | --- | --- |
| WY update storage | One W buffer per panel, about `n²/2` doubles | One `n * kPanelColumns` buffer reused per panel |
| Q replay | Reads stored W for every panel | Recomputes W from reflectors, `tau` and `Gram` before applying |
| Order 2048 peak / latency on RTX 4090 | 80.20 MiB / 45.22 ms | 64.27 MiB / 47.02 ms |
| Order 1024 peak / latency on RTX 4090 | 21.05 MiB / 12.14 ms | 16.13 MiB / 13.02 ms |
| Order 512 peak / latency on RTX 4090 | 5.05 MiB / 3.84 ms | 4.07 MiB / 4.28 ms |

The single-panel scratch cuts peak VRAM by about 20% at the measured orders
and costs about 7–11% QR latency from the extra WY launch per panel.  Full
diagrams and reproduction notes are in
[GPU linear algebra](gpu-linalg.md#bounded-norm-fallbacks-and-blocked-qr-scratch).

```bash
PYTHONPATH=. python scripts/bench_torch_linalg_scratch.py cpu_range
PYTHONPATH=. python scripts/bench_torch_linalg_scratch.py cuda_vnorm
PYTHONPATH=. python scripts/bench_torch_linalg_scratch.py cuda_qr
```

## Host FP64 Cholesky scratch

`fp64_cholesky` factors host-resident FP64 SPD matrices on MLX's CPU stream in
blocks of at most `DIRECT_MAX` (1536) rows. The previous implementation
returned a full factor from every recursive call, copied each block through a
temporary torch tensor, and rebuilt each parent factor with zero padding and
nested `mx.concatenate`. While the trailing recursion ran, every parent's
working matrix, panel, upper factor and assembled factor stayed live.

The new loop factors one diagonal block, copies that block and its panel
directly into the preallocated torch output, and replaces the MLX working
matrix with the smaller trailing block. No parent factor is assembled. The
output's upper triangle is cleared once with `tril_`; the existing finiteness
fallback and torch error path are unchanged.

```mermaid
flowchart LR
    subgraph OLD["Before: recursive factor assembly"]
        A0["_factor_into matrix, out"] --> A1["Factor upper block recursively"]
        A1 --> A2["Copy block through temporary torch tensor"]
        A2 --> A3["Assemble factor with mx.zeros and nested mx.concatenate"]
        A3 --> A4["Keep parent work, panel and upper factor live<br/>during trailing recursion"]
        A4 --> A5["Allocate torch.zeros output and write blocks"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: one shrinking trailing workspace"]
        B0["fp64_cholesky"] --> B1["Copy input once with _to_mx"]
        B1 --> B2["Factor diagonal block at or below DIRECT_MAX"]
        B2 --> B3["Copy diagonal block into torch output"]
        B3 --> B4["Build panel from tri_inv and copy into output"]
        B4 --> B5["Compute trailing block and drop prior work and panel"]
        B5 --> B6{"Trailing order above DIRECT_MAX?"}
        B6 -- yes --> B2
        B6 -- no --> B7["Factor final block, clear upper triangle with tril_"]
        B7 --> B8["Check finiteness; fall back to torch only on failure"]
    end
```

| Scratch | Before | After |
| --- | --- | --- |
| Per-level output staging | `_from_mx` allocated a torch block beside every MLX factor | Rows copied straight into the preallocated torch output |
| Parent factor assembly | `mx.zeros` pad plus two `mx.concatenate` calls per level | None; diagonal blocks and panels are written as they are produced |
| Recursive workspace | Parent work, upper factor and panel stayed live while trailing recursion ran | One shrinking trailing matrix and its current panel only |
| Output allocation | `torch.zeros` zeroed the full matrix before block writes | `torch.empty`, with the upper triangle cleared once by `tril_` |

Measured on the shared host CPU (MLX 0.32.4 CPU stream, torch 2.15.0+cu132,
host load 36-55; `CUDA_VISIBLE_DEVICES` empty), using the same 256-row
low-rank damped Hessian for both arms. Peak is `mx.get_peak_memory()` minus
the baseline active bytes for one call; RSS is the sampled process delta.
Latency is the median of two alternating in-process rounds. Both arms produced
bitwise-identical factors at orders 2048, 2049, 2050, 2100, 3072 and 4096;
reconstruction relative error stayed at `1.4e-15` to `1.7e-15`.

| Order | MLX peak before | MLX peak after | RSS peak before | RSS peak after | Median latency before | Median latency after |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 72.4 MiB | 53.9 MiB | 125.5 MiB | 114.2 MiB | 1332.1 ms | 1331.8 ms |
| 3072 | 162.0 MiB | 126.0 MiB | 273.2 MiB | 192.0 MiB | 4782.1 ms | 4723.6 ms |
| 4096 | 360.9 MiB | 262.4 MiB | 544.8 MiB | 366.0 MiB | 12202.4 ms | 11957.1 ms |

The regression is
[`test_fp64_cholesky_mlx_scratch_stays_bounded`](../tests/test_metal_fp64_cholesky.py).
On base `5c06f55a9`, its order-3072 peak was 162.0 MiB against the 136.8 MiB
bound and failed; after the change the same node passes at 126.0 MiB.

## Gated delta and unit-lower solve scratch

`torch_chunk_gated_delta_rule` feeds two unit-lower solves per chunk.  The old
path transposed the inputs and padded them with `torch.nn.functional.pad`,
which preserved the transposed strides.  Each solve then copied its
right-hand side to contiguous memory, and the `weighted_key @ key.T` matmul
copied both operands.  `lower + torch.eye` materialised a second `[B,H,N,C,C]`
system, and the two right-hand sides (`v * rate` and
`weighted_key * gate.exp()`) each materialised a full FP32 block beside the
solve output.  At the end, `torch.cat`, `.contiguous()` and the dtype cast kept
the block list, concatenated tensor and transposed copy live together.

`blocks` now writes one contiguous FP32 block per operand, zeroing only a
partial tail and scaling `q` in place.  The solve receives that strict lower
triangle directly: the kernel ignores the diagonal, so no identity tensor is
needed.  In inference the fresh right-hand-side blocks are multiplied in place
instead of creating another full block, and the large intermediates are
released before the final concatenation.  The differentiable path keeps its
out-of-place operands and graph.

`_UnitLowerSolve.backward` now checks `ctx.needs_input_grad` and runs only the
requested `backsolve` / `dl` stages, so a right-hand-side-only backward no
longer allocates a system-sized gradient.  `uls_dl` also returns one zero
tensor for an empty right-hand side instead of allocating an empty output and
then `zeros_like`.  The native forward, back-substitution and `dl` kernels keep
no global scratch; their only per-call storage is fixed shared memory (32 KiB
for the chunk-64 forward, 18 KiB for `dl`).  Paged-KV single-query decode has
no transient global scratch beyond its output and the small page-pointer table.

```mermaid
flowchart TD
    subgraph OLD["Before: strided blocks and repeated copies"]
        A0["transpose + float"] --> B0["blocks: pad preserves strides"]
        B0 --> C0["unit_lower_solve: rhs.contiguous<br/>16 MiB per solve"]
        B0 --> D0["matmul operand copies<br/>16 MiB per operand"]
        B0 --> E0["lower + torch.eye<br/>8 MiB system copy"]
        E0 --> F0["two compiled solves"]
        C0 --> F0
        F0 --> G0["outputs list 16 MiB"]
        G0 --> H0["torch.cat 16 MiB"]
        H0 --> I0["transpose + contiguous 16 MiB"]
        I0 --> J0["cast to query dtype"]
        F0 --> K0["backward always runs backsolve and dl"]
    end
```

```mermaid
flowchart TD
    subgraph NEW["After: contiguous blocks and requested gradients"]
        A1["transpose + float"] --> B1["blocks: one contiguous FP32 copy"]
        B1 --> C1["scale q in place"]
        C1 --> D1["strict lower system<br/>no identity allocation"]
        D1 --> E1["two compiled solves"]
        B1 --> F1["inference reuses fresh rhs blocks<br/>v * rate, weighted_key * gate.exp"]
        F1 --> E1
        E1 --> G1["release large intermediates"]
        G1 --> H1["torch.cat then transpose<br/>cast to query dtype"]
        E1 --> I1["backward checks needs_input_grad"]
        I1 --> J1["backsolve only if rhs needs grad"]
        I1 --> K1["dl only if system needs grad"]
        K1 --> L1["empty rhs: one zero gradient allocation"]
    end
```

| Scratch | Before | After |
| --- | --- | --- |
| Block layout | `pad` kept transposed strides; solves and matmuls copied operands again | One contiguous FP32 block per operand; partial tail zeroed |
| Query scaling | Out-of-place `q * scale` beside the block | In-place on the owned block |
| Solve right-hand sides | Full `v * rate` / `weighted_key * gate.exp()` beside the solve output | Inference multiplies the fresh block in place; training keeps out-of-place graph |
| System diagonal | `lower + torch.eye` allocated a second system | Strict lower triangle passed directly; unit diagonal is implicit |
| One-sided backward | Always ran `backsolve` and `dl`, allocating both gradients | `ctx.needs_input_grad` skips the unused stage |
| Empty-rhs `uls_dl` | Allocated `empty` output then `zeros_like` | Allocates one zero system gradient |
| Native scratch | Fixed shared memory only | Fixed shared memory only; no global scratch |

Measured on RTX 4090 with torch 2.15.0+cu132 and
[`scripts/bench_gated_delta_scratch.py`](../scripts/bench_gated_delta_scratch.py);
peak is the `torch.cuda.max_memory_allocated` delta for one call.  The host was
shared during timing, so latency is the median of three runs and is reported
with the GPU-busy profiler sum for the prefill row.

| Workload | Before peak | After peak | Before latency | After latency |
| --- | ---: | ---: | ---: | ---: |
| Prefill 1x16x2048 FP32, chunk 64 | 170.5 MiB | 100.5 MiB | 4.48 ms | 4.46 ms (GPU busy 2.97 -> 2.86 ms) |
| Prefill 1x16x2048 BF16, chunk 64 | 170.5 MiB | 100.5 MiB | 4.62 ms | 4.61 ms |
| Chunked decode, length 1, chunk 64 | 15.63 MiB | 14.13 MiB | 0.414 ms | 0.421 ms |
| Recurrent decode, length 1 | 3.03 MiB | 3.03 MiB | 0.122 ms | 0.131 ms |
| Unit-lower solve forward, 512x64x64 | 16.00 MiB | 16.00 MiB | 0.025 ms | 0.024 ms |
| Unit-lower solve rhs-only backward | 64.00 MiB | 32.00 MiB | 0.283 ms | 0.134 ms |
| Paged-KV single-query decode | 0.001 MiB | 0.001 MiB | 0.047 ms | 0.049 ms |

On RTX 5090 (SM120) the same prefill drops from 172.5 to 124.4 MiB; the
32 MiB floor is cuBLAS workspace retained during the matmuls.  ROCm was not
run for this change.

```bash
PYTHONPATH=. python scripts/bench_gated_delta_scratch.py --device cuda:0
```

## Tenstorrent int4 staging and Triton negative views

The TT int4 host helpers and the out-axis block-float Triton projection no
longer materialise whole-layer staging planes.  `pack_codes_to_words` used to
copy every code to int64, build eight int64 lane slices and accumulate int64
words.  `reference_dequant` stacked eight float32 lanes for the whole layer and
`bf16_truncate` widened the whole float32 plane to int64 before masking; the
fused GEMM/grid helpers repeated the same per-lane int64 construction.

`pack_codes_to_words` now narrows one bounded chunk at a time to uint8 and
writes the four packed bytes of each int32 word into the word's own storage.
`reference_dequant` broadcasts the nibble shifts over a bounded word chunk and
truncates BF16 in place; `bf16_truncate` masks the int32 view directly.
`_pack_tile_words` shares the bounded packer, and the grid path fills a
preallocated row buffer instead of stacking one tensor per K tile.

```mermaid
flowchart LR
    subgraph OLD["Before: whole-layer int64 planes"]
        C1["codes"] --> F1["reshape and to int64"]
        F1 --> L1["eight lane slices in int64"]
        L1 --> W1["int64 words"]
        W1 --> O1["to int32"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: bounded uint8 chunk"]
        C2["codes"] --> P2["chunk up to 4M codes"]
        P2 --> N2["to uint8 and mask 0xF"]
        N2 --> B2["pair nibbles into 4 bytes"]
        B2 --> W2["write into int32 word storage"]
    end
```

`linear_out_axis` also resolved a negative-view activation with
`resolve_neg()`, which materialised a full contiguous copy before the Triton
launch.  The kernel now receives the negative view and applies a compile-time
`NEG_X` negation to each loaded activation value, so the result stays bitwise
identical without the copy.

```mermaid
flowchart LR
    subgraph OLD2["Before: materialised negative view"]
        X1["x negative view"] --> R1["reshape and resolve_neg"]
        R1 --> A1["contiguous activation copy"]
        A1 --> K1["Triton kernel"]
    end
```

```mermaid
flowchart LR
    subgraph NEW2["After: kernel-side negation"]
        X2["x negative view"] --> R2["reshape view"]
        R2 --> K2["Triton kernel with NEG_X"]
        K2 --> N2["negate loaded fp32 value"]
    end
```

Measured with
`python scripts/bench_tt_int4_memory.py --repeats 25 --threads 8` on RTX 4090
(torch 2.15.0+cu132, Triton 3.9.0).  CPU peak is the profiler's largest single
allocation event; total is the sum of positive allocation events.  GPU peak is
the `torch.cuda.max_memory_allocated` delta; latency is the median of 25 runs.

| Probe | Before peak / total | After peak / total | Before median | After median |
| --- | --- | --- | --- | --- |
| `pack_codes_to_words` uint8, 1M codes | 8.000 / 59.500 MiB | 1.000 / 4.500 MiB | 0.750 ms | 0.349 ms |
| `pack_codes_to_words` int32, 1M codes | 8.000 / 59.500 MiB | 1.000 / 7.500 MiB | 0.732 ms | 0.368 ms |
| `pack_codes_to_words` int64, 1M codes | 1.000 / 35.500 MiB | 1.000 / 7.500 MiB | 0.456 ms | 0.373 ms |
| `reference_dequant`, 65536 words | 4.000 / 74.500 MiB | 2.000 / 10.000 MiB | 3.479 ms | 0.212 ms |
| `bf16_truncate`, 1M float32 values | 8.000 / 84.000 MiB | 4.000 / 8.000 MiB | 4.972 ms | 0.019 ms |
| `linear_out_axis` negative view, K=N=4096, M=256 bf16 | 4.000 MiB / 451.584 us | 2.000 MiB / 446.464 us | 451.584 us | 446.464 us |
| `linear_out_axis` plain view, K=N=4096, M=256 bf16 | 2.000 MiB / 448.224 us | 2.000 MiB / 448.512 us | 448.224 us | 448.512 us |

The negative-view and plain-view GPU peaks differ by the 2 MiB activation
plane before the change and are equal afterwards; the negated output matches
`-positive_view` bitwise.

## Machete and Swordfish forward scratch

`MacheteLinear`, `AwqMacheteLinear`, `SwordfishLinear`, and
`AwqSwordfishLinear` are SM90/SM100 kernels. Their Python wrappers used to
keep three full-tensor temporaries that are only needed for one call:

- a pre-`contiguous()` copy of the activation while a `desc_act` permutation
  was materialized, so a strided input briefly held two activation copies;
- a second full FP32 output tensor for the bias add in the Machete FP32 image;
- for a biased Swordfish layer, the reconstructed weight stayed alive through
  the bias add and output cast, and the bias add created a second full FP32
  output.

The forward now packs the permuted activation in one copy, folds the bias into
the native call-owned FP32 image, and releases the Swordfish weight before the
in-place bias add and output cast. An already ordered `g_idx` stores an empty
`input_perm`, so it does not gather the activation at all. The arithmetic and
rounding order are unchanged: the Machete epilogue still adds the bias to the
complete FP32 image once, and Swordfish still computes the wide reduction and
rounds once to the activation dtype.

```mermaid
flowchart LR
    subgraph OLD["Old forward scratch"]
        X1["x: strided view"] --> C1["contiguous copy: M x K"]
        C1 --> P1["permuted copy: M x K"]
        P1 --> MM1["native GEMM"]
        MM1 --> F1["FP32 image: M x N"]
        F1 --> B1["bias sum: M x N"]
        B1 --> O1["output: M x N activation dtype"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["New forward scratch"]
        X2["x: strided view"] --> P2["permuted contiguous copy: M x K"]
        P2 --> MM2["native GEMM"]
        MM2 --> F2["FP32 image: M x N"]
        F2 --> B2["add bias in place"]
        B2 --> O2["output: M x N activation dtype"]
        W2["Swordfish reconstructed weight"] --> MM2
        MM2 -->|"released before bias add"| B2
    end
```

Measured on an RTX 4090 (torch 2.15.0+cu132) with
`scripts/bench_cutlass_fwd_scratch.py --iters 20 --warmup 2`. The native
kernels are SM90/SM100-only, so the harness mocks their entry points with
stand-ins that allocate the same output, weight, and activation tensors; the
measurement is of the Python wrapper's transient scratch, not native kernel
scratch.

| Scenario (FP16, K=4096, N=4096) | Before peak | After peak | Before median | After median |
| --- | --- | --- | --- | --- |
| Machete bias prefill M=4096 | 160.0 MiB | 96.0 MiB | 0.3328 ms | 0.2450 ms |
| Swordfish bias prefill M=4096 | 160.0 MiB | 104.12 MiB | 0.9288 ms | 0.8849 ms |
| Machete permuted activation M=2048 | 32.03 MiB | 16.25 MiB | 0.2057 ms | 0.1997 ms |
| Swordfish permuted activation M=2048 | 32.03 MiB | 16.25 MiB | 0.0952 ms | 0.0911 ms |
| Machete bias decode M=1 | 0.04 MiB | 0.02 MiB | 0.0881 ms | 0.0891 ms |

The regression is [tests/kernels/test_cutlass_fwd_scratch.py](../tests/kernels/test_cutlass_fwd_scratch.py).
It pins the in-place FP32 epilogue on CPU, bitwise equality with
`linear_wide_bias`, and the peak-memory ceilings on CUDA. The native SM90 and
SM100 kernels were not executed on the available Ada/Blackwell-consumer GPUs.

## Swordfish wide-bias column tiling

The earlier Machete/Swordfish fix released the reconstructed weight before the
Swordfish bias add and folded the bias into the call-owned FP32 image. The
reconstructed weight itself was still a full `[K, N]` panel and the FP32
product a full `[M, N]` plane, so a biased `4096 x 4096` prefill held 32 MiB of
reconstructed weight beside a 64 MiB FP32 product. Swordfish's native dequant
decodes the packed ABI in 64-column blocks, so the Python launcher can slice
packed blocks and the matching contiguous scale / zero-point column slices and
reconstruct one block-aligned panel at a time.

`_wide_bias_linear` now uses `linear_wide_bias_tiled` for batches of at least
2048 rows: balanced weight panels of at most 1024 columns (up to 28 MiB for
`K = 14336`, 8 MiB for `K = 4096`) and row chunks under a 64 MiB FP32-product
budget. The final output
tensor is still full size because it is returned to the caller; only the
reconstructed weight and the FP32 product are bounded. Smaller batches keep
the single full-width GEMM so decode latency is unchanged, and grad-enabled
calls, non-contiguous scale tables and non-tileable biases keep the original
path.

```mermaid
flowchart LR
    subgraph OLD["Old biased Swordfish forward"]
        X1["x: M x K"] --> W1["swordfish_dequant_dense: full K x N"]
        W1 --> G1["torch.mm FP32: M x N"]
        G1 --> B1["add bias in place"]
        B1 --> O1["cast to activation dtype"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["New biased Swordfish forward (M 2048+)"]
        X2["x: M x K"] --> T2["1024-column packed blocks"]
        T2 --> W2["swordfish_dequant_dense: K x max-1024 panel"]
        W2 --> G2["row-chunked torch.mm FP32"]
        G2 --> B2["add bias slice in place"]
        B2 --> O2["copy into full output panel"]
        T2 -.->|"M < 2048, grad, non-contiguous scales"| F2["single full-width GEMM fallback"]
    end
```

Measured on an idle RTX 4090 (GPU 1, shared host with another GPU busy,
torch 2.15.0+cu132) with
`scripts/bench_swordfish_wide_bias_scratch.py --rounds 4 --iters 10`.
The native Swordfish extension targets SM100/SM103/SM110 and cannot execute on
Ada, so the harness substitutes `swordfish_dequant_dense` with a call-local
stand-in that allocates the same weight panels; the GEMM, bias add, cast and
packed-block column slicing are the real wrapper code. Both arms run in one
process and alternate order each round. The observed round-to-round spread was
below 5% for latency and zero for peak memory.

| Scenario (FP16, K=4096 unless noted) | Before peak | After peak | Before median | After median | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| decode M=1, N=4096 | 40.14 MiB | 40.14 MiB | 0.0635 ms | 0.0645 ms | unchanged (noise) |
| decode M=8, N=4096 | 40.25 MiB | 40.25 MiB | 0.0430 ms | 0.0440 ms | unchanged (noise) |
| decode M=16, N=4096 | 40.38 MiB | 40.38 MiB | 0.0584 ms | 0.0594 ms | unchanged (noise) |
| decode M=1, K=14336, N=4096 | 120.14 MiB | 120.14 MiB | 0.3717 ms | 0.3708 ms | unchanged |
| prefill M=2048, N=4096 | 72.12 MiB | 40.12 MiB | 0.5632 ms | 0.5120 ms | -44% peak, -9% time |
| prefill M=4096, N=4096 | 104.12 MiB | 64.12 MiB | 0.9042 ms | 0.8233 ms | -38% peak, -9% time |
| prefill M=4096, K=14336, N=4096 | 184.12 MiB | 72.12 MiB | 2.9798 ms | 2.9501 ms | -61% peak, -1% time |

The peak deltas include an ~8 MiB cuBLAS workspace that the platform allocates
on the first GEMM of a shape. The regression is
[tests/kernels/test_swordfish_wide_bias_scratch.py](../tests/kernels/test_swordfish_wide_bias_scratch.py).
On the pre-fix tree the prefill peak assertion fails at 104.12 MiB against the
88 MiB ceiling; the branch passes at 64.12 MiB. The same test pins block-aligned
packed/scale/zero slices, the small-batch/grad/non-contiguous fallbacks, and a
FP64 oracle gate (FP16 within `2e-3`; BF16 carries its storage epsilon). Column
tiling may pick a different cuBLAS kernel, so it is compared within the
inference tolerance rather than bitwise. The native SM100/SM103/SM110 kernel
was compiled but not executed; the residual native dense-tier `[K, N]` weight
panel (unrelated to the bias epilogue) is unchanged. The Machete audit found
no comparable residual: its StreamK workspace query is at most 0.50 MiB on the
tested decode shapes and zero on prefill shapes, and its biased forward holds
only the call-owned FP32 image plus the final activation-dtype cast.

## ExLlamaV2 and ExLlamaV2-AWQ bias epilogue

`ExllamaV2Linear` and `AwqExllamaV2Linear` run their native GEMM into an FP32
output whenever a checkpoint bias is present, so the bias joins the complete
reduction before the single cast to the activation dtype. That output is
call-local: it is never aliased to the activation, a packed weight, or a
retained cache. The bias add nevertheless used to allocate a second full-width
FP32 plane (`out.float() + bias` for GPTQ, `out + bias` for AWQ) before the
final cast, so a biased prefill held two FP32 outputs and the narrowed result.

The epilogue now folds the bias into the call-local FP32 output in place. The
in-place add is taken only when the promoted result dtype is the output dtype
and no differentiable operand requires grad; an FP64 bias or a grad-enabled
call keeps the out-of-place add, preserving the previous rounding and
autograd behaviour. The single output cast is unchanged.

```mermaid
flowchart LR
    subgraph OLD["Old biased forward"]
        X1["x: activation dtype"] --> K1["native GEMM"]
        K1 --> F1["FP32 output: M x N"]
        F1 --> B1["out-of-place bias add: second FP32 M x N"]
        B1 --> O1["cast to activation dtype: M x N"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["New biased forward"]
        X2["x: activation dtype"] --> K2["native GEMM"]
        K2 --> F2["FP32 output: M x N"]
        F2 --> B2["add bias in place"]
        B2 --> O2["cast to activation dtype: M x N"]
        G2["grad enabled or wider bias"] -.->|"out-of-place fallback"| F2
    end
```

The AllSpark wrappers were audited in the same pass. Their CUDA kernel adds
the bias inside the FP32 accumulator and returns the activation dtype, so
`AllSparkLinear.forward` and `AllSparkAwqLinear.forward` allocate no second
full activation or output; the only full activation copy is the mandatory
contiguous view for a strided input.

Measured on an RTX 4090 (SM89, torch 2.15.0+cu132) with the GPU idle and
`python -m scripts.bench_exllamav2_bias_scratch`; the `bench_ab` A/A control
reported 3.0% noise. The legacy arm reproduces the pre-change out-of-place
epilogue in the same process.

| Variant (FP16, K=256, N=8192) | M | Before peak | After peak | Before median | After median | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| ExLlamaV2 GPTQ | 2048 | 128.0 MiB | 96.0 MiB | 212.3 us | 189.2 us | 1.12x, noise 3.0% |
| ExLlamaV2 AWQ | 2048 | 128.0 MiB | 96.0 MiB | 217.9 us | 194.7 us | 1.12x, noise 3.0% |
| ExLlamaV2 GPTQ | 4096 | 256.0 MiB | 192.0 MiB | 498.5 us | 485.3 us | within noise |
| ExLlamaV2 AWQ | 4096 | 256.0 MiB | 192.0 MiB | 508.5 us | 496.8 us | within noise |

The peak reduction is one full FP32 output plane: 64 MiB at M=4096 and 32 MiB
at M=2048. The regression is
[tests/kernels/test_exllamav2_bias_scratch.py](../tests/kernels/test_exllamav2_bias_scratch.py).
It pins the wide-oracle parity across FP16/BF16/FP32 activations and
FP16/BF16/FP32/FP64 biases, the FP16 cancellation case, the bias-gradient
autograd fallback, graph replay with changed input, and the peak-allocation
bound on CUDA. On base commit
`4de17d186` the memory assertions fail at 128.0 MiB against the 100.0 MiB
bound; the parity and autograd cases pass.

## ExLlamaV2 dense fallback column tiles

`ExllamaV2Linear` and `AwqExllamaV2Linear` route FP16 rows above
`MAX_Q_GEMM_ROWS` and every BF16/FP32 call through the extension's dense
fallback. That fallback used to reconstruct the whole `K x N` weight matrix,
then run one GEMM. For a `4096 x 11008` layer the FP16 reconstruction was
86 MiB and the FP32 reconstruction was 172 MiB. The BF16/FP32 path also kept a
full `M x K` FP32 activation cast and a full `M x N` FP32 matmul result before
copying into the output. At `M = 2048` the FP32 weight, activation cast, product
and output made the measured peak 341 MiB.

The fallback now reconstructs one output-column tile at a time. The FP16
weight tile budget is 16 MiB and the FP32 weight tile budget is 64 MiB; column
widths are rounded down to a multiple of 128 (at least four packed columns) so
the GPTQ reconstruct kernel's four-column loads stay aligned. A BF16/FP32 call
casts at most 32 MiB of activation rows and materializes at most 16 MiB of
FP32 product per tile. Each tile is released before the next column tile is
allocated, and the output is copied into the caller's column slice. The FP16
path keeps FP16 operands with FP32 accumulation in cuBLAS, as before, and runs
`repair_gptq_prefill` once after every column tile has been written.

```mermaid
flowchart TD
    subgraph OLD["Old: full dense weight fallback"]
        X0["x: M x K"] --> B0{"FP16 and M <= 50?"}
        B0 -- Yes --> Q0["native packed GEMM"]
        B0 -- "FP16, M > 50" --> W0["reconstruct full K x N FP16 weight<br/>86 MiB at 4096 x 11008"]
        W0 --> G0["cuBLAS GEMM into c"]
        B0 -- "BF16 / FP32" --> W1["reconstruct full K x N FP32 weight<br/>172 MiB at 4096 x 11008"]
        X0 --> C0["full M x K FP32 activation cast"]
        C0 --> G1["FP32 matmul"]
        W1 --> G1
        G1 --> P1["full M x N FP32 product"]
        P1 --> O1["copy into output c"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["New: bounded column tiles"]
        X1["x: M x K"] --> B1{"Dense fallback?"}
        B1 -- No --> Q1["native packed GEMM"]
        B1 -- "FP16, M > 50" --> T1["reconstruct one FP16 column tile<br/>16 MiB budget"]
        T1 --> G1["cuBLAS FP16 GEMM into c tile"]
        B1 -- "BF16 / FP32" --> T2["reconstruct one FP32 column tile<br/>64 MiB budget"]
        X1 --> A1["cached FP32 activation chunk<br/>32 MiB budget"]
        A1 --> G2["at::mm"]
        T2 --> G2
        G2 --> P2["FP32 product tile<br/>16 MiB budget"]
        P2 --> C2["copy into c column slice"]
        G1 --> C1["c column slice"]
        C1 -.-> NEXT["next column tile"]
        C2 -.-> NEXT
    end
```

The GPTQ reconstruct kernels share a block barrier before inactive columns
return, so a partial column tile (for example the final `2816`-column tile of
an `11008`-column layer) does not leave some threads blocked on a barrier that
active threads never reach. No tile, activation cast or product survives the
call: only the packed weights, scales, zeros and the caller's output remain.

Measured with
[`scripts/bench_exllamav2_dense_scratch.py`](../scripts/bench_exllamav2_dense_scratch.py)
on an RTX 4090 (SM89, torch 2.15.0+cu132, shared host, GPU 3 idle at the start,
`bench_ab.py` A/A noise floor 3.0%), `K = 4096`, `N = 11008`, group 128, no
bias. Peak is the `torch.cuda.max_memory_allocated` delta around one forward
(including the required output and the platform's ~8 MiB cuBLAS workspace);
latency is the median of five synchronized CUDA-event batches. The baseline is
the untouched `origin/main` tree in a separate process.

| Variant | M | Before peak | After peak | Saved | Before median | After median | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| GPTQ FP16 | 16 | 21.84 MiB | 21.84 MiB | 0.0 MiB | 52.5 us | 52.3 us | unchanged, packed path |
| GPTQ FP16 | 64 | 87.34 MiB | 17.34 MiB | 70.0 MiB | 197.2 us | 137.6 us | 1.43x faster |
| GPTQ FP16 | 512 | 96.75 MiB | 26.75 MiB | 70.0 MiB | 443.0 us | 325.6 us | 1.36x faster |
| GPTQ FP16 | 2048 | 129.00 MiB | 59.00 MiB | 70.0 MiB | 1415.4 us | 1164.7 us | 1.22x faster |
| GPTQ BF16 | 1 | 180.20 MiB | 72.18 MiB | 108.0 MiB | 470.7 us | 286.0 us | 1.65x faster |
| GPTQ BF16 | 512 | 220.38 MiB | 98.88 MiB | 121.5 MiB | 1085.0 us | 1101.8 us | 0.98x, within 3.0% noise |
| GPTQ BF16 | 2048 | 341.12 MiB | 147.12 MiB | 194.0 MiB | 3725.8 us | 3595.0 us | 1.04x faster |
| GPTQ FP32 | 1 | 180.21 MiB | 72.18 MiB | 108.0 MiB | 469.7 us | 264.7 us | 1.77x faster |
| GPTQ FP32 | 512 | 223.12 MiB | 101.62 MiB | 121.5 MiB | 1081.2 us | 1068.0 us | 1.01x faster |
| AWQ FP16 | 64 | 87.34 MiB | 17.34 MiB | 70.0 MiB | 195.8 us | 119.9 us | 1.63x faster |
| AWQ FP16 | 2048 | 129.00 MiB | 59.00 MiB | 70.0 MiB | 1406.0 us | 1116.7 us | 1.26x faster |
| AWQ BF16 | 2048 | 341.12 MiB | 147.12 MiB | 194.0 MiB | 3714.6 us | 3757.8 us | 0.99x, within 3.0% noise |

The output and bias epilogue remain the required activation-dtype result; a
biased prefill still holds the call-local FP32 output and final cast, so its
peak is the larger of those two planes and the bounded dense scratch. The
residual FP16 packed split-K buffer is capped separately at 32 MiB and was not
changed here because row-tiling it regressed 12-16-row decode by 12-16%.

[`tests/kernels/test_exllamav2_dense_scratch.py`](../tests/kernels/test_exllamav2_dense_scratch.py)
pins GPTQ and AWQ memory bounds for FP16 prefill and BF16/FP32 calls, exact
Torch-oracle parity on deterministic packed fixtures, and CUDA Graph
capture/replay with changed input. On the pre-fix tree all 12 memory assertions
fail: FP16 `4096 x 4096` peaks at 32.5/33.0 MiB against 24.0 MiB, and the
`4096 x 8192` FP32 reconstruction peaks at 136.4 MiB against 80.0 MiB. The four
graph tests pass on both trees. On the branch all 16 cases pass. A separate
random fixture against an FP64 Torch oracle stayed within one output ULP
(maximum absolute drift `0.001953125` FP16, `0.00390625` BF16, `1.07e-6` FP32);
the BF16/FP32 outputs are bitwise equal to the pre-change tree, while FP16
column tiling can select a different cuBLAS kernel and differs by at most one
FP16 ULP.

## Tetra and LLVQ portable forward scratch

`TetraLinear` is the portable Torch decoder for both Tetra and LLVQ
checkpoints; `LLVQLinear` inherits its forward.  The old forward allocated a
full FP32 copy of the activation before the sign multiply, retained every
tiled `F.linear` output while concatenating them, and then allocated another
full FP32 output for each tail and bias add.  For an FP16/BF16 prefill this
kept three full activation-sized buffers during rotation plus a duplicate
output-sized buffer during the epilogue.

The sign multiply now promotes FP16/BF16 inputs itself because
`rotation_signs` is FP32, so the separate activation cast is gone.  Dtypes
wider than FP32 still narrow to FP32 as before.  The tile output list is
released after concatenation, the tail and bias adds run in place, and the
rotated activation is released before the final dtype cast.  The GEMM tiles,
reduction order, and rounding are unchanged; the same packed buffers and
metadata are retained.

```mermaid
flowchart LR
    subgraph OLD["Old portable forward scratch"]
        X1["x: activation dtype"] --> C1["to FP32 copy: M x K"]
        C1 --> R1["sign multiply: M x K FP32"]
        R1 --> W1["WHT ping-pong: M x K FP32"]
        W1 --> G1["row-tile linear outputs"]
        G1 --> J1["cat: M x N FP32"]
        J1 --> T1["tail add: new M x N FP32"]
        T1 --> B1["bias add: new M x N FP32"]
        B1 --> O1["output: M x N activation dtype"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["New portable forward scratch"]
        X2["x: activation dtype"] --> R2["sign multiply: M x K FP32"]
        R2 --> W2["WHT ping-pong: M x K FP32"]
        W2 --> G2["row-tile linear outputs"]
        G2 --> J2["cat: M x N FP32"]
        J2 -->|"release tile outputs"| T2["tail add in place"]
        T2 --> B2["bias add in place"]
        B2 -->|"release rotated activation"| O2["output: M x N activation dtype"]
    end
```

Measured with `python -m scripts.bench_tetra_forward_scratch` on an idle
NVIDIA GeForce RTX 4090 (torch 2.15.0+cu132, Triton 3.9.0) using synthetic
packed layers.  Peak is the CUDA allocator peak above the resident inputs and
packed buffers; latency is the alternating A/B median of four rounds, with a
3.0% measured noise floor.

| Layer shape (out x in) | Dtype | M | Before peak | After peak | Before median | After median |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4096 x 4096 | FP16 | 1 | 238.2 MiB | 238.2 MiB | 2.744 ms | 2.747 ms |
| 4096 x 4096 | FP16 | 2048 | 290.6 MiB | 290.6 MiB | 5.016 ms | 4.914 ms |
| 4096 x 4096 | FP16 | 8192 | 640.0 MiB | 458.8 MiB | 16.758 ms | 16.479 ms |
| 4096 x 11008 | FP16 | 4096 | 524.1 MiB | 463.4 MiB | 24.388 ms | 23.952 ms |
| 4096 x 11008 | FP16 | 8192 | 1040.1 MiB | 696.1 MiB | 42.629 ms | 41.965 ms |
| 4096 x 11008 | BF16 | 8192 | 1040.1 MiB | 696.1 MiB | 42.584 ms | 41.677 ms |
| 4096 x 4096 | FP32 | 8192 | 640.0 MiB | 458.8 MiB | 16.353 ms | 16.341 ms |

Decode-sized rows are dominated by the bounded weight-tile decode and do not
change.  Large-prefill rows drop the duplicate activation and output
allocations; the largest measured reduction is 344.0 MiB (33%) at
4096 x 11008 and 8192 rows.  Every measured latency stayed within the 3.0%
noise floor.  The regression is
[tests/kernels/test_tetra_linear.py](../tests/kernels/test_tetra_linear.py):
`test_forward_wht_scratch_is_bounded` and
`test_tiled_forward_releases_tile_outputs_before_epilogue` cover CPU and CUDA.
On the unmodified base both new FP16/BF16 bounds and both tiled epilogue
bounds fail (six failures, with the FP32 control passing).

## Tetra CUDA strided-row staging scratch

`TetraCudaLinear.forward` used to call `x.reshape(-1, in_features).contiguous()`
before every fused launch.  For a non-contiguous activation (a sliced column
view, a transposed 3-D or 4-D tensor, or an expanded row view) that allocated
a full `rows x in_features` staging copy beside the output, even though the
kernel reads each activation row once.  The fused kernel itself already bound
its shared rotation buffer to 32 KiB per CTA; the remaining transient cost was
this host-side staging copy.

The launcher now classifies the activation layout in
`gptqmodel/quantization/tetra_cuda_kernel.py`.  Contiguous rows keep the flat
kernel.  A row-strided view passes its row and column strides directly.  A
non-viewable leading layout (for example a transposed 3-D activation) passes
up to four leading sizes and strides as scalar kernel arguments, and the
kernel resolves each row's storage offset from them.  Small non-viewable
batches (fewer than 32 rows) and layouts with more than four leading
dimensions keep the short contiguous copy, where staging a few KiB is cheaper
than the extra layout arithmetic.  The packed buffers, output dtype, launch
geometry and arithmetic order are unchanged, and no row-offset tensor or
workspace is allocated.

```mermaid
flowchart LR
    subgraph OLD["Old Tetra CUDA forward"]
        X1["activation rows"] --> F1["reshape to 2-D"]
        F1 --> C1{"contiguous?"}
        C1 -- no --> S1["allocate M x K staging copy"]
        S1 --> K1["cutlass_tetra_forward"]
        C1 -- yes --> K1
        K1 --> O1["output"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["New Tetra CUDA forward"]
        X2["activation rows"] --> L2{"_layout"}
        L2 -- "contiguous" --> K2["cutlass_tetra_forward MODE=0"]
        L2 -- "row-strided" --> K3["cutlass_tetra_forward MODE=1"]
        L2 -- "non-viewable, 32 or more rows, up to 4 leading dims" --> K4["cutlass_tetra_forward MODE=2"]
        L2 -- "small or deeper rank" --> S2["short contiguous copy"] --> K2
        K2 --> O2["output"]
        K3 --> O2
        K4 --> O2
    end
```

| Scratch | Previous lifetime | Current lifetime |
| --- | --- | --- |
| Contiguous activation staging copy | Allocated for every non-contiguous input before each launch, sized `M x K` elements | Not allocated for row-strided or non-viewable layouts of 32 or more rows within four leading dimensions; read directly by the kernel |
| Row offsets for non-viewable layouts | Not applicable (full staging copy) | Resolved in kernel registers from four scalar leading sizes and strides; no device tensor |
| Small non-viewable or deep-rank copy | Full activation copy | Kept only below 32 rows or above four leading dimensions, where the copy is a few KiB |

Measured with `python -m scripts.bench_tetra_cuda_strided_scratch --device cuda:0
--in-features 4096 --out-features 4096 --rows 1 4 16 512 2048 --rounds 4
--iters 5 --warmup 2 --warm-gpu-seconds 0.5` (and `--in-features 8192`) on an
idle NVIDIA GeForce RTX 4090 (GPU 3, SM89, PyTorch 2.15.0+cu132, CUDA 13.2)
on a shared host whose load average was 4-7; GPU 3 was otherwise idle.  The
`scripts/bench_ab.py` self-check measured 1.01x within its 3.0% noise floor.
Peaks are CUDA allocator peaks above the resident inputs and packed buffers in
MiB; latencies are alternating A/B medians in milliseconds.  Both arms run the
module's dispatch checks; the legacy arm adds only the contiguous staging copy.

| Layer shape (out x in) | Layout | Rows | Before peak | After peak | Before median | After median | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4096 x 4096 | row-strided | 1 | 0.0 MiB | 0.0 MiB | 0.091 ms | 0.086 ms | 1.05x faster |
| 4096 x 4096 | row-strided | 512 | 8.0 MiB | 4.0 MiB | 11.619 ms | 11.643 ms | within noise |
| 4096 x 4096 | row-strided | 2048 | 32.0 MiB | 16.0 MiB | 46.304 ms | 46.407 ms | within noise |
| 4096 x 4096 | transposed 3-D | 512 | 8.0 MiB | 4.0 MiB | 11.620 ms | 11.601 ms | within noise |
| 4096 x 4096 | transposed 3-D | 2048 | 32.0 MiB | 16.0 MiB | 46.308 ms | 46.253 ms | within noise |
| 4096 x 8192 | row-strided | 512 | 12.0 MiB | 4.0 MiB | 47.196 ms | 47.180 ms | within noise |
| 4096 x 8192 | row-strided | 2048 | 48.0 MiB | 16.0 MiB | 188.186 ms | 188.516 ms | within noise |
| 4096 x 8192 | transposed 3-D | 512 | 12.0 MiB | 4.0 MiB | 47.121 ms | 47.062 ms | within noise |
| 4096 x 8192 | transposed 3-D | 2048 | 48.0 MiB | 16.0 MiB | 188.147 ms | 188.166 ms | within noise |

The peak columns include the output tensor, so the staging copy removed by
this change is the before-minus-after delta: 4 MiB at 512 rows and 16 MiB at
2048 rows on a 4096 x 4096 layer, and 8 MiB and 32 MiB on a 4096 x 8192 layer.
Small decode rows are within the 3.0% noise floor apart from the row-strided
one-row case, where skipping the copy is a small win.  The regression is
[tests/kernels/test_tetra_cuda_linear.py](../tests/kernels/test_tetra_cuda_linear.py):
`test_noncontiguous_rows_match_contiguous_oracle`,
`test_strided_forward_does_not_stage_full_activation` and
`test_strided_layout_modes`.  On the unmodified base commit `3ae987caf`, both
memory-bound cases fail at 8.0 MiB against the 4.5 MiB bound while the parity
cases pass, and the layout test cannot import the new mode helper.

## Tetra, LLVQ and SqueezeLLM codec scratch

The Tetra and LLVQ codecs previously expanded every packed word into full
length word-field and `[N, 3, 8]` coordinate planes before writing the returned
point or weight matrix.  A 4096 x 4096 layer decode therefore held about
944 MiB of transient CUDA scratch beside its outputs, and the trellis encoder
held all candidate paths at once.  SqueezeLLM packing built full int64 padded
codes, words, unsigned and signed planes, and LLVQ column equalization built
full normalized and squared planes.

The codec paths now bound those intermediates while keeping the same arithmetic
order and bitwise outputs.  Tetra decoding processes bounded word chunks,
builds the flat table index in place and writes points/weights directly into
the returned planes.  Weight-only decode reuses its output plane as the point
buffer.  Tetra encoding bounds the search to a block and configuration chunk,
gathers pattern costs in 16-byte blocks and joins the trellis in eight-state
blocks with the first-path tie order preserved.  SqueezeLLM pack/unpack and
code validation process bounded output-row chunks.  LLVQ column equalization
computes row statistics in row chunks and medians in column chunks; LLVQ
decode normalizes and scales its batch in place instead of allocating a second
full batch plane.

```mermaid
flowchart LR
    subgraph OLD["Old Tetra decode"]
        W1["N packed words"] --> F1["full N word fields"]
        F1 --> C1["full N x 3 x 8 coordinates"]
        C1 --> P1["int64 points plus float copy and scale"]
        P1 --> O1["points and weights"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["New Tetra decode"]
        W2["N packed words"] --> B2["word block"]
        B2 --> F2["int32 word fields"]
        F2 --> G2["in-place flat index"]
        G2 --> O2["write points and weights"]
        O2 --> C2["chunk scratch released"]
    end
```

```mermaid
flowchart LR
    subgraph OLDENC["Old Tetra encode"]
        X1["all blocks x all configs"] --> S1["rows x 128 x 8 section gather"]
        S1 --> M1["rows x 64 x 16 middle paths"]
        M1 --> J1["rows x 2 x 2 x 64 x 16 join"]
    end
```

```mermaid
flowchart LR
    subgraph NEWENC["New Tetra encode"]
        X2["block chunk"] --> C2["configuration chunk"]
        C2 --> S2["pattern block 16 section costs"]
        S2 --> J2["state block 8 join"]
        J2 --> B2["running best by flat index"]
    end
```

```mermaid
flowchart LR
    subgraph OLDPACK["Old SqueezeLLM pack"]
        C1["codes N x K"] --> V1{"codes in range?"}
        V1 -->|no| E1["raise ValueError"]
        V1 -->|yes| P1["full padded int64 N x padded"]
        P1 --> W1["full words, unsigned and signed int64 planes"]
        W1 --> R1["int32 packed result"]
    end
    classDef fail fill:#fdd,stroke:#c00,color:#900
    class E1 fail
```

```mermaid
flowchart LR
    subgraph NEWPACK["New SqueezeLLM pack"]
        C2["codes N x K"] --> V2{"codes in range?"}
        V2 -->|no| E2["raise ValueError"]
        V2 -->|yes| R2["row chunk"]
        R2 --> P2["padded int64 chunk"]
        P2 --> W2["words chunk"]
        W2 --> R3["write int32 columns"]
    end
    classDef fail fill:#fdd,stroke:#c00,color:#900
    class E2 fail
```

```mermaid
flowchart LR
    subgraph OLDLLVQ["Old LLVQ column scales and decode"]
        A1["weight N x K"] --> N1["full abs, normalized and squared planes"]
        N1 --> M1["full column median"]
        D1["decode batch"] --> V1{"valid shell and gain?"}
        V1 -->|no| E1["raise ValueError"]
        V1 -->|yes| E1b["normalize copy and scaled copy"]
    end
    classDef fail fill:#fdd,stroke:#c00,color:#900
    class E1 fail
```

```mermaid
flowchart LR
    subgraph NEWLLVQ["New LLVQ column scales and decode"]
        A2["weight N x K"] --> R2["row chunk statistics"]
        R2 --> C2["column chunk normalize and median"]
        D2["decode batch"] --> V2{"valid shell and gain?"}
        V2 -->|no| E2["raise ValueError"]
        V2 -->|yes| E2b["normalize in place"]
        E2b --> F2["scale in place and copy"]
    end
    classDef fail fill:#fdd,stroke:#c00,color:#900
    class E2 fail
```

Measured with `python -m scripts.bench_codec_scratch --device cuda:0 --iters 3
--rounds 4 --warmup 1` on 2026-12-30 with `/root/venv/bin/python`, PyTorch
`2.15.0+cu132`, Triton `3.9.0`, an RTX 4090 (`CUDA_VISIBLE_DEVICES=1`,
SM89) and a shared host (load average 36-48; GPU idle at measurement).
Peaks are CUDA allocator deltas above the resident inputs and packed buffers
in MiB; latencies are alternating A/B medians in milliseconds with the 3.0%
noise floor reported by `scripts/bench_ab.py`.  Both arms are in one process
and every output is checked bitwise before timing.

| Workload | Before peak | After peak | Before median | After median | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tetra decode words, 1024-row tile | 236.2 MiB | 134.0 MiB | 0.637 ms | 0.548 ms | -43% / 1.16x faster |
| Tetra decode weights, tile | 34.0 MiB | 30.3 MiB | 11.825 ms | 1.483 ms | -11% / 7.97x faster |
| Tetra decode words, full layer | 944.7 MiB | 321.0 MiB | 3.366 ms | 1.869 ms | -66% / 1.80x faster |
| Tetra decode weights, full layer | 136.0 MiB | 78.3 MiB | 46.291 ms | 5.301 ms | -42% / 8.73x faster |
| Tetra encode blocks, 16384 blocks | 861.0 MiB | 262.6 MiB | 64.909 ms | 57.696 ms | -69% / 1.13x faster |
| Tetra encode blocks, 65536 blocks | 3444.1 MiB | 291.1 MiB | 210.012 ms | 231.715 ms | -92% / 0.91x |
| SqueezeLLM pack, 4096 x 4096 4-bit | 256.0 MiB | 88.0 MiB | 1.767 ms | 2.038 ms | -66% / 0.87x |
| SqueezeLLM pack, 8192 x 4096 4-bit | 512.0 MiB | 96.0 MiB | 5.006 ms | 4.047 ms | -81% / 1.24x faster |
| LLVQ column scales, 4096 x 4096 BF16 | 80.0 MiB | 24.0 MiB | 2.496 ms | 2.831 ms | -70% / 0.88x |
| LLVQ column scales, 4096 x 4096 FP32 | 160.0 MiB | 48.1 MiB | 4.045 ms | 3.861 ms | -70% / 1.05x |
| LLVQ decode words, tile | 66.0 MiB | 35.3 MiB | 0.306 ms | 0.305 ms | -46% / 1.00x |
| LLVQ decode words, full layer | 142.3 MiB | 118.3 MiB | 1.056 ms | 1.032 ms | -17% / 1.02x |

The end-to-end portable forward uses these decoders in its row tiles.  On a
4096 x 4096 Tetra or LLVQ layer, FP16 activation rows:

| Forward | Rows | Before peak | After peak | Before median | After median | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tetra | 1 | 238.2 MiB | 136.0 MiB | 2.693 ms | 2.298 ms | -43% / 1.17x faster |
| LLVQ | 1 | 68.0 MiB | 37.4 MiB | 1.640 ms | 1.571 ms | -45% / 1.04x faster |
| Tetra | 2048 | 290.6 MiB | 190.0 MiB | 4.937 ms | 4.424 ms | -35% / 1.12x faster |
| LLVQ | 2048 | 123.0 MiB | 104.1 MiB | 3.910 ms | 3.853 ms | -15% / 1.01x |
| Tetra | 8192 | 458.8 MiB | 392.1 MiB | 16.592 ms | 16.127 ms | -15% / 1.03x |
| LLVQ | 8192 | 392.1 MiB | 392.1 MiB | 15.574 ms | 15.552 ms | 1.00x |

The two SqueezeLLM packing and LLVQ column-scale workloads are
quantization-time paths; the 65536-block Tetra row exercises the internal
block chunk bound beyond the normal 16384-block quantization chunk and is the
only codec cell above the noise floor slower.  Decode and portable-forward
latency is equal or faster on every measured cell.  Bitwise parity against
the base commit was checked for Tetra decode and encode, SqueezeLLM
pack/unpack and LLVQ decode and column scales across CPU and CUDA.  The
regression is [tests/test_codec_scratch_memory.py](../tests/test_codec_scratch_memory.py):
the six memory-bound assertions fail on the unmodified base (Tetra decode
CPU/CUDA, Tetra encode, SqueezeLLM pack, LLVQ column scales and LLVQ decode
CUDA), while the chunk-boundary and oracle parity controls pass on both
the base-independent values and the bounded implementation.

## GGUF Triton biased forward scratch

The biased GGUF Triton path used to hold two full activation/output planes
beside the packed weights:

- BF16 activations were widened to an FP32 copy before the matmul, even when
  the matmul could widen the activation in-register.
- Every biased matmul wrote an FP32 output plane, and the bias epilogue
  allocated a second public-dtype output plane.

`GGUFTritonKernel.forward` now selects a bias mode from the qtype, activation
dtype and row count. The packed block cache and its compact scale/min planes
are unchanged; no dense or expanded weight copy is introduced.

```mermaid
flowchart LR
    subgraph OLD["Before: two full planes beside packed weights"]
        X1["x: activation dtype"] --> C1["optional FP32 activation copy for BF16"]
        C1 --> MM1["GGUF Triton matmul"]
        B1["bias"] --> E1["bias epilogue"]
        MM1 --> D1["FP32 matmul output: M x N"]
        D1 --> E1
        E1 --> O1["second output: M x N public dtype"]
    end
```

```mermaid
flowchart TD
    X2["x: activation dtype"] --> M2["_gguf_triton_bias_mode(qtype, dtype, rows)"]
    B2["bias"] --> M2
    M2 -- "fused" --> F2["matmul store adds bias in FP32"]
    F2 --> FO2["public-dtype output: M x N"]
    FO2 --> R2["repair non-finite entries in FP64"]
    M2 -- "in_place" --> I2["matmul output: FP32 M x N"]
    I2 --> IE2["add bias into the same tensor"]
    IE2 --> IO2["public-dtype output: M x N"]
    M2 -- "two_stage" --> T2["FP32 activation and FP32 matmul output"]
    T2 --> TE2["epilogue allocates public-dtype output"]
    TE2 --> TO2["output: M x N public dtype"]
```

| Tensor | Before lifetime | After lifetime |
| --- | --- | --- |
| BF16 FP32 activation copy | Allocated before every biased matmul and held through the epilogue | Removed on fused paths; retained only on measured-faster two-stage BF16 cells |
| FP32 matmul output | Held beside the second output through the bias epilogue | Eliminated by fused stores; reused in place for Q6_K/Q1_0 FP32 inputs |
| Public-dtype output | Allocated by the epilogue after the matmul | Written directly by the fused matmul store or by the in-place FP32 epilogue |

The measured dispatch is:

| Regime | Bias path | Reason |
| --- | --- | --- |
| Q5_K, all dtypes | Fused matmul store | Bitwise equal; neutral or faster across decode and prefill |
| Q4_K BF16 and FP32 | Fused matmul store | Bitwise equal; neutral or faster across decode and prefill |
| Q4_K FP16 | Two-stage FP32 epilogue | Fused store regressed mid-size prefill rows on SM120 |
| Q1_0 BF16, rows >= 128 | Fused matmul store | Faster and lower peak on prefill; decode rows keep the original path |
| Q1_0 BF16, rows < 128 | Two-stage FP32 epilogue | Fused matmul regressed decode rows |
| Q6_K FP16/BF16, Q1_0 FP16 | Two-stage FP32 epilogue | Fused matmul regressed decode or prefill |
| Q6_K FP32 and Q1_0 FP32 | Two-stage epilogue in place | Reuses the FP32 matmul output; no second full plane |

Measured with `scripts/bench_gguf_triton_bias_memory.py` on RTX 4090
(SM89) and RTX 5090 (SM120), torch 2.15.0+cu132, Triton 3.9.0. Each arm ran
in one process through `scripts/bench_ab.py` with five alternating rounds,
ten iterations per round, and a 0.5 s GPU warm-up; the 3% noise floor is
reported by the harness. The baseline subclasses `GGUFTritonKernel` with the
pre-change `forward`, so both arms share the packed module and allocator.
Every tested cell was bitwise equal (`torch.equal`) between arms. Peaks are
allocator deltas in MiB; latencies are medians in microseconds.

| GPU | Qtype | Dtype | M | Peak before | Peak after | Before | After | Speedup |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 4090 | Q4_K | BF16 | 1 | 0.04 | 0.01 | 101.8 | 98.9 | 1.03x |
| RTX 4090 | Q4_K | BF16 | 256 | 10.00 | 2.00 | 456.4 | 423.8 | 1.08x |
| RTX 4090 | Q4_K | BF16 | 2048 | 80.00 | 16.00 | 3356.7 | 3076.7 | 1.09x |
| RTX 4090 | Q4_K | FP32 | 2048 | 64.00 | 32.00 | 3367.0 | 3315.8 | 1.02x |
| RTX 4090 | Q4_K | FP16 | 2048 | 48.00 | 48.00 | 927.0 | 925.7 | 1.00x |
| RTX 4090 | Q5_K | BF16 | 2048 | 80.00 | 16.00 | 3468.1 | 3135.1 | 1.11x |
| RTX 4090 | Q5_K | FP16 | 2048 | 48.00 | 16.00 | 1110.8 | 1103.3 | 1.01x |
| RTX 4090 | Q6_K | FP32 | 2048 | 64.00 | 32.00 | 3385.7 | 3417.0 | 0.99x |
| RTX 4090 | Q6_K | BF16 | 2048 | 80.00 | 80.00 | 3442.5 | 3424.7 | 1.01x |
| RTX 4090 | Q1_0 | BF16 | 128 | 5.00 | 1.00 | 239.3 | 230.7 | 1.04x |
| RTX 4090 | Q1_0 | BF16 | 2048 | 80.00 | 16.00 | 3330.1 | 2575.8 | 1.29x |
| RTX 4090 | Q1_0 | FP32 | 2048 | 64.00 | 32.00 | 3191.9 | 3018.0 | 1.06x |
| RTX 5090 | Q4_K | BF16 | 1 | 0.04 | 0.01 | 100.9 | 97.8 | 1.03x |
| RTX 5090 | Q4_K | BF16 | 256 | 10.00 | 2.00 | 464.2 | 422.7 | 1.10x |
| RTX 5090 | Q4_K | BF16 | 2048 | 80.00 | 16.00 | 3327.5 | 3043.8 | 1.09x |
| RTX 5090 | Q4_K | FP32 | 2048 | 64.00 | 32.00 | 3328.8 | 3305.4 | 1.01x |
| RTX 5090 | Q4_K | FP16 | 2048 | 48.00 | 48.00 | 909.4 | 907.7 | 1.00x |
| RTX 5090 | Q5_K | BF16 | 2048 | 80.00 | 16.00 | 3469.0 | 3065.6 | 1.13x |
| RTX 5090 | Q5_K | FP16 | 2048 | 48.00 | 16.00 | 1116.9 | 1108.3 | 1.01x |
| RTX 5090 | Q6_K | FP32 | 2048 | 64.00 | 32.00 | 3417.0 | 3404.4 | 1.00x |
| RTX 5090 | Q1_0 | BF16 | 128 | 5.00 | 1.00 | 242.2 | 233.0 | 1.04x |
| RTX 5090 | Q1_0 | BF16 | 256 | 10.00 | 2.00 | 424.2 | 390.9 | 1.09x |
| RTX 5090 | Q1_0 | BF16 | 2048 | 80.00 | 16.00 | 3295.0 | 2574.3 | 1.28x |
| RTX 5090 | Q1_0 | FP32 | 2048 | 64.00 | 32.00 | 3190.2 | 2998.5 | 1.06x |

Q4_K FP16 was kept on the two-stage path after fused-store measurements
regressed 3-4% at M=256/512/1024 on SM120; its peak therefore stays 48 MiB
at M=2048. The Q1_0 BF16 fused threshold is M=128; M=64 remains on the
two-stage path and measured 0.99x. The SM80 Q1_0 u32 layout was exercised by
forcing the capability on SM89 hardware; no native SM80 device was available.
ROCm was not measured.

The regression is
[tests/kernels/test_gguf_triton_biased_forward_memory.py](../tests/kernels/test_gguf_triton_biased_forward_memory.py).
It pins one output plane for Q4_K BF16/FP32 and Q5_K FP16, in-place FP32 bias
for Q6_K/Q1_0, and the forced SM80 u32 BF16 prefill path, each against an
independent NumPy GGUF decode plus FP64 Torch dot product. The benchmark is
[scripts/bench_gguf_triton_bias_memory.py](../scripts/bench_gguf_triton_bias_memory.py).

## GGUF Torch forward, NumPy decode and CPU scan scratch

Earlier GGUF passes bounded Triton metadata, biased forward, Torch block
dequantization, exact-bias fallback and BF16 reader scratch. Three transient
lifetimes remained in the Torch and CPU paths.

### GGUF Torch fused-forward chunk and bias lifetime

`GGUFTorchLinear._forward_fused_k` dequantizes one bounded K chunk at a time.
The loop used to leave the previous decoded `weight_chunk` referenced while the
next chunk was decoded, and left the final chunk alive through the bias add
and public-dtype cast. The low-precision branch allocated a fresh FP32 output
plane for every chunk, and the CPU FP16/BF16 dense bias branch added the bias
out of place before casting, holding three output planes beside the FP32
weight.

Each iteration now releases its decoded chunk before the next allocation. The
low-precision `torch.addmm` writes into the owned FP32 output with `out=`. The
activation copy is released before the epilogue, and the bias is added in
place when autograd is not tracking it. The CPU dense bias branch delegates to
`_forward_wide_dequant`, which keeps the same FP32 math and adds the bias in
place before the single output rounding.

```mermaid
flowchart TD
    subgraph OLD["Old: two chunks and overlapping epilogue planes"]
        C1["chunk i: decode q and weight"] --> G1["addmm"]
        G1 --> C2["chunk i+1: decode while chunk i is still referenced"]
        C2 --> G2["addmm"]
        G2 --> H["last chunk still referenced"]
        H --> B["output + bias: second FP32 plane"]
        B --> C["to public dtype: third plane"]
    end
    classDef fail fill:#ffe5e5,stroke:#b00020,color:#111;
    class H,B,C fail;
```

```mermaid
flowchart TD
    subgraph NEW["New: one live chunk and one epilogue plane"]
        C3["chunk i: decode q and weight"] --> G3["addmm into owned output"]
        G3 --> D3["release weight chunk"]
        D3 --> N3["next chunk or finish"]
        N3 --> X3["release activation copy"]
        X3 --> B3["add bias in place when grad is off"]
        B3 --> C4["single cast to public dtype"]
    end
    classDef ok fill:#e5f5e5,stroke:#2e7d32,color:#111;
    class C4 ok;
```

Measured on an RTX 4090 (SM89, torch 2.15.0+cu132, Triton 3.9.0) on GPU 3
while other GPUs on the shared host were busy, with
`scripts/bench_gguf_remaining_scratch.py --mode gpu-fused` on a `14336 x 4096`
layer, eight rows and no bias. Peaks are
`torch.cuda.max_memory_allocated` deltas; latencies are medians of seven
rounds of five calls.

| Qtype | Input dtype | Peak before (MiB) | Peak after (MiB) | Median before (ms) | Median after (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| Q4_K | BF16 | 75.19 | 43.19 | 1.191 | 1.169 |
| Q4_K | FP16 | 41.69 | 25.69 | 0.974 | 0.933 |
| Q5_K | BF16 | 75.19 | 43.19 | 1.450 | 1.446 |
| Q6_K | BF16 | 82.19 | 50.19 | 1.345 | 1.332 |
| Q4_0 | BF16 | 69.56 | 40.69 | 0.852 | 0.782 |
| Q8_0 | BF16 | 65.56 | 40.69 | 0.616 | 0.581 |

The regression is
[tests/kernels/test_gguf_remaining_scratch_memory.py](../tests/kernels/test_gguf_remaining_scratch_memory.py).
It pins one decoded chunk for every qtype and dtype above, and checks the
multi-chunk fused output against an independent Torch FP64 oracle.

### GGUF pure-NumPy block decoders

`_dequantize_gguf_tensor_numpy` feeds `internal_gguf.dequantize_to_torch`, the
CPU dense fallback, and the generic chunked fused path for formats without a
dedicated Torch decoder. The Q4_0/Q4_K/Q5_K/Q6_K/Q5_0/Q2_0/TQ/MXFP4/NVFP4 and
Q8 decoders used to build full-size code, cast, product and minimum planes
before producing the float32 output. A 4096 x 4096 Q5_K weight is 64 MiB, but
its decode peaked at 229 MiB.

Each decoder now fills one compact code plane, converts it once into the owned
float32 output, and applies scale and minimum in place. Every output stays
bitwise identical to the pre-change decoder. Formats that resolve through the
ggml SIMD dequantizer (`Q4_1`, `Q5_1`, `Q2_K`, `Q3_K`, the IQ layouts) already
returned one output plane and are unchanged.

```mermaid
flowchart TD
    subgraph OLD["Old: full-size intermediates"]
        P0["packed blocks"] --> C0["uint8 code plane"]
        C0 --> F0["float32 code copy"]
        F0 --> M0["scale product plane"]
        M0 --> S0["minimum subtract plane"]
        S0 --> O0["float32 output"]
    end
```

```mermaid
flowchart TD
    subgraph NEW["New: one compact code plane and one output"]
        P1["packed blocks"] --> C1["uint8 or int16 code plane"]
        C1 --> F1["owned float32 output"]
        F1 --> S1["in-place scale multiply and minimum subtract"]
        S1 --> O1["float32 output"]
    end
```

Measured with the same script on a 4096 x 4096 weight (64 MiB FP32 output);
peaks are `tracemalloc` deltas and latencies are medians of nine calls.

| Qtype | Peak before (MiB) | Peak after (MiB) | Median before (ms) | Median after (ms) |
| --- | ---: | ---: | ---: | ---: |
| Q4_K | 197.29 | 85.25 | 36.23 | 26.57 |
| Q5_K | 229.29 | 85.25 | 51.01 | 40.58 |
| Q6_K | 168.03 | 104.00 | 41.52 | 34.61 |
| Q4_0 | 178.03 | 74.01 | 29.50 | 20.33 |
| Q5_0 | 242.03 | 84.00 | 55.81 | 30.69 |
| Q2_0 | 145.03 | 81.00 | 53.17 | 48.82 |
| TQ1_0 | 160.28 | 80.25 | 34.79 | 25.88 |
| TQ2_0 | 144.28 | 80.25 | 22.79 | 18.76 |
| MXFP4 | 162.03 | 82.00 | 47.18 | 44.62 |
| NVFP4 | 148.03 | 84.00 | 56.73 | 51.16 |
| Q8_1 | 130.03 | 66.03 | 13.75 | 11.21 |
| Q8_K | 128.03 | 64.03 | 11.61 | 9.03 |
| Q1_0 | 97.07 | 81.07 | 79.01 | 78.93 |

### GGUFCppKernel CPU Q8_0 validity scan

The CPU native path checks for non-finite rows and, for Q8_0, activation blocks
whose FP16 scale rounded to zero. It used to materialize full
`np.isfinite(native)` and `np.abs(native_input)` planes while the FP32 native
result and its public-dtype cast were both live; the FP32 activation copy was
also still referenced through the bias epilogue and output cast.

`_ggml_invalid_rows` now scans bounded row chunks with a 4 MiB FP32 chunk
budget, and runs before the public-dtype output is allocated. The FP32
activation copy is released before `_finish_ggml_output`, so it cannot overlap
the bias add or final cast. Rows that fail the scan still take the exact Torch
recompute.

Measured on the same host with
`scripts/bench_gguf_remaining_scratch.py --mode cpp-cpu`, an `8192 x 4096`
Q8_0 layer, 512 BF16 rows and no bias:

| Metric | Before | After |
| --- | ---: | ---: |
| NumPy validation peak (`tracemalloc`) | 18.88 MiB | 4.23 MiB |
| Median forward latency (9 calls) | 83.02 ms | 58.88 ms |

The bound is the NumPy validation scratch; ggml's own compute buffers still
set the end-to-end RSS peak on square layers.

## GGUF residual decoder, packer, epilogue and FP16 load scratch

Earlier GGUF passes bounded dense dequantization, fused-forward chunks, the
NumPy block decoders and the CPU Q8_0 validity scan. Four transient lifetimes
remained full-width: the NumPy row packer and simple-scale repair scan, the
sign-only NumPy and Torch decoders, the CPU native bias epilogue, and the
FP16-to-FP32 internal GGUF load. Each now runs in bounded row or block chunks
without changing output bytes.

### GGUF row-chunked packer and scale repair

`_pack_gguf_tensor_numpy` used to hand the entire 2D matrix to the quantizer.
The `gguf` reference quantizer and the fallback packer materialized full-size
float64, integer and code planes per call, so a 4096 x 4096 FP32 source peaked
at 218 MiB for Q4_K and 386 MiB for Q2_0. The simple-scale underflow repair
also computed `np.abs` and `np.any` over every source block at once.

The packer now processes C-contiguous 2D inputs whose width divides the block
size in row chunks of 1M source elements and writes each chunk directly into a
preallocated packed array. Other shapes keep the previous full-input call so
existing errors and layouts are unchanged. `_repair_simple_scale_underflow`
uses `_block_abs_peaks_and_nonzero` to scan 1M-element block chunks once and
passes the per-block peaks and nonzero mask to `_simple_zero_code_suspects`,
reusing those arrays for the suspicious and lost-code checks.

```mermaid
flowchart TD
    subgraph OLD["Old: full-matrix pack and scan"]
        P0["4096 x 4096 FP32 source"] --> Q0["full-matrix quantizer temporaries"]
        Q0 --> B0["packed bytes"]
        B0 --> R0["np.abs and np.any over every block"]
        R0 --> U0["scale-underflow repair"]
        U0 --> C0["_check_packed_fp16_fields"]
    end
    classDef oldfail fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class Q0,R0 oldfail
```

```mermaid
flowchart TD
    subgraph NEW["New: bounded row and block chunks"]
        P1["C-contiguous 2D source"] --> C1{"Width divides block size?"}
        C1 -- Yes --> R1["for each 1M-element row chunk<br/>_pack_gguf_tensor_rows"]
        C1 -- No --> F1["_pack_gguf_tensor_rows full input"]
        R1 --> B1["preallocated packed bytes"]
        F1 --> B1
        B1 --> S1["scan 1M-element block chunks<br/>peaks and nonzero mask"]
        S1 --> U1["repair reuses peaks for<br/>check rows and lost codes"]
        U1 --> C2["_check_packed_fp16_fields"]
        R1 -. "no quantizer for qtype" .-> E1["NotImplementedError"]
    end
    classDef fail fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class E1 fail
```

Measured with `scripts/bench_gguf_residual_scratch.py --mode pack` on an idle
RTX 4090 GPU 3 host (shared host GPU 4 busy at 80%) with torch 2.15.0+cu132.
The source is a 4096 x 4096 FP32 matrix; peaks are `tracemalloc` deltas and
latencies are medians of seven calls.

| Qtype | Peak before (MiB) | Peak after (MiB) | Saved (MiB) | Median before (ms) | Median after (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K | 218.38 | 22.66 | 195.72 | 137.00 | 112.95 |
| Q6_K | 156.69 | 22.93 | 133.76 | 141.78 | 122.37 |
| Q2_0 | 386.00 | 28.63 | 357.37 | 189.42 | 116.03 |
| Q8_1 | 326.00 | 38.38 | 287.62 | 184.64 | 150.91 |
| Q8_0 | 86.00 | 28.02 | 57.98 | 126.73 | 100.94 |
| Q1_0 | 67.50 | 6.91 | 60.59 | 52.27 | 30.26 |

### GGUF sign-only NumPy and Torch decoders

The Q1_0/prism sign-only NumPy decoder built full-width scale, unpacked-sign
and `where` planes beside the float32 output. Its Torch counterpart widened
the packed sign bytes to an int64 index plane, gathered int8 signs, cast them
to the output dtype and materialized a full product before writing the output.
On a 4096 x 4096 matrix the NumPy path peaked at 81.07 MiB and the Torch FP32
path at 144.50 MiB.

`_dequantize_sign_only_numpy` now fills the preallocated float32 output from
4 MiB row chunks. `_dequantize_sign_only_torch` writes into one preallocated
output in 12 MiB chunks, uses a `(device, dtype)` read-only 256-entry sign LUT,
gathers signs directly in the output dtype, multiplies the scale in place and
copies the chunk into the output. The LUT is constant data, not a decoded
weight cache. The fused `_forward_fused_k` Q1_0 path calls this decoder per
block chunk, so its decode and prefill peaks drop with the same bound.

```mermaid
flowchart TD
    subgraph OLD["Old: full-width sign-only planes"]
        A0["packed Q1_0 rows"] --> N0["NumPy: full scales,<br/>unpacked bits, where plane"]
        A0 --> T0["Torch: int64 sign index,<br/>int8 gather, cast, product"]
        N0 --> O0["float32 output"]
        T0 --> O0
    end
    classDef oldfail fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class N0,T0 oldfail
```

```mermaid
flowchart TD
    subgraph NEW["New: bounded row chunks into one output"]
        A1["packed Q1_0 rows"] --> C1{"decoder"}
        C1 -- NumPy --> N1["4 MiB output-row chunks<br/>unpack bits and where into slice"]
        C1 -- Torch --> T1["12 MiB output-row chunks<br/>dtype LUT gather + in-place scale"]
        N1 --> O1["preallocated output"]
        T1 --> O1
        O1 --> Q1["bitwise equal to independent oracle"]
    end
    classDef ok fill:#e5f5e5,stroke:#2e7d32,color:#111;
    class Q1 ok;
```

Direct decoder measurements on 4096 x 4096 Q1_0 (CUDA peaks are
`torch.cuda.max_memory_allocated` deltas; latencies are medians of seven
rounds of five calls):

| Decoder | Peak before (MiB) | Peak after (MiB) | Saved (MiB) | Median before (ms) | Median after (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| NumPy FP32 | 81.07 | 69.14 | 11.94 | 78.92 | 79.16 |
| Torch FP32 CUDA | 144.50 | 91.09 | 53.41 | 0.283 | 0.223 |
| Torch FP16 CUDA | 80.25 | 62.09 | 18.16 | 0.134 | 0.135 |

Fused `GGUFTorchLinear` Q1_0 forward on a 4096 x 4096 layer, BF16/FP16/FP32
activations, decode rows 1 and 8, prefill rows 512 and 2048:

| Dtype | Rows | Peak before (MiB) | Peak after (MiB) | Saved (MiB) | Median before (ms) | Median after (ms) |
| --- | ---: | ---: | ---: | ----: | ---: | ---: |
| BF16 | 1 | 73.41 | 60.25 | 13.16 | 0.227 | 0.272 |
| BF16 | 8 | 73.63 | 60.47 | 13.16 | 0.265 | 0.280 |
| BF16 | 512 | 144.50 | 128.00 | 16.50 | 0.813 | 0.660 |
| BF16 | 2048 | 144.50 | 136.13 | 8.38 | 3.018 | 2.295 |
| FP16 | 1 | 41.27 | 35.23 | 6.03 | 0.160 | 0.175 |
| FP16 | 8 | 41.38 | 35.34 | 6.03 | 0.164 | 0.169 |
| FP16 | 512 | 80.25 | 64.00 | 16.25 | 0.272 | 0.279 |
| FP16 | 2048 | 80.25 | 80.00 | 0.25 | 1.127 | 0.671 |
| FP32 | 1 | 73.39 | 60.23 | 13.16 | 0.223 | 0.233 |
| FP32 | 8 | 73.50 | 60.34 | 13.16 | 0.255 | 0.266 |
| FP32 | 512 | 144.50 | 128.00 | 16.50 | 0.736 | 0.650 |
| FP32 | 2048 | 144.50 | 128.00 | 16.50 | 1.584 | 1.508 |

The fused path's existing chunk bound limits the residual peak reduction at
FP16 rows 2048, where the activation and output planes dominate. Latencies on
this shared host are within the observed 3-5% noise floor except where the
single output plane also removes extra allocation work.

### GGUFCppKernel CPU bias epilogue

The CPU native path adds the stored FP32 bias to the native FP32 result before
rounding once to the activation dtype. `_finish_ggml_output` used to add the
bias out of place, allocating a second full FP32 plane, then cast that result
to a third public-dtype plane while the first two were live. On a 2048-row
`2048 x 8192` Q8_0 layer that extra FP32 add was 64 MiB and overlapped the
32 MiB FP16/BF16 result.

For non-grad calls the epilogue now preallocates the public-dtype result and
adds the bias into bounded 2 MiB row chunks copied into that result. The
native output tensor is never mutated, so a mocked native tensor can be
reused. Grad-enabled or wider-bias paths keep the existing out-of-place add.

```mermaid
flowchart LR
    subgraph OLD["Old: out-of-place add then cast"]
        O0["native FP32 output"] --> A0["new FP32 output + bias"]
        A0 --> C0["cast to activation dtype"]
        O0 -. "still live during add" .-> A0
    end
    classDef oldfail fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class A0,C0 oldfail
```

```mermaid
flowchart LR
    subgraph NEW["New: preallocated result and bounded add"]
        O1["native FP32 output"] --> R1["empty activation-dtype result"]
        R1 --> L1["for each 2 MiB row chunk:<br/>add bias and copy into result"]
        L1 --> F1["return result"]
        O1 --> G1["grad-enabled path<br/>unchanged out-of-place add"]
    end
    classDef ok fill:#e5f5e5,stroke:#2e7d32,color:#111;
    class F1 ok;
```

Measured with `--mode cpp-epilogue` on a `2048 x 8192` Q8_0 layer, 2048 BF16
rows, biased; peaks are sums of Torch CPU allocation events from
`torch.profiler`, and latency is the median across three alternating
before/after runs on the shared host:

| Metric | Before | After |
| --- | ---: | ---: |
| Isolated epilogue allocation peak | 96.0 MiB | 34.0 MiB |
| Full biased forward allocation peak | 160.0 MiB | 98.0 MiB |
| Median forward latency (3 alternating runs) | 81.20 ms | 72.55 ms |

### FP16-to-FP32 internal GGUF load

`dequantize_to_torch` for an F16 tensor used to copy the source into a narrow
FP16 array, wrap it in Torch and then widen it to FP32. The 32 MiB narrow copy
and 64 MiB FP32 destination overlapped, for 96 MiB of transient allocation on a
4096 x 4096 tensor. The direct NumPy float32 copy that first replaced it cut
the peak but was twice as slow because NumPy performed the conversion.

For a native, C-contiguous FP16 NumPy input the path now uses
`torch.asarray(data, dtype=torch.float32)`, which writes directly into one owned
FP32 tensor without a NumPy staging copy and without the read-only-memmap
warning from `torch.from_numpy`. Non-contiguous, byte-swapped or non-FP16
inputs keep the staged conversion so shape, layout and byte order remain
exact.

```mermaid
flowchart LR
    subgraph OLD["Old: narrow copy overlaps wide tensor"]
        S0["F16 memmap"] --> N0["32 MiB FP16 copy"]
        N0 --> W0["64 MiB FP32 tensor"]
    end
    classDef oldfail fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class N0,W0 oldfail
```

```mermaid
flowchart LR
    subgraph NEW["New: one owned FP32 allocation"]
        S1["native C-contiguous F16"] --> D1["torch.asarray(dtype=float32)"]
        D1 --> T1["64 MiB owned FP32 tensor"]
        S1 -. "non-contiguous or byte-swapped" .-> F1["staged FP16 then FP32"]
    end
    classDef ok fill:#e5f5e5,stroke:#2e7d32,color:#111;
    class T1 ok;
```

Measured with `--mode internal-f16`, 4096 x 4096, combining `tracemalloc`
NumPy allocations with Torch profiler allocation events:

| Metric | Before | After |
| --- | ---: | ---: |
| Combined allocation peak | 96.01 MiB | 64.06 MiB |
| Median decode latency | 12.70 ms | 7.03 ms |

All four bounds and their bitwise parity are pinned by
[`tests/kernels/test_gguf_residual_scratch_memory.py`](../tests/kernels/test_gguf_residual_scratch_memory.py).
On the base tree the 11 peak nodes fail (for example sign-only NumPy 81.07 MiB,
CUDA FP32/FP16 144.50/80.25 MiB, pack peaks 67.50-386.00 MiB, FP16 load
96.01 MiB and CPU epilogue 96.0 MiB) while the parity nodes pass.

## Paro dense fallback weight tiles

`ParoLinear` and `ParoTritonLinear` keep only packed AWQ weights, scales, zero
points, rotation buffers and bias resident. Their dense fallback paths used to
reconstruct the whole dense weight once per forward: an FP32 weight for
`_dense_matmul_for_dtype`, an activation-dtype weight for
`_forward_dense_batch`, and, on the Triton dense plan, either one activation
weight or a source-dtype weight followed by a second full-width cast. On a
4096x14336 FP16 layer the reconstructed weight is 112 MiB; on 8192x28672 it is
448 MiB, so one call transiently held several times the output.

The fallback now tiles output channels whenever the full reconstructed weight
exceeds 64 MiB. A tile decodes only its own output columns, multiplies, adds
the bias slice, and copies into the preallocated output before the next tile.
The Paro CUDA decoder and its Triton fallback accept an 8-column-aligned
`col_start`/`col_stop` range so the kernel reads the full packed operands with
a tile-local output stride instead of first copying packed slices. Three
secondary lifetimes are also bounded:

- Triton dense with a scale/activation dtype mismatch streams the decode into
  one target-dtype buffer in 32 MiB tiles, so the source-dtype and target-dtype
  full weights never coexist.
- `ParoTritonLinear` can release the reconstructed weight before the output
  cast on large batches (`rows >= 512`) by splitting the CUDA wide reduction
  from its activation-dtype cast.
- Autograd paths, the full-weight fallback below 64 MiB, and the native fused
  Triton plans are unchanged. No dequantized weight is cached.

```mermaid
flowchart LR
    subgraph OLD["Old: full reconstructed weight per call"]
        X1["x: M x K"] --> W1["dequantize full weight: K x N"]
        W1 --> MM1["dense matmul"]
        MM1 --> B1["FP32 bias and cast"]
        W1 -.->|"Triton dtype mismatch"| W2["cast full weight to activation dtype"]
        W2 --> MM1
    end
```

```mermaid
flowchart LR
    subgraph NEW["New: bounded output-column tiles"]
        X2["x: M x K"] --> L{"rows and weight bytes"}
        L -- "below 64 MiB" --> F["full-weight fast path"]
        L -- "tileable" --> T["dequantize K x tile_columns"]
        T --> MM2["tile matmul"]
        MM2 --> B2["add bias slice in FP32"]
        B2 --> C2["copy tile into output: M x N"]
        C2 --> N{"more columns?"}
        N -- "Yes" --> T
        N -- "No" --> OUT["return output"]
        L -- "Triton dtype mismatch" --> S["decode 32 MiB tiles into one target-dtype weight"]
        S --> MM3["matmul_fp32_reduce"]
        L -- "large rows" --> R["wide FP32 matmul, release weight, cast once"]
    end
```

Tile policy (`paro.py`, `paro_triton.py`):

| Path | Full-weight gate | Small rows 1-64 | Rows 65-511 | Rows 512-1023 | Rows 1024+ |
| --- | --- | --- | --- | --- | --- |
| `_dense_matmul_for_dtype` | FP32 compute weight > 64 MiB | 64 MiB compute-dtype budget | full weight | 64 MiB activation-dtype budget, outputs wider than 8192 columns | 32 MiB activation-dtype budget |
| `_forward_dense_batch` | activation-dtype weight > 64 MiB | half-width tile capped at 4096 columns | full weight | half-width tile capped at 4096 columns, outputs wider than 8192 columns | same capped tile |
| `_forward_triton_dense` | activation-dtype weight > 64 MiB | 64 MiB activation-dtype budget | full weight | full weight | full weight |

Measured with
`PYTHONPATH=. python scripts/bench_paro_dense_tile_memory.py --device cuda:0 --rounds 6 --iters 15 --warmup 4`
and a focused re-run of the narrowed 8192x8192 mid/prefill cells with
`--rounds 10 --iters 20`. The baseline arms reproduce the pre-tiling
algorithms in the same process; peak is the delta of
`torch.cuda.max_memory_allocated()` around one call. Hardware: RTX 4090
(SM 8.9, GPU 3 or 0) and RTX 5090 (SM 12.0, GPU 2), torch 2.15.0+cu132,
Triton 3.9.0. The GPUs were shared with other agents; both arms run
interleaved and the A/A self-check reported 1.00x with a 3.0-3.8% noise floor.

| Shape and path | Rows | 4090 before / after MiB | 5090 before / after MiB | 4090 latency | 5090 latency |
| --- | --- | --- | --- | --- | --- |
| 4096x14336 dense matmul | 1 | 234.5 / 74.3 | 256.1 / 97.9 | 1.20x | 1.10x |
| 4096x14336 dense matmul | 2048 | 376.1 / 193.9 | 400.0 / 217.8 | 1.01x | 0.99x |
| 4096x14336 dense batch | 1 | 120.8 / 40.6 | 144.1 / 64.1 | 1.05x | 1.01x |
| 4096x14336 dense batch | 2048 | 232.1 / 128.2 | 256.0 / 152.1 | 0.97x (within 3% noise) | 1.04x |
| 4096x14336 Triton dense | 1 | 113.1 / 65.1 | 113.1 / 65.1 | 1.28x | 1.07x |
| 4096x14336 Triton dense | 2048 | 280.0 / 225.0 | 280.0 / 225.0 | 1.00x | 1.02x |
| 4096x14336 Triton mismatch | 1 | 224.0 / 128.0 | 224.0 / 128.0 | 1.09x | 1.10x |
| 4096x14336 Triton mismatch | 2048 | 280.0 / 225.0 | 280.0 / 225.0 | 1.08x | 1.04x |
| 8192x8192 dense matmul | 1 | 268.0 / 74.6 | 288.1 / 98.1 | 1.05x | 1.02x |
| 8192x8192 dense matmul | 2048 | 392.1 / 186.2 | 416.0 / 210.0 | 1.00x | 0.99x |
| 8192x8192 dense batch | 1 | 138.0 / 73.0 | 160.0 / 96.1 | 1.01x | 1.01x |
| 8192x8192 Triton dense | 1 | 129.0 / 65.0 | 129.0 / 65.0 | 1.26x | 1.77x |
| 8192x28672 dense matmul | 1 | 918.0 / 79.7 | 928.1 / 103.2 | 1.08x | 1.13x |
| 8192x28672 dense batch | 1 | 463.0 / 73.2 | 480.1 / 96.2 | 1.11x | 1.14x |
| 8192x28672 Triton dense | 1 | 449.1 / 65.1 | 449.1 / 65.1 | 1.44x | 1.94x |
| 8192x28672 dense matmul | 2048 | 1192.1 / 271.2 | 1216.0 / 295.1 | 0.99x | 0.99x |
| 8192x28672 dense batch | 2048 | 680.1 / 216.2 | 704.0 / 240.1 | 0.98x | 1.03x |
| 8192x28672 Triton dense | 2048 | 784.0 / 673.0 | 784.0 / 673.0 | 0.99x | 1.00x |
| 2048x8192 dense matmul | 1 | 73.0 / 73.0 | 96.0 / 96.0 | 1.01x | 1.00x |
| 2048x8192 dense batch | 1 | 40.5 / 40.5 | 64.0 / 64.0 | 1.00x | 1.00x |
| 2048x8192 Triton dense | 1 | 33.0 / 33.0 | 33.0 / 33.0 | 0.98x | 0.98x |

The 2048x8192 row stays on the full-weight fast path because its reconstructed
weight is below the 64 MiB threshold. The 8192x8192 mid and prefill dense batch
cells were narrowed back to the full weight after a 4096-column split measured
0.97x on SM 12.0. Latency ratios are candidate/baseline; a value below 1.0 is
slower. All rows not listed above (16, 256, 512, 1024) measured within the 3%
noise floor or faster; `8192x8192` at 512 and 2048 rows is 1.00x after the
narrowing.

The regression tests live in
[tests/kernels/test_paro_dense_tile_memory.py](../tests/kernels/test_paro_dense_tile_memory.py).
They pin bitwise column-range equality against the full Triton decode for group
sizes 32/64/128/-1 and FP16/BF16 outputs, FP64-oracle parity for the tiled
paths, bitwise equality of the release-before-cast split with
`matmul_fp32_reduce`, bitwise equality of the streamed cast with full decode
plus cast, autograd preservation, and peak ceilings on CUDA. On the unmodified
base commit `4de17d186` the eight peak tests fail with the pre-tiling peaks
(234.5, 376.1, 120.8, 232.1, 113.1, 280.0, 224.0 and 280.0 MiB) against their
150, 300, 90, 200, 90, 250, 170 and 250 MiB limits.

Limitations: the Triton dense plan still materializes one full activation-dtype
weight above 64 rows and when the weight is below 64 MiB; tiling is not applied
to autograd calls, 2D bias, non-4-bit layers or cross-device operands. The
measurements cover SM 8.9 and SM 12.0 only; ROCm and other architectures were
not run.

## AWQ Torch output-column tiles

`AwqTorchLinear.forward` used to reconstruct one full `[in_features,
out_features]` dense weight for every call, then run the wide reduction over
the whole output. On an 8192x28672 FP16 layer the weight is 448 MiB, so a
one-row decode transiently held the full weight beside the packed buffers. The
lower-level `dequantize_gemm` row tiling did not bound the returned dense
weight that the forward retained until its matmul finished.

The inference forward now slices 4-bit packed columns when the full weight is
above 32 MiB, the output width exceeds 8192 columns, the batch is at most 2048
rows, and no trainable operand requires grad. Each tile decodes only its own
output columns, runs the existing reduction and bias epilogue, copies into a
preallocated output, and releases the tile before decoding the next one. The
default path, autograd, other bit widths and non-word-aligned widths are
unchanged. Large prefill batches above 2048 rows keep the full path because
tiling measured slower there; the same shape split at 4096 or 8192 rows was
unchanged by the gate.

```mermaid
flowchart LR
    subgraph OLD["Old: one full dense weight per call"]
        X1["x: M x K"] --> W1["dequantize full K x N weight"]
        W1 --> MM1["wide matmul"]
        MM1 --> B1["bias, cast and adapter"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["New: bounded output-column tiles"]
        X2["x: M x K"] --> G{"4-bit, N > 8192,<br/>weight > 32 MiB,<br/>M <= 2048, no grad?"}
        G -- "no" --> F["full-weight forward"]
        G -- "yes" --> T["_awq_torch_tile_columns<br/>64 MiB budget, 8-column aligned"]
        T --> D["dequantize K x tile_columns"]
        D --> MM2["wide matmul"]
        MM2 --> B2["add bias slice and copy"]
        B2 --> C{"more columns?"}
        C -- "yes" --> D
        C -- "no" --> OUT["return output"]
    end
```

The tile policy uses 8192 columns for rows at most 64 and 4096 columns above
that, then caps the tile by a 64 MiB reconstructed-weight budget and a
multiple-of-eight output width. The weight, bias and activation dtypes decide
the budget, so a wide bias or FP32/FP64 decode does not enlarge the tile beyond
the budget. The output plane is the required return tensor; it is not retained
after the call, and no dense weight is cached.

```mermaid
flowchart TD
    A["AwqTorchLinear.forward"] --> B["_tile_columns_for"]
    B --> C{"bits == 4 and<br/>grad inactive?"}
    C -- "no" --> F["_dequantize_weight_for_inference full"]
    C -- "yes" --> D{"_awq_torch_tile_columns<br/>returns out_features?"}
    D -- "yes" --> F
    D -- "no" --> T["_forward_tiled"]
    T --> W["_dequantize_weight_for_inference<br/>col_start / col_stop"]
    W --> R["matmul_fp32_reduce or linear_wide_bias"]
    R --> O["output slice copy; del weight, tile"]
    O --> N{"more columns?"}
    N -- "yes" --> W
    N -- "no" --> Z["return output"]
    F --> R2["matmul_fp32_reduce or linear_wide_bias"]
    R2 --> Z2["return output"]
    classDef failure fill:#fce8e6,stroke:#a33,color:#111
    classDef added fill:#e6f4ea,stroke:#2e7d32,color:#111
    class W,R,O added
```

The small-branch oracle tests compare the tiled output bitwise with the full
path across FP16/BF16/FP32 activations, FP16/BF16/FP32/FP64 scales and biases,
and ambient autocast. On the large GPU shape, splitting the output columns
changes cuBLAS reduction rounding by at most `0.03125` on a `467` output
(relative `8.9e-4`, within the `2e-3` inference tolerance). An independent
hand-decoded FP64 oracle pins the small branches. CUDA graph capture and
replay, the full-graph trace, and trainable-operand fallback are covered by
[tests/kernels/test_awq_torch_tile_scratch.py](../tests/kernels/test_awq_torch_tile_scratch.py)
and
[tests/kernels/test_awq_torch_tile_policy.py](../tests/kernels/test_awq_torch_tile_policy.py).

Measured on an idle RTX 4090 (GPU 1), torch 2.15.0+cu132, with the alternating
protocol in `scripts/bench_ab.py`; the A/A self-check reported 1.00x with a
3.0% noise floor. Command:

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. /root/venv/bin/python \
  scripts/bench_awq_torch_tile_memory.py --device cuda:0
```

| Shape | Rows | Before peak | After peak | Latency change |
| --- | ---: | ---: | ---: | ---: |
| 4096x11008 | 1 | 92.72 MiB | 73.02 MiB | 1.29x faster |
| 4096x11008 | 16 | 92.72 MiB | 73.34 MiB | 1.34x faster |
| 4096x11008 | 128 | 94.06 MiB | 43.19 MiB | 1.26x faster |
| 4096x11008 | 2048 | 215.00 MiB | 123.00 MiB | 1.24x faster |
| 4096x11008 | 4096 | 344.00 MiB | 344.00 MiB | 1.00x, within noise |
| 4096x28672 | 1 | 235.48 MiB | 73.06 MiB | 1.12x faster |
| 4096x28672 | 2048 | 560.00 MiB | 192.00 MiB | 1.14x faster |
| 8192x28672 | 1 | 462.98 MiB | 73.06 MiB | 1.15x faster |
| 8192x28672 | 2048 | 784.00 MiB | 224.00 MiB | 1.10x faster |
| 4096x4096 | 1 | 40.50 MiB | 40.50 MiB | 0.99x, within noise |
| 4096x4096 | 2048 | 80.00 MiB | 80.00 MiB | 0.99x, within noise |

Peak is the synchronized `torch.cuda.max_memory_allocated` delta around one
forward after warmup, including the returned output. The baseline arm
reproduces the pre-tiling full-weight forward in the same process. On the
unmodified base commit `d80f3ba6c` the three behavioral regression tests fail
with one full-width decode call and peaks of 235.5 MiB and 215.0 MiB against
their 96 MiB and 144 MiB limits; the other regression tests pass as controls.

The 4-bit gate, word-aligned columns, and `bits == 4` restriction match the
packed INT4 layout; other bit widths use the continuous bit stream and remain
on the full path. The tiled path is inference-only: a trainable input, scale
or bias keeps the full differentiable path. CPU correctness follows the same
tiled code and is covered by the oracle and trace tests; CPU peak RSS and ROCm
latency were not measured here. The existing `TorchInt8AwqLinear` entry remains
retired and still raises `NotImplementedError` before constructing a module.

## Paro and SINQ wide row-chunked reductions

The [Paro dense fallback weight tiles](#paro-dense-fallback-weight-tiles) and
the [SINQ tiled decoder](sinq.md#tiled-decode-flow) bound the reconstructed
weight plane, but their wide reductions still materialized the full
compute-dtype activation and product planes for the whole flattened batch. A
2048-row prefill on a 4096x14336 Paro layer produced a 112 MiB FP32 product,
and a 16384-row SINQ decode materialized a full FP32 activation copy before
the first output tile. Both scales grew with the batch instead of the tile
policy.

`ParoLinear._dense_matmul_for_dtype`, `ParoLinear._dense_matmul_tiled`,
`ParoLinear._forward_dense_batch`, `ParoLinear._forward_dense_batch_tiled`,
`ParoTritonLinear._forward_triton_dense` and `SinqLinear._forward_tiled`
(inference path) now write the wide reduction in bounded row chunks into one
preallocated activation-dtype output. The tiled Paro path halves its row batch
when the batch is large enough, SINQ casts each activation row chunk per
output-column tile, and the Triton dense epilogue chunks the FP32 product only
above its row and output-byte gates. No scratch survives the call.

```mermaid
flowchart LR
    subgraph OLD["Old: full activation and product planes"]
        X1["x: M x K, activation dtype"] --> C1["cast whole activation to FP32"]
        C1 --> M1["torch.mm: M x N FP32 product"]
        W1["dequantized weight or column tile"] --> M1
        M1 --> B1["add bias and cast whole output"]
        S1["SINQ: x: M x K"] --> C2["cast whole activation to FP32"]
        C2 --> M2["torch.mm per output-column tile"]
        M2 --> P1["full M x tile FP32 product"]
        P1 --> O1["copy into visible output"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["New: bounded row chunks into one preallocated output"]
        X2["x: M x K, activation dtype"] --> G{"row chunk beneficial and bias 1D?"}
        G -- "No" --> F["full-width fast path"]
        G -- "Yes" --> E["torch.empty: M x N activation dtype"]
        E --> R["for row_start in range(0, rows, chunk_rows)"]
        R --> C3["cast chunk rows to FP32"]
        C3 --> M3["torch.mm chunk x weight"]
        W2["dequantized weight or column tile"] --> M3
        M3 --> B2["add bias in FP32"]
        B2 --> P2["copy chunk into output rows"]
        P2 --> N{"more row chunks?"}
        N -- "Yes" --> R
        N -- "No" --> D["return activation-dtype output"]
        G -- "grad or 2D bias" --> F
    end
    classDef fallback fill:#fef3c7,stroke:#b45309,color:#78350f
    class F fallback
```

`paro_row_chunk_rows` derives the chunk from the combined per-row activation
and product width (`in_features + out_features` or the tile width) so the
estimated peak is strictly lower than the full-plane path; otherwise the
existing full-width path runs unchanged. The Triton wide epilogue checks the
same trade-off in `_wide_row_chunk_rows`.

| Path | Chunk budget | Minimum rows | Gate |
| --- | --- | --- | --- |
| `ParoLinear._dense_matmul_for_dtype` | 24 MiB GPU / 128 MiB CPU | 256 GPU / 1024 CPU | `chunk_rows < rows`, estimated scratch smaller, bias `None` or 1D |
| `ParoLinear._dense_matmul_tiled` | halves the row batch | 1024 GPU / 2048 CPU | rows at or above the floor |
| `ParoLinear._forward_dense_batch` | 8 MiB | 256 | `chunk_rows < rows`, estimated scratch smaller, bias `None` or 1D |
| `ParoLinear._forward_dense_batch_tiled` | 8 MiB per column tile | 256 | chunked whenever the row chunk is smaller |
| `ParoTritonLinear._forward_triton_dense` | 64 MiB, at most four chunks | 64 | rows at least 2048, full FP32 product at least 64 MiB, chunked peak lower |
| `SinqLinear._forward_tiled` | 8 MiB CUDA / 16 MiB CPU | 1 | inference path; autograd keeps the concatenated full plane |

Measured on RTX 4090 (SM 8.9, GPU 3), torch 2.15.0+cu132, Triton 3.9.0 with
`CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. python scripts/bench_qlinear_row_chunk_memory.py --cuda-only --rounds 6 --iters 5 --warmup 2`.
Both arms run in the same process with interleaved rounds; the A/A self-check
reported 1.00x with a 3.0% noise floor. The GPU was shared with other agents
and was otherwise idle during the run.

| Case | Peak before (MiB) | Peak after (MiB) | Change (MiB) | Latency after / before |
| --- | ---: | ---: | ---: | ---: |
| Paro dense non-tiled 2048x8192, rows 2048 | 152.16 | 128.14 | -24.02 | 0.97x (at noise floor) |
| Paro dense tiled 4096x14336, rows 2048 | 192.18 | 160.18 | -32.00 | 0.96x |
| Paro batch tiled 4096x14336, rows 2048 | 129.05 | 105.05 | -24.00 | 1.06x |
| Paro Triton dense 4096x14336, rows 2048 | 225.00 | 197.00 | -28.00 | 1.06x |
| SINQ uniform 4096x4096, rows 2048 | 62.28 | 36.78 | -25.50 | 1.04x |
| SINQ uniform 4096x4096, rows 8192 | 212.28 | 84.78 | -127.50 | 0.90x |

CPU measurements use the `TorchDispatchMode` live-storage probe with the input
activation ignored and `--threads 4` to damp shared-host contention. On the
loaded host the default-thread timings varied by more than 100%; the pinned
run reported:

| Case | Peak before (MiB) | Peak after (MiB) | Latency after / before |
| --- | ---: | ---: | ---: |
| SINQ uniform 512x512, rows 16384 | 81.14 | 49.14 | 1.04x (within 5.7% noise) |
| Paro dense tiled 128x256, rows 2048 | 3.08 | 2.08 | 0.84x |

The regression tests live in
[tests/kernels/test_qlinear_row_chunk_memory.py](../tests/kernels/test_qlinear_row_chunk_memory.py).
They compare Paro dense, tiled, batch and Triton outputs against an independent
FP64 packed-code oracle and compare SINQ against an FP64 decoded-weight
oracle; row-chunked results stay within 1-2 FP16 ULP or 2-4 BF16 ULP of the
unchunked path, and the FP64 oracle error is unchanged or slightly smaller.
Peak-memory assertions cover Paro dense non-tiled, dense tiled, batch tiled,
Triton wide, SINQ CPU and SINQ CUDA. On the unmodified base commit, seven
memory-bound tests fail at the intended peaks: Paro dense non-tiled 152.1 MiB
(limit 140), dense tiled 120.2 MiB (limit 108), batch tiled 104.1 MiB (limit
92), Triton wide 97.0 MiB (limit 88), SINQ CPU 80.3 MiB (limit 60), SINQ CUDA
68.2 MiB (limit 50) and Paro dense tiled CPU 3.1 MiB (limit 2.5); the nine
oracle/parity tests pass on the base.

Limitations: row chunking changes the FP32 GEMM M dimension, so it is not
bitwise identical to the unchunked path even though column tiling remains
bitwise. The Paro Triton dense plan still materializes one full activation-dtype
weight for rows above 64 when the weight is below the tile threshold. The
Paro dense tiled CPU path trades 16% latency for a 1 MiB reduction on a
128x256 layer, and SINQ at 8192 rows is about 10% slower at the 8 MiB chunk
budget. The GPU numbers cover SM 8.9 only; CPU numbers ran on the shared host
with four Torch threads.

## GPTQ quantization block scratch

Plain GPTQ quantizes one working projection at a time, but the block pass used
to keep two full FP32 weight matrices: the working `W` and a separate
`zeros_like(W)` output `Q`. Each 128-column block also cloned its `W1` slice and
allocated an `Err1` slice beside the loss scratch. On a 14336 x 4096 FP16
projection, `W` and `Q` are 224 MiB each, so the block pass peaked above the
Hessian inverse it had just finished. `desc_act` and `act_group_aware` then
allocated a second full `Q` for `Q[:, invperm]`.

The block pass now writes each processed column's quantized value back into the
working `W`; the processed column is never read again, and the block error is
still propagated to trailing columns through the reused error scratch. The
fused CUDA kernel accepts `quantized` aliasing `work` and suppresses its
trailing work store so the last column keeps its quantized value. On CPU, the
eager block keeps one contiguous `W1` copy for cache locality while writing the
quantized result into `W`. The per-block `W1`/`Err1` pair no longer survives as
two separate W-shaped block allocations; only a bounded rows x block scratch is
reused. Activation-order un-permutation reuses `_permutation_scratch` and
`_apply_column_permutation`, so it is bounded by `_PERMUTE_CHUNK_VALUES` rather
than allocating another full projection. `clone_module` widens directly to
FP32 in the transfer instead of holding an intermediate module-dtype copy.

```mermaid
flowchart LR
    subgraph OLD["Before: full output copy plus block staging"]
        direction TB
        M0["module weight FP16"] --> C0["clone FP16"]
        C0 --> W0["float cast W FP32"]
        W0 --> Q0["zeros_like Q FP32"]
        W0 --> B0["W1 block clone"]
        B0 --> E0["Err1 block scratch"]
        B0 --> L0["Losses1 block scratch"]
        Q0 --> O0["un-permute copy"]
        O0 --> R0["narrow replay copy"]
    end
    style Q0 fill:#ffccc7,stroke:#cf1322
    style C0 fill:#ffccc7,stroke:#cf1322
    style O0 fill:#ffccc7,stroke:#cf1322
```

```mermaid
flowchart LR
    subgraph NEW["After: quantized columns overwrite W in place"]
        direction TB
        M1["module weight FP16"] --> W1["safe_move_to dtype FP32"]
        W1 --> Q1["quantized columns replace processed W columns"]
        W1 --> E1["reused rows x block error scratch"]
        W1 --> L1["reused rows x block loss scratch"]
        Q1 --> P1["chunked in-place un-permute"]
        P1 --> R1["narrow replay copy"]
    end
    style Q1 fill:#d9f7be,stroke:#237804
    style P1 fill:#d9f7be,stroke:#237804
```

| Tensor | Before | After |
| --- | --- | --- |
| Working weight `W` | FP32 clone | FP32 clone, unchanged lifetime |
| Quantized output `Q` | Separate FP32 `zeros_like(W)` through the block pass | Processed columns overwrite `W` in place |
| Per-block work `W1` | Full rows x block clone every block | View of `W` on GPU; one contiguous CPU cache copy |
| Per-block errors `Err1` | `empty_like(W1)` every block | One reused rows x min(blocksize, columns) scratch |
| Loss scratch | One rows x block scratch | Unchanged size, released before finalization |
| `desc_act` / `act_group_aware` output | Full `Q[:, perm]` gather copy | Chunked in-place permutation through bounded scratch |
| Module clone | Module-dtype clone, then FP32 cast | One transfer/cast directly to FP32 |
| Fused CUDA `work` / `quantized` | Separate tensors | Alias supported; trailing work store suppressed |

Measured on an NVIDIA RTX 4090 (`CUDA_VISIBLE_DEVICES=3`, CUDA 13.0, Torch
2.16.0.dev20261102) with FP16 weights, 4-bit group 128, synchronized repeated
`quantize(blocksize=128)` calls. Peak values are the median of
`max_memory_allocated - baseline` over five fresh tasks; latency is the median
wall time. The host was shared with other workers, but device 3 was idle and
every arm was repeated on the same commit pair.

| Case (14336 x 4096 unless noted) | Before peak | After peak | Peak change | Before median | After median | Latency change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fused, natural order, `mse=0` | 480.74 MiB | **352.02 MiB** | -128.72 MiB (-26.8%) | 50.6 ms | 49.4 ms | -2.4% |
| Fused, `desc_act`, `mse=0` | 480.80 MiB | **352.08 MiB** | -128.72 MiB (-26.8%) | 52.5 ms | 51.5 ms | -1.9% |
| Fused, natural order, default MSE | 747.96 MiB | **516.96 MiB** | -231.00 MiB (-30.9%) | 475.6 ms | 474.5 ms | -0.2% |
| Eager, natural order, `mse=0` | 486.67 MiB | **352.02 MiB** | -134.65 MiB (-27.7%) | 343.9 ms | 327.4 ms | -4.8% |
| 8192 x 2048, fused, `mse=0` | 149.19 MiB | **96.01 MiB** | -53.18 MiB (-35.6%) | 19.4 ms | 17.5 ms | -9.8% |
| 4096 x 4096, fused, `mse=0` | 192.02 MiB | 192.02 MiB | 0 | 29.8 ms | 31.3 ms | +5.0% |

The square `4096 x 4096` case was unchanged by the block-scratch change
because its peak was set by the FP32 Hessian inverse, not the block scratch;
the Hessian solve change below lowers it to 128.10 MiB. The small timing
difference is within the observed host noise. For the wide output projection, the quantized
output checksum, scale sum, zero sum and reported loss were bitwise identical
between the two commits in every row. The measured quantized outputs were
unchanged on `8192 x 2048` as well.

On CPU (AMD Eng Sample 100-000001458-01, 8 Torch threads), a 2048 x 1024 FP16
layer, 4-bit group 128, `mse=0`, median of eight fresh-process runs:
RSS delta fell from 45.52 MiB to 34.82 MiB (-10.70 MiB, -23.5%), while median
latency stayed 0.2073 s versus 0.2078 s (+0.2%, within run-to-run noise). The
CPU memory probe samples process RSS every 2 ms around one quantization call.

```bash
# GPU peak + latency, repeated on the base commit and this branch:
CUDA_VISIBLE_DEVICES=3 PYTHONPATH=<tree> /opt/venvs/cu130t/bin/python \
  /tmp/bench_gptq_quant.py --device cuda:0 --rows 14336 --cols 4096 \
  --dtype float16 --fused --repeat 5 --ordering none --mse 0

# CPU RSS delta + latency:
PYTHONPATH=<tree> /opt/venvs/cu130t/bin/python \
  /tmp/bench_cpu_gptq.py --rows 2048 --cols 1024 --threads 8
```

The regression tests are
[tests/test_gptq_inplace_block_memory.py](../tests/test_gptq_inplace_block_memory.py).
They pin the absence of a full W-shaped `zeros_like` allocation across
FP32/FP16/BF16 dtypes, odd/ragged and full-block shapes, 2/4/8-bit grids,
static groups and all three column orderings; FP64-oracle parity for the
in-place arithmetic; a CUDA peak budget for FP16/BF16/FP32 and fused/eager
paths; and the fused kernel's aliased output contract. On unmodified base
`9af52cb0e`, 34 of 46 new tests fail at their intended assertions: the 15
allocation-contract cases see the W-shaped zero-fill, the 18 peak cases exceed
the 1.8x budget (for example 149.17 MiB against 115.20 MiB), and the aliased
kernel case sees the trailing work store overwrite the quantized column.

Limitations: the CPU eager block still uses one rows x block contiguous copy
for cache locality; the fused kernel alias is validated on SM89 (RTX 4090) and
not on ROCm or other architectures. GPTAQ and FOEM use the bounded block
scratch described in the next section. The peak budget test covers CUDA only.

## GPTQ fallback and embedding quantization scratch

Two GPTQ-family entry points bypass the block pass but still narrowed and
reported an FP32 working plane.  `_fallback_quantize` cloned the module weight
into FP32 `W`, allocated a separate FP32 `Q = empty_like(W)`, and then reduced
`(Q - weight).abs().mean()` over the full plane.  The quantized columns can
overwrite the owned clone, and the diagnostic mean-abs reduction streams
bounded row chunks on device with one final host read.

`_quantize_embedding` cloned the token table into an FP32 `(dim, vocab)` plane,
allocated a second FP32 output, copied the full plane for `desc_act` and
`act_group_aware`, gathered a second full un-permutation, and materialized full
difference and square planes for `column_error`.  The working clone now
receives quantized columns in place, both permutations run through
`_permutation_scratch`, and the column error accumulates in bounded row chunks
after the in-place un-permutation.  The embedding pass still keeps one full
FP32 working plane for the narrowed replay copy; the extra output, permutation,
difference and square planes are gone.

```mermaid
flowchart LR
    subgraph OLD["Before: two FP32 planes plus full diagnostics"]
        direction TB
        W0["module weight FP16"] --> C0["clone_module FP32 W"]
        C0 --> Q0["empty_like Q FP32"]
        W0 --> P0["full permuted copy"]
        Q0 --> P1["full inverse-permuted copy"]
        P0 --> D0["full difference and square planes"]
        P1 --> D0
        D0 --> E0["column_error"]
    end
    style C0 fill:#ffccc7,stroke:#cf1322
    style Q0 fill:#ffccc7,stroke:#cf1322
    style P0 fill:#ffccc7,stroke:#cf1322
    style P1 fill:#ffccc7,stroke:#cf1322
    style D0 fill:#ffccc7,stroke:#cf1322
```

```mermaid
flowchart LR
    subgraph NEW["After: one working plane and bounded scratch"]
        direction TB
        W1["module weight FP16"] --> WK["clone_module FP32"]
        WK --> Q1["quantized columns overwrite W"]
        Q1 --> P2["bounded permutation scratch"]
        P2 --> E1["bounded row-chunk column error"]
        Q1 --> R1["narrowed replay copy"]
        E1 --> L1["reported loss"]
    end
    style Q1 fill:#d9f7be,stroke:#237804
    style P2 fill:#d9f7be,stroke:#237804
    style E1 fill:#d9f7be,stroke:#237804
```

| Plane | Before | After | Lifetime |
| --- | --- | --- | --- |
| Fallback working `W` | FP32 clone | FP32 clone | Fallback call only |
| Fallback output `Q` | Separate FP32 `empty_like(W)` | Processed columns overwrite the owned clone | Fallback call only |
| Fallback diagnostic | Full `(Q - weight)` and `abs` planes | At most 4M-element row chunk; one final host read | Diagnostic call only |
| Embedding working plane | FP32 clone plus separate FP32 output | One FP32 working clone | Embedding call only |
| Embedding permutation | Full `weight[:, perm]` and inverse copies | Bounded `_permutation_scratch` reuse | Each permutation only |
| Embedding column error | Full difference and square planes | At most 4M-element row chunk | Error reduction only |

Measured on an NVIDIA GeForce RTX 4090 (`CUDA_VISIBLE_DEVICES=0`, CUDA 13.2,
Torch 2.15.0+cu132) on a shared host whose load average was 195-600 during the
runs; device 0 was otherwise idle.  Peaks are the maximum
`max_memory_allocated - baseline` over five fresh calls and were identical
across two interleaved rounds; latency is the median synchronized wall time per
round, shown as a range where the shared host moved it.  All payload digests
matched the base tree bit for bit.

| Case (FP16, 4-bit, group 128) | Before peak | After peak | Peak change | Before median | After median |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fallback 14336 x 4096, CUDA | 574.34 MiB | **339.95 MiB** | -234.39 MiB (-40.8%) | 14.31-16.18 ms | 14.14-15.87 ms |
| Embedding 32000 x 4096, `desc_act`, CUDA | 2016.42 MiB | **1000.00 MiB** | -1016.42 MiB (-50.4%) | 94.78-133.02 ms | 116.32-129.95 ms |
| Fallback 4096 x 2048, CPU RSS | 124.21 MiB | **66.12 MiB** | -58.09 MiB (-46.8%) | 36.09 ms | 25.17 ms |
| Embedding 4096 x 2048, `desc_act`, CPU RSS | 138.66 MiB | **98.45 MiB** | -40.21 MiB (-29.0%) | 82.79 ms | 82.72 ms |

The latency ranges reflect shared-host load rather than a systematic change, and
CPU RSS peaks are allocator-sensitive.  The payload digest matched in every run.
The bounded diagnostic reduction accumulates in FP32, so the reported
`fallback:` mean can differ in its last digits for FP16/BF16 modules while
quantized weights, scales, zero points and group indices stay bitwise
identical.  The embedding column error is reduced in bounded row chunks; in the
measured cases its reported loss also matched, and quantized payloads matched
bit for bit.

```bash
# Before/after peak and latency on the base and candidate trees:
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=<tree> /root/venv/bin/python \
  scripts/bench_legacy_quant_scratch.py --case fallback --device cuda
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=<tree> /root/venv/bin/python \
  scripts/bench_legacy_quant_scratch.py --case embed --device cuda
CUDA_VISIBLE_DEVICES="" PYTHONPATH=<tree> /root/venv/bin/python \
  scripts/bench_legacy_quant_scratch.py --case fallback --device cpu
```

The regression tests are
[tests/test_legacy_quant_memory.py](../tests/test_legacy_quant_memory.py).
They pin the absence of a full FP32 fallback/embedding output plane, the
bounded diagnostic subtraction, independent FP32-oracle parity for FP16, BF16
and FP32 embeddings and all five fallback strategies, and CUDA peak budgets.
On unmodified base `d80f3ba6c`, the allocation and bounded-reduction cases fail
at their intended assertions (the full planes are observed, and the CUDA peaks
are 328.20 MiB against the 204.80 MiB fallback budget and 290.25 MiB against
the 140.80 MiB embedding budget).

## GPTQ Hessian solve and finalization scratch

`recover_damped_hessian_factor` solves the GPTQ Hessian in three stages:
`cholesky_ex` produces a lower factor, `cholesky_inverse` produces the inverse,
and `cholesky_upper` returns the upper factor of that inverse.  The Torch
Cholesky factor is column-major.  The native `cholesky_inverse` kernel could
reuse its output buffer only for row-major lower factors, so a column-major
factor kept a separate `n × n` inverse workspace.  The following
`cholesky_upper` call also allocated a fresh `n × n` factor in Torch.  At order
4096 FP32, the two extra matrices held the Hessian solve at 128 MiB of
transient scratch above the input.

Three changes remove those extra planes:

- `cholesky_inverse.cu` moves a column-major lower factor into row-major
  storage in place (`cutlass_transpose_lower_inplace`), then reuses the factor
  buffer as the inverse workspace.  The result is bitwise equal to the
  separate-workspace path.
- `cholesky_upper` runs in place through `out=factor` when Torch owns the
  path.  For a row-major symmetric inverse written by the native kernel, the
  transpose view has the same values and column-major strides, which keeps the
  Torch upper factorization from allocating a full matrix-sized temporary.
  Native upper Cholesky orders (up to 2048) keep their fresh output.
- `materialize_global_hessian` reuses the single on-device FP32 partial as the
  normalized Hessian (`mul_(2 / total_samples)`) instead of allocating a
  separate zero matrix while the partial stays live.  Other devices, dtypes
  and multi-device reductions keep the staging path.

The column permutation path was also tightened.  `_PERMUTE_CHUNK_VALUES`
dropped from 8M to 2M elements, bounding both the symmetric Hessian gather
and the weight gather to 8 MiB of FP32 scratch instead of 32 MiB.  In
`desc_act` and `act_group_aware` orderings, the natural-order Hessian is now
released (`self.H = H_permuted`) before the weight-permutation scratch is
allocated; previously both the old and permuted Hessians were live while the
weight scratch was allocated.  A failure allocating that weight scratch still
falls back to CPU with the already-permuted Hessian and weight.

```mermaid
flowchart LR
    subgraph OLD["Before: extra matrices through solve and finalization"]
        direction TB
        H0["resident H"] --> C0["cholesky_ex"]
        C0 --> L0["column-major factor"]
        L0 --> W0["native inverse workspace<br/>n x n"]
        W0 --> I0["inverse buffer"]
        I0 --> U0["Torch upper factor<br/>n x n"]
        P0["device partial"] --> Z0["zero accumulator<br/>n x n"]
        Z0 --> R0["normalized H"]
        H1["natural-order H"] --> HP0["permuted H<br/>plus 32 MiB gather scratch"]
        HP0 --> W1["32 MiB weight scratch<br/>while old H is still live"]
    end
    style W0 fill:#ffccc7,stroke:#cf1322
    style U0 fill:#ffccc7,stroke:#cf1322
    style Z0 fill:#ffccc7,stroke:#cf1322
    style W1 fill:#ffccc7,stroke:#cf1322
```

```mermaid
flowchart LR
    subgraph NEW["After: each solve stage reuses one matrix"]
        direction TB
        H1["resident H"] --> C1["cholesky_ex"]
        C1 --> L1["column-major factor"]
        L1 --> T1["cutlass_transpose_lower_inplace<br/>move lower triangle in place"]
        T1 --> I1["native inverse reuses factor buffer"]
        I1 --> U1["Torch upper Cholesky in place"]
        P1["device partial"] --> R1["mul_(2 / total_samples)<br/>becomes the Hessian"]
        H2["natural-order H"] --> HP1["permuted H plus 8 MiB gather scratch"]
        HP1 --> REL["self.H = H_permuted<br/>release old H"]
        REL --> W2["8 MiB weight scratch"]
    end
    style T1 fill:#d9f7be,stroke:#237804
    style I1 fill:#d9f7be,stroke:#237804
    style U1 fill:#d9f7be,stroke:#237804
    style R1 fill:#d9f7be,stroke:#237804
    style W2 fill:#d9f7be,stroke:#237804
```

| Scratch | Before | After |
| --- | --- | --- |
| Native Cholesky inverse, column-major aliased factor | `n × n` inverse workspace beside the factor | Lower triangle moved in place; factor buffer reused |
| Torch upper Cholesky of the inverse | Fresh `n × n` output | In-place `out=factor`; row-major native output uses its symmetric transpose view |
| Single-device FP32 partial finalization | Zero `n × n` accumulator plus live partial | First ordered partial normalized in place |
| Hessian / weight permutation scratch | 8M elements (32 MiB FP32) | 2M elements (8 MiB FP32) |
| `desc_act` / `act_group_aware` order | Natural-order H live during weight scratch | Natural-order H released before weight scratch |

Measured on an idle RTX 4090 (GPU 3, SM89, CUDA 13.2, Torch
2.15.0+cu132, shared host) with `PYTHONPATH` pointed at the base `086b219a6`
tree and the candidate tree.  Peaks are synchronized
`max_memory_allocated - baseline` deltas around one call after a warmup;
latencies are medians of three warmed runs (solve: seven).  Quantized
payload hashes and the reported loss were bitwise identical in every row.

| Case | Before peak (MiB) | After peak (MiB) | Saved (MiB) | Before median (ms) | After median (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `recover_damped_hessian_factor`, 4096 × 4096 FP32 | 128.02 | **64.08** | 64.0 | 8.15 | 8.14 |
| GPTQ quantize 4096 × 4096, natural order | 192.04 | **128.10** | 64.0 | 24.69 | 23.05 |
| GPTQ quantize 4096 × 4096, `desc_act` | 192.10 | **136.05** | 56.0 | 24.53 | 24.21 |
| GPTQ quantize 4096 × 4096, `act_group_aware` | 192.12 | **136.10** | 56.0 | 24.30 | 23.71 |
| GPTQ quantize 11008 × 4096, natural order | 300.04 | **236.10** | 64.0 | 39.63 | 39.29 |
| GPTQ quantize 11008 × 4096, `desc_act` | 300.10 | **244.05** | 56.0 | 41.39 | 40.41 |
| GPTQ quantize 11008 × 4096, `act_group_aware` | 300.12 | **244.10** | 56.0 | 41.51 | 41.20 |

At 4096 × 4096 the natural-order peak still includes the 64 MiB working FP32
weight clone; the saved 64 MiB is Hessian solve scratch.  The ordering modes
retain the 8 MiB gather scratch, so their saving is 56 MiB.  The permutation
budget cut alone measures 1.03-1.34 ms for a 11008 × 4096 FP32 weight at 2M
versus 1.03-1.33 ms at 8M, and 0.25 ms versus 0.28 ms for a 4096 × 4096
Hessian gather, so the memory reduction stays inside shared-host noise.  The
inference path is untouched: `scripts/bench_torch_helpers_scratch.py` reports
identical live and CUDA peaks for one-row decode and 2048-row prefill
(`8.093 / 10.438 MiB` and `72.031 / 75.407 MiB`), with median times of
4.353 vs 4.804 ms and 5.423 vs 5.429 ms (minimum 4.334 vs 4.368 ms and
5.351 vs 5.423 ms) on the shared host.

Regression coverage is in
[tests/test_gpu_cholesky_inverse.py](../tests/test_gpu_cholesky_inverse.py)
(`test_column_major_alias_uses_no_inverse_workspace`),
[tests/test_gptq_hessian_memory.py](../tests/test_gptq_hessian_memory.py)
(`test_hessian_solve_keeps_only_one_factor_buffer`,
`test_single_device_partial_becomes_hessian_without_copy`,
`test_weight_permutation_scratch_runs_after_natural_hessian_release`), and
[tests/test_gptq_cuda.py](../tests/test_gptq_cuda.py)
(`test_weight_scratch_oom_falls_back_after_hessian_permutation`).  On the
unmodified base tree, six parameterized cases of the first four new test
functions fail at their memory or lifetime assertions: the column-major alias
retains 16/64 MiB, the 4096 solve retains 128.02 MiB, the partial finalization
allocates a second 16 MiB matrix, and the natural-order Hessian is still live
when the weight scratch is allocated.

Limitations: the native inverse is selected for aligned orders up to 8192, so
larger Hessians keep the Torch inverse path and its workspace.  At order 2048
the native upper Cholesky still returns a fresh output matrix, leaving the
peak at two matrices there; the in-place Torch upper path applies to orders
above the native upper band.  The column-major alias and its transpose kernel
were measured on NVIDIA SM89; ROCm shares the source but was not timed here.
No inference kernel or `gptq_cuda.py` scratch changed.

## Looper native-capture handoff scratch

`NativeProcessor` records the first decoder-layer activations for GPTAQ, FOEM
and the other native-correction solvers.  When the following `GPTQProcessor`
reuses that capture, `ModuleLooper` must give each processor its own cache
containers: both passes replace per-batch list slots and add replay kwargs to
their own dictionaries, so sharing those containers would let one stream move
the other stream's frontier (#5831).  The captured tensors themselves are
read-only during replay.

The previous handoff called `copy.deepcopy` on the whole `InputCache`.  That
copied every hidden state, attention mask, position id and nested replay kwarg,
so the native capture and its GPTQ replay copy existed side by side until the
native processor advanced to the next layer.  On a Llama-3-8B calibration
window, eight `[1, 2048, 4096]` FP16 batches and their `[1, 1, 2048, 2048]`
attention masks are 160.14 MiB; the handoff added a second 160.14 MiB copy.

```mermaid
flowchart LR
    subgraph OLD["Before: deep copy duplicates every capture tensor"]
        direction TB
        C0["NativeProcessor capture<br/>hidden states, masks, positions"]
        C0 --> D0["copy.deepcopy(InputCache)"]
        D0 --> N0["native cache<br/>160.14 MiB"]
        D0 --> G0["GPTQ cache<br/>160.14 MiB"]
        N0 -.-> L0["both resident until native<br/>advances to next layer"]
        G0 -.-> L0
    end
    style N0 fill:#ffccc7,stroke:#cf1322
    style G0 fill:#ffccc7,stroke:#cf1322
    style L0 fill:#ffccc7,stroke:#cf1322
```

```mermaid
flowchart LR
    subgraph NEW["After: independent containers, one tensor storage"]
        direction TB
        C1["NativeProcessor capture"] --> S1["InputCache.copy_for_consumer()"]
        S1 --> K1["clone lists and dicts<br/>clone mask entries"]
        K1 --> T1["detach tensor leaves<br/>same storage, new object"]
        T1 --> N1["native cache<br/>own containers"]
        T1 --> G1["GPTQ cache<br/>own containers"]
        N1 --> R1["native advances to next layer<br/>drops its list references"]
        G1 --> R2["shared storage stays resident<br/>only for GPTQ replay"]
    end
    style K1 fill:#d9f7be,stroke:#237804
    style T1 fill:#d9f7be,stroke:#237804
    style R2 fill:#d9f7be,stroke:#237804
```

`InputCache.copy_for_consumer` clones lists, dictionaries, tuples,
`CapturedAttnMasks` entries and nested branch caches recursively while
`_alias_capture_storage` returns `tensor.detach()` for every tensor leaf.  The
alias is a distinct Python tensor object, so the existing private-container
contract holds, but its `untyped_storage()` is the source storage.  A memo keeps
repeated references (for example `src_inputs` pointing at the same hidden-state
objects) aliased inside the new cache.  Disk-backed sequences stay immutable
and are reused directly; non-tensor leaves keep `copy.deepcopy` semantics.  A
caller-supplied tensor that actually requires gradients falls back to a real
clone so autograd metadata is never shared.

| Cache element | Before | After | Lifetime |
| --- | --- | --- | --- |
| Hidden-state tensors | Full clone per batch | Distinct tensor object sharing storage | Until last consumer drops it |
| Attention masks and keep masks | Full clone of `CapturedAttnMasks` entries | Independent entry list and tensor objects aliasing storage | Until native advances or replay finishes |
| Position ids and nested kwargs | Deep-copied tensors | Cloned dict/list containers, aliased tensor leaves | Per replay stream |
| `src_inputs` and branch caches | Deep-copied | Recursive container clone; source aliases preserved by memo | Per replay stream |
| Disk-backed layer outputs | Reused immutable sequence | Reused immutable sequence | Owned by spill storage |

The regression tests are
[tests/test_looper_capture_storage_share.py](../tests/test_looper_capture_storage_share.py)
and the new handoff assertion in
[tests/test_gptaq_foem_first_capture_5831.py](../tests/test_gptaq_foem_first_capture_5831.py).
The first pins storage aliasing, container independence, repeated-reference
preservation, bitwise tensor parity across FP16/BF16/FP32 on CPU and CUDA, and
the single-copy storage budget.  The second drives the real tiny-model GPTAQ
path and asserts that the native and GPTQ caches hold different tensor objects
with identical storage pointers.  On the unmodified base, the new handoff test
fails at its storage-pointer assertion; the existing
`test_reused_capture_matches_double_capture` continues to compare the quantized
state dictionary bit for bit against a double-capture control.

Measured with
[scripts/bench_looper_capture_copy.py](../scripts/bench_looper_capture_copy.py)
on an NVIDIA GeForce RTX 4090 (`CUDA_VISIBLE_DEVICES=1`, CUDA 13.2, Torch
2.15.0+cu132).  The host was shared: load average was about 30-37 and GPU 1 was
idle at 1 MiB used and 0% utilization when the CUDA run started.  CUDA peaks are
`max_memory_allocated - baseline` deltas over five synchronized calls after one
warmup; CPU peaks are sampled RSS deltas after `malloc_trim`.  Latencies are
median synchronized wall times with observed min-max ranges.

| Case (FP16) | Source | Before peak | After peak | Peak change | Before median | After median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CUDA, `[1, 2048, 4096]`, 8 batches | 160.14 MiB | 160.14 MiB | **0.00 MiB** | -160.14 MiB (-100%) | 1.85 ms (0.89-1.98) | **0.12 ms (0.11-0.14)** |
| CPU, `[1, 512, 2048]`, 4 batches | 9.02 MiB | 9.03 MiB | **0.01 MiB** | -9.02 MiB (-99.9%) | 3.92 ms (3.31-43.01) | **0.16 ms (0.14-0.19)** |

The CPU latency range includes a shared-host scheduling outlier; a separate
run observed the same `0.14-0.18 ms` candidate range and a wider baseline
range.  The extra unique tensor storage column in the benchmark reports
`160.14 MiB -> 0.00 MiB` and `9.02 MiB -> 0.00 MiB`; it is the allocator-free
confirmation that no new tensor storage is created.

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. /root/venv/bin/python \
  scripts/bench_looper_capture_copy.py --device cuda \
  --seq 2048 --hidden 4096 --batches 8 --mode both
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. /root/venv/bin/python \
  scripts/bench_looper_capture_copy.py --device cpu \
  --seq 512 --hidden 2048 --batches 4 --mode both
```

## Looper capture all-kept scratch

Calibration hooks filter padded positions with the `[B, S]` keep mask before
capturing an activation.  Even when every position was kept, the generic masked
hook, GPTQ's per-sample capture, NativeProcessor's per-sample split and AWQ's
host staging all ran a boolean gather (`x[keep_mask]`) and materialized a full
copy.  For a `[1, 2048, 4096]` FP16 activation that is 16 MiB per captured
module, and for a routed `[8192, 4096]` expert input the AWQ padding check
`(feature != 0).any(dim=-1)` also materialized a full 32 MiB boolean plane.
`LoopProcessor.calibration_rows` similarly gathered a flattened `[B*S, H]`
grid even when every row was kept.

`bind_processor_masks` now computes one `mask.sum(dim=1).tolist()` row-count
reduction per batch and publishes `sample_has_tokens`, `sample_all_kept` and
`all_kept`.  The masked hook passes `all_kept` to `apply_keep_mask_bt`, which
returns a reshaped view instead of a gather.  GPTQ uses per-sample slice views
for fully kept samples and gathers only padded samples; its embedding capture
and `calibration_rows` also reuse the input view.  NativeProcessor copies a
fully kept sample directly to the consumer device while still owning storage,
and AWQ's host capture clones only a CPU all-kept view so cached captures never
pin a live activation.  Routed padding scans reduce directly with
`torch.any(feature, dim=-1)`.

```mermaid
flowchart LR
    subgraph OLD["Before: every fully kept capture gathered a full copy"]
        direction TB
        M0["bind_processor_masks(mask)"] --> F0["mask.any(dim=1)<br/>sample_has_tokens only"]
        F0 --> H0["masked hook / GPTQ capture /<br/>AWQ host / Native split"]
        H0 --> G0["x[keep_mask] or sample[mask]"]
        G0 --> C0["full [N_kept, H] scratch copy<br/>16-32 MiB per capture"]
        R0["routed-expert feature"] --> N0["(feature != 0).any(dim=-1)"]
        N0 --> B0["full boolean plane<br/>32 MiB for [8192, 4096]"]
        B0 --> K0["feature[keep_rows].contiguous()"]
    end
    style C0 fill:#ffccc7,stroke:#cf1322
    style B0 fill:#ffccc7,stroke:#cf1322
```

```mermaid
flowchart LR
    subgraph NEW["After: one count reduction publishes keep flags"]
        direction TB
        M1["bind_processor_masks(mask)"] --> F1["mask.sum(dim=1).tolist()<br/>sample_has_tokens / sample_all_kept / all_kept"]
        F1 --> Q1{"all kept?"}
        Q1 -- "yes" --> V1["reshape or slice view<br/>zero scratch"]
        Q1 -- "no" --> G1["boolean gather only padded samples"]
        F1 --> R1{"routed padding present?"}
        R1 -- "yes" --> A1["torch.any(feature, dim=-1)<br/>direct row reduction"]
        R1 -- "no" --> Z1["return feature unchanged"]
        A1 --> K1["compact kept rows"]
        V1 --> O1["owned capture copy where a task<br/>stores the tensor: AWQ CPU clone,<br/>Native target-device copy"]
    end
    style V1 fill:#d9f7be,stroke:#237804
    style A1 fill:#d9f7be,stroke:#237804
    style O1 fill:#d9f7be,stroke:#237804
```

The forward dtype contract is unchanged: views and direct copies preserve the
activation dtype, and only padded rows still allocate a compact gather.  The
NativeProcessor and AWQ host paths keep owned storage for tensors retained in
tasks; the all-kept view is never cached as a live-activation alias.

Measured with
[scripts/bench_looper_capture_scratch.py](../scripts/bench_looper_capture_scratch.py)
on an NVIDIA GeForce RTX 4090 (SM89, `CUDA_VISIBLE_DEVICES=4`, CUDA 13.2,
Torch 2.15.0+cu132).  The host was shared: load average was 107 and GPU 4 was
idle at 1 MiB used and 0% utilization when the run started.  CUDA peaks are
`max_memory_allocated - baseline` deltas over five synchronized calls after one
warmup; latencies are median synchronized wall times with observed min-max
ranges.  Both arms ran interleaved in one process.

| Case (FP16, CUDA) | Shape / condition | Before peak | After peak | Peak change | Before median | After median |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Generic masked hook, all kept | `[1, 2048, 4096]` | 16.03 MiB | **0.00 MiB** | -16.03 MiB (-100%) | 0.612 ms (0.607-0.721) | **0.079 ms (0.058-0.083)** |
| GPTQ per-sample capture, all kept | `[1, 2048, 4096]` | 16.02 MiB | **0.00 MiB** | -16.02 MiB (-100%) | 0.681 ms (0.644-0.722) | **0.083 ms (0.079-0.132)** |
| AWQ host capture, all kept | `[1, 2048, 4096]` | 16.02 MiB | **0.00 MiB** | -16.02 MiB (-100%) | 2.031 ms (1.986-2.145) | **1.468 ms (1.457-1.505)** |
| AWQ routed padding scan, all kept | `[8192, 4096]` | 32.01 MiB | **0.01 MiB** | -32.00 MiB (-100%) | 0.764 ms (0.690-0.859) | **0.255 ms (0.224-0.299)** |
| AWQ routed padding scan, 6144 padded rows | `[8192, 4096]` | 32.01 MiB | **16.02 MiB** | -15.99 MiB (-50%) | 0.857 ms (0.787-0.902) | **0.354 ms (0.307-0.421)** |
| NativeProcessor per-sample split, all kept | `[1, 2048, 4096]` | 16.02 MiB | **0.02 MiB** | -16.00 MiB (-99.9%) | 1.624 ms (1.614-3.806) | **1.623 ms (1.562-1.659)** |

The NativeProcessor split is dominated by the device-to-host copy in both arms,
so its latency is unchanged while the intermediate GPU gather disappears.  The
AWQ routed-padding case keeps its compact 16.02 MiB output allocation for real
kept rows; only the full boolean plane and fully-kept staging copies are gone.
A separate run on the base tree (`e066986ab70fad4a6f0730b110b9a1086d48f7b6`)
with `--mode baseline` reproduced the same peaks within 0.01 MiB; its medians
were 0.634 ms (masked), 0.634 ms (GPTQ), 2.751 ms (AWQ host, range
1.995-7.934), 0.699 ms (AWQ routed), 0.862 ms (AWQ routed padded) and 1.568 ms
(Native), under the same shared-host load.

```bash
CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. /root/venv/bin/python \
  scripts/bench_looper_capture_scratch.py --device cuda --dtype float16 \
  --case all --batch 1 --seq 2048 --hidden 4096 --rows 8192 \
  --rounds 5 --warmup 1 --mode both
# base-tree cross-check: same command with --mode baseline
```

The regression tests are
[tests/test_looper_capture_scratch.py](../tests/test_looper_capture_scratch.py).
They pin the mask flags, all-kept views for `apply_keep_mask_bt`, the masked
hook wrapper, GPTQ per-sample/embedding/flattened/routed captures, AWQ
all-kept/masked/routed captures, owned AWQ CPU host storage, and
`calibration_rows`; mixed masks and the AWQ masked control also assert the
legacy filtering behavior.  On the base commit, 18 of the 21 cases fail; on the
candidate, all 21 pass.  The wider affected looper suite reports 145 passed and
2 skipped on GPU 4.  Only SM89 CUDA and CPU unit paths were exercised here;
ROCm, Blackwell and end-to-end quantization peak memory were not measured.

## RTN row-streamed quantization scratch

Plain RTN used to widen the whole module weight into an FP32 clone and
allocate a second full FP32 quantized plane before narrowing.  Rows are
independent, so `RTN.quantize` now streams row chunks on CPU and CUDA: one
bounded FP32 tile is widened, fitted and narrowed into the preallocated replay
output, then released before the next tile.  The streamed path is selected for
CPU/CUDA when MLX, GSQ and `SmoothRowCol(axis="col")` are inactive; MLX, GSQ,
column-smoothed and other device-family paths keep the legacy clone flow.

```mermaid
flowchart TD
    A["RTN.quantize"] --> B{"MLX, GSQ or column smoother?"}
    B -- "Yes" --> L["Legacy clone_module FP32 W"]
    L --> Q["empty_like FP32 Q"]
    Q --> N["Narrow full plane"]
    B -- "No, CPU or CUDA" --> R["Loop over bounded row chunks"]
    R --> T["Widen one FP32 tile"]
    T --> F["Fit and quantize into tile"]
    F --> C["Copy narrowed rows into output"]
    C --> D["Release tile before next chunk"]
    D --> R
    D --> E["Bounded mean-abs diagnostic"]
```

| Tensor | Before | After |
| --- | --- | --- |
| FP32 source copy | Full `rows x columns` clone | At most 16M elements (CUDA) or 1M (CPU) |
| FP32 quantized output | Second full `rows x columns` plane | Chunk is overwritten in place |
| Narrowed replay output | Full module-dtype plane | Full output, filled in bounded strips |
| Diagnostic mean-abs | Full difference and absolute planes | Bounded row chunks, one host read |

Measured on the same shared host and GPU lock as above.  Payload digests
matched for every run.

| Case (FP16, 4-bit, group 128) | Before peak | After peak | Peak change | Before median | After median |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTN 14336 x 4096, CUDA | 616.00 MiB | **246.25 MiB** | -369.75 MiB (-60.0%) | 9.64-10.25 ms | 8.02-16.86 ms |
| RTN 4096 x 2048, CPU RSS | 123.63 MiB | **59.68 MiB** | -63.95 MiB (-51.7%) | 44.76 ms | 30.43 ms (-32.0%) |

The CUDA latency moved between 8.02 ms and 16.86 ms across two interleaved
rounds on the shared host; the CPU run was faster because the streamed tile
avoids the legacy full-plane writes.  Across 35 CPU and 20 CUDA configurations
(2/4/8 bits, symmetric/asymmetric, group 32/128/-1, row and column smoothing,
MAD, percentile, outlier, softnorm, log and MSE shrink, Conv1d, Conv2d, GPT-2
Conv1D and tensor-parallel padding, plus the BF16 8-bit asymmetric packing
source), the quantized weight, scale, zero point, group index and pack source
were bitwise identical to the base tree.  The reported `rtn:` diagnostic is
reduced in bounded chunks: FP32 matches exactly, while FP16/BF16 can differ in
the last reported decimal.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=<tree> /root/venv/bin/python \
  scripts/bench_legacy_quant_scratch.py --case rtn --device cuda
PYTHONPATH=<tree> /root/venv/bin/python \
  scripts/bench_legacy_quant_scratch.py --case rtn --device cpu
```

The regression tests are
[tests/test_legacy_quant_memory.py](../tests/test_legacy_quant_memory.py):
independent FP32 oracle parity across FP16/BF16/FP32 and symmetric/asymmetric
grids, streamed-versus-legacy parity across smoothers, layouts and the BF16
packing source, absence of a full FP32 `empty_like`, and the CUDA peak budget.
On unmodified base `d80f3ba6c`, the allocation and CUDA peak cases fail at their
intended assertions (the CUDA peak is 352.00 MiB against the 256.00 MiB
budget); the benchmark script also shows the CPU RSS delta halving.

## SpQR solver and decode scratch

SpQR's quantizer and portable Torch decoder kept full-projection scratch planes
in both phases.  The solver computed column variance with one
`work.var(dim=0)` call, which on CUDA allocates a full-projection workspace
(128 MiB for a 2048 x 2048 FP32 matrix); it also kept int64 `q_codes`,
`s_codes` and `z_codes` beside an FP32 decoded copy and a source-dtype cast, and
packed with full-matrix int32 work and bit planes.  The decoder unpacked int64
code planes and expanded `scale`/`zero` back to `[rows, in_features]` before
the multiply.  Both phases now bound their scratch: column variance is reduced
in 128-column chunks, code buffers are one byte per code, the solver writes
directly into its source-dtype replay output, packing works in a bounded bit
chunk, unpacking gathers two adjacent bytes per column, and decoding applies
grouped `sub_`/`mul_` without expanded scale/zero planes.

```mermaid
flowchart LR
    subgraph OLDQ["Before: full-projection SpQR scratch"]
        W0["weight fp16"] --> W1["work fp32 copy"]
        W1 --> V0["work.var(dim=0)<br/>full workspace"]
        V0 --> T0["tau"]
        W1 --> C0["q_codes/s_codes/z_codes<br/>int64"]
        W1 --> D0["decoded_weight fp32"]
        D0 --> D1["decoded_cpu cast"]
        C0 --> P0["pack_codes<br/>full int32 work and planes"]
        P0 --> U0["unpack_codes<br/>int64 planes"]
        U0 --> E0["repeat_interleave<br/>expanded scale and zero"]
        E0 --> R0["decoded fp32 tile"]
        R0 --> G0["FP32 linear"]
        G0 --> O0["output"]
    end
    C0 -.->|"non-finite grid or FP16 outlier overflow"| X0["ValueError"]
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class X0 failure
```

```mermaid
flowchart LR
    subgraph NEWQ["After: bounded SpQR scratch"]
        W1["weight fp16"] --> W2["work fp32 copy"]
        W2 --> V1["_column_variance<br/>128-column chunks"]
        V1 --> T1["tau"]
        W2 --> C1["uint8 code buffers"]
        W2 --> D1["decoded_cpu source dtype<br/>written per column"]
        C1 --> P1["pack_codes<br/>bounded bit chunks"]
        D1 --> M1["chunked float64 MSE"]
        P1 --> U1["unpack_codes<br/>two-byte int16 gather"]
        U1 --> B1["grouped sub_/mul_<br/>no expanded planes"]
        B1 --> R1["decoded fp32 tile"]
        R1 --> G1["FP32 linear"]
        G1 --> O1["output"]
    end
    C1 -.->|"non-finite grid or FP16 outlier overflow"| X1["ValueError"]
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class X1 failure
```

| Mechanism | Before | After |
| --- | --- | --- |
| Solver column variance, 2048 x 2048 FP32 | One `work.var(dim=0)` call, up to 128 MiB internal workspace | `_column_variance` in 128-column chunks, at most 8 MiB |
| Solver code buffers | `int64` `q_codes`, `s_codes`, `z_codes` (32 MiB for 2048 x 2048 `q_codes`) | `uint8` code buffers (4 MiB) |
| Solver decoded output | FP32 `decoded_weight` plus a source-dtype cast copy | Direct write into the source-dtype `quantized_weight` |
| Bit packing | Full int32 work plus int64/int32 bit planes | 2 Mbit row chunks written into uint8 bit positions |
| Code unpacking | Full int64 result plus per-bit int64 planes | Two adjacent bytes combined in int16, uint8 decode result |
| Scale/zero expansion | `repeat_interleave` materializes `[rows, K]` copies | Grouped `sub_`/`mul_` broadcasts over `[rows, groups, group_size]` |
| Sparse outlier sort | Composite int64 `(row, col)` key and argsort | Stable argsort on row; column-major insertion preserves column order |
| Finite checks and MSE | Full-size bool and FP64 temporaries | Bounded row chunks with in-place difference and square |

Measured on an idle RTX 4090 (GPU index 1, SM89, torch 2.15.0+cu132, CUDA
13.2) on a shared host with
[`scripts/bench_spqr_scratch.py`](../scripts/bench_spqr_scratch.py) for the
codec and forward arms, and `--fit-only` against the same script on an
`origin/main` checkout for the solver arm.  Peak is
`torch.cuda.max_memory_allocated` above the resident input/packed buffers;
latency is the alternating `scripts/bench_ab.py` median
(`--rounds 6 --iters 10 --warmup 3 --warm-gpu-seconds 0.5`).  The measured
noise floor was 3.0% except the M=1 forward row at 14.8%.  All payloads and
outputs were bitwise equal across the arms except the reported MSE last digit
(chunked FP64 sum order).

| Case | Before peak | After peak | Before median | After median | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| `fit_spqr_weight` 2048 x 2048 FP16, simplified outliers | 154.51 MiB | 35.55 MiB | 358.81 ms | 348.11 ms | within host spread, -119.0 MiB |
| `pack_codes` 2048 x 2048 3-bit | 86.0 MiB | 7.5 MiB | 0.541 ms | 0.537 ms | 1.01x, within noise |
| `decode_spqr_rows` tile 512 x 2048 | 32.0 MiB | 11.4 MiB | 0.500 ms | 0.422 ms | 1.19x, -20.6 MiB |
| `SpQRLinear.forward` M=1 | 36.0 MiB | 12.1 MiB | 2.031 ms | 1.727 ms | 1.18x, -23.9 MiB |
| `SpQRLinear.forward` M=16 | 36.3 MiB | 12.4 MiB | 2.053 ms | 1.743 ms | 1.18x, -23.9 MiB |
| `SpQRLinear.forward` M=2048 | 72.0 MiB | 48.1 MiB | 2.130 ms | 1.834 ms | 1.16x, -23.9 MiB |

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=<tree> /root/venv/bin/python \
  -m scripts.bench_spqr_scratch --device cuda:0 \
  --rounds 6 --iters 10 --warmup 3 --warm-gpu-seconds 0.5
# Baseline fit arm, using the same script against the unmodified checkout:
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=<base>:<tree> /root/venv/bin/python \
  <tree>/scripts/bench_spqr_scratch.py --device cuda:0 --fit-only
```

The forward rows include a bias and the returned output tensor, so their peak
is higher than the decoder-only row.  The fit arm's peak includes the returned
payload and source-dtype replay weight.  `_column_variance` chunks independent
columns, which can shift the last FP32 variance bit and therefore a boundary
outlier decision; the quantized payloads, CSR tables and replay weights were
bitwise equal on the exercised fixtures.  The regression tests are
[`tests/test_spqr_scratch_memory.py`](../tests/test_spqr_scratch_memory.py):
independent bit packing and decode-reference parity across CPU and CUDA, and
CUDA peak bounds for the solver, decoder tile, small-M decode and large-M
prefill.  On the pre-change tree the solver, decoder and forward memory cases
fail at their intended assertions (43.5 MiB against 20 MiB, 32.0 MiB against
16 MiB, and 32.0 MiB against 16 MiB), and the packing test fails because the
new dtype option is absent.

## GPTAQ and FOEM quantization block scratch

GPTAQ and FOEM share GPTQ's per-column solver, but their native-correction
terms used to hold several full-projection buffers at once.  Both allocated a
separate ``rows x columns`` FP32 output ``Q`` beside the working ``W``; every
block cloned ``W1``, zero-filled ``Q1`` and ``Err1``, and allocated
``W1_pre``; FOEM's default ``beta`` also kept a second full FP32 raw-weight
copy.  The corrected trailing propagation then evaluated two or three full
``rows x remaining_columns`` products before subtracting them into ``W``.

```mermaid
flowchart TD
    subgraph OLD["Before: full-copy block pass"]
        W0["working W FP32"] --> Q0["Q = zeros_like(W)<br/>full rows x columns"]
        W0 --> W10["W1 = clone(block)<br/>rows x block"]
        W10 --> Q10["Q1 = zeros_like(W1)"]
        W10 --> E10["Err1 = zeros_like(W1)"]
        W10 --> P10["W1_pre = empty_like(W1)"]
        RAW0["FOEM beta != 0"] --> R0["W_raw = full FP32 clone"]
        E10 --> PROP0["Err1 @ Hinv - W1_pre @ P1<br/>two full trailing products"]
        PROP0 --> W0
        W0 --> PERM0["W[:, perm] and Q[:, invperm]<br/>full copy per ordering"]
    end
```

Both solvers now reuse bounded block scratch and write the quantized columns
back into the working weight once per block.  Propagation keeps one full
trailing product buffer plus one reusable product buffer, so it evaluates the
same rounded products and subtractions as the old expression while releasing
the third full-width temporary.  The uncorrected path keeps one product
buffer.  FOEM stores its raw plane in the module dtype when the source is
FP16 or BF16, so every live value round-trips exactly while the plane is half
the FP32 size.

```mermaid
flowchart TD
    subgraph NEW["After: bounded block scratch and in-place output"]
        W1["working W FP32"] --> WS["reused work_scratch<br/>rows x block"]
        WS --> QS["reused quant_scratch<br/>rows x block"]
        WS --> ES["reused errors_scratch"]
        WS --> PS["reused pre_scratch"]
        QS --> WB["processed columns copied back to W"]
        ES --> DELTA["delta = Err @ Hinv"]
        PS --> PROD["product = W1_pre @ P<br/>reused buffer"]
        DELTA --> ACC["delta -= product"]
        PROD --> ACC
        ACC --> W1["W -= delta"]
        RAW1["FOEM beta != 0"] --> R1["W_raw in module dtype<br/>FP16 or BF16"]
        W1 --> PERM1["bounded permutation scratch"]
    end
```

The CPU fallback contract is unchanged: an accelerator allocation failure
moves ``W``, ``H``, ``dXXT``, the ordering permutations and static groups to
the host before retrying the inverse.  Every state transition and permutation
is bit-identical to the previous full-buffer path; only the lifetime of the
scratch changes.

| Tensor or product | Before | After |
| --- | --- | --- |
| Quantized output `Q` | Full `rows x columns` FP32 `zeros_like(W)` | Processed columns overwrite `W` through one bounded `quant_scratch` block |
| Per-block work `W1` | New contiguous clone every block | One reused contiguous `rows x block` buffer |
| Per-block errors `Err1` | New `zeros_like(W1)` every block | One reused `rows x block` buffer |
| Correction pre-update `W1_pre` | New `empty_like(W1)` every block | One reused `rows x block` buffer when corrections exist |
| FOEM raw weight `W_raw` | Full `rows x columns` FP32 clone | Full plane in module FP16/BF16 dtype; FP32 only for FP32 or `module_copy` |
| Trailing propagation | Up to three simultaneous full trailing products | One reusable product buffer beside the delta buffer; one buffer when uncorrected |
| Pre/post column ordering | Full `W[:, perm]` or `Q[:, invperm]` copy | In-place chunked gather through bounded `_permutation_scratch` |

Measured on an NVIDIA RTX 4090 (`CUDA_VISIBLE_DEVICES=3`, CUDA 13.0, Torch
2.16.0.dev20261102) with FP16 weights, 4-bit group 128, `mse=0`, 10 fresh tasks
per arm and two warmups. Peak is `max_memory_allocated - baseline` after the
Hessian and native-delta inputs are resident; latency is the median
`quantize(blocksize=128)` wall time. The host was shared, and per-run samples
varied by up to 25%; the paired values below come from the same repeated run
set.

| Case | Before peak | After peak | Peak change | Before median | After median | Latency change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPTAQ, 14336 x 4096, natural order | 1134.44 MiB | **701.56 MiB** | -432.88 MiB (-38.2%) | 529.0 ms | 526.9 ms | -0.4% |
| FOEM, 14336 x 4096, natural order | 1365.44 MiB | **817.06 MiB** | -548.38 MiB (-40.2%) | 641.5 ms | 679.5 ms | +5.9% |
| GPTAQ, 14336 x 4096, `desc_act` | 1134.50 MiB | **701.63 MiB** | -432.87 MiB (-38.2%) | 539.7 ms | 546.4 ms | +1.2% |
| FOEM, 14336 x 4096, `desc_act` | 1365.50 MiB | **817.13 MiB** | -548.37 MiB (-40.2%) | 680.4 ms | 653.7 ms | -3.9% |
| GPTAQ, 4096 x 4096, natural order | 330.13 MiB | **264.12 MiB** | -66.01 MiB (-20.0%) | 508.6 ms | 527.0 ms | +3.6% |
| FOEM, 4096 x 4096, natural order | 394.13 MiB | **296.12 MiB** | -98.01 MiB (-24.9%) | 625.6 ms | 616.1 ms | -1.5% |

The latency deltas are within the observed shared-host noise; an alternating
same-host A/B on the 14336-wide cases showed no consistent regression. On CPU
(8 Torch threads, 2048 x 1024 FP16, three fresh processes), the RSS delta fell
from 65.28 to 50.26 MiB for GPTAQ and from 70.00 to 58.19 MiB for FOEM; median
latency was 190.9 vs 184.4 ms and 236.3 vs 234.0 ms.

```bash
# GPU peak and latency, repeated on base and this branch:
CUDA_VISIBLE_DEVICES=3 PYTHONPATH=<tree> /opt/venvs/cu130t/bin/python \
  /tmp/bench_gptaq_foem.py --kind gptaq --rows 14336 --cols 4096 \
  --dtype float16 --ordering none --warmup 2 --repeat 10
CUDA_VISIBLE_DEVICES=3 PYTHONPATH=<tree> /opt/venvs/cu130t/bin/python \
  /tmp/bench_gptaq_foem.py --kind foem --rows 4096 --cols 4096 \
  --dtype float16 --ordering none --warmup 2 --repeat 10

# CPU RSS delta and latency:
PYTHONPATH=<tree> /opt/venvs/cu130t/bin/python \
  /tmp/bench_cpu_gptaq.py --kind gptaq --rows 2048 --cols 1024 --threads 8
```

The regression tests are
[tests/test_gptaq_foem_block_memory.py](../tests/test_gptaq_foem_block_memory.py).
They pin the absence of a full W-shaped zero fill across FP32/FP16/BF16,
ragged/odd shapes, static/dynamic groups and all three column orderings; a
CUDA peak budget across the same dtype and ordering matrix; and a sequential
FP64 oracle for both GPTAQ and FOEM. On unmodified base `9b473d5e6`, 42 of the
44 new tests fail at their intended assertions: 30 allocation-contract cases
see the W-shaped `zeros_like`, and 12 peak cases exceed the per-dtype budget
(for example 84.13 MiB for GPTAQ and 102.13 MiB for FOEM against 72.00 MiB at
4.5x; FP32 FOEM is 102.09 MiB against 84.00 MiB at 5.25x); the two
FP64-oracle cases pass on both trees.

Limitations: a corrected propagation keeps two full
`rows x remaining_columns` buffers to preserve the original rounding order;
the uncorrected path keeps one. FP32 FOEM modules keep a full FP32 raw-weight
plane, while FP16/BF16 modules halve it. The Hessian and `dXXT` ordering gather
still allocates one replacement matrix, and the Hessian inverse workspace is
unchanged. The peak and latency measurements cover SM 8.9 (RTX 4090) only;
ROCm and other GPU families were not timed.

### ResComp original-weight snapshot

ResComp snapshots the pre-quantization working weight `W0` for its
compensation-aware residual.  The snapshot was always an FP32 clone, even for
an FP16/BF16 module whose source values already fit the module dtype.  It is
now stored in the module dtype: dead columns are zeroed before the snapshot
and the remaining values are exactly the widened module weights, so promotion
at the per-column use site reproduces the FP32 arithmetic bit for bit while
halving the resident snapshot plane.

```mermaid
flowchart LR
    subgraph OLD["Before"]
        A["FP32 working clone W"] --> B["W0 = W.clone() FP32"]
    end
    subgraph NEW["After"]
        C["FP32 working clone W"] --> D{"module dtype FP32?"}
        D -- "Yes" --> E["clone FP32"]
        D -- "No" --> F["copy in FP16/BF16"]
        F --> G["promote at use site"]
    end
```

| Item | Before | After |
| --- | --- | --- |
| FP16/BF16 module snapshot | Full FP32 clone | Full module-dtype copy |
| Snapshot values | FP32 | Exact module values, promoted at use |
| Arithmetic at use site | FP32 | FP32 (unchanged) |
| FP32 module snapshot | FP32 clone | FP32 clone (unchanged) |

Measured on the same shared host and GPU lock.  The payload digest (quantized
weight, scale, zero point and group index) matched bit for bit.

| Case (FP16) | Before peak | After peak | Peak change | Before median | After median |
| --- | ---: | ---: | ---: | ---: | ---: |
| Snapshot 14336 x 4096, CUDA | 224.00 MiB | **112.00 MiB** | -112.00 MiB (-50.0%) | 0.51-0.56 ms | 0.38 ms |
| Snapshot 4096 x 2048, CPU RSS | 32.42 MiB | **16.04 MiB** | -16.38 MiB (-50.5%) | 4.00 ms | 1.54 ms (-61.5%) |
| Full ResComp 14336 x 4096, CUDA | 1124.58 MiB | **1012.58 MiB** | -112.00 MiB (-10.0%) | 820.58-931.97 ms | 824.88-922.23 ms |
| Full ResComp 2048 x 1024, CPU RSS | 83.33 MiB | **78.59 MiB** | -4.74 MiB (-5.7%) | 319.77 ms | 412.38 ms |

The full-solver latency was noisy on the shared host; the CUDA ranges overlap
and the CPU delta is within observed load variance.  The snapshot copy itself
halves its bytes.
The parity regression runs the fixed-grid solver with an FP32 snapshot and the
module-dtype snapshot and asserts bitwise equality of the replay weight, scale,
zero point, group index and reported loss for FP16 and BF16 modules.

## GSQ staged-training and fused-relaxation scratch

Staged GSQ trains a decoder block by replaying captured microbatches through
the attention and MLP stages. The fused scalar relaxation is the autograd
function behind those training steps. Two transient buffers dominated the
peak: `_GSQCudaRelaxation.backward` materialized a full `[rows, columns]` FP32
`scale_terms` plane before the group-scale reduction, and
`LazyLlamaStageBatches.__getitem__` collated every microbatch of an optimizer
batch at once and kept their padded hidden states, attention masks, positions
and rotary embeddings resident until the batch finished training.

### Fused relaxation scale reduction

```mermaid
flowchart LR
    subgraph OLD["Before: full scale_terms plane"]
        B0["cutlass_gsq_backward<br/>one thread per element"] --> S0["scale_terms[rows, columns]<br/>FP32"]
        S0 --> R0["cutlass_gsq_scale_reduce<br/>reads scale_terms"]
        R0 --> G0["grad_scales[rows, groups]"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: direct group reduction"]
        B1["cutlass_gsq_backward<br/>writes grad_logits only"] --> L1["grad_logits"]
        G1["grad_output + expected"] --> R1["cutlass_gsq_scale_reduce<br/>computes grad_output * expected in warp order"]
        R1 --> G2["grad_scales[rows, groups]"]
    end
```

`cutlass_gsq_scale_reduce` now reads `grad_output` and `expected` directly
instead of a materialized `terms` buffer. The FP32 product and warp-order
reduction are the same operations the old backward kernel and reduce kernel
performed, so `grad_scales` is bitwise unchanged; the full
`[rows, columns]` FP32 plane (`4 * rows * columns` bytes) is no longer
allocated. The saved FP32 probability and expected tensors remain because the
eager/fused precision contract and the existing autograd save contract require
them.

### Lazy staged microbatch materialization

```mermaid
flowchart TD
    A["LazyLlamaStageBatches[optimizer_batch]"] --> B["collate every microbatch"]
    B --> C["list of materialized microbatches<br/>hidden + kwargs + mask"]
    C --> D["train one microbatch"]
    C -. "all earlier and later microbatches stay live" .-> M["N microbatches resident"]
```

```mermaid
flowchart TD
    A2["LazyLlamaStageBatches[optimizer_batch]"] --> B2["list of _LazyLlamaMicrobatch proxies<br/>documents + count only"]
    B2 --> C2["train_stage_update consumes one proxy"]
    C2 --> D2["proxy iteration calls collate_llama_documents"]
    D2 --> E2["one materialized microbatch<br/>forward + backward"]
    E2 --> F2["release before the next microbatch"]
```

`_LazyLlamaMicrobatch` stores only the captured document references, device and
implicit-causal flag; iterating it materializes one padded microbatch. It
retains no tensor references after iteration, so a consumed microbatch is freed
before the next one is built. Boundary batches (partial trailing batch, single
document, empty document list) and the element-count weighting match eager
staging.

### Measured effect

Measured with synchronized repeated runs on GPU 4, NVIDIA GeForce RTX 4090
(SM 89), torch 2.15.0+cu132, BF16 logits and group size 64 unless noted. Peak
is the delta of `torch.cuda.max_memory_allocated()` around one call; latency
is the median of 10 synchronized forward+backward runs for the fused path and
5 synchronized staging passes for the batch path. The fused harness multiplies
the output by an FP32 upstream tensor and reduces it; the staging harness
consumes 8 documents of 2048 tokens x 2048 width in an optimizer batch of 8
with microbatch size 2.

| Path | Before | After | Change |
| --- | --- | --- | --- |
| Fused 4096x4096, peak | 737.0 MiB | 673.0 MiB | -64.0 MiB |
| Fused 4096x4096, latency | 1.370 ms | 1.344 ms | within noise |
| Fused 2048x2048, peak | 184.1 MiB | 168.1 MiB | -16.0 MiB |
| Fused 2048x2048, latency | 0.338 ms | 0.339 ms | within noise |
| Fused 2048x2048 FP32, peak | 224.1 MiB | 208.1 MiB | -16.0 MiB |
| Fused 2048x2048 FP32, latency | 0.415 ms | 0.421 ms | within noise |
| Staged batching 8x2048x2048, device peak | 66.3 MiB | 16.7 MiB | -49.6 MiB (4.0x) |
| Staged batching 8x2048x2048, latency | 9.72 ms | 8.56 ms | within noise |

At paper scale (64 documents of 4096 tokens, width 4096, BF16), the old
staging held all 32 microbatches of an optimizer batch (~2 GiB of padded hidden
states) while the new path holds one microbatch (~64 MiB). The fused relaxation
removes one full FP32 plane per projection; at 4096x4096 that is 64 MiB per
projection.

The host CPU is shared with other jobs, so its wall-clock staging latency was
dominated by host load rather than this change (repeated runs ranged from
18.6 to 515 ms before and from 3.9 to 494 ms after). Both arms perform the same
collate work per microbatch; only the lifetime of each materialized microbatch
changes. The synchronized GPU medians above are the timing gate.

The regression is
[tests/test_gsq_memory_lifecycle.py](../tests/test_gsq_memory_lifecycle.py).
On the unmodified base `9af52cb0e`, the three peak/lifetime tests fail with the
old peaks (737 MiB fused, 66 MiB staged) and a retained consumed microbatch;
the FP64 oracle and edge-geometry tests pass on both trees.

Contracts:

- The fused backward allocates no `[rows, columns]` FP32 scale-term plane; the
  scale reduction reads `grad_output` and `expected` in the same FP32 product
  and warp order as before.
- A lazy staged batch materializes one microbatch on demand and retains no
  materialized tensor after its consumer releases it.
- Empty relaxation geometry still returns to the eager path, and an empty
  document list has zero staged batches.

## GSQ scalar-training initialization and eager-relaxation scratch

Staged GSQ prepares trainable scalar candidates before replaying a block.
W2 projections and fallback runs use the eager `_ScalarRelaxation` autograd
function in `gptqmodel/quantization/gsq_training.py`: the fused kernel does not
serve W2, explicit draws (`trusted_uniform=False`), empty geometry, or a
disabled backend. Both initialization and eager relaxation previously
materialized several full `[choices, rows, columns]` planes at once.

### Candidate initialization

```mermaid
flowchart LR
    subgraph OLD["Before: full-plane initialization"]
        W0["weight / scales[:, group]"] --> I0["initial[rows, columns]"]
        I0 --> C0["candidates[choices, rows, columns]"]
        I0 --> P0["prior[choices, rows, columns]"]
        C0 --> L0["logits[choices, rows, columns]"]
        P0 --> L0
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: 16 MiB row chunks"]
        W1["weight and scales"] --> R1["row chunk"]
        R1 --> C1["candidates chunk"]
        R1 --> V1["valid chunk"]
        R1 --> P1["prior chunk"]
        P1 --> L1["logits chunk"]
        C1 --> C2["candidates buffer"]
        V1 --> V2["valid buffer"]
        L1 --> L2["logits buffer"]
    end
```

`scalar_training_candidates` now computes one row chunk at a time, bounded by
16 MiB for the candidate plane, and fills the existing persistent
`candidates`, `valid`, `initial` and `logits` buffers. The candidate, validity,
prior and logit values are bitwise identical to the pre-change full-plane
formula across W2/W3/W4 and FP16/BF16/FP32 weight, scale and noise dtypes.

### Eager relaxation forward and backward

```mermaid
flowchart LR
    subgraph OLD2["Before: full-plane eager relaxation"]
        U0["uniform[choices, rows, columns]"] --> N0["noise full plane"]
        L0["logits full plane"] --> M0["masked logits full plane"]
        M0 --> S0["scaled full plane"]
        N0 --> S0
        S0 --> P0["probability full plane"]
        P0 --> E0["expected"]
        P0 --> B0["backward categorical full plane"]
    end
```

```mermaid
flowchart LR
    subgraph NEW2["After: row-chunked eager relaxation"]
        U1["uniform"] --> R1["row chunk bounded by 16 MiB"]
        L1["logits and valid mask"] --> R1
        R1 --> P1["probability chunk"]
        R1 --> E1["expected chunk"]
        P1 --> B1["backward categorical chunk"]
        P1 --> PS["saved probability plane"]
        E1 --> ES["saved expected plane"]
    end
```

`relaxed_scalar_weights` accepts the module's `valid` mask directly, so the
module no longer builds a full masked copy of `logits` before calling the
autograd function. `_ScalarRelaxation.forward` and `backward` iterate row
chunks sized to 16 MiB for one candidate plane, reuse the Gumbel-noise scratch
in place, and write into the existing full `probability`, `expected`, output,
`logit_gradient` and `scale_gradient` results. The saved probability and
expected tensors remain because they are part of the autograd contract. No
dense or dequantized persistent cache is introduced.

The chunked forward and backward preserve the eager arithmetic order and
match an independent FP64 Torch oracle; the candidate initialization matches
the pre-change formula bitwise. `GSQScalarTrainingModule` uses the eager path
for W2 and whenever `trusted_uniform=False`, NVRTC/HIPRTC is unavailable, or
geometry is empty.

### Measured effect

Measured with [`scripts/bench_gsq_training_scratch.py`](../scripts/bench_gsq_training_scratch.py)
on GPU 1, an idle NVIDIA GeForce RTX 4090 (SM 89, 48 GiB) on a shared host
where GPUs 0 and 4 were busy, torch 2.15.0+cu132. Peak is the synchronized
`torch.cuda.max_memory_allocated()` delta around one call with inputs
pre-allocated outside the window; latency is the median of 5 synchronized
calls (3 for 4096x4096) for construction (`init`) and eager forward+backward
(`step`). BF16 weights, FP32 scales/logits, group size 64.

| Shape / bits | Metric | Before | After | Change |
| --- | --- | --- | --- | --- |
| 2048x2048 W2 | init peak | 224.0 MiB | 116.0 MiB | -108.0 MiB |
| 2048x2048 W2 | init latency | 1.38 ms | 0.94 ms | -0.44 ms |
| 2048x2048 W2 | step peak | 440.3 MiB | 184.3 MiB | -256.0 MiB |
| 2048x2048 W2 | step latency | 4.75 ms | 2.47 ms | -2.28 ms |
| 2048x2048 W3 | init peak | 316.0 MiB | 262.3 MiB | -53.7 MiB |
| 2048x2048 W3 | init latency | 1.84 ms | 2.53 ms | +0.69 ms |
| 2048x2048 W3 | step peak | 516.3 MiB | 253.0 MiB | -263.3 MiB |
| 2048x2048 W3 | step latency | 5.12 ms | 3.00 ms | -2.12 ms |
| 2048x2048 W4 | init peak | 316.0 MiB | 262.3 MiB | -53.7 MiB |
| 2048x2048 W4 | init latency | 1.83 ms | 2.51 ms | +0.68 ms |
| 2048x2048 W4 | step peak | 516.3 MiB | 253.0 MiB | -263.3 MiB |
| 2048x2048 W4 | step latency | 5.13 ms | 2.99 ms | -2.14 ms |
| 4096x4096 W3 | init peak | 1264.0 MiB | 850.2 MiB | -413.8 MiB |
| 4096x4096 W3 | init latency | 8.67 ms | 9.01 ms | +0.34 ms |
| 4096x4096 W3 | step peak | 2065.0 MiB | 877.7 MiB | -1187.3 MiB |
| 4096x4096 W3 | step latency | 22.23 ms | 11.76 ms | -10.47 ms |

The persistent candidate, validity, initial and logits buffers remain
unchanged; only the transient planes are bounded. The 2048x2048
initialization pays a small launch/loop overhead for the row chunks, while
4096x4096 initialization and both step shapes are faster because the full
planes no longer overflow working-set locality.

The regression is
[tests/test_gsq_training_scratch.py](../tests/test_gsq_training_scratch.py).
On unmodified base `3ae987caf`, the two CUDA peak tests fail at the intended
assertions (1264.0 MiB > 1000 MiB for initialization, 2065.0 MiB > 1200 MiB for
the eager step); the same tests pass on the candidate branch (850.2 MiB and
877.7 MiB). The FP64-oracle and bitwise candidate-parity tests pass on both
trees.

Contracts:

- Initialization and eager relaxation allocate only bounded 16 MiB row chunks
  for transient candidate, masked-logit, noise, scaled, probability and
  backward categorical planes; the required full saved probability and
  expected tensors remain.
- Candidate/valid/initial/logits values are bitwise unchanged from the
  pre-change full-plane formula, and eager forward and backward match the FP64
  oracle including invalid candidate masks.
- The fused `cutlass_gsq_*` kernel path is unchanged; empty geometry and
  unsupported draws continue to use the eager fallback.

## GSQ local-refinement candidate scratch

The per-linear scalar refinement in `gsq_scalar.py` and the QQQ refinement in
`gsq_qqq.py` search a candidate code grid for one row chunk at a time, bounded
by `GSQConfig.max_candidate_bytes`. That budget bounded the logits tensor, but
each relaxation step and decode still materialized several more full candidate
planes beside it: QQQ built an int64 candidate bank (eight bytes per candidate,
twice the configured budget), an all-true validity plane, and a full FP32
decode plane per arithmetic stage. The affine relaxation likewise allocated an
all-true validity plane, a separate Gumbel-noise plane and masked/added/divided
score planes for every step.

```mermaid
flowchart LR
    subgraph OLD["Before: full candidate planes beside the bank"]
        C0["QQQ candidates<br/>int64 [rows,width,choices]"] --> V0["values FP32"]
        V0 --> A0["values - 16<br/>or values - 8"]
        A0 --> P0["product plane"]
        P0 --> R0["round and clamp planes"]
        R0 --> O0["channel-scaled output"]
        U0["uniform plane"] --> N0["noise plane"]
        N0 --> M0["masked logits plane"]
        M0 --> S0["added and divided score planes"]
        S0 --> Q0["probabilities plane"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: one owned work plane and in-place relaxation"]
        C1["uint8 expanded grid<br/>16-byte storage"] --> V1["one FP32 work plane"]
        V1 --> D1["add, remainder, sub, mul in place<br/>or sub, mul, round, clamp, mul"]
        D1 --> O1["decode result"]
        U1["Gumbel draw"] --> N1["log, neg, log, neg in place"]
        L1["logits"] --> S1["clone or masked copy"]
        N1 --> S1
        S1 --> S2["add noise and divide tau in place"]
        S2 --> Q1["softmax probabilities"]
        S1 -.->|released before backward| F1["freed"]
        N1 -.->|released before backward| F1
    end
```

`qqq_candidate_values` now owns one FP32 work plane and applies the signed
nibble map and channel multiplier in place. The channelwise signed map is
exactly `((code + 8) % 16) - 8` for integer nibbles; the grouped branch still
rounds, clamps and scales that same plane. `refine_qqq_codes` keeps the full
grid as a 16-byte expanded `uint8` view and skips the all-true validity plane
when every grid value is legal; it also builds logits, Gumbel noise and
softmax scores in place and releases the score/noise planes before backward.
`refine_affine_scalar` applies the same in-place noise, score and full-grid
validity treatment. The Adam parameters and saved autograd probabilities stay
unchanged, so results are bitwise identical to the pre-change formulas.

Measured with
[`scripts/bench_gsq_refinement_scratch.py`](../scripts/bench_gsq_refinement_scratch.py)
on GPU 1, an idle NVIDIA GeForce RTX 4090 (SM 89, 48 GiB) on a shared host
where GPU 0 held 498 MiB from another job, torch 2.15.0+cu132. Peak is the
synchronized `torch.cuda.max_memory_allocated()` delta around one call with
inputs and the identity metric factor preallocated outside the window;
latency is the median of 5 synchronized calls. Shape 256 x 4096, group size
64, 16 candidates, 64 MiB candidate budget, 2 optimization steps.

| Path | Before peak | After peak | Peak change | Before latency | After latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| QQQ decode, grouped | 196.0 MiB | 132.0 MiB | -64.0 MiB | 1.52 ms | 1.31 ms |
| QQQ decode, channelwise | 256.0 MiB | 64.0 MiB | -192.0 MiB | 1.43 ms | 1.11 ms |
| QQQ refinement | 840.1 MiB | 609.1 MiB | -231.0 MiB | 17.47 ms | 14.39 ms |
| Affine refinement | 736.4 MiB | 640.4 MiB | -96.0 MiB | 17.39 ms | 14.43 ms |

The regression is
[tests/test_gsq_refinement_scratch.py](../tests/test_gsq_refinement_scratch.py).
On the unmodified base commit the three CUDA peak tests fail at the intended
assertions (196.0 MiB > 160 MiB for grouped decode, 840.1 MiB > 700 MiB for
QQQ refinement, 736.4 MiB > 700 MiB for affine refinement); the same tests pass
on the candidate branch (132.0, 609.1 and 640.4 MiB). The 43 parity/oracle tests
pass on both trees: `qqq_candidate_values` matches both the pre-change formula
and an FP64 oracle bitwise across grouped/channelwise, 2-D/3-D and
uint8/int32/int64/FP16/FP32/FP64 inputs, and the two refinement loops match
their pre-change reference bitwise for full and partial candidate sets.

Contracts:

- QQQ candidate codes use a compact `uint8` grid; a full candidate set is a
  zero-stride expanded view rather than an int64 plane, and the all-true
  validity plane is omitted.
- Candidate decode and relaxation own one FP32 work plane at a time and mutate
  it in place; no full-plane intermediate is retained beside the candidate
  bank or after backward.
- `refine_qqq_codes` and `refine_affine_scalar` produce bitwise-identical
  selected codes, weights, scales, before/after scores and histories, and
  `qqq_candidate_values` is bitwise identical to the pre-change formula and an
  FP64 oracle.

## Paro STE calibration scratch

The Paro calibration loop evaluates the affine and symmetric
quantize/dequantize straight-through estimators once per optimizer step. The
Triton forwards originally saved full-size intermediates for their backwards:

| Path | Old saved/transient tensors | New saved/transient tensors |
| --- | --- | --- |
| Affine CUDA forward | `centered` and `-scaled / bounded_scale`, two full-size FP32 tensors beside the output | Dequantized output plus `bounded_scale` and `round_zero_point` per-group buffers |
| Affine hybrid backward | Saved intermediates plus full-size `grad_scaled`, `grad_scale_mul` and `grad_scale_div` | Recomputes centered and neg-scaled factors in 2 Mi-element row chunks; one full-size `grad_weight` |
| Affine CUDA backward (`paro_affine_ste_cuda_backward=True`) | Saved intermediates plus three full-size partials (`grad_weight`, `grad_scale_mul`, `grad_scale_div`) | Recomputes centered and neg-scaled factors in two kernels; one full-size `grad_weight` plus one reused full-size partial buffer |
| Symmetric CUDA STE | `quant` and `-scaled / bounded_scale` saved full-size; full-size partials in the backward | Dequantized output plus `bounded_scale`; recomputes in 2 Mi-element row chunks |
| Eager `_AffineQuantDequantSTE` | Saved `scaled`, `bounded_scale` and `centered`; full-size backward partials | Saves the input view plus small qparams; recomputes in eight row chunks in eager execution and one chunk inside a Dynamo trace |

The chunk size is 2,097,152 elements (8 MiB of FP32) per row chunk in the
CUDA hybrid and symmetric backward; the eager torch node uses eight row
chunks. Both keep the per-row reductions in Torch so `grad_scale` keeps the
reference reduction order bitwise. The CUDA affine backward writes one reused
full-size partial buffer and reduces it twice, trading one extra kernel launch
for removing two full-size partials. The compiled large-train path keeps one
chunk because Dynamo can reassociate sums across unrolled chunks (breaking
bitwise parity) and materialize the chunk buffers concurrently (raising peak
memory).

The optimizer stage's best-state snapshot used to copy every parameter and
buffer in `state_dict`, including the frozen weight, on every stage entry and
validation improvement. It now copies only parameters that the stage's
optimizer can mutate and refreshes the snapshot in place. `optimize_paro_linear`
also reuses the freshly cast FP32 weight when the input was FP16/BF16 instead of
cloning it again; FP32 inputs are still cloned so the caller's weight is never
mutated.

```mermaid
flowchart LR
    subgraph OLD["Old: full-size saved intermediates"]
        W1["weight N"] --> F1["fused forward"]
        F1 --> O1["output N"]
        F1 --> C1["centered N saved"]
        F1 --> N1["neg_scaled_over_scale N saved"]
        O1 --> B1["backward"]
        C1 --> B1
        N1 --> B1
        B1 --> P1["grad_weight N + grad_scale_mul N + grad_scale_div N"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["New: bounded recompute"]
        W2["weight view N (saved)"] --> F2["fused forward"]
        F2 --> O2["output N"]
        F2 --> Q2["bounded_scale + round_zero_point<br/>per-group buffers"]
        W2 --> B2["backward, 2 Mi-element row chunks"]
        Q2 --> B2
        B2 --> GW2["grad_weight N"]
        B2 --> GS2["grad_scale small"]
        B2 -.->|"released per chunk"| CH2["centered + neg-scaled chunk, 8 MiB each"]
        O2 -.->|"opt-in CUDA backward"| T2["one reused N partial buffer"]
    end
```

The following historical results predate the CUDA STE migration.
Measured on an idle RTX 4090 (SM 8.9, GPU 0 at 0% utilization before both runs),
torch 2.16.0.dev20261102+cu130, Triton 3.9.0, `CUDA_VISIBLE_DEVICES=0`, FP32
group size 128, with synchronized CUDA-event runs (warmup 5, 20 iterations).
Peak is the delta of `torch.cuda.max_memory_allocated()` around one call;
latency is the median forward or forward+backward call.

| Path and shape | Forward peak before / after | Step peak before / after | Forward median before / after | Step median before / after |
| --- | --- | --- | --- | --- |
| Affine hybrid, 4096x4096 | 192.5 / 65.0 MiB | 385.5 / 169.6 MiB | 0.322 / 0.170 ms | 1.105 / 0.944 ms |
| Affine Triton backward, 4096x4096 | 192.5 / 65.0 MiB | 386.0 / 194.5 MiB | 0.319 / 0.168 ms | 0.907 / 0.799 ms |
| Symmetric, 4096x4096 | 192.0 / 64.5 MiB | 385.5 / 169.1 MiB | 0.319 / 0.165 ms | 1.133 / 0.835 ms |
| Affine hybrid, 4096x14336 | 673.8 / 227.5 MiB | 1349.2 / 493.4 MiB | 1.025 / 0.531 ms | 4.327 / 3.210 ms |
| Affine Triton backward, 4096x14336 | 673.8 / 227.5 MiB | 1351.0 / 680.8 MiB | 1.025 / 0.529 ms | 3.183 / 2.799 ms |
| Symmetric, 4096x14336 | 672.0 / 225.8 MiB | 1349.2 / 491.6 MiB | 1.034 / 0.523 ms | 4.060 / 2.696 ms |

The same change was measured through `optimize_paro_linear` on a 4096x4096
FP32 weight, group 128, one rotation and one finetune epoch, 48 train / 16
validation rows, batch 16, reference quantizer, RTX 4090:

| Optimize configuration | Peak before | Peak after |
| --- | --- | --- |
| Both stages | 546.2 MiB | 518.6 MiB |
| Rotation only | 546.2 MiB | 482.1 MiB |
| Finetune only | 518.7 MiB | 518.6 MiB |
| Best state FP16 | 514.2 MiB | 486.1 MiB |
| CUDA-graph stage | 611.0 MiB | 584.3 MiB |
| Fast quantizer | 709.0 MiB | 515.9 MiB |

The remaining full-optimize peak is dominated by rotation backward in
`gptqmodel/utils/paro.py`, which is outside this change. The CPU composed
reference path is unchanged (4096x4096 FP32 affine 258.0 MiB, symmetric
193.5 MiB before and after); no CPU kernel path was modified.

The regression tests live in
[tests/kernels/test_paro_ste_memory.py](../tests/kernels/test_paro_ste_memory.py).
They pin forward and step peak ceilings, bitwise forward/backward parity
against the composed graph for group sizes 32/64/128, bits 2/4/8, boundary ties
and clamp endpoints, non-contiguous upstream gradients, an independent FP64
forward/gradient oracle, compiled parity against the previous graph, and
active-only snapshot staging. On the unmodified base commit `9af52cb0e`, the
memory and snapshot tests fail (5 failures: affine forward 192.5 MiB against
96 MiB, affine training 385.5/386.0 MiB against 260 MiB, symmetric forward
192.0 MiB against 96 MiB, and missing active-snapshot helpers); the 24
correctness tests pass on both.

## Paro calibration pseudo-quantize and export scratch

Paro's non-STE calibration paths—the reference
`pseudo_quantize_dequant(use_ste=False)` used by identity export and
`_ParoOptimLinear._export_runtime_state`—used to materialize several full-weight
planes.  The affine reference path held the scaled, rounded, shifted, clamped
and dequantized planes as separate full-size tensors; on a 4096x14336 FP32
layer that is 675.5 MiB of transient peak.  Export also kept the transformed
weight live through the inverse rotation and materialized the scaled pseudo
weight as a second product, peaking at 906.5 MiB for the same layer.

The non-STE reference now computes in one fresh plane when no differentiable
input requires an autograd graph: it divides, rounds, shifts, clamps and
multiplies in place, then casts once if the stored dtype differs.  Differentiable
calls keep the out-of-place expression so gradients and version counters are
unchanged.  Export releases the transformed plane after the packed qparams and
quantized plane are produced, detaches the rotation parameter before the
inverse rotation, and multiplies the fresh inverse-rotation output in place
when it is distinct from the quantized plane.

```mermaid
flowchart LR
    subgraph OLD["Old: full-size calibration planes"]
        W1["weight plane"] --> P1["scaled plane"]
        P1 --> Q1["rounded plane"]
        Q1 --> C1["shifted and clamped plane"]
        C1 --> D1["dequantized plane"]
        E1["export: transformed plane"] --> T1["quantized plane"]
        T1 --> I1["inverse rotation plane"]
        I1 --> S1["scaled pseudo plane"]
        E1 -.->|"held through inverse rotation"| S1
    end
```

```mermaid
flowchart LR
    subgraph NEW["New: in-place reference and released transform"]
        W2["weight plane"] --> P2["scaled plane"]
        P2 --> Q2["round, shift, clamp and multiply in place"]
        E2["export: transformed plane"] --> T2["quantized plane"]
        T2 --> R2["release transformed"]
        R2 --> I2["inverse rotation plane"]
        I2 --> M2["multiply by runtime scales in place"]
    end
```

| Area | Before | After |
| --- | --- | --- |
| Non-STE pseudo quantize | Separate scaled, rounded, shifted/clamped and dequantized full planes | One fresh full plane mutated in place; final cast only for a dtype mismatch |
| Export transform lifetime | Transformed weight kept alive through the inverse rotation | Transformed weight released after quantization |
| Export pseudo weight | `inverse_rotation(quantized) * runtime_scales` allocated a second plane | The inverse-rotation result is scaled in place; an aliased empty-schedule result is copied first |
| Differentiable calls | Out-of-place composition | Unchanged: the in-place path is gated to calls with no grad-requiring operand |
| Inference paths | Triton GEMM and dense fallbacks | Unchanged; measured decode/prefill digests and peaks match the baseline |

Measured on a shared host with an RTX 4090 (SM 8.9, GPU 0), torch
`2.15.0+cu132`, Triton 3.9.0, Python 3.14.4, FP32 weights, group size 128,
4-bit, 10 synchronized CUDA-event iterations after 3 warmups.  No other CUDA
compute process was visible on GPU 0 when the runs started; the machine itself
is shared with other agents.  Baseline and candidate ran in separate processes
with the same script and inputs; peak is the delta of
`torch.cuda.max_memory_allocated()` around one call including its required
output, and every digest matched bitwise.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
  scripts/bench_paro_calibration_scratch.py --device cuda:0 --iters 10 --warmup 3
```

| Path | Shape | Symmetry | Peak before | Peak after | Saved | Median before | Median after | Digest |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `pseudo_quantize_dequant` | 4096x4096 | affine | 193.0 MiB | 65.0 MiB | 128.0 MiB | 0.878 ms | 0.588 ms | equal |
| `pseudo_quantize_dequant` | 4096x4096 | symmetric | 128.5 MiB | 64.5 MiB | 64.0 MiB | 0.588 ms | 0.427 ms | equal |
| `_export_runtime_state` | 4096x4096 | affine | 259.0 MiB | 131.0 MiB | 128.0 MiB | 1.419 ms | 1.039 ms | equal |
| `pseudo_quantize_dequant` | 4096x14336 | affine | 675.5 MiB | 227.5 MiB | 448.0 MiB | 3.021 ms | 3.011 ms | equal |
| `pseudo_quantize_dequant` | 4096x14336 | symmetric | 449.8 MiB | 225.8 MiB | 224.0 MiB | 2.019 ms | 2.013 ms | equal |
| `_export_runtime_state` | 4096x14336 | affine | 906.5 MiB | 458.5 MiB | 448.0 MiB | 5.215 ms | 5.164 ms | equal |
| `ParoTritonLinear` decode | 1x4096->4096 | — | 0.0 MiB | 0.0 MiB | 0.0 MiB | 0.0554 ms | 0.0543 ms | equal |
| `ParoTritonLinear` prefill | 2048x4096->4096 | — | 65.0 MiB | 65.0 MiB | 0.0 MiB | 0.4869 ms | 0.4852 ms | equal |

The large 4096x14336 shapes are bandwidth-bound, so latency is within the
run-to-run noise floor; the 4096x4096 calibration calls also drop latency
because fewer full-size allocations and copies run.  The regression tests live
in
[tests/kernels/test_paro_calibration_scratch.py](../tests/kernels/test_paro_calibration_scratch.py).
They pin the affine/symmetric peak ceilings, bitwise parity against explicit
out-of-place formulas at rounding boundaries for group sizes 32/64/128 and
bits 2/4/8, FP16/BF16 dtype rounding, autograd preservation for
differentiable calls, and export's distinct pseudo/quantized planes.  On the
unmodified base commit `568add2b6`, the four peak tests fail (affine pseudo
193.0 MiB, symmetric pseudo 128.5 MiB, affine export 259.0 MiB and symmetric
export 257.5 MiB against 96/96/160/160 MiB limits) while the 25 parity and
autograd tests pass on both.

## Paro rotation-gradient partials

`rotate_pair_grad` (`gptqmodel_ext/paro/rotation.cu`) sweeps the saved
activation and the incoming gradient back through every Paro rotation and
accumulates the angle gradient.  It used to write one FP32 partial per 4-row
granule before a second kernel folded them, so the partial buffer grew with the
token count: `[KROT, ceil(rows / 4), hidden / 2]` FP32, or
`rows * hidden * KROT / 2` bytes.  At `rows = 8192`, `hidden = 8192` and
`KROT = 8` that is 256 MiB of transient scratch beside the 512 MiB of required
outputs; at `rows = 2048` it is 64 MiB.

```mermaid
flowchart LR
    subgraph OLD["Old: one partial per 4-row granule"]
        A0["rotate_pair_grad rows=8192"] --> B0["allocate partials<br/>krot x granules x h/2 FP32<br/>256 MiB at 8192 x 8192"]
        B0 --> C0["grid row_tiles x groups<br/>one CTA per CTA_M rows"]
        C0 --> D0["CTA writes one partial per granule"]
        D0 --> E0["reduce folds every granule<br/>in ascending order"]
    end
```

The partial buffer is now bounded by `kRotateGradPartialBudgetBytes` (16 MiB)
and at most 256 chunks.  Below the cap each granule keeps its own partial.
Above it, the granules are split into chunk slots of at least four granules
(16 rows, the largest `CTA_M`), and one CTA per slot loops over its row tiles:
each rotation's granule sums are accumulated in registers in ascending granule
order, and one partial is written per slot.  The unchanged reduce kernel walks
the slots in ascending order.  Chunk boundaries depend only on the granule
count and the slot count, never on `cta_m`/`row_pad`, so every launch plan
still produces bit-identical output.

```mermaid
flowchart LR
    subgraph NEW["New: bounded chunked partials"]
        A1["rotate_pair_grad rows=8192"] --> B1{"granules above chunk cap?"}
        B1 -- "No" --> C1["slots = granules<br/>per-granule partials"]
        B1 -- "Yes" --> D1["slots <= 16 MiB / per-slot bytes<br/>at least four granules per slot"]
        C1 --> E1["CTA writes one partial per granule"]
        D1 --> F1["CTA loops its chunk's row tiles<br/>acc[r] += granule sum in ascending order"]
        F1 --> G1["write one partial per slot"]
        E1 --> H1["reduce folds slots in ascending order"]
        G1 --> H1
    end
```

| Area | Before | After |
| --- | --- | --- |
| Partial scratch size | `[KROT, granules, hidden / 2]` FP32; grows with rows and hidden | At most 16 MiB (`kRotateGradPartialBudgetBytes`) and at most 256 slots (`kRotateGradMaxChunks`) |
| Granule coverage | One CTA per `CTA_M`-row tile, one partial per 4-row granule | Above the cap one CTA per slot loops over its chunk's row tiles; at least 16 rows per slot |
| Gradient order | Granule partials folded in ascending order | Slot partials folded in ascending order; each slot folds its granules in ascending order |
| Launch-plan independence | Fixed 4-row granule partials | Unchanged: slot boundaries use only the granule and slot counts |
| Numerics | FP32 sum over every granule | Non-chunked shapes are bitwise identical to the previous kernel; chunked shapes change only the FP32 summation association (measured max drift 2.6e-4 on 8192x2048 against values of order 50, within the 2e-3 inference tolerance) |

`scripts/bench_paro_rotation_scratch.py` measures `rotate` and
`rotate_pair_grad` over decode and prefill row counts on the baseline and
candidate trees.  Peak is the delta of `torch.cuda.max_memory_allocated()`
around one call (including required outputs); scratch subtracts the two rotated
outputs and the angle gradient; latency is the median CUDA-event time after
warmup.

Measured on an RTX 4090 (SM 8.9, shared host), `torch 2.15.0+cu132`,
`CUDA_VISIBLE_DEVICES=0`, FP32, `hidden = 8192`, `krot = 8`, `cta_m = 8`,
`row_pad = 2`, 30 iterations:

| Regime | Rows | Peak before | Peak after | Scratch before | Scratch after | Median before | Median after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Decode | 1 | 0.312 MiB | 0.312 MiB | 0.125 MiB | 0.125 MiB | 0.0145 ms | 0.0143 ms |
| Decode | 16 | 1.625 MiB | 1.625 MiB | 0.500 MiB | 0.500 MiB | 0.0163 ms | 0.0151 ms |
| Prefill | 512 | 48.125 MiB | 48.125 MiB | 16.000 MiB | 16.000 MiB | 0.0922 ms | 0.0870 ms |
| Prefill | 2048 | 192.125 MiB | 144.125 MiB | 64.000 MiB | 16.000 MiB | 0.4588 ms | 0.3523 ms |
| Prefill | 8192 | 768.125 MiB | 528.125 MiB | 256.000 MiB | 16.000 MiB | 1.8632 ms | 1.2784 ms |

The forward `rotate` op is unchanged: its peak equals the required output and
its latency and output digest match the baseline at every row count.  FP16
`rotate_pair_grad` at `hidden = 4096`, `rows = 2048` shows the same effect:
peak 64.062 to 40.062 MiB, scratch 32 to 8 MiB, median 0.1382 to 0.0886 ms.
Output digests match the baseline for every non-chunked shape; the two chunked
rows differ only in the FP32 gradient association.

Smaller hidden widths do not regress: at `hidden = 2048`, `rows = 8192`, peak
drops from 192.031 to 136.031 MiB and median from 0.4578 to 0.3287 ms; at
`hidden = 512`, `rows = 8192`, peak drops from 48.008 to 34.008 MiB and median
from 0.1127 to 0.0718 ms; at `hidden = 128`, `rows = 8192`, peak drops from
12.002 to 8.502 MiB and median from 0.0543 to 0.0357 ms.

The regression tests live in
[`tests/test_paro.py`](../tests/test_paro.py):
`test_paro_pair_grad_chunked_partials_match_per_slot_fold`,
`test_paro_pair_grad_chunked_launch_plan_invariant`,
`test_paro_pair_grad_chunked_matches_fp64_oracle` and
`test_paro_pair_grad_chunked_scratch_is_bounded`.  On the unmodified base
commit `47d9ad293`, the slot-fold test and the 80 MiB peak bound fail (the
base peak is 96.06 MiB); the launch-plan and FP64 oracle tests pass on both.

## Paro rotation fallback scratch

`apply_paro_rotation` uses the fused CUDA rotation when the shape is eligible
and otherwise falls back to a Python rotation.  That fallback used to call
`apply_paro_rotation_reference`, which materialized the whole activation as an
FP32/FP64 plane, cloned the full plane for every Givens stage, and then cast
the full plane back to the activation dtype.  The peak therefore grew with the
prefill row count: at `8192 x 4096` FP16 the peak was 261 MiB for a 64 MiB
required output.

The unfused forward now calls `apply_paro_rotation_vectorized`, which splits
the activation rows into `_PARO_ROTATION_TILE_BYTES` (8 MiB) work tiles.  Each
tile keeps one FP32/FP64 work plane and one per-stage copy, writes the
activation-dtype slice directly into the required output, and releases the
work plane before the next tile.  Row tiles do not change per-row arithmetic,
so the output bits match the reference.  `apply_paro_rotation_autograd` keeps
the whole-tensor reference fallback because tiled accumulation would change
the floating-point reduction order of channel-scale gradients; training
gradients remain bitwise identical to the reference.

```mermaid
flowchart LR
    A0["apply_paro_rotation"] --> D0{"fused kernel ready?"}
    D0 -- "Yes" --> F0["fused CUDA op"]
    D0 -- "No" --> W0["full FP32/FP64 plane<br/>rows x hidden"]
    W0 --> S0["clone full plane per stage"]
    S0 --> C0["full-plane cast to activation dtype"]
    C0 --> O0["output"]
```

```mermaid
flowchart LR
    A1["apply_paro_rotation"] --> D1{"fused kernel ready?"}
    D1 -- "Yes" --> F1["fused CUDA op"]
    D1 -- "No" --> T1["row tile <= 8 MiB FP32/FP64"]
    T1 --> G1["gather and scatter one rotation row"]
    G1 --> C1["write activation-dtype slice into output"]
    C1 --> M1{"more rows?"}
    M1 -- "Yes" --> T1
    M1 -- "No" --> O1["return required output"]
```

Measured on a shared host with an idle RTX 4090 (SM 8.9, GPU 0), torch
`2.15.0+cu132`, Python 3.14.4, FP16, hidden 4096, group size 64, `krot=4`.
The fallback path was forced by the ineligible group size.  Peak is the
`torch.cuda.max_memory_allocated` delta around one call; CPU peak is the peak
live tensor bytes recorded by `TorchDispatchMode`.  Medians are from the same
reproducible script, run on the base and candidate trees in separate
processes:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
  scripts/bench_paro_rotation_fallback_scratch.py \
  --device cuda:0 --rows 2048,8192 --iters 5 --warmup 2

PYTHONPATH=. /root/venv/bin/python \
  scripts/bench_paro_rotation_fallback_scratch.py \
  --device cpu --rows 2048,4096 --iters 2 --warmup 1
```

| Path | Rows | Peak before | Peak after | Scratch before | Scratch after | Median before | Median after | Output digest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| RTX 4090 CUDA | 2048 | 65.393 MiB | 60.189 MiB | 49.393 MiB | 44.189 MiB | 18.36 ms | 2.19 ms | equal (`db58dbaf5137`) |
| RTX 4090 CUDA | 8192 | 261.143 MiB | 108.189 MiB | 197.143 MiB | 44.189 MiB | 18.38 ms | 8.44 ms | equal (`2c7901b1fbfa`) |
| CPU | 2048 | 65.391 MiB | 60.189 MiB | 49.391 MiB | 44.189 MiB | 302.9 ms | 76.9 ms | equal (`cb1709393a62`) |
| CPU | 4096 | 130.641 MiB | 76.189 MiB | 98.641 MiB | 44.189 MiB | 494.7 ms | 110.0 ms | equal (`c7132d888ebb`) |

The CPU timings are from a shared host and varied with background CPU load;
the peak live bytes and output digests were stable.  The regression tests are
in
[`tests/kernels/test_paro_rotation_fallback_scratch.py`](../tests/kernels/test_paro_rotation_fallback_scratch.py).
On the unmodified base commit, its CPU and CUDA peak tests fail at 130.7 MiB
and 261.2 MiB against 100 MiB and 160 MiB bounds; the 38 parity, padding,
autograd, tile-tail, compile and CUDA-graph tests pass on both trees.

## Torch INT8 activation and bias scratch

`TorchInt8Linear` / `Int8PackedModule` runs one
`aten::_weight_int8pack_mm` per nonempty group on CPU.  The forward used to
materialize the whole FP32 activation plane, stack padded group copies, keep
the last group product alive, and allocate a second full FP32 plane for the
bias epilogue.  On a large prefill batch those planes add up to several times
the visible output.  The streaming path now fills one reusable
`[rows, group_width]` FP32 group scratch, releases each group product before
the next group, accumulates asymmetric groups directly into the single FP32
output, and adds the bias in place.

Small batches whose full FP32 activation is at most
`_INT8_FULL_ACTIVATION_BYTES` (256 KiB) keep the single-cast path so decode
latency is unchanged and the old activation strides remain bitwise identical.
Larger batches stream one group at a time.

```mermaid
flowchart LR
    subgraph OLD["Before: full-width activation and output copies"]
        X0["x: rows x K"] --> P0["index_select full input_perm"]
        P0 --> C0["ordered.float(): rows x K fp32"]
        C0 --> S0["stack padded groups: rows x G x W fp32"]
        S0 --> K0["_weight_int8pack_mm per group"]
        K0 --> O0["output fp32: rows x N"]
        O0 --> B0["output + bias.float(): new rows x N fp32"]
        B0 --> T0["to input dtype"]
    end
```

```mermaid
flowchart TD
    A["Int8PackedModule.forward"] --> Q{"rows * K * 4 <= 256 KiB?"}
    Q -- yes --> F["one FP32 activation plane, slice per group"]
    Q -- no --> G["reused rows x group_width FP32 scratch"]
    F --> K["per-group _weight_int8pack_mm or asymmetric tile accumulate"]
    G --> K
    K --> O["single FP32 output accumulator; release group product"]
    O --> E["add bias in place when present"]
    E --> R["one cast to the input dtype"]
```

The asymmetric decoder still bounds its weight scratch at
`_INT8_ASYMMETRIC_DECODE_TILE` output channels, but now writes each tile into
the shared FP32 accumulator instead of allocating a second full `[rows, N]`
group output, and scales the decoded tile in place instead of keeping two
tile-sized temporaries.

Measured with `torch.profiler(profile_memory=True)` peak live CPU tensor
bytes during one forward (`self_cpu_memory_usage` timeline), `M=2048`,
`K=4096`, `N=2048`, FP16 input and bias, group size 128, on the same CPU host:

| Layout / groups | Before | After | Reduction |
| --- | ---: | ---: | ---: |
| Dense, symmetric | 80.01 MiB | 33.00 MiB | 58.8% |
| Dense, asymmetric | 82.12 MiB | 25.00 MiB | 69.6% |
| Ragged dense, symmetric | 100.00 MiB | 33.06 MiB | 66.9% |
| Ragged dense, asymmetric | 100.00 MiB | 25.06 MiB | 74.9% |
| Flat per-group widths, symmetric | 80.01 MiB | 33.06 MiB | 58.7% |
| Flat per-group widths, asymmetric | 82.12 MiB | 25.06 MiB | 69.5% |

The remaining symmetric peak is the FP32 output plus one FP32 group product;
the remaining asymmetric peak is the FP32 output plus the FP16 result cast.
Both are the minimum required to preserve the exact per-group reduction and
one output rounding.

Wall-clock latency on the same host with 4 CPU threads, alternating baseline
and candidate order in one process, `K=4096`, `N=1024`, FP16 input and bias,
group size 128:

| Layout / regime | M | Symmetric before | Symmetric after | Asymmetric before | Asymmetric after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense decode | 1 | 0.921 ms | 0.920 ms | 2.164 ms | 2.066 ms |
| Dense decode | 16 | 13.068 ms | 13.070 ms | 4.771 ms | 4.676 ms |
| Dense prefill | 512 | 406.88 ms | 403.03 ms | 34.95 ms | 31.46 ms |
| Flat decode | 1 | 0.966 ms | 0.966 ms | 2.239 ms | 2.129 ms |
| Flat decode | 16 | 14.841 ms | 14.521 ms | 4.053 ms | 3.846 ms |
| Flat prefill | 512 | 460.14 ms | 456.62 ms | 26.04 ms | 23.88 ms |

The shared host was under concurrent load; the symmetric cells stay within
2.2% and the asymmetric cells are 2-10% faster because the second FP32 output
plane and bias copy are gone.  Process CPU time for the `M=1` symmetric
decode cell was 4.038 ms before and 4.008 ms after for FP16 (4.018 / 4.003 ms
for FP32), confirming the small-batch path does not regress decode.

The regression tests live in
[tests/kernels/test_torch_int8_activation_scratch.py](../tests/kernels/test_torch_int8_activation_scratch.py).
On unmodified base `9af52cb0e` the six large-batch peak tests fail (for example
`flat asym=True` peaks at 30.54 MB against a 16.78 MB budget); the other 57
oracle, edge and autocast cases pass.  After the change all 63 cases pass.
The streaming FP32 asymmetric path can differ from the old strided matmul by
at most 1.5e-5 (two output ulps) because the shared scratch is contiguous;
all symmetric and FP16/BF16 cases are bitwise equal, and every case meets the
independent FP64 oracle bound.

## Torch INT8 repack and symmetric group scratch

The checkpoint-to-INT8 repack and the symmetric Torch INT8 forward are the two
remaining full-layer scratch sites in `torch_int8.py`.  `transform_cpu` used to
widen the whole packed checkpoint into an INT32 shift plane, cast it to INT16,
mask it, reorder every channel through a full `index_select`, and then
subtract the zero point into a second full INT8 plane.  A 4096x14336 layer
therefore held several 8-bit-equivalent planes while the final runtime layout
was still being assembled.  Symmetric `Int8PackedModule.forward` called
`aten::_weight_int8pack_mm` over every output column at once, holding one full
`[rows, out_features]` FP32 group product beside the FP32 accumulator.  The
asymmetric path also materialized a `[rows, tile]` product before adding it
into the accumulator.

```mermaid
flowchart TD
    subgraph OLD["Before: full-layer repack planes"]
        Q0["packed qweight"] --> R0["bitwise shift to full INT32 plane"]
        R0 --> C0["cast and mask to full INT16 plane"]
        C0 --> S0["index_select full ordered INT16 plane"]
        S0 --> G0["group panels and subtract 128 to INT8"]
    end
```

```mermaid
flowchart TD
    A["transform_cpu"] --> B["allocate ordered signed-INT8 rows"]
    B --> C["slice packed rows under 8 MiB"]
    C --> D["decode chunk to signed INT8 residual"]
    D --> E["index_copy_ into inverse permutation rows"]
    E --> F{"more packed rows?"}
    F -- yes --> C
    F -- no --> G["assemble dense or flat group panels"]
    G --> H["_write_group_buffers, release ordered plane"]
    H --> I["verify checkpoint inverse in bounded column tiles"]
```

The ordered buffer is preallocated once and each packed-row chunk is scattered
through the inverse channel permutation, so no second full-layer INT16 plane is
materialized.  Padding slots keep the previous `-128` sentinel so the stored
bytes are bitwise identical to the old full-plane formula.  The symmetric
group product is now reduced in output-column tiles bounded by
`_INT8_GROUP_PRODUCT_BYTES` (16 MiB) and copied or added straight into the
single FP32 accumulator; the asymmetric tile writes through `torch.mm(...,
out=...)` / `Tensor.addmm_` instead of allocating a temporary product.

```mermaid
flowchart LR
    subgraph OLD2["Before: full group product"]
        A0["group activations"] --> B0["_weight_int8pack_mm rows x N FP32"]
        B0 --> C0["add to rows x N FP32 accumulator"]
        D0["asymmetric decoded tile"] --> E0["matmul rows x tile FP32"]
        E0 --> F0["add into accumulator slice"]
    end
```

```mermaid
flowchart LR
    subgraph NEW2["After: bounded column tiles and in-place accumulation"]
        A1["group activations"] --> B1{"rows x N x 4 over 16 MiB?"}
        B1 -- no --> C1["one full product, add in place"]
        B1 -- yes --> D1["slice output columns to budget"]
        D1 --> E1["_weight_int8pack_mm per column tile"]
        E1 --> F1["copy or add into shared FP32 output"]
        G1["asymmetric decoded tile"] --> H1["mm out= or addmm_ into output slice"]
    end
```

Measured on the shared host CPU (AMD sample, 8 Torch intra-op threads, torch
2.15.0+cu132).  Peak is live tensor bytes allocated during one call, with
pre-existing checkpoint buffers excluded, and includes the resulting layout or
output.  Latency is the median of five alternating baseline/candidate rounds
(four for `M=2048`) in one process, FP16 input and bias, group size 128.

| Operation | Shape | Before (MiB) | After (MiB) | Saved (MiB) |
| --- | --- | ---: | ---: | ---: |
| `transform_cpu` | 4096 x 4096 | 112.31 | 43.38 | 68.93 (61.4%) |
| `transform_cpu` | 4096 x 14336 | 392.94 | 118.22 | 274.72 (69.9%) |
| symmetric forward, M=2048 | 4096 x 4096 | 65.00 | 49.00 | 16.00 (24.6%) |
| symmetric forward, M=2048 | 4096 x 14336 | 225.00 | 169.00 | 56.00 (24.9%) |
| asymmetric forward, M=2048 | 4096 x 4096 | 49.00 | 49.00 | 0.00 |
| symmetric forward, M=1 | 4096 x 4096 | 0.05 | 0.05 | 0.00 |
| asymmetric forward, M=1 | 4096 x 4096 | 0.16 | 0.16 | 0.00 |

| Regime | M | Symmetric before | Symmetric after | Asymmetric before | Asymmetric after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Decode | 1 | 1.66 ms | 1.67 ms | 9.13 ms | 8.76 ms |
| Decode | 16 | 25.97 ms | 25.37 ms | 37.42 ms | 32.55 ms |
| Prefill | 512 | 861.39 ms | 861.63 ms | 81.02 ms | 64.09 ms |
| Prefill | 2048 | 3614.08 ms | 3538.87 ms | 167.63 ms | 159.65 ms |

The checkpoint repack also ran faster at the measured size (73.43 ms before,
56.82 ms after).  Decode is structurally unchanged: its `rows x N x 4` product
stays under the 16 MiB budget, and the symmetric cells are within the shared
host's run-to-run spread.  The asymmetric cells are 4-21% faster because the
temporary tile product and separate accumulation pass are gone.  The remaining
symmetric peak is the FP32 accumulator plus the final FP16 output cast; both
are required for one rounding across the per-group reduction.

The regression tests live in
[tests/kernels/test_torch_int8_repack_scratch.py](../tests/kernels/test_torch_int8_repack_scratch.py).
On unmodified base `origin/main` 9 of 11 cases fail at their intended
assertions: the four repack cases exceed the 55 MiB budget (56.19 to 90.36
MiB), the symmetric prefill exceeds 56 MiB (65.00 MiB), and four odd-width
cases show only two kernel launches instead of the column-tiled count.  The
width-one control cases pass on both.  After the change all 11 pass, including
bitwise equality between tiled and single-call products and FP64 oracle
bounds.

## Portable CPU int4pack forward and decode scratch

The portable CPU GPTQ/AWQ linears (`TorchFusedLinear`, `TorchAtenLinear`,
`TorchCpuAvx512Linear`, and their AWQ variants) keep their packed weights
resident and decode only for the current call. Three per-call scratch paths
were unbounded or duplicated:

1. **Biased fused epilogue.** `_fused_bias_epilogue`
   (`torch_fused.py:149`) replaces the out-of-place
   `(product.float() + bias).to(dtype)` expression in the four ATen/fused
   kernels (`torch_fused.py:920`, `torch_fused_awq.py:679`,
   `torch_aten_kernel.py:694`, `torch_aten_kernel_awq.py:544`). The FP32
   product is the wide plane; the bias is added in place on it and the output
   is rounded once. An FP64 bias still promotes the sum before that cast.
2. **Dense runtime decode.** `runtime_int4pack_dense_weight`
   (`_cpu_int4pack_layout.py:192`) and the AVX512 decoders
   (`torch_cpu_avx512.py:341`, `torch_cpu_avx512_awq.py:284`) fill the output
   weight one bounded input-row tile at a time, broadcasting each group's
   scale and zero row. `dense_decode_rows_per_tile`
   (`_cpu_int4pack_layout.py:55`) caps one tile at 8 MiB of decode-dtype
   values.
3. **Casting int4pack temporary.** `_int4pack_mm_cast_op`
   (`torch_fused.py:179`) releases the widened activation and metadata before
   casting the FP32 product to the activation dtype (`torch_fused.py:213`).

### Old and new tensor lifecycle

#### Biased fused epilogue

```mermaid
flowchart LR
    subgraph OLD_BIAS["Before: out-of-place bias epilogue"]
        X0["x"] --> OP0["fused int4pack product"]
        OP0 --> P0["FP32 product plane"]
        P0 --> ADD0["product + bias<br/>new FP32 plane"]
        ADD0 --> CAST0["to activation dtype<br/>new output plane"]
        P0 -.-> PEAK0["three full planes live"]
        ADD0 -.-> PEAK0
    end
```

```mermaid
flowchart LR
    subgraph NEW_BIAS["After: in-place bias epilogue"]
        X1["x"] --> OP1["fused int4pack product"]
        OP1 --> P1["FP32 product plane"]
        P1 --> ADD1["out.add_(wide_bias)<br/>in place"]
        ADD1 --> CAST1["to activation dtype<br/>one output plane"]
        P1 -.-> PEAK1["product plane reused"]
        ADD1 -.-> PEAK1
    end
```

```mermaid
flowchart TD
    A["_fused_bias_epilogue"] --> B{"wide bias dtype?"}
    B -- "FP64" --> C["out.to(float64)<br/>add in place"]
    B -- "FP16, BF16 or FP32" --> D["out.float() if needed<br/>add in place"]
    C --> E{"target dtype differs?"}
    D --> E
    E -- "yes" --> F["cast once to target dtype"]
    E -- "no" --> G["return wide product"]
```

Dispatch and failure boundaries are unchanged:

```mermaid
flowchart TD
    START["portable CPU int4pack linear"] --> VALID{"_validate widths and group?"}
    VALID -- "no" --> VERR["raise validation error"]
    VALID -- "yes" --> LOCK{"forward dtype lock?"}
    LOCK -- "no" --> LERR["raise forward-dtype error"]
    LOCK -- "yes" --> GRAD{"grad-requiring operand?"}
    GRAD -- "yes" --> DENSE["dense runtime decode"]
    GRAD -- "no" --> FUSED["fused int4pack forward"]
    DENSE --> META{"metadata covers packed weight?"}
    META -- "no" --> MERR["raise metadata error"]
    META -- "yes" --> OUT["call-local weight"]
    FUSED --> OUT2["output"]
```

#### Dense runtime decode

```mermaid
flowchart LR
    subgraph OLD_DEC["Before: full-plane dense decode"]
        Q0["packed qweight"] --> C0["codes [out, in] uint8"]
        S0["scales"] --> R0["repeat_interleave<br/>full [in, out] plane"]
        Z0["qzeros"] --> RZ0["repeat_interleave<br/>full [in, out] plane"]
        C0 --> T0["codes.t().to(dtype)<br/>full [in, out] plane"]
        T0 --> SUB0["subtract zero plane"]
        RZ0 --> SUB0
        SUB0 --> MUL0["multiply scale plane"]
        R0 --> MUL0
    end
```

```mermaid
flowchart LR
    subgraph NEW_DEC["After: bounded input-row tiles"]
        Q1["packed qweight"] --> C1["codes [out, in] uint8"]
        C1 --> TILE1["row tile <= 8 MiB"]
        S1["group scale row"] --> TILE1
        Z1["group zero row"] --> TILE1
        TILE1 --> FILL1["copy into output weight [in, out]"]
        FILL1 --> NEXT{"more rows?"}
        NEXT -- "yes" --> TILE1
        NEXT -- "no" --> OUT1["return call-local dense weight"]
    end
```

#### Casting int4pack temporary

```mermaid
flowchart LR
    subgraph OLD_CAST["Before: casting int4pack op"]
        A0["x half"] --> XC0["x.to(FP32)"]
        M0["scales_and_zeros"] --> MC0["to compute dtype"]
        XC0 --> G0["aten::_weight_int4pack_mm_for_cpu"]
        MC0 --> G0
        G0 --> O0["FP32 product"]
        O0 --> C0["cast to output dtype<br/>activation plane still live"]
    end
```

```mermaid
flowchart LR
    subgraph NEW_CAST["After: casting int4pack op"]
        A1["x half"] --> XC1["x.to(FP32)"]
        M1["scales_and_zeros"] --> MC1["to compute dtype"]
        XC1 --> G1["aten::_weight_int4pack_mm_for_cpu"]
        MC1 --> G1
        G1 --> O1["FP32 product"]
        G1 --> REL1["release widened operands"]
        REL1 --> C1["cast to output dtype"]
        O1 --> C1
    end
```

The dispatch predicates and failure paths are unchanged: ragged or
misaligned shapes are still rejected by `_validate`, a second activation dtype
on one module still raises the forward-dtype lock, and a grad-requiring call
still selects the call-local dense fallback. No decoded weight is cached.

| Area | Before | After | Code |
| --- | --- | --- | --- |
| Biased fused epilogue | `product.float() + bias` allocated a second FP32 plane, then the output cast held both | Bias added in place on the wide product, one output cast | `torch_fused.py:149`, `torch_fused.py:920`, `torch_fused_awq.py:679`, `torch_aten_kernel.py:694`, `torch_aten_kernel_awq.py:544` |
| ATen/fused runtime decode | `repeat_interleave` expanded scales and zeros to full `[in, out]` planes beside `codes.t().to(dtype)` | Bounded input-row tiles broadcast the group rows | `_cpu_int4pack_layout.py:192`, `_cpu_int4pack_layout.py:280` |
| AVX512 GPTQ decode | Full `index_select` zero/scale planes, full subtract and multiply planes | Bounded input-row tiles | `torch_cpu_avx512.py:341`, `torch_cpu_avx512.py:393` |
| AVX512 AWQ decode | Full `index_select` zero/scale planes, full FP32 weight plane | Bounded input-row tiles | `torch_cpu_avx512_awq.py:284`, `torch_cpu_avx512_awq.py:331` |
| Casting int4pack op | Widened activation and metadata stayed live through the output cast | Widened operands released before the cast | `torch_fused.py:179`, `torch_fused.py:213` |
| Retained state | Packed qweight, qzeros, scales, and bias | Unchanged; dense weights remain call-local | n/a |

### Measured impact

Run on the same host (AMD Eng Sample `100-000001458-01`, 320 logical CPUs,
AVX512-BF16 available), torch `2.15.0+cu132`, `torch.set_num_threads(32)`.
Peak is the median of three RSS-delta samples per call after `malloc_trim(0)`;
latency is the median of 10 calls after two warmups. Output SHA-256 prefixes
matched between the base and candidate runs for every row.

```bash
python scripts/bench_cpu_int4pack_memory.py --threads 32 --warmup 2 --iters 10 --peak-repeats 3
```

Base commit `9af52cb0ebceb27fb052a6f565670ca180663102`:

| Case (shape) | Family | Peak MiB before | Peak MiB after | Latency ms before | Latency ms after |
| --- | --- | ---: | ---: | ---: | ---: |
| bias BF16 prefill `2048x1024->4096` | fused | 79.24 | 47.07 | 468.73 | 465.35 |
| bias BF16 prefill | aten | 80.02 | 47.60 | 468.27 | 463.78 |
| bias BF16 prefill | fused_awq | 79.68 | 47.97 | 469.09 | 482.16 |
| bias BF16 prefill | aten_awq | 87.91 | 55.82 | 464.83 | 488.53 |
| bias BF16 prefill (native bias) | avx | 16.02 | 16.02 | 3.53 | 3.38 |
| bias BF16 prefill (native bias) | avx_awq | 16.01 | 16.01 | 3.35 | 3.15 |
| bias FP32 prefill `2048x1024->4096` | fused | 63.16 | 32.02 | 469.90 | 490.23 |
| bias FP32 prefill | fused_awq | 63.91 | 32.02 | 471.19 | 489.76 |
| cast BF16 prefill `2048x2048->4096` | fused | 63.43 | 48.00 | 929.08 | 958.26 |
| cast BF16 prefill | aten | 63.98 | 48.00 | 929.68 | 975.55 |
| cast BF16 prefill | fused_awq | 63.86 | 48.00 | 966.02 | 932.89 |
| cast BF16 prefill | aten_awq | 63.89 | 48.00 | 965.55 | 951.52 |
| dense decode `2048->4096` | fused | 105.34 | 27.74 | 33.98 | 17.92 |
| dense decode | aten | 104.99 | 27.21 | 34.12 | 18.18 |
| dense decode | avx | 143.95 | 45.52 | 47.15 | 14.11 |
| dense decode | fused_awq | 186.14 | 47.16 | 43.98 | 28.82 |
| dense decode | aten_awq | 186.13 | 48.20 | 43.27 | 29.47 |
| dense decode | avx_awq | 144.04 | 26.88 | 28.15 | 5.23 |
| grad fallback `2048x2048->4096` | fused | 120.11 | 107.96 | 55.11 | 56.10 |
| grad fallback | aten | 122.20 | 107.96 | 53.07 | 56.12 |
| grad fallback | avx | 146.53 | 92.60 | 67.35 | 38.00 |
| grad fallback | fused_awq | 186.15 | 93.95 | 65.75 | 52.83 |
| grad fallback | aten_awq | 186.15 | 84.63 | 60.37 | 50.57 |
| grad fallback | avx_awq | 146.04 | 59.05 | 39.38 | 20.53 |

Decode-M=1 cases (`bias_bf16_decode`, `bias_fp32_decode`,
`cast_bf16_decode`) stay below 0.1 MiB and under 1 ms for the biased/cast
classes; the AVX512 native-bias decode stays near 0.01 MiB. Run-to-run
latency noise on the shared host is about ±5% for the prefill cells; the
decode speedups and peak reductions are well outside that noise.

The regression tests are in
[`tests/kernels/test_cpu_int4pack_scratch_memory.py`](../tests/kernels/test_cpu_int4pack_scratch_memory.py).
On the unmodified base commit, the 20 peak-bound nodes fail with the old
numbers (bias half 80 MiB, FP32 64 MiB, profiler-tree decode 80/144/160 MiB,
RSS cast 62.6–64.0 MiB);
all 77 nodes pass after the change, and every result matches the removed
formulation bitwise.

### Bounded checkpoint decode and tiled AVX512 unpack

Two transient planes still escaped the earlier bounded decode work:

1. **Checkpoint-layout GPTQ decode.** Before the first fused inference
   forward installs a runtime layout, `TorchFusedLinear`,
   `TorchAtenLinear` and `TorchCpuAvx512Linear` call the inherited
   `PackableQuantLinear.dequantize_weight` for grad/training fallbacks.
   That decoder materialized the full `[in_features, out_features]` code
   plane, both gathered zero/scale planes, the difference plane and the
   product plane beside the returned weight. `bounded_checkpoint_gptq_weight`
   (`_cpu_int4pack_layout.py:328`) now decodes the same continuous 4-bit
   checkpoint packing in bounded input-row chunks, keeping the base decoder
   as fallback for any layout it does not own. The fused and ATen dense hooks
   route through it, and the AVX512 checkpoint branch delegates to it before
   `super().dequantize_weight`. A live transformed AVX512 layout still takes
   the subclass decoder.
2. **Transformed AVX512 unpack.** `unpack_hf_int4`
   (`torch_cpu_avx512.py:72`) always unpacked every input row into a full
   `[out_features, in_features]` byte plane before the bounded per-group
   affine decode. The AVX512 GPTQ and AWQ `dequantize_weight` methods now
   unpack one even-aligned input-row window at a time, capped at a 2 MiB
   packed-code budget (`_AVX512_UNPACK_TILE_BYTES`,
   `torch_cpu_avx512.py:32`). Each window is then consumed by the existing
   bounded per-group affine tile, and the window is released before the next
   unpack. Odd input widths retain the full-unpack fallback.

The forward dtype selection, deterministic row order, packed buffer layout,
dispatch predicates and retained state are unchanged. No dense weight or
unpacked code plane outlives the call.

#### Checkpoint decode old and new flow

```mermaid
flowchart LR
    subgraph OLD_CHECKPOINT["Before: full-plane checkpoint decode"]
        Q0["qweight"] --> C0["codes [in, out] uint8"]
        G0["g_idx"] --> Z0["index_select<br/>full zero plane"]
        S0["scales"] --> SP0["index_select<br/>full scale plane"]
        C0 --> SUB0["subtract full zero plane"]
        Z0 --> SUB0
        SUB0 --> MUL0["multiply full scale plane"]
        SP0 --> MUL0
    end
```

```mermaid
flowchart LR
    subgraph NEW_CHECKPOINT["After: bounded checkpoint row tiles"]
        Q1["qweight"] --> C1["unpacked code tile<br/>bounded to 8 MiB budget"]
        G1["g_idx"] --> GATHER1["gather group zero and scale rows"]
        C1 --> VALUE1["subtract and multiply in tile"]
        GATHER1 --> VALUE1
        VALUE1 --> COPY1["copy into preallocated output"]
        COPY1 --> MORE1{"more rows?"}
        MORE1 -- "yes" --> C1
        MORE1 -- "no" --> OUT1["return call-local dense weight"]
    end
```

#### Transformed AVX512 decode old and new flow

```mermaid
flowchart LR
    subgraph OLD_AVX["Before: full-plane AVX512 unpack"]
        P0["packed qweight"] --> U0["unpack_hf_int4<br/>all input rows"]
        U0 --> CODES0["codes [out, in] uint8"]
        CODES0 --> TILE0["per-group affine tile"]
        S0["scales and qzeros"] --> TILE0
        TILE0 --> W0["copy into output weight"]
    end
```

```mermaid
flowchart LR
    subgraph NEW_AVX["After: windowed AVX512 unpack"]
        P1["packed qweight"] --> W1["packed row window<br/>at most 2 MiB"]
        W1 --> U1["unpack_hf_int4<br/>row_start and row_stop"]
        U1 --> CODES1["codes [out, window] uint8"]
        CODES1 --> TILE1["per-group affine tile"]
        S1["scales and qzeros"] --> TILE1
        TILE1 --> OUT1["copy into output weight"]
        TILE1 --> MORE1{"more windows?"}
        MORE1 -- "yes" --> W1
        MORE1 -- "no" --> DONE1["return call-local dense weight"]
    end
```

#### Measured impact

The same host and torch build as above, `torch.set_num_threads(16)`,
warmup 2, 5 measured iterations and 3 peak repeats. Peak is the RSS delta
after `malloc_trim(0)`; latency is the median. Base commit is
`d89fe9611`; the candidate adds the bounded checkpoint and windowed AVX512
decoders. The output SHA-256 prefixes matched between arms for every row.

```bash
PYTHONPATH=$PWD /root/venv/bin/python scripts/bench_cpu_int4pack_memory.py \
  --threads 16 --warmup 2 --iters 5 --peak-repeats 3 \
  --cases decode,checkpoint_decode,grad_decode_cold,grad_prefill_cold,grad_forward \
  --families fused,aten,avx,avx_awq
```

| Case (shape) | Family | Peak MiB before | Peak MiB after | Latency ms before | Latency ms after |
| --- | --- | ---: | ---: | ---: | ---: |
| checkpoint decode `2048->4096` | fused | 80.32 | 24.12 | 18.71 | 1.91 |
| checkpoint decode | aten | 79.36 | 24.62 | 16.53 | 2.28 |
| checkpoint decode | avx | 80.46 | 24.82 | 17.78 | 1.95 |
| cold grad decode `1x2048->4096` | fused | 80.64 | 57.03 | 23.58 | 8.40 |
| cold grad decode | aten | 80.64 | 57.03 | 22.22 | 7.69 |
| cold grad decode | avx | 80.64 | 57.03 | 21.32 | 7.58 |
| cold grad prefill `2048x2048->4096` | fused | 136.65 | 105.03 | 50.61 | 37.72 |
| cold grad prefill | aten | 136.65 | 105.03 | 49.85 | 45.43 |
| cold grad prefill | avx | 136.65 | 105.03 | 46.21 | 46.32 |
| transformed decode `2048->4096` | avx | 45.91 | 39.73 | 14.80 | 12.17 |
| transformed decode | avx_awq | 28.51 | 21.18 | 4.61 | 3.56 |
| warm grad fallback `2048x2048->4096` | avx | 92.60 | 89.10 | 49.07 | 50.63 |

Profiler allocation-tree peaks on the 2048×4096 regression fixtures confirm
the same bounds: checkpoint decode falls from 48.08 MiB to 24.05 MiB, AVX512
GPTQ transformed decode from 44.02 MiB to 36.02 MiB, and AVX512 AWQ
transformed decode from 27.02 MiB to 19.02 MiB. AWQ checkpoint decode was
already tiled by `dequantize_gemm` and keeps its prior 31.4 MiB peak. The
shared host showed latency noise on the warm `avx_awq` cell; the bounded
unpack cell above and the deterministic profiler peaks are outside that
noise.

The regression tests are in
[`tests/kernels/test_cpu_int4pack_scratch_memory.py`](../tests/kernels/test_cpu_int4pack_scratch_memory.py):
`test_checkpoint_dense_decode_peak_and_bitwise` covers GPTQ fused/ATen/AVX
with and without `desc_act`, `test_avx512_tiled_unpack_decode_peak_and_bitwise`
covers AVX GPTQ/AWQ, `test_unpack_hf_int4_row_slice_matches_full` pins the
row-range contract, and `test_bounded_checkpoint_gptq_weight_matches_base`
checks bitwise parity across `desc_act`, `num_itr` and five decode dtypes. On
the base commit the new peak assertions fail at the old 48.08 / 44.02 / 27.02
MiB peaks; the candidate passes all 106 nodes in this file and the existing
gradient suites.

### Kernel contract

| Field | Value |
| --- | --- |
| Operation | 4-bit GPTQ/AWQ dequantization and GEMM through `aten::_weight_int4pack_mm_for_cpu` or the AVX512-BF16 extension GEMM, with an FP32 wide bias epilogue for half products |
| Regimes | Small-M decode (M=1) and large-M prefill (M=2048) on real layer widths; dense fallback decode for grad/export at any M |
| Dispatch domain | Unchanged: `TorchFusedLinear`/`TorchFusedAwqLinear` use the fused op; `TorchAtenLinear`/`TorchAtenAwqLinear` use local ATen int4pack; AVX512 classes use `int4_qzero_group_scaled_cpu`; grad-requiring calls take the dense fallback; invalid group/out widths still raise from `_validate` |
| Layouts | Unchanged packed `qweight`/`qzeros`/`scales`; see [Torch Fused INT4 transformations](torch_fused_int4_transformations.md) |
| Numerics | Bit-exact against the removed full-plane decode formula for every tested dtype/group/`desc_act` cell, including the bounded checkpoint GPTQ decode and windowed AVX512 unpack; bias epilogue keeps FP32/FP64 promotion and one output rounding; forward dtype contract unchanged |
| Determinism | Elementwise decode and bias add have no reductions, atomics, or tie ordering; repeated runs are bitwise identical |
| Arch coverage | CPU x86-64 with AVX512-BF16 for the AVX classes and ATen int4pack for the fused/ATen classes; XPU path unchanged and not re-run here |
| Resources | Runtime decode scratch is bounded by one 8 MiB row tile, or a 2 MiB packed-code unpack window plus the per-group affine tile, beside the call-local output weight; no dense weight is retained after the call |
| Runtime contract | `SUPPORTS_GRAPH_CAPTURE` and compile levels unchanged; compiled CPU grad tests pass; no new environment switch or global state |
| Selectability | Existing `backend=` selections and `dequantize_model` paths unchanged; forced dense fallback remains `backend="gptq_torch"` for unsupported shapes |

## AVX512-BF16 INT4 recovery scratch

The AVX512-BF16 INT4 group-scaled CPU kernel normally reduces BF16
activations against integer residuals and applies each group's FP32 scale.
Its rare recovery path (`gemm_int4` in
`gptqmodel_ext/int4_qzero_group_scaled_cpu/int4_qzero_group_scaled.cpp`) takes
over when the input contains a BF16 subnormal or the native output contains a
non-finite value. That path previously materialised two full planes on top of
the call-local output:

1. `input.to(torch::kDouble)` built the entire `[M, K]` FP64 activation, which
   grows without bound with batch rows.
2. For every 128-column weight tile, `repeat_interleave` expanded `zeros` and
   `absmax` into separate `[128, K]` FP64 planes, and `codes`, `restored` and
   the intermediate subtract/multiply results each allocated again.

`gemm_int4` now allocates one reusable activation row buffer capped at 64 MiB
(`input_tile_bytes`), one reusable `[min(128, N), K]` FP64 decoded-weight tile,
and broadcasts each group's zero point and scale in place over that tile. Row
chunks only split the `M` dimension, so the `K` reduction and 128-column tile
order are unchanged and every output stays bitwise equal to the previous
formulation. No scratch is retained after the call.

```mermaid
flowchart LR
    subgraph OLD_RECOVERY["Before: full-width FP64 recovery"]
        IN0["BF16 activation M x K"] --> W0["FP64 cast M x K"]
        W0 --> MM0["matmul per 128-column tile"]
        WT0["packed weight tile"] --> D0["FP64 decoded 128 x K"]
        Z0["qzeros and scales"] --> E0["repeat_interleave<br/>128 x K planes each"]
        E0 --> D0
        D0 --> MM0
        MM0 --> OUT0["BF16 output"]
    end
```

```mermaid
flowchart LR
    subgraph NEW_RECOVERY["After: reusable bounded row and column scratch"]
        IN1["BF16 activation"] --> R1["copy rows into reusable FP64 buffer<br/>at most 64 MiB"]
        R1 --> MM1["matmul against 128-column tile"]
        WT1["packed weight tile"] --> D1["reusable FP64 decoded tile<br/>min(128, N) x K"]
        Z1["qzeros and scales"] --> B1["in-place group broadcast<br/>no expanded planes"]
        B1 --> D1
        D1 --> MM1
        MM1 --> OUT1["copy BF16 output slice"]
        MM1 --> MORE1{"more column tiles or rows?"}
        MORE1 -- "yes" --> WT1
        MORE1 -- "no" --> DONE1["return"]
    end
```

| Area | Before | After | Code |
| --- | --- | --- | --- |
| Activation cast | Full `[M, K]` FP64 copy, growing with `M` | One reusable row buffer capped at 64 MiB, filled per row chunk | `int4_qzero_group_scaled.cpp` |
| Weight tile | New `[128, K]` FP64 decode per tile | One reusable `[min(128, N), K]` FP64 tile | `int4_qzero_group_scaled.cpp` |
| Group metadata | `repeat_interleave` expanded zeros and scales to `[128, K]` planes | In-place broadcast `sub_`/`mul_` over the decoded tile | `int4_qzero_group_scaled.cpp` |
| Arithmetic | `(codes - zeros) * scales` then FP64 matmul | Same `(codes - zeros) * scales` and FP64 matmul per tile, row-chunked | `int4_qzero_group_scaled.cpp` |
| Retained state | None; scratch freed when the call returns | None; scratch freed when the call returns | n/a |

### Measured impact

Run on the same host (AMD Eng Sample `100-000001458-01`, 640 logical CPUs,
AVX512-BF16 available), torch `2.15.0+cu132`, `torch.set_num_threads(32)`.
The host was shared (load average about 16–20) and the GPU devices were idle;
this benchmark is CPU-only. Peak is the median of three RSS-delta samples per
call after `malloc_trim(0)`; latency is the median of seven calls after two
warmups. Each figure is the median of three alternating baseline/candidate
rounds. Output SHA-256 prefixes matched between the base and candidate runs
for every row.

```bash
python scripts/bench_int4_qzero_recovery_memory.py --threads 32 \
  --warmup 2 --iters 7 --peak-repeats 3
```

Base commit `0a5626e29` (the kernel, caller and test sources are unchanged in
this PR's parent `d3a65edb9`):

| Case (shape) | Trigger | Peak MiB before | Peak MiB after | Latency ms before | Latency ms after |
| --- | --- | ---: | ---: | ---: | ---: |
| decode GPTQ `1x4096->4096` | subnormal | 17.82 | 5.85 | 22.13 | 19.43 |
| decode AWQ `1x4096->4096` | subnormal | 17.82 | 5.85 | 19.63 | 19.08 |
| prefill GPTQ `512x4096->4096` | subnormal | 42.28 | 25.81 | 51.31 | 46.74 |
| prefill AWQ `512x4096->4096` | subnormal | 42.28 | 25.82 | 49.84 | 42.27 |
| prefill GPTQ `2048x4096->4096` | subnormal | 101.79 | 87.82 | 92.60 | 92.31 |
| prefill AWQ `2048x4096->4096` | subnormal | 103.79 | 87.82 | 91.15 | 92.92 |
| prefill GPTQ `2048x4096->4096` | overflow | 103.79 | 87.82 | 102.68 | 96.21 |
| prefill GPTQ `2048x4096->512` | subnormal | 87.79 | 73.82 | 19.24 | 18.10 |
| prefill GPTQ `4096x4096->512` | subnormal | 153.79 | 75.82 | 36.75 | 28.97 |
| prefill GPTQ `4096x4096->512` | overflow | 153.79 | 75.82 | 39.27 | 33.67 |
| normal GPTQ `512x4096->4096` (control) | normal | 4.00 | 4.00 | 2.01 | 1.92 |

The normal AVX512-BF16 path is unchanged. On the recovery path the peak grows
with `M` in the old implementation (153.79 MiB at `M=4096`) and is bounded by
the 64 MiB row buffer in the new implementation (75.82 MiB at `M=4096`).
Run-to-run latency noise on the shared host is about ±10%; no recovery row
showed a consistent regression.

The regression tests are in
[`tests/kernels/test_cpu_avx512_recovery_scratch.py`](../tests/kernels/test_cpu_avx512_recovery_scratch.py).
On the unmodified base commit, the 20 peak-bound nodes fail with the old
numbers (17.8–153.8 MiB), while the 38 correctness nodes pass; all 58 nodes
pass after the change, and every output matches an independent FP64 Torch
oracle or a deterministic expected result bitwise.

## CDQuant and ReCast quantization scratch

CDQuant and ReCast quantize one projection at a time, so their transient peak
is set by the solver and grid-search planes rather than retained weights. Four
quantization-time allocations dominated that peak:

1. CDQuant `_build_owc_candidates` materialized separate quotient, rounded-code,
   decoded-grid and residual planes for every clipping candidate and every
   group. `_initial_gamma_indices` and `_refine_gamma_indices` then allocated a
   second full candidate plane to multiply a residual by itself.
2. CDQuant's damping path built `hessian + lam * torch.eye(columns)` in
   `cdquant_gradient`, `_recompute_gradient`, `_cd_steps`, `_bcd_steps` and the
   FP64 near-tie checks. That expression materialized an identity matrix, a
   scaled copy and a sum beside the Hessian. `_objective_pair` also rebuilt the
   `[rows, columns]` residual twice per call, once for the gradient and once for
   the projection.
3. `solve_cdquant_weight` collected every row chunk in lists and concatenated
   them with `torch.cat`, holding a full work-dtype decode beside the output
   cast. `CDQuant.quantize_weight` evaluated
   `work_weight * (work_weight @ hessian)` as full FP64 planes to obtain one
   scalar calibration energy.
4. ReCast `initialize_recast_grid` converted each candidate code plane to
   `int64` and back to the work dtype, and allocated quotient, decoded, squared
   and weighted-error planes for every `(zero, ratio)` pair while keeping
   `best_codes` in `int64`. `finalize_recast_quantization` converted the weight
   and Hessian and then `fixed_grid_gptq` cloned them again; the Hessian clone
   stayed live through `torch.linalg.inv` and `cholesky_upper`; signed tail
   groups padded codes through `torch.cat`; and the packed/decode intermediates
   stayed live while the FP32 decoded weight was allocated.

The optimized paths keep the same arithmetic order, candidate order and
selection ties. They reuse bounded work buffers in place, clone a damped
Hessian once without an identity matrix, write row chunks directly into
preallocated outputs, and compute FP64 energy and projection sums over bounded
row chunks. No scratch is retained on a task, layer or module after the call.

### Old and new tensor lifecycle

```mermaid
flowchart LR
    subgraph OLD_CD["Before: CDQuant per-candidate and full-plane staging"]
        direction TB
        W0["weight row chunk"] --> Q0["quotient plane"]
        Q0 --> C0["rounded code plane<br/>int64 or work dtype"]
        C0 --> D0["decoded grid plane"]
        D0 --> R0["residual plane"]
        R0 --> E0["separate product plane<br/>for initial error"]
        R0 --> U0["error plane then u plane"]
        H0["Hessian"] --> M0["identity matrix<br/>scaled identity then sum"]
        M0 --> G0["damped matrix"]
        CH0["row chunk results"] --> L0["chunk lists"]
        L0 --> CAT0["torch.cat work decode"]
        CAT0 --> CAST0["cast to output dtype"]
        EW0["FP64 work weight"] --> EP0["FP64 matmul and product planes"]
    end
    style Q0 fill:#ffccc7,stroke:#cf1322
    style D0 fill:#ffccc7,stroke:#cf1322
    style E0 fill:#ffccc7,stroke:#cf1322
    style M0 fill:#ffccc7,stroke:#cf1322
    style CAT0 fill:#ffccc7,stroke:#cf1322
    style EP0 fill:#ffccc7,stroke:#cf1322
```

```mermaid
flowchart LR
    subgraph NEW_CD["After: bounded CDQuant row chunks"]
        direction TB
        W1["weight row chunk"] --> Q1["one residual buffer<br/>divide, round and clamp in place"]
        Q1 --> C1["uint8 codes"]
        Q1 --> R1["decoded then residual in place"]
        R1 --> E1["product multiplied in place"]
        R1 --> U1["u plane reused by refinement"]
        H1["Hessian"] --> M1["clone plus diagonal add"]
        M1 --> G1["damped matrix"]
        S1["scales and codes"] --> O1["one residual plane<br/>for loss and projection"]
        CH1["row chunk"] --> OUT1["preallocated packed, grid and output"]
        CH1 --> P1["bounded FP64 projection chunk"]
        W1 --> EN1["bounded FP64 energy chunk"]
    end
    style Q1 fill:#d9f7be,stroke:#237804
    style O1 fill:#d9f7be,stroke:#237804
    style P1 fill:#d9f7be,stroke:#237804
    style EN1 fill:#d9f7be,stroke:#237804
```

```mermaid
flowchart LR
    subgraph OLD_RC["Before: ReCast candidate staging and duplicate ownership"]
        direction TB
        W0["weight group"] --> Q0["quotient plane"]
        Q0 --> C0["int64 candidate codes"]
        C0 --> D0["decoded work plane"]
        D0 --> E0["residual, square and weighted planes"]
        C0 --> B0["best codes in int64"]
        B0 --> OUT0["codes_out int64"]
        F0["finalize weight and Hessian"] --> CV0["to work dtype"]
        CV0 --> CL0["fixed_grid_gptq clone"]
        CL0 --> INV0["inverse and Cholesky factor<br/>Hessian clone still live"]
        T0["signed tail codes"] --> CAT0["padding tensor and torch.cat"]
        PACK0["packed codes and scales"] --> DEC0["decode while work planes live"]
    end
    style Q0 fill:#ffccc7,stroke:#cf1322
    style C0 fill:#ffccc7,stroke:#cf1322
    style E0 fill:#ffccc7,stroke:#cf1322
```

The two diagrams above describe the same boundary: candidate staging and the
finalize handoff. The new finalize path clones the mutable work inputs once,
releases the Hessian before the Cholesky factor, pads signed tails into one
preallocated buffer, and releases packing intermediates before decoding.

```mermaid
flowchart LR
    subgraph NEW_RC["After: ReCast reused buffers and single ownership"]
        direction TB
        W1["weight group"] --> Q1["reused quotient buffer<br/>round and clamp in place"]
        Q1 --> D1["reused decoded buffer"]
        D1 --> E1["reused error buffer"]
        Q1 --> B1["best codes in work dtype<br/>convert once per group"]
        B1 --> OUT1["codes_out int64"]
        F1["owned weight and Hessian clones"] --> INV1["Hessian released before factor"]
        INV1 --> FAC1["inverse then Cholesky factor"]
        T1["signed tail codes"] --> PAD1["preallocated padded buffer<br/>copy real columns"]
        PACK1["packed codes and scales"] --> REL1["release work and code planes"]
        REL1 --> DEC1["decode into result"]
    end
    style Q1 fill:#d9f7be,stroke:#237804
    style PAD1 fill:#d9f7be,stroke:#237804
    style REL1 fill:#d9f7be,stroke:#237804
```

| Tensor / plane | Before | After |
| --- | --- | --- |
| CDQuant candidate quotient, code, decoded and residual | Separate full candidate planes per group; `int64`/work conversion at assembly | One in-place residual buffer per group; `uint8` codes stored once |
| CDQuant initial error product | `(product * residual)` allocated a second candidate plane | `product.mul_(residual)` reuses the product plane |
| CDQuant refinement score | `((h @ block) * h)` and `(h * u_block)` each allocated a candidate plane | Product and linear planes reused in place |
| CDQuant damped Hessian | `hessian + lam * torch.eye(columns)` allocated identity, scaled identity and sum | One clone with `diagonal().add_(lam)`; no copy when `lam == 0` |
| CDQuant objective pair | Gradient call built a residual, then projection rebuilt `a`, `b` and `e` | One residual plane feeds loss and projection; `a`/`b` temporaries are released first |
| CDQuant solver row chunks | Chunk lists retained, then `torch.cat` decoded in work dtype and cast | Preallocated packed, scales, offsets and output buffers filled per chunk |
| CDQuant FP64 projection and energy | Full work-dtype decode cast and full FP64 product planes | Bounded row chunks (`_PROJECTION_CHUNK_ELEMENT_BUDGET`, `_ENERGY_CHUNK_ELEMENT_BUDGET`) |
| ReCast grid candidate codes | Per-candidate `int64` conversion, quotient, decoded and error planes | Reused work buffers; best codes stay in work dtype until one per-group `int64` conversion |
| ReCast finalize work inputs | `to(work)` then a second clone inside `fixed_grid_gptq` | One owned clone per mutable input; scales/zeros read-only |
| ReCast Hessian and Cholesky | Hessian clone stayed live while `inv` and `cholesky_upper` allocated their results | Hessian released before the Cholesky factor; inverse released after factorization |
| ReCast signed tail padding | Padding tensor plus `torch.cat` full copy | Preallocated padded buffer with real columns copied once |
| ReCast decode handoff | Work and code planes stayed live through decode | Packing intermediates released before decode |
| Retained state | No quantization scratch retained | Unchanged: no scratch or expanded weight cache retained |

### Measured impact

Measured on the shared host CPU (`AMD Eng Sample: 100-000001458-01`, 640
logical CPUs, Torch `2.15.0+cu132`, `torch.set_num_threads(8)`), with wall and
CPU times synchronized across repeated runs. Peak is the live-storage probe
peak for one call; latency is the median of repeated calls after warmup. The
host was shared with other workers, so latency includes host scheduling noise.

```bash
# Base worktree at 9b473d5e6e7bdce24dde677451d943606a9c0a16:
cd <base-tree>
PYTHONPATH=<base-tree> CUDA_VISIBLE_DEVICES="" \
  /root/venv/bin/python \
  tests/benchmark/bench_cdquant_recast_quant_memory.py \
  --threads 8 --save /tmp/cdquant_recast_base.pt

# This branch:
cd <branch-tree>
PYTHONPATH=<branch-tree> CUDA_VISIBLE_DEVICES="" \
  /root/venv/bin/python \
  tests/benchmark/bench_cdquant_recast_quant_memory.py \
  --threads 8 --load /tmp/cdquant_recast_base.pt
```

The `--load` run prints bitwise parity for every payload field. All
`codes`/`scales`/`offsets`/`quantized_weight` fields matched bitwise, and the
`relative` statistic matched exactly in every row.

| Scenario (CPU, 8 threads) | Peak before | Peak after | Peak change | Wall before | Wall after | Wall change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ReCast grid init, 128 x 1024, 4-bit asymmetric, group -1, FP32 | 5.51 MiB | **4.01 MiB** | -1.50 MiB (-27.3%) | 0.1550 s | 0.0726 s | -53.2% |
| ReCast GPTQ finalize, 512 x 513, 2-bit signed, group 128, FP32 | 12.62 MiB | **7.85 MiB** | -4.77 MiB (-37.8%) | 0.0308 s | 0.0285 s | -7.6% |
| CDQuant solve, 128 x 512, 2-bit, group -1, OWC only, FP32 | 41.96 MiB | **30.08 MiB** | -11.88 MiB (-28.3%) | 0.0340 s | 0.0134 s | -60.6% |
| CDQuant energy path, 2048 x 1024, 2-bit, group 128, gamma 2 | 124.55 MiB | **80.50 MiB** | -44.05 MiB (-35.4%) | 0.1083 s | 0.0870 s | -19.7% |
| CDQuant default path, 64 x 512, 2-bit, group 128, gamma 50, CD/BCD 4 | 15.12 MiB | **14.42 MiB** | -0.70 MiB (-4.6%) | 0.1947 s | 0.1678 s | -13.8% |

The last row's latency is the median of five alternating base/candidate
invocations with the same command (`--scenarios cdquant_default`), because the
single-pair host noise floor was about ±10% on this small shape; CPU-time
medians moved from 1.528 s to 1.344 s (-12.0%). For every other row the
latency medians come from the same paired `--save`/`--load` run.

The same script also ran the paired scenarios on one CUDA device
(`CUDA_VISIBLE_DEVICES=0`, NVIDIA GeForce RTX 4090, Torch `2.15.0+cu132`, shared
device). The probe peak and CUDA `max_memory_allocated - baseline` peak agree
except where cuBLAS workspace or allocator granularity adds a fixed few MiB:

```bash
cd <base-tree>
PYTHONPATH=<base-tree> CUDA_VISIBLE_DEVICES=0 \
  /root/venv/bin/python \
  tests/benchmark/bench_cdquant_recast_quant_memory.py \
  --device cuda --threads 8 --save /tmp/cdquant_recast_gpu_base.pt

cd <branch-tree>
PYTHONPATH=<branch-tree> CUDA_VISIBLE_DEVICES=0 \
  /root/venv/bin/python \
  tests/benchmark/bench_cdquant_recast_quant_memory.py \
  --device cuda --threads 8 --load /tmp/cdquant_recast_gpu_base.pt
```

| Scenario (RTX 4090) | Probe peak before | Probe peak after | CUDA peak before | CUDA peak after | Wall before | Wall after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ReCast grid init, 128 x 1024, 4-bit asymmetric | 5.51 MiB | **4.01 MiB** | 5.51 MiB | **4.01 MiB** | 0.0632 s | 0.0669 s |
| ReCast GPTQ finalize, 512 x 513, 2-bit signed | 12.62 MiB | **7.85 MiB** | 14.21 MiB | **13.19 MiB** | 0.0425 s | 0.0407 s |
| CDQuant solve, 128 x 512, 2-bit, group -1 | 41.96 MiB | **30.08 MiB** | 41.96 MiB | **38.07 MiB** | 2.20 ms | 2.12 ms |
| CDQuant energy path, 2048 x 1024, gamma 2 | 124.55 MiB | **80.50 MiB** | 124.55 MiB | **82.44 MiB** | 12.51 ms | 18.28 ms |
| CDQuant default path, 64 x 512, gamma 50, CD/BCD 4 | 15.12 MiB | **14.42 MiB** | 22.50 MiB | 22.55 MiB | 0.300 s | 0.329 s |

The GPU default row's wall time is the median of three alternating base and
candidate invocations; the single-pair range was 0.296-0.430 s and the GPU was
shared with other workers. The synthetic small-gamma energy row trades two
extra bounded row-chunk launches for the 34% CUDA peak reduction; the default
gamma-50 path does not add row chunks for its 64-row fixture. All GPU payload
fields matched the base bitwise as well.

The regression tests are in
[tests/test_cdquant_recast_quant_memory.py](../tests/test_cdquant_recast_quant_memory.py).
On unmodified base `9b473d5e6e7bdce24dde677451d943606a9c0a16`, five peak-bound
nodes fail at their intended assertions (for example ReCast grid init 5.51 MiB
against a 4.8 MB budget, CDQuant solve 21.48 MiB against 19 MB, and CDQuant
energy 64.28 MiB against 52 MB); all 29 nodes pass after the change. The
payload tests compare against an independent ReCast scalar/vector reference,
an independent fixed-grid Schur oracle, a scalar FP64 CDQuant fixture captured
from the base commit, and an independent packed-code decoder.

### Quantization scratch contract

| Field | Value |
| --- | --- |
| Operation | CDQuant OWC/OWC-CD/CD/BCD affine solve and packed payload; ReCast second-moment grid search, fixed-grid GPTQ/RTN encode, FP16 grid rounding and packing |
| Regimes | Quantization-time solver for every projection; 2/3/4-bit CDQuant, 2/3/4-bit signed/asymmetric and 2-bit ternary ReCast, arbitrary group sizes including `-1` and trailing partial groups; FP32 and FP64 work dtypes |
| Dispatch domain | Unchanged public entry points: `solve_cdquant_weight`, `CDQuant.quantize_weight`, `initialize_recast_grid`, `finalize_recast_quantization`, `fixed_grid_gptq`; no AUTO or backend selection change |
| Layouts | Unchanged `cdquant-affine-v1` and `recast-uniform-v1` payloads, bit order, padding, FP16 group grids and signed mirror storage |
| Numerics | Codes, scales, offsets, zeros and decoded weights are bitwise unchanged against base and independent oracles; only FP64 scalar projection/energy sums may round across row-chunk boundaries within `1e-9` relative tolerance |
| Determinism | Candidate enumeration, tie order and block partitions unchanged; no new sort or top-k; repeated calls produce identical payloads |
| Arch coverage | CPU x86-64 and one CUDA RTX 4090 measured for FP32/FP64 work; ROCm not measured; GPU inference kernels unchanged |
| Resources | CDQuant candidate, decoded and projection planes bounded by row-chunk budgets; ReCast per-candidate planes reuse one group-width work buffer set; no identity matrix, chunk list or full FP64 energy plane is materialized |
| Runtime contract | Quantization-only, no graph capture or training change; no environment switch, monkeypatch or global cache; scratch released before return |
| Selectability | n/a: quantization API and payload layout are unchanged |

## QQQ and SINQ quantization scratch

This section covers transient allocations made while **quantizing** QQQ and
SINQ weights, not their inference kernels.  The changes keep every quantized
code, scale and zero bit-identical while bounding the scratch live at once.

QQQ's fallback and main block passes previously did `clone()` followed by
`.float()`, holding two full weight copies while narrowing a half-precision
layer, and then allocated a second full FP32 output plane (`Q`) beside the
working `W`.  The extra-quantizer fit also cloned its finished FP32 plane.
QQQ now takes one FP32 working copy with `.to(dtype=torch.float32, copy=True)`;
the block pass overwrites each consumed column of that copy with its quantized
value, and the extra quantizer reads the finished plane without a clone.

SINQ's transient scratch was concentrated in five places: Sinkhorn's CUDA
`torch.std` reduction workspace grew with the whole reduced tile; each
Sinkhorn iteration allocated a fresh normalized plane; `_fit_tiles` allocated
a second plane for `dequant * row_scale`; `_fit_codebook_tiles` materialized a
full INT64 code plane and a full FP32 `levels[codes]` gather beside the values;
and A-SINQ kept the fitted replay plane alive beside the folded scale plane
through the candidate projection.  The replacements reuse or chunk those
planes without changing arithmetic order.

```mermaid
flowchart LR
    subgraph OLD["Before: QQQ full-plane duplicates"]
        direction TB
        M0["module weight FP16"] --> C0["clone FP16"]
        C0 --> W0["float cast W FP32"]
        W0 --> Q0["empty_like Q FP32"]
        W0 --> X0["extra_weight clone"]
    end
    style Q0 fill:#ffccc7,stroke:#cf1322
    style C0 fill:#ffccc7,stroke:#cf1322
    style X0 fill:#ffccc7,stroke:#cf1322
```

```mermaid
flowchart LR
    subgraph NEW["After: QQQ reuses its working plane"]
        direction TB
        M1["module weight FP16"] --> W1["to(dtype=float32, copy=True)"]
        W1 --> Q1["processed columns overwritten in W"]
        W1 --> X1["extra_weight passed without clone"]
    end
    style Q1 fill:#d9f7be,stroke:#237804
```

```mermaid
flowchart LR
    subgraph OLD["Before: SINQ transient planes"]
        direction TB
        N0["normalized tile"] --> S0["full-tensor torch.std CUDA workspace"]
        N0 --> F0["INT64 codes plus full FP32 levels gather"]
        N0 --> D0["dequant times row_scale new plane"]
        N0 --> K0["fresh normalized plane per Sinkhorn iteration"]
        N0 --> R0["replay plus effective planes through projection"]
    end
    style F0 fill:#ffccc7,stroke:#cf1322
    style S0 fill:#ffccc7,stroke:#cf1322
    style R0 fill:#ffccc7,stroke:#cf1322
```

```mermaid
flowchart LR
    subgraph NEW["After: bounded, reused SINQ scratch"]
        direction TB
        N1["normalized tile"] --> S1["independent-axis std chunks with at least 128 output lanes"]
        N1 --> K1["one reused Sinkhorn current buffer via out= and div_"]
        N1 --> F1["row-chunked distances, uint8 codes, reused INT64 index scratch"]
        N1 --> D1["dequant.mul_(row_scale)"]
        N1 --> R1["1-D scale folded in place, replay released before projection"]
        N1 --> Q1["1-D dequant copied into target view"]
    end
    style F1 fill:#d9f7be,stroke:#237804
    style S1 fill:#d9f7be,stroke:#237804
    style R1 fill:#d9f7be,stroke:#237804
```

| Path | Before | After |
| --- | --- | --- |
| QQQ working weight `W` | `clone()` FP16, then `.float()` into a second plane | One `.to(dtype=torch.float32, copy=True)` transfer/cast |
| QQQ quantized output `Q` | Separate full FP32 `empty_like(W)` through the block pass | Processed columns overwrite `W`; `Q` aliases the working plane |
| QQQ extra-quantizer input | Full `.clone()` of the finished FP32 plane | Read directly; the fit does not retain the input |
| SINQ Sinkhorn std | Full-tile `torch.std`; CUDA reduction workspace grows with the reduced tensor | Independent-axis slices bounded by `_STD_CHUNK_ELEMENTS` when each slice keeps at least 128 output lanes and splits evenly; otherwise the direct call is kept |
| SINQ Sinkhorn normalized plane | New full plane each iteration plus a final plane | One reusable `current` buffer filled with `torch.div(..., out=)` and `div_` |
| SINQ `_fit_tiles` dequant | `dequant * row_scale` allocates another full plane | `dequant.mul_(row_scale)` in place |
| SINQ codebook fit | Full INT64 code plane and full FP32 `levels[codes]` gather beside `values` | Row-chunked distances, uint8 destination codes, one bounded reused INT64 index buffer, and `index_select` into preallocated values |
| SINQ codebook centering | `scaled - mean` and separate centered plane | In-place centering and scaling on the working plane |
| SINQ `_quantize_1d` | `permute().reshape()` materializes a copy | Writes into the target view with `.view(...).copy_(...)` |
| A-SINQ candidate scoring | Replay and folded `effective` planes both live through projection | 1-D scale folded in place and replay released before projection; 2-D scale applied then replay released; candidate error subtracted, squared and reduced in place |

### Measured impact

Measured on an NVIDIA RTX 4090 (`CUDA_VISIBLE_DEVICES=4`, CUDA 13.0, Torch
`2.16.0.dev20261102+cu130`) and on the same host's CPU.  Peak memory is the
allocator delta around one quantization call (`torch.cuda.max_memory_allocated`
for CUDA, live storage bytes through a Torch dispatch probe for CPU, excluding
prepared inputs).  Latency is the median of repeated synchronized calls on the
same host; the host was shared with other workers, so repeated paired runs
overlap for most cases.

GPU, FP16 weights, 4-bit group 128, median of seven synchronized rounds:

| Case | Before peak | After peak | Peak change | Before median | After median | Latency change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| QQQ `4096 x 4096` | 311.16 MiB | **247.16 MiB** | -64.00 MiB (-20.6%) | 25.186 ms | 23.076 ms | -8.4% |
| SINQ uniform `4096 x 4096` | 306.29 MiB | **242.29 MiB** | -64.00 MiB (-20.9%) | 9.065 ms | 8.532 ms | -5.9% |
| SINQ NF4 `4096 x 4096` | 325.54 MiB | **261.54 MiB** | -64.00 MiB (-19.7%) | 11.181 ms | 10.358 ms | -7.4% |
| SINQ codebook fit `4 x 512 x 512` NF4 | 32.05 MiB | **26.05 MiB** | -6.00 MiB (-18.7%) | 0.499 ms | 0.556 ms | +11.4% |
| A-SINQ candidate search `2048 x 2048`, 2048 tokens | 224.98 MiB | **160.98 MiB** | -64.00 MiB (-28.4%) | 28.970 ms | 27.374 ms | -5.5% |

CPU, single Torch thread, median of five rounds:

| Case | Before peak | After peak | Peak change | Before median | After median | Latency change |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| QQQ `256 x 256` | 1.40 MiB | **1.13 MiB** | -0.27 MiB (-19.3%) | 12.554 ms | 13.502 ms | +7.6% |
| SINQ uniform `1024 x 1024` | 28.29 MiB | 28.29 MiB | 0 | 57.042 ms | 63.838 ms | +11.9% |
| SINQ NF4 `1024 x 1024` | 50.22 MiB | **44.22 MiB** | -6.00 MiB (-11.9%) | 90.569 ms | 95.102 ms | +5.0% |
| SINQ codebook fit `4 x 512 x 512` NF4 | 32.05 MiB | **26.05 MiB** | -6.00 MiB (-18.7%) | 39.805 ms | 34.654 ms | -12.9% |

The CPU latency cells are one paired run; three further paired CPU runs gave
overlapping ranges for every case (for example SINQ NF4 91.5–100.9 ms before
and 84.4–106.2 ms after), while the peak deltas repeated exactly.  The
sub-millisecond codebook case trades about 0.05 ms of extra chunk launches for
removing the full INT64 and gather planes; the full SINQ NF4 quantization
benchmark above is faster after the change.  The bounded std path splits only
when each piece still has at least 128 output lanes, because PyTorch's CUDA
reduction picks a different vectorized schedule below that floor; the direct
call is retained otherwise.  Codebook ties keep first-level selection through
`torch.argmin` on chunk rows in the original level order.

```bash
# GPU peak and latency (same command against base and branch trees):
CUDA_VISIBLE_DEVICES=4 PYTHONPATH=$PWD /opt/venvs/cu130t/bin/python \
  tests/benchmark/bench_qqq_sinq_quant_scratch.py --device cuda --rounds 7

# CPU peak and latency:
PYTHONPATH=$PWD /opt/venvs/cu130t/bin/python \
  tests/benchmark/bench_qqq_sinq_quant_scratch.py --device cpu --rounds 5
```

The regression suite is
[tests/test_qqq_sinq_quantization_scratch.py](../tests/test_qqq_sinq_quantization_scratch.py).
It pins QQQ and SINQ peak bounds across FP16/BF16/FP32, checks the QQQ fallback
against an independent separate-buffer reference, checks chunked Sinkhorn
`torch.std` bitwise against the unchunked call across zero, constant and
single-lane boundary rows, and checks chunked NF3/NF4 codebook fitting
bitwise against a full independent reference including exact midpoint ties.
On unmodified base `9b473d5e6`, 17 of its 29 tests fail at the peak assertions
(QQQ CPU 1.21–1.22 MiB and CUDA 82.51–82.52 MiB against 1.05/74 MiB limits;
SINQ 192.81–197.50 MiB against 160 MiB; codebook 28.05–28.06 MiB against
12 MiB; A-SINQ 224.98 MiB against 190 MiB); all 29 pass after the change.
An independent 28-case output dump (QQQ static/fused and SINQ 1-D/2-D
uniform/NF4/NF3 plus A-SINQ and Sinkhorn, CPU and CUDA, FP16/BF16/FP32)
compared bitwise across the base and branch trees with zero mismatches.

Limitations: measured on one RTX 4090 and CPU only; ROCm, XPU and other GPU
architectures were not re-run here.  The `torch.std` chunking floor is a
PyTorch CUDA schedule property observed on this torch build, not a public
contract; a future reduction schedule change would be caught by the bitwise
test rather than assumed.

## AQLM quantization scratch

This section covers transient allocations made while fitting and decoding AQLM
codebooks (`gptqmodel/quantization/aqlm.py` and `aqlm_codec.py`).  It does not
change `AQLMLinear` inference dispatch or its forward-dtype contract.

The solver previously kept full-layer FP64 and FP32 copies alive together:
`quantize_weight` materialized a second full FP64 Hessian for symmetrization,
cloned it again for `owns_hessian`, built a full FP64 weight and a full FP64
normalized weight, cloned the normalized FP32 residual, and allocated full
scaled-weight, error and error-Hessian planes for greedy search.  The objective
built another full FP64 weight, `torch.isfinite` built a full `abs` plane for
each large tensor it checked, and `materialize_hessian` allocated a zero
accumulator beside the captured partial.  Packing and decoding likewise
materialized full int64 planes and accumulated every decoded row tile before
one final `torch.cat`.

The replacement reuses the first captured Hessian partial as its accumulator,
reads a previously materialized Hessian directly when the target matches,
symmetrizes an owned Hessian in bounded tiles, converts FP64 work in row chunks,
reuses one residual plane for k-means, and keeps greedy-search scaling bounded
to one row chunk.  The search releases its residual before entering the group
loop.  Codec packing performs sign extension in one private int64 copy, and
decoding unpacks and writes one bounded tile at a time directly into the
preallocated output.

### Old and new tensor lifecycle

```mermaid
flowchart LR
    subgraph OLD_SOLVER["Before: full-plane AQLM solver copies"]
        direction TB
        H0["captured FP64 Hessian partial"] --> M0["materialize allocates zero accumulator"]
        M0 --> S0["full FP64 symmetrized Hessian"]
        S0 --> C0["owned clone FP64 Hessian"]
        S0 --> F0["full FP32 Hessian"]
        W0["FP32 weight"] --> W64["full FP64 weight copy"]
        W64 --> N0["full FP64 normalized weight"]
        N0 --> R0["cloned FP32 residual"]
        W0 --> G0["full scaled weight and decoded error"]
        G0 --> G1["full error Hessian"]
        W0 --> O0["full FP64 objective weight"]
        I0["int64 codes"] --> P0["mask and subtraction planes"]
    end
    style W64 fill:#ffccc7,stroke:#cf1322
    style N0 fill:#ffccc7,stroke:#cf1322
    style G0 fill:#ffccc7,stroke:#cf1322
    style O0 fill:#ffccc7,stroke:#cf1322
```

```mermaid
flowchart LR
    subgraph NEW_SOLVER["After: reused and bounded AQLM solver scratch"]
        direction TB
        H1["captured FP64 Hessian partial"] --> M1["reuse partial as accumulator"]
        M1 --> S1["owned Hessian symmetrized in tiles"]
        S1 --> F1["FP32 Hessian cast in row chunks"]
        W1["FP32 weight"] --> N1["normalize one row chunk into residual"]
        N1 --> R1["residual updated in row chunks"]
        W1 --> G1["greedy scales one row chunk in place"]
        G1 --> H1E["one error Hessian plane then released"]
        W1 --> O1["objective converts one row chunk to FP64"]
        I1["int64 codes"] --> P1["in-place sign extension on one copy"]
    end
    style M1 fill:#d9f7be,stroke:#237804
    style S1 fill:#d9f7be,stroke:#237804
    style N1 fill:#d9f7be,stroke:#237804
    style G1 fill:#d9f7be,stroke:#237804
```

```mermaid
flowchart LR
    subgraph OLD_DECODE["Before: full-layer decode scratch"]
        direction TB
        C0["all codes"] --> U0["full int64 unsigned plane"]
        U0 --> T0["decoded tile and selected tile"]
        T0 --> L0["list of all target tiles"]
        L0 --> CAT0["torch.cat full output copy"]
    end
    style U0 fill:#ffccc7,stroke:#cf1322
    style L0 fill:#ffccc7,stroke:#cf1322
```

```mermaid
flowchart LR
    subgraph NEW_DECODE["After: bounded tile decode"]
        direction TB
        C1["row tile codes"] --> U1["tile int64 indices"]
        U1 --> T1["decode into output slice"]
        T1 --> MORE{"more rows?"}
        MORE -- yes --> C1
        MORE -- no --> OUT1["preallocated output"]
    end
    style U1 fill:#d9f7be,stroke:#237804
    style OUT1 fill:#d9f7be,stroke:#237804
```

| Path | Before | After |
| --- | --- | --- |
| Hessian materialization | Zero accumulator beside each captured FP64 partial | Reuse the first same-device partial as the accumulator; incremental materializations reuse `H2` in place |
| Owned Hessian preparation | Full `H + H.T` temporary and another owned clone | Tile the symmetrization over `_HESSIAN_TILE_ROWS` on the owned buffer; no second full FP64 copy |
| FP32 Hessian | Full FP64 division and cast plane | Row-chunked FP64 division/cast into one preallocated FP32 plane |
| Initial scales | Full FP64 weight copy for row norms | Row-chunked FP64 norm, clamped and cast into a small FP32 vector |
| Residual normalization | Full FP64 weight, FP64 normalized plane, FP32 plane and residual clone | Row-chunked FP64 normalization into one FP32 residual plane |
| Residual update | Full `centers.index_select` output | Bounded residual row chunks |
| Greedy search | Full scaled weight, decoded plane, error plane, error-Hessian plane | Row-chunked scaled weight; in-place error; error-Hessian plane released before the group loop |
| Objective scoring | Full FP64 source-weight copy | Convert one row chunk at a time |
| Finiteness checks | Full-size `torch.isfinite` composite `abs` plane | Row-chunked `isnan`/`isinf` checks |
| Packing | Boolean mask, subtraction and `where` planes | One private int64 copy with in-place two's-complement conversion |
| Decoding | Whole-layer int64 unpack, tile list and `torch.cat` | Per-tile unpack and direct write into preallocated output; internal tile cap is 1M values |

The bounded work is not a weight cache.  The only retained state is the
existing captured Hessian until `free()`; solver, search and decode scratch are
released before the call returns.

### Measured impact

Measured on an RTX 4090 (`CUDA_VISIBLE_DEVICES=0`, Torch `2.15.0+cu132`) and
on the shared host CPU against baseline `36277a140`; the AQLM code is unchanged
at PR base `3dc6e7e25`.  GPU 0 was idle (`0%`, `4 MiB` used) during the runs;
the CPU host was shared (`load average` about 60 on 320 threads), so CPU
latencies were collected single-threaded (`torch.set_num_threads(1)`) across
three interleaved rounds of seven timed calls.  GPU rounds used eight CPU
threads, five interleaved rounds for quantization and three for decoding.
Peak memory is the allocator delta around one call on CUDA and live storage
bytes through a Torch dispatch probe on CPU, excluding prepared inputs.
Latency is the median of repeated synchronized calls.

| Case | Device | Before peak | After peak | Peak change | Before median | After median | Latency change |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Quantize 1x8 `2048 x 2048`, zero epochs | RTX 4090 | 272.04 MiB | **90.02 MiB** | -182.02 MiB (-66.9%) | 65.54 ms | 61.44 ms | -6.3% |
| Quantize 1x8 `4096 x 4096`, zero epochs | RTX 4090 | 1088.08 MiB | **336.02 MiB** | -752.06 MiB (-69.1%) | 359.24 ms | 354.06 ms | -1.4% |
| Quantize 1x8 `1024 x 1024`, one epoch | RTX 4090 | 72.04 MiB | **36.02 MiB** | -36.02 MiB (-50.0%) | 36.46 ms | 37.04 ms | +1.6% |
| Decode `2048 x 2048`, `tile_rows=64` | RTX 4090 | 40.50 MiB | **17.25 MiB** | -23.25 MiB (-57.4%) | 1.16 ms | 1.42 ms | +0.26 ms |
| Decode `2048 x 2048`, default tile | RTX 4090 | 56.00 MiB | **26.00 MiB** | -30.00 MiB (-53.6%) | 0.10 ms | 0.19 ms | +0.09 ms |
| Quantize 1x8 `512 x 512`, zero epochs | CPU, 1 thread | 31.53 MiB | **22.52 MiB** | -9.01 MiB (-28.6%) | 161.49 ms | 156.73 ms | -2.9% |
| Quantize 1x8 `512 x 512`, one epoch | CPU, 1 thread | 31.53 MiB | **22.52 MiB** | -9.01 MiB (-28.6%) | 216.06 ms | 216.48 ms | +0.2% |
| Decode `512 x 1024`, `tile_rows=64` | CPU, 1 thread | 5.25 MiB | **2.63 MiB** | -2.63 MiB (-50.0%) | 1.24 ms | 1.19 ms | -4.0% |
| Decode `2048 x 2048`, default tile | CPU, 1 thread | 56.00 MiB | **26.00 MiB** | -30.00 MiB (-53.6%) | 30.87 ms | 9.02 ms | -70.8% |

The bounded decode tiles trade 0.09–0.26 ms of extra tile/copy launches on
CUDA for removing the full-layer index and concatenation planes; the explicit
full-layer CPU decode is faster because it no longer builds and copies a tile
list.  `AQLMLinear.forward` already slices its own output-row tile before
calling the decoder, so its tile remains one bounded call; a separate
`2048 x 2048` FP32 forward check with batch 8 measured 0.235–0.244 ms before
and 0.240–0.264 ms after, with 12.19 MiB peak on both sides (host noise range).

```bash
# Peak memory and latency (same command against base and branch trees):
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD /root/venv/bin/python \
  tests/benchmark/bench_aqlm_quant_memory.py \
  --device cuda --rows 2048 --cols 2048 --scenario quantize_zero --runs 5

# CPU peak and latency:
PYTHONPATH=$PWD /root/venv/bin/python \
  tests/benchmark/bench_aqlm_quant_memory.py \
  --device cpu --rows 512 --cols 512 --scenario quantize_zero \
  --threads 1 --runs 7
```

The regression suite is
[tests/test_aqlm_quant_memory.py](../tests/test_aqlm_quant_memory.py).  On
unmodified base `3dc6e7e25`, six peak assertions fail: CPU quantize 31.53 MiB
against 26 MiB, CUDA quantize 272.04 MiB against 140 MiB, tiled decode 5.25
CPU / 40.50 CUDA MiB against 4 / 25 MiB, and default decode 56.00 CPU / CUDA
MiB against 40 MiB.  All 18 nodes pass after the change.  A separate
CPU/CUDA comparison of 26 CPU and 31 CUDA solver, search, extreme-Hessian,
fallback, materialization and decode outputs, including FP16 and FP64 decode
casts and tiled/full decode, found zero bitwise mismatches against the base
tree.

### Kernel and scratch contract

| Field | Value |
| --- | --- |
| Operation | AQLM additive-codebook fitting, FP64 objective scoring, signed code packing and additive codebook decoding |
| Regimes | Quantization-time solver for any positive output/input shape divisible by `in_group_size`; explicit decode and `AQLMLinear` bounded output-row forward |
| Dispatch domain | Unchanged: `AQLMLinear` / `BACKEND.AQLM_TORCH`; no kernel or backend selection change |
| Layouts | Unchanged `[M, K, 1, g]` codebooks, `[O, J, M]` signed container codes and `[O, 1, 1, 1]` scales |
| Numerics | Bitwise identical solver and codec outputs across the exercised CPU/CUDA matrix; independent FP64 scalar decode and projection-oracle tests retained; inference keeps `AQLMLinear` forward dtype and output rounding |
| Determinism | Stable sorting, `deterministic_topk` and fixed device partial order unchanged; row chunks are elementwise or row-independent, with no atomics |
| Arch coverage | CPU x86-64 and NVIDIA RTX 4090 (sm_89) run; ROCm and other CUDA architectures were not rerun here |
| Resources | 32 MiB row-chunk budget, 1024-row FP64 Hessian tile, 1M-value decode tile; no persistent dense or dequantized cache |
| Runtime contract | Quantization-time solver and eager `AQLMLinear`; no graph-capture or compile claim changes |
| Selectability | No new environment switch, backend, config field or public API; existing `owns_hessian` ownership contract documented |

## RPTQ scratch lifecycle

RPTQ's packed codec, `RPTQLinear` row-tile decode and `solve_rptq_weight`
staging used to materialize whole-projection temporary planes. The codec
widened a full `[rows, columns]` code plane to INT64 before packing and
unpacking, and `.contiguous()` added a second packed copy. The linear module
decoded each 1M-value output tile through full-tile scale, zero, code and
activation planes, and the dynamic activation fake-quant allocated a second
full FP32 activation copy. The solver indexed its Hessian twice into a full
copy and then cloned it, cloned the full permuted weight and Hessian again for
the GPTQ loop, and decoded and scored the whole projection through full FP64
error and Hessian planes.

The codec now processes bounded row chunks into a preallocated packed or
signed output; 4-bit and 8-bit codecs use the same nibble/byte layout without
full INT64 staging. The linear module gathers in the input dtype before the
FP32 cast, fake-quantizes its owned FP32 activation plane in place, and decodes
weight tiles in bounded row chunks directly into the returned tile. The solver
owns one row-chunked permutation of the weight and one row-chunked permutation
of the Hessian, reuses those buffers for the GPTQ loop, and fills the decoded
weight, MSE and projection in row/column chunks. No transient plane is retained
after the call.

```mermaid
flowchart LR
    subgraph OLD_RPTQ["Before: full-plane RPTQ staging"]
        direction TB
        P0["signed codes"] --> U0["full unsigned int64 plane"]
        U0 --> B0["full padded int64 plane"]
        B0 --> O0["packed uint8 output"]
        P0 --> X0["unpack int64 values and unsigned planes"]
        X0 --> T0["signed int32 tile"]
        T0 --> D0["full scale and zero column planes"]
        D0 --> W0["decoded weight tile"]
        A0["input activation"] --> A1["FP32 copy then permuted FP32 copy"]
        A1 --> A2["dynamic fake-quant output copy"]
        H0["Hessian"] --> H1["row permute copy"]
        H1 --> H2["column permute copy and clone"]
        W1["weight"] --> W2["full permuted and cloned solver copy"]
        H2 --> W2
        W2 --> E0["full decoded and FP64 error planes"]
        H0 --> E1["full FP64 Hessian plane"]
        E0 --> S0["MSE and projection"]
        E1 --> S0
    end
    style U0 fill:#ffccc7,stroke:#cf1322
    style B0 fill:#ffccc7,stroke:#cf1322
    style X0 fill:#ffccc7,stroke:#cf1322
    style D0 fill:#ffccc7,stroke:#cf1322
    style A1 fill:#ffccc7,stroke:#cf1322
    style A2 fill:#ffccc7,stroke:#cf1322
    style H1 fill:#ffccc7,stroke:#cf1322
    style H2 fill:#ffccc7,stroke:#cf1322
    style E0 fill:#ffccc7,stroke:#cf1322
    style E1 fill:#ffccc7,stroke:#cf1322
```

```mermaid
flowchart LR
    subgraph NEW_RPTQ["After: bounded row chunks and owned buffers"]
        direction TB
        C1["codec row chunk"] --> U1["bounded int32 or uint8 planes"]
        U1 --> O1["packed or signed output slice"]
        O1 --> MORE1{"more rows?"}
        MORE1 -- yes --> C1
        MORE1 -- no --> OUT1["preallocated output"]
        A1["input activation"] --> A2["input-dtype permuted gather"]
        A2 --> A3["owned FP32 activation plane"]
        A3 --> A4["in-place dynamic fake-quant"]
        A4 --> W1["chunked weight decode into tile"]
        W2["Hessian"] --> P1["row-chunk permute into owned buffer"]
        W3["weight"] --> P2["row-chunk permute into owned buffer"]
        P1 --> S1["GPTQ solver reuses owned buffers"]
        P2 --> S1
        S1 --> Q1["row-chunk decode into preallocated weight"]
        Q1 --> E1["row-chunk FP64 error"]
        E1 --> H1["column-chunk FP64 Hessian slice"]
        H1 --> S2["accumulated MSE and projection"]
        Q1 --> PK1["row-chunk pack into preallocated bytes"]
    end
    style U1 fill:#d9f7be,stroke:#237804
    style OUT1 fill:#d9f7be,stroke:#237804
    style A4 fill:#d9f7be,stroke:#237804
    style W1 fill:#d9f7be,stroke:#237804
    style P1 fill:#d9f7be,stroke:#237804
    style P2 fill:#d9f7be,stroke:#237804
    style Q1 fill:#d9f7be,stroke:#237804
    style H1 fill:#d9f7be,stroke:#237804
    style PK1 fill:#d9f7be,stroke:#237804
```

| Path | Before | After |
| --- | --- | --- |
| Packed codec | Full rows x columns INT64 unsigned and padded planes, plus `.contiguous()` output copy | Bounded row chunk with direct fill of the preallocated `uint8` output |
| Unpack codec | Full rows x columns INT64 values and unsigned planes | Bounded row chunk; 4-bit and 8-bit use direct byte/nibble operations |
| `RPTQLinear` decode | Full-tile `unpack_codes`, full scale/zero column planes, full activation output copy | 1M-value row chunks (one per existing 1M-value forward tile); decode into the returned tile, activation gathered before cast and fake-quantized in place |
| Explicit dequantize/decode helpers | Full FP64/FP32 decoded planes and full permutation copy | Bounded row chunks written directly into the requested output dtype |
| Solver permutation | Hessian row copy, column copy, then clone; full weight copy and solver clone | One chunked permutation into an owned weight and Hessian buffer |
| Solver decode and score | Full decoded FP32/FP64 planes, full FP64 error and Hessian planes | Row-chunk decode and error; column-chunk FP64 Hessian slice; bounded accumulation of MSE and projection |
| Packing in solver | Full INT64 planes for the whole projection | Bounded codec row chunks into the CPU payload |

Measured on an NVIDIA GeForce RTX 4090 (GPU 1, `CUDA_VISIBLE_DEVICES=1`,
CUDA 13.2, Torch `2.15.0+cu132`, Triton 3.9.0, Python 3.14.4) and on the
shared host CPU (AMD Eng Sample 100-000001458-01). GPU 1 was idle (`4 MiB`
used) before and after the runs; the host was shared with other workers
(`load average` about 61-103 on 320 threads). GPU peak is
`torch.cuda.max_memory_allocated()` delta around one call after a warmup;
codec and solver latency is the median of five synchronized calls after two
warmups (three calls after one warmup for solver cases). Forward latency uses
five rounds of ten synchronized calls after two warmups, reported as the median
of the round medians. CPU peak is the `torch.profiler` event-tree live-byte peak
around one call; CPU latency used `torch.set_num_threads(4)`, interop thread 1,
three rounds of five timed calls after two warmups (three calls after one
warmup for solver cases), reported as the median of the round medians.

| Case | Device | Before peak | After peak | Peak change | Before median | After median | Latency change |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pack_codes` `2048 x 4096`, 4-bit | RTX 4090 | 164.00 MiB | **24.00 MiB** | -140.00 MiB (-85.4%) | 0.785 ms | 0.278 ms | -64.6% |
| `unpack_codes` `2048 x 4096`, 4-bit | RTX 4090 | 196.00 MiB | **36.00 MiB** | -160.00 MiB (-81.6%) | 0.884 ms | 0.340 ms | -61.5% |
| `RPTQLinear` `4096 x 4096`, act 16, M=1 | RTX 4090 | 24.59 MiB | **16.16 MiB** | -8.43 MiB (-34.3%) | 2.251 ms | 1.698 ms | -24.6% |
| `RPTQLinear` `4096 x 4096`, act 16, M=128 | RTX 4090 | 28.44 MiB | **20.00 MiB** | -8.44 MiB (-29.7%) | 2.307 ms | 1.756 ms | -23.9% |
| `RPTQLinear` `4096 x 4096`, act 4 dynamic, M=1 | RTX 4090 | 24.59 MiB | **16.16 MiB** | -8.43 MiB (-34.3%) | 6.112 ms | 5.500 ms | -10.0% |
| `RPTQLinear` `4096 x 4096`, act 4 dynamic, M=128 | RTX 4090 | 28.44 MiB | **20.00 MiB** | -8.44 MiB (-29.7%) | 6.186 ms | 5.561 ms | -10.1% |
| Solver RTN `1024 x 1024` | RTX 4090 | 48.14 MiB | **32.14 MiB** | -16.00 MiB (-33.2%) | 16.8 ms | 16.7 ms | -0.6% |
| Solver GPTQ `1024 x 1024` | RTX 4090 | **68.27 MiB** | **40.14 MiB** | -28.13 MiB (-41.2%) | 86.3 ms | 95.8 ms | +11.0% |
| `pack_codes` `2048 x 4096`, 4-bit | CPU, 4 threads | 164.00 MiB | **24.00 MiB** | -140.00 MiB (-85.4%) | 84.792 ms | 11.702 ms | -86.2% |
| `unpack_codes` `2048 x 4096`, 4-bit | CPU, 4 threads | 196.00 MiB | **36.00 MiB** | -160.00 MiB (-81.6%) | 92.039 ms | 5.017 ms | -94.5% |
| `RPTQLinear` `4096 x 4096`, act 16, M=1 | CPU, 4 threads | 24.59 MiB | **16.16 MiB** | -8.43 MiB (-34.3%) | 110.712 ms | 72.041 ms | -34.9% |
| `RPTQLinear` `4096 x 4096`, act 16, M=128 | CPU, 4 threads | 28.44 MiB | **20.00 MiB** | -8.44 MiB (-29.7%) | 137.584 ms | 118.360 ms | -14.0% |
| `RPTQLinear`, act 4 dynamic, M=1 | CPU, 4 threads | 24.59 MiB | **16.16 MiB** | -8.43 MiB (-34.3%) | 145.728 ms | 64.496 ms | -55.7% |
| `RPTQLinear`, act 4 dynamic, M=128 | CPU, 4 threads | 28.44 MiB | **20.00 MiB** | -8.44 MiB (-29.7%) | 119.069 ms | 89.664 ms | -24.7% |
| Solver RTN `1024 x 1024` | CPU, 4 threads | 48.65 MiB | **32.14 MiB** | -16.51 MiB (-33.9%) | 24.2 ms | 20.211 ms | -16.5% |
| Solver GPTQ `1024 x 1024` | CPU, 4 threads | **60.65 MiB** | **40.14 MiB** | -20.51 MiB (-33.8%) | 132.843 ms | 120.41 ms | -9.3% |

Forward tiles keep the existing 1M-value budget and are decoded as one
1M-value row chunk, so the earlier 524,288-value split regression is gone:
forward latency improves on both CPU and CUDA while the peak still falls by
8.43–8.44 MiB (29.7–34.3%) on every forward case. The 524,288-value staging
chunk applies to the solver's row/column staging, not to `RPTQLinear` forward.
The solver stats remain within a strict 1e-9 relative oracle tolerance; the
chunked FP64 reduction can differ in the last rounding digit (for example
`4795.778806373339` before and `4795.778806373342` after in the parity probe).

```bash
# CUDA peak + latency (run in base and branch trees):
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=<tree> /root/venv/bin/python \
  /tmp/r9_measure.py cuda

# CPU profiler peak + latency with torch.set_num_threads(4):
PYTHONPATH=<tree> /root/venv/bin/python /tmp/r9_measure.py cpu
PYTHONPATH=<tree> /root/venv/bin/python /tmp/r9_cpu_lat.py
```

The regression suite is [tests/test_rptq_memory.py](../tests/test_rptq_memory.py).
On unmodified base `13c98f46c`, 12 peak assertions fail at their intended
thresholds (pack CPU/CUDA 20.50 MiB against 15 MiB, unpack 24.50 against 15 MiB,
forward 24.75 against 20 MiB, RTN solver 48.65 CPU / 48.14 CUDA against 40 MiB,
GPTQ solver 60.65 CPU / 68.27 CUDA against 50 MiB); the 26 independent codec,
linear and solver parity nodes pass on both trees. After the change all 38 nodes
pass, together with the existing `tests/test_rptq_codec.py` and
`tests/test_rptq.py` suite (64 nodes). The parity nodes check odd widths and
chunk-boundary rows against an independent bit oracle, decode and forward
against independent dense references for static/dynamic activation modes, and
the solver against an independent FP64 MSE/projection oracle.

### RPTQ scratch contract

| Field | Value |
| --- | --- |
| Operation | RPTQ per-cluster affine weight quantization, packed codec, and portable Torch linear decode |
| Regimes | Any positive output/input shape and batch size; 2/3/4/8-bit weights, 3/4/8/16-bit activations, dynamic or static grids |
| Dispatch domain | Unchanged: `METHOD.RPTQ`, `FORMAT.RPTQ`, `BACKEND.RPTQ_TORCH`; AUTO still selects `RPTQLinear` on CPU, CUDA and ROCm |
| Layouts | Unchanged `rptq-cluster-v1`: packed UINT8 codes, FP16 scales, INT16 zeros, INT32 permutation and bounds, FP16/INT16 activation parameters; no padding alignment requirement |
| Numerics | Weight codes, packed bytes, scales, zeros, permutation, bounds and `quantized_weight` stay bitwise identical; decode and forward parity holds against independent references; solver FP64 statistics remain within 1e-9 relative oracle tolerance |
| Determinism | Clustering, code ordering and per-row/per-cluster arithmetic unchanged; no new sorts, top-k, atomics or device-dependent ordering |
| Arch coverage | CPU and NVIDIA RTX 4090 (`sm_89`) run; ROCm and other CUDA architectures were not rerun here |
| Resources | Codec row chunk target 1M values; linear decode chunk target 1M values (one chunk per forward tile); solver staging chunk target 524,288 values; preallocated output tensors only; no retained dense or expanded cache |
| Runtime contract | Eager operations on the current stream; `SUPPORTS_GRAPH_CAPTURE = False`, `SUPPORTS_COMPILE_LEVEL = COMPILE_LEVEL.EAGER` and forward dtype lock unchanged |
| Selectability | No new environment switch, config field, backend or public API; existing `backend="rptq_torch"` still selects the portable path |

## TesseraQ quantization scratch

TesseraQ learns per-weight rounding offsets and per-group scales against a
decoder block.  Before this change, each solver stage expanded the small
per-group grid into full `[rows, columns]` FP32 planes and held them beside the
weight:

1. `build_grid` cast the whole weight to FP32 before slicing groups.
2. `initialize_state`, `soft_dequant` (forward and backward) and `finalize`
   called `_expand_grid`, materializing full FP32 scale and zero-point planes
   and then full alpha, code and dequantized planes beside the weight.
3. `_SoftDequantContiguous` did not exist: autograd saved the expanded
   forward intermediates for backward, so a training forward retained them
   until the backward pass.
4. `hardening_scores` allocated a full alpha plane beside a full score plane;
   `select_hardening` sorted the entire score tensor into value and index
   planes and then allocated a full `new_code` plane; `_stable_quantile`
   always used a stable sort even on CPU, where order statistics need no
   sorted value or index plane.
5. `finalize` expanded `fold_scale` and zero-point grids into full FP32
   `folded_exp` and `zero_exp_i` planes before multiplying into a full
   `dequantized` plane.
6. The processor cloned the FP32 training weight twice, ran one backward over
   all sampled training batches (retaining one full autograd graph per batch),
   and cloned the hardening state on every round.

The replacement recognizes canonical contiguous group layouts with
`_contiguous_group_layout`, writes preallocated state and output tensors in
bounded group chunks from `_iter_group_chunks`, and broadcasts per-group
metadata through `_strided_group_view`.  Arbitrary `g_idx` layouts, non-contiguous
tensors, and grad-requiring weight or grid inputs keep the general
index-select path.  The processor reuses the clone's FP32 weight tensor,
hardens its own state in place, and backpropagates each sampled batch before
the next batch's graph is built.

```mermaid
flowchart LR
    subgraph OLD["Before: full expanded grids and saved planes"]
        direction TB
        G0["group grid scale and zero"] --> E0["full expanded scale and zero"]
        E0 --> A0["full alpha and factor planes"]
        E0 --> C0["full floor code plane"]
        A0 --> D0["full dequantized output"]
        C0 --> D0
        D0 --> S0["forward planes saved to backward"]
        S0 --> B0["backward recomputes from saved planes"]
        W0["processor batch list"] --> L0["all batch losses added"]
        L0 --> G0B["single backward retains every batch graph"]
    end
    style E0 fill:#ffccc7,stroke:#cf1322
    style A0 fill:#ffccc7,stroke:#cf1322
    style S0 fill:#ffccc7,stroke:#cf1322
    style G0B fill:#ffccc7,stroke:#cf1322
```

```mermaid
flowchart LR
    subgraph NEW["After: bounded group broadcast and recompute"]
        direction TB
        L1["canonical g_idx layout"] --> C1["balanced group chunks"]
        C1 --> B1["broadcast per-group scale and zero"]
        B1 --> I1["in-place chunk code and output"]
        I1 --> O1["preallocated state or output plane"]
        O1 --> R1["backward saves tensor references only"]
        R1 --> C2["backward recomputes each group chunk"]
        P1["processor sampled batch"] --> P2["per-batch backward"]
        P2 --> P1
        L1 --> F1{"arbitrary g_idx or grad weight"}
        F1 -- "yes" --> G1["general index-select fallback"]
        F1 -- "no" --> C1
    end
    style B1 fill:#d9f7be,stroke:#237804
    style I1 fill:#d9f7be,stroke:#237804
    style R1 fill:#d9f7be,stroke:#237804
    style P2 fill:#d9f7be,stroke:#237804
    style G1 fill:#fff1b8,stroke:#ad8b00
```

```mermaid
flowchart LR
    subgraph OLD_PROC["Before: processor training copy"]
        direction TB
        M0["deepcopy block"] --> C0["FP32 clone in clone_for_training"]
        C0 --> W0["second FP32 clone in TesseraQLinear"]
        W0 --> H0["select_hardening clones mask and code"]
        H0 --> T0["all sampled batch graphs retained"]
    end
    style C0 fill:#ffccc7,stroke:#cf1322
    style W0 fill:#ffccc7,stroke:#cf1322
    style H0 fill:#ffccc7,stroke:#cf1322
    style T0 fill:#ffccc7,stroke:#cf1322
```

```mermaid
flowchart LR
    subgraph NEW_PROC["After: processor training copy"]
        direction TB
        M1["deepcopy block"] --> C1["cast deepcopied tensors in place"]
        C1 --> W1["reuse source_weight in TesseraQLinear"]
        W1 --> H1["in-place hardening on owned state"]
        H1 --> T1["count valid batches before loop"]
        T1 --> T2["backward each batch graph then release"]
    end
    style C1 fill:#d9f7be,stroke:#237804
    style W1 fill:#d9f7be,stroke:#237804
    style H1 fill:#d9f7be,stroke:#237804
    style T2 fill:#d9f7be,stroke:#237804
```

| Stage | Before | After | Retained after call |
| --- | --- | --- | --- |
| `build_grid` | Whole-weight FP32 cast plus a full `isfinite` mask | Per-group FP32 casts; chunked finiteness check | Grid metadata only |
| `initialize_state` | Full FP32 weight, expanded scale/zero, quotient and latent planes | Preallocated `nu`, `hard_mask`, `hard_code`; bounded chunks over group views | State tensors |
| `soft_dequant` forward | Expanded scale, zero, alpha, factor, code and output planes | Chunked group-broadcast math into preallocated output | Output only |
| `soft_dequant` backward | Saved expanded forward intermediates | Saves tensor references; recomputes chunks from them | Gradients only |
| `hardening_scores` | Full `nu` cast and alpha plane beside score plane | In-place score plane | Score while selecting |
| `select_hardening` | Full stable-sort values and indices plus full `new_code` | CPU `kthvalue` order statistics; CUDA stable sort; masked fill on owned code | State tensors |
| `finalize` | Expanded folded scale and zero planes beside codes and dequantized output | Preallocated `codes` and `dequantized`; chunked broadcast math | Result tensors |
| Processor training | Two FP32 clones per projection; one graph per sampled batch; cloned hardening state | Reused FP32 weight; one batch graph at a time; in-place hardening | Result payload only |

The output contract is unchanged: every quantized code, scale, zero point,
`g_idx`, dequantized value and processor loss matches the removed expanded-grid
formulation bit for bit in the tested dtypes and layouts.  Gradients are
mathematically identical, with FP32 rounding differences below `1e-5`
relative; an FP64 oracle pins the gradient formula.  No dense, dequantized or
expanded cache is retained between calls.  Inference still uses the packed
GPTQ tensors and the existing kernels; no inference path was modified.

### Measurement and tests

Measured on the same host with `torch.set_num_threads(8)` for CPU and
`CUDA_VISIBLE_DEVICES=4` (RTX 4090) for CUDA, Torch `2.15.0+cu132`, Python
3.14.4.  Peak memory is the live allocator delta around one call excluding
prepared inputs.  Latencies are medians of all synchronized rounds from two
interleaved paired runs (5 rounds per run for CPU, 3 rounds per run for CUDA);
individual round ranges are noted below the tables.  The host and GPU 4 were
shared with other workers: GPU 4 showed other Python processes holding
0.5-1.7 GiB and 0-19% utilization during the runs, so CUDA latency is
noisy while the peak deltas repeated exactly.

CPU, `2048 x 2048` FP32 weights, group 128, 4-bit:

| Case | Before peak | After peak | Peak change | Before median | After median | Latency change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `build_grid` | 28.00 MiB | **3.34 MiB** | -24.66 MiB (-88.1%) | 9.45 ms | 9.02 ms | -4.6% |
| `initialize_state` | 112.00 MiB | **48.00 MiB** | -64.00 MiB (-57.1%) | 30.35 ms | 18.85 ms | -37.9% |
| `soft_dequant` forward | 176.27 MiB | **36.12 MiB** | -140.15 MiB (-79.5%) | 31.13 ms | 13.25 ms | -57.4% |
| `soft_dequant` forward + backward | 176.27 MiB | **80.47 MiB** | -95.80 MiB (-54.3%) | 38.39 ms | 35.18 ms | -8.4% |
| `select_hardening` | 64.00 MiB | **40.00 MiB** | -24.00 MiB (-37.5%) | 523.38 ms | 118.25 ms | -77.4% |
| `finalize` | 156.20 MiB | **40.69 MiB** | -115.51 MiB (-73.9%) | 54.91 ms | 20.89 ms | -62.0% |
| Processor `1024 x 1024` | 133.61 MiB | **45.39 MiB** | -88.22 MiB (-66.0%) | 197.25 ms | 63.38 ms | -67.9% |
| Processor `2048 x 2048` | 533.92 MiB | **169.01 MiB** | -364.91 MiB (-68.3%) | 873.18 ms | 301.06 ms | -65.5% |

CUDA (RTX 4090, shared GPU 4), same shapes:

| Case | Before peak | After peak | Peak change | Before median | After median | Latency change |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `build_grid` | 28.00 MiB | **3.34 MiB** | -24.66 MiB (-88.1%) | 4.32 ms | 3.44 ms | -20.4% |
| `initialize_state` | 112.00 MiB | **48.00 MiB** | -64.00 MiB (-57.1%) | 1.23 ms | 2.51 ms | +104.1% |
| `soft_dequant` forward | 176.27 MiB | **36.12 MiB** | -140.15 MiB (-79.5%) | 1.41 ms | 1.72 ms | +22.0% |
| `soft_dequant` forward + backward | 176.27 MiB | **80.47 MiB** | -95.80 MiB (-54.3%) | 1.58 ms | 2.93 ms | +85.4% |
| `select_hardening` | 144.77 MiB | 144.77 MiB | 0 (0%) | 1.16 ms | 1.32 ms | +13.8% |
| `finalize` | 156.20 MiB | **40.69 MiB** | -115.51 MiB (-73.9%) | 1.58 ms | 3.37 ms | +113.3% |
| Processor `1024 x 1024` | 145.51 MiB | **53.16 MiB** | -92.35 MiB (-63.5%) | 15.82 ms | 14.75 ms | -6.8% |
| Processor `2048 x 2048` | 517.67 MiB | **197.16 MiB** | -320.51 MiB (-61.9%) | 17.80 ms | 20.80 ms | +16.9% |

The CUDA `select_hardening` peak at `2048 x 2048` is dominated by PyTorch's
stable-sort workspace, which the CPU `kthvalue` path avoids; at `1024 x 1024`
the peak drops from 19 MiB to 14 MiB.  The sub-millisecond CUDA solver cases
pay extra Python and kernel-launch overhead for bounded chunks; the processor
`2048` case trades about 3 ms for 320 MiB less transient VRAM.  All CPU
solver cases are faster, and the CPU processor cases are 3.1x and 2.9x faster.

The regression suite is
[tests/test_tesseraq_quant_memory.py](../tests/test_tesseraq_quant_memory.py).
It pins peak bounds on CPU and CUDA, compares every solver stage bitwise
against independent expanded-grid references, checks FP64 gradients, checks
that backward saves no new full plane, and covers tie-heavy hardening,
single-column and oversized-group boundaries, and processor peaks at 1024 and
2048.  On unmodified base `8ebf7ce83`, 15 of its 76 tests fail: backward saves
38,784 new bytes; `build_grid` 28.00 MiB; `initialize_state` 112.00 MiB;
`soft_dequant` 176.27 MiB; CPU hardening 19.00 MiB against 16 MiB; `finalize`
156.20 MiB; and processor peaks 133.61 MiB CPU / 145.51 MiB CUDA at 1024 and
533.92 MiB CPU / 517.67 MiB CUDA at 2048.  All 76 pass on the branch.  The
affected suite (TesseraQ config/math/packing, dead-column grids, sort
determinism, the new memory suite and tiny Llama end-to-end quantization)
reports 246 passed.  A 29-tensor payload (soft dequant, three hardening rounds,
finalization and processor results) matched bitwise across base and branch on
both CPU and CUDA.

```bash
# CPU and CUDA benchmark (run the same command in base and branch trees):
PYTHONPATH=$PWD /root/venv/bin/python \
  tests/benchmark/bench_tesseraq_memory.py --device cpu --rounds 5
CUDA_VISIBLE_DEVICES=4 PYTHONPATH=$PWD /root/venv/bin/python \
  tests/benchmark/bench_tesseraq_memory.py --device cuda --rounds 3

# Affected tests:
CUDA_VISIBLE_DEVICES=4 PYTHONPATH=$PWD /root/venv/bin/python -m pytest \
  tests/test_tesseraq.py tests/test_tesseraq_math.py \
  tests/test_tesseraq_packing.py tests/test_dead_column_grids.py \
  tests/test_sort_determinism_contract.py \
  tests/test_tesseraq_quant_memory.py \
  tests/models/test_tesseraq_e2e.py -q -rs --disable-warnings
```

Limitations: measured on one RTX 4090 (shared GPU 4) and one host CPU; ROCm,
MPS and other GPU architectures were not re-run here.  The CUDA stable-sort
workspace for `select_hardening` remains a full-plane allocation; only the CPU
path avoids the sorted planes.  The chunk budgets are module constants, not
environment switches.  The general fallback still expands the grid for
arbitrary `g_idx`, non-contiguous tensors, or grad-requiring weight and grid
inputs, preserving the differentiable contract for those cases.

### Scratch contract

| Field | Value |
| --- | --- |
| Operation | TesseraQ grid fitting, state initialization, soft-dequant forward/backward, hardening, finalization, and processor training |
| Regimes | Quantization-time CPU and CUDA solver paths; packed inference unchanged |
| Dispatch domain | Canonical contiguous group layouts use bounded group broadcast; arbitrary `g_idx`, non-contiguous tensors, and grad-requiring weight/grid inputs keep the expanded index-select path |
| Layouts | Weight remains `[rows, columns]`; group metadata remains `[rows, groups]`; `g_idx` is unchanged |
| Numerics | Forward outputs, masks, codes, scales, zero points and losses are bitwise identical to the expanded-grid formulation in tested dtypes and layouts; backward recomputes in bounded chunks and matches the FP64 oracle within FP32 rounding |
| Determinism | Quantiles use `kthvalue` on CPU and `stable=True` sort on CUDA; equal scores produce the same threshold and selected set; no device-dependent tie ordering |
| Forward dtype | Quantized outputs and state tensors keep their existing FP32/FP16 dtypes; no forward dtype cache or dtype-change invalidation |
| Arch coverage | CPU x86-64 and NVIDIA RTX 4090 (sm_89) exercised; ROCm, MPS and other CUDA architectures were not rerun here |
| Resources | Bounded chunk scratch (`_CHUNK_ELEMENTS = 4,000,000`, `_ONESHOT_CHUNK_ELEMENTS = 1,000,000`, `_FINITE_CHECK_ELEMENTS = 500,000`); output/state planes only; CUDA stable-sort workspace at hardening |
| Runtime contract | No persistent dense or dequantized cache; autograd saves tensor references and recomputes; no environment switch, monkeypatch or global registration |
| Selectability | No new backend or config field; canonical layout detection is automatic with a general fallback |

## GPTVQ quantization scratch

GPTVQ quantizes one projection at a time in
`gptqmodel/quantization/gptvq.py` and packs/decodes it in
`gptqmodel/quantization/gptvq_codec.py`.  Its calibration, solver and replay
paths are separate from `GPTVQLinear` inference, which already decodes bounded
output-row tiles.  The quantization-time peak came from several full-size
planes that coexisted:

1. `solve_gptvq_weight` converted and cloned the weight and Hessian with two
   copies when the source dtype differed from the work dtype, then kept the
   Hessian copy alive through the solve and the FP64 loss.
2. The loss materialized FP64 weight, decoded weight, residual, Hessian and
   matmul planes for the whole projection at once.
3. `indices_blocks` and `pack_gptvq_indices` used INT64 planes for 4-bit
   indices and materialized another full INT64 copy plus comparison planes.
4. `select_gptvq_indices` built the full `[..., N, K, d]` weighted difference
   and an INT64 candidate plane for every k-means and pair assignment.
5. `decode_gptvq_weight` unpacked every group to INT64 and gathered a full
   decoded plane before materializing the contiguous `[out, in]` weight.
6. `_snapshot_locked` and `_merge_locked` allocated a full `raw_new` sum
   beside the previous Hessian and a new combined Hessian, even when a single
   device chunk could be reused.

The optimized paths keep the same arithmetic order for codes, codebooks,
scales, decoded weights and loss within FP64 chunk boundaries.  No scratch or
expanded weight is retained after the call; `GPTVQLinear` still retains only
the packed buffers and bias.

### Old and new tensor lifecycle

```mermaid
flowchart LR
    subgraph OLD_SOLVER["Before: full GPTVQ solver planes"]
        direction TB
        W0["weight"] --> WW0["to work dtype then clone"]
        H0["Hessian"] --> HW0["to work dtype then clone"]
        HW0 --> F0["Cholesky factor U"]
        WW0 --> SOLVE0["column-block compensation"]
        F0 --> SOLVE0
        SOLVE0 --> IDX0["int64 index plane"]
        IDX0 --> PK0["int64 pack copy"]
        SOLVE0 --> DEC0["full work-dtype decode"]
        DEC0 --> LOSS0["full FP64 residual, weight, decoded, Hessian and product"]
    end
    style WW0 fill:#ffccc7,stroke:#cf1322
    style HW0 fill:#ffccc7,stroke:#cf1322
    style IDX0 fill:#ffccc7,stroke:#cf1322
    style PK0 fill:#ffccc7,stroke:#cf1322
    style LOSS0 fill:#ffccc7,stroke:#cf1322
```

```mermaid
flowchart LR
    subgraph NEW_SOLVER["After: bounded GPTVQ solver scratch"]
        direction TB
        H1["owned or single-copy Hessian"] --> F1["Cholesky factor U"]
        F1 --> REL1["release Hessian before weight copy"]
        REL1 --> W1["single weight work copy"]
        W1 --> SOLVE1["column-block compensation"]
        SOLVE1 --> IDX1["uint8 index plane"]
        IDX1 --> PK1["pack in 2 Mi element chunks"]
        SOLVE1 --> REL2["release work, U, error block and views"]
        REL2 --> DEC1["chunked decode above forward tile budget"]
        DEC1 --> LOSS1["FP64 loss in row and column chunks"]
        H1 -.->|"non-finite or Cholesky failure"| ERR1["ValueError fail closed"]
    end
    style F1 fill:#d9f7be,stroke:#237804
    style W1 fill:#d9f7be,stroke:#237804
    style IDX1 fill:#d9f7be,stroke:#237804
    style PK1 fill:#d9f7be,stroke:#237804
    style LOSS1 fill:#d9f7be,stroke:#237804
    style ERR1 fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
```

```mermaid
flowchart LR
    subgraph OLD_CODEC["Before: full codec planes"]
        direction TB
        S0["select: N x K x d weighted difference and int64 candidate"] --> R0["indices and min distance"]
        P0["pack: full int64 copy and comparison planes"] --> BY0["packed bytes"]
        U0["unpack: full int64 index plane"] --> G0["full gather plane"]
        G0 --> D0["contiguous decoded weight copy"]
    end
    style S0 fill:#ffccc7,stroke:#cf1322
    style P0 fill:#ffccc7,stroke:#cf1322
    style U0 fill:#ffccc7,stroke:#cf1322
    style D0 fill:#ffccc7,stroke:#cf1322
```

```mermaid
flowchart LR
    subgraph NEW_CODEC["After: bounded selection, packing and decode"]
        direction TB
        S1["small select: original direct path"] --> R1["indices and min distance"]
        S2["large select: per-coordinate accumulation and int32 candidate"] --> R1
        P1["pack: aminmax validation then 2 Mi element chunks"] --> BY1["packed bytes"]
        U1["row-block chunk bounded by index and value planes"] --> G1["chunk gather"]
        G1 --> D1["copy permuted chunk into weight view"]
        T1["forward tile at most 1 Mi elements"] --> U1
        P1 -.->|"index out of range"| ERR2["ValueError before return"]
        S2 -.->|"non-broadcastable"| ERR2
    end
    style S2 fill:#d9f7be,stroke:#237804
    style P1 fill:#d9f7be,stroke:#237804
    style U1 fill:#d9f7be,stroke:#237804
    style D1 fill:#d9f7be,stroke:#237804
    style ERR2 fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
```

Every decode, including `GPTVQLinear` tiles at most
`DECODE_TILE_VALUES = 2^20` decoded values, uses the row-block chunk path; the
returned weight is the only full plane.  The inference decode update is
documented in [AQLM and GPTVQ inference scratch](#aqlm-and-gptvq-inference-scratch).

| Tensor / plane | Before | After |
| --- | --- | --- |
| Weight work copy | `.to(work_dtype).clone()` created a second copy when dtypes differed | `_work_copy` creates one private plane |
| Hessian work copy | Always cloned, then stayed live through solve and loss | Reused when `owns_hessian=True` and dtype/device match; otherwise one copy; diagonal restored; released before weight copy |
| Solver indices | `int64` `[row_blocks, col_blocks, 8, 128]` plane | `uint8` plane; packed bytes written in bounded chunks |
| Pack validation | Full comparison planes plus full `int64` conversion | `aminmax` scalar validation plus 2 Mi element packing chunks |
| Selection | Full `[..., N, K, d]` weighted difference and `int64` candidate | Direct path below 262,144 elements; per-coordinate accumulation and `int32` candidate above it |
| Distance weights | Full `u_factor * u_factor` square plane | Column chunks bounded to 2 Mi elements |
| Decode | Full `int64` unpack, full gather and a second contiguous weight copy | Row-block chunks copying a permuted view directly into the output; inference decode bounds both index and value planes |
| Hessian merge | `raw_new` plus `combined` beside the old Hessian | Single chunk becomes the merged plane; existing Hessian merge uses one combined copy |
| Loss | Full FP64 residual, weight, decoded, Hessian and product planes | Row/column chunks of 2 Mi FP64 elements; identical oracle result within FP64 rounding |
| Retained state | No quantization scratch retained | Unchanged: none |

### Measured impact

Measured with `tests/benchmark/bench_gptvq_quant_memory.py` on a shared host
CPU (`torch.set_num_threads(8)`) and one RTX 4090 (`CUDA_VISIBLE_DEVICES=1`,
Torch `2.15.0+cu132`).  The CPU host was shared with other workers; the paired
CPU solve rounds were interleaved base/candidate.  GPU device 1 was idle at
the start of each paired run, but the host remained shared.  Peak is the live
storage probe peak for one call (excluding prepared inputs); CUDA peak is
`max_memory_allocated - baseline`.  Latencies are medians of repeated
synchronized calls after warm-up.  Solver loss differs by at most FP64
summation rounding (observed 2.9e-11 absolute on a 4096x2048 fixture); all
discrete payload fields and decoded weights matched bitwise.

CPU, 8 threads, shared host:

| Scenario | Peak before | Peak after | Peak change | Wall median before | Wall median after | Latency change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `select_gptvq_indices` 256x1024x2, K=16 | 149.00 MiB | **64.00 MiB** | -85.00 MiB (-57.0%) | 77.1 ms | **17.8 ms** | -76.9% |
| `pack_gptvq_indices` 4096 groups, int64 | 32.00 MiB | **6.00 MiB** | -26.00 MiB (-81.3%) | 5.87 ms | **0.85 ms** | -85.5% |
| `decode_gptvq_weight` 2048x2048, FP32 | 48.25 MiB | **24.25 MiB** | -24.00 MiB (-49.7%) | 2.81 ms | 4.29 ms | +52.7% |
| `solve_gptvq_weight` 512x2048, kmeans 1 | 101.82 MiB | **52.77 MiB** | -49.05 MiB (-48.2%) | 774 ms | **603 ms** | -22.1% |
| `GPTVQ.materialize_hessian` 1024 columns | 8.00 MiB | **4.00 MiB** | -4.00 MiB (-50.0%) | 0.292 ms | **0.256 ms** | -12.3% |
| `GPTVQ.quantize` 128x1024, kmeans 1 | 24.93 MiB | **15.50 MiB** | -9.43 MiB (-37.8%) | 113.1 ms | 112.9 ms | -0.2% |

The CPU host was heavily shared during these runs; a later paired run of the
task row varied from 114 ms to 215 ms while the peak stayed at 15.50 MiB.
The interleaved `solve_gptvq_weight` rounds are the more reliable CPU latency
comparison.

CUDA, RTX 4090 device 1:

| Scenario | Probe peak before | Probe peak after | CUDA peak before | CUDA peak after | Wall median before | Wall median after |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `select_gptvq_indices` 256x1024x2, K=16 | 149.00 MiB | **64.00 MiB** | 149.00 MiB | **64.00 MiB** | 0.268 ms | **0.196 ms** |
| `pack_gptvq_indices` 4096 groups, int64 | 32.00 MiB | **6.00 MiB** | 32.00 MiB | **6.00 MiB** | 0.089 ms | 0.096 ms |
| `decode_gptvq_weight` 2048x2048, FP32 | 48.25 MiB | **24.25 MiB** | 48.25 MiB | **24.25 MiB** | 0.292 ms | 0.413 ms |
| `solve_gptvq_weight` 512x2048, kmeans 1 | 101.82 MiB | **52.77 MiB** | 101.94 MiB | **52.77 MiB** | 0.155 ms | 0.165 ms |
| `GPTVQ.materialize_hessian` 1024 columns | 8.00 MiB | **4.00 MiB** | 12.13 MiB | 12.13 MiB | 0.089 ms | **0.080 ms** |
| `GPTVQ.quantize` 128x1024, kmeans 1 | 24.93 MiB | **15.50 MiB** | 32.05 MiB | **23.29 MiB** | 0.070 ms | 0.081 ms |

The CUDA solve and task latencies are interleaved base/candidate medians of
four and five paired rounds on a shared host; their ranges overlap
(solve 0.140-0.168 ms before, 0.151-0.217 ms after; task 0.063-0.071 ms before,
0.074-0.088 ms after).  The standalone 2048x2048 decode trades extra chunk
launches for a smaller peak.  `GPTVQLinear.forward` now uses the same bounded
chunked decode for its tiles; its updated measurements are in
[AQLM and GPTVQ inference scratch](#aqlm-and-gptvq-inference-scratch).
The merge CUDA peak is unchanged because the caching allocator's existing
cuBLAS workspace dominates the live probe delta.

```bash
# Base tree then branch tree, CPU (shared host):
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. /root/venv/bin/python \
  tests/benchmark/bench_gptvq_quant_memory.py --threads 8 \
  --save /tmp/gptvq_cpu_base.pt

# Branch tree, CPU parity and measurements:
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. /root/venv/bin/python \
  tests/benchmark/bench_gptvq_quant_memory.py --threads 8 \
  --load /tmp/gptvq_cpu_base.pt

# CUDA on RTX 4090 device 1:
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. /root/venv/bin/python \
  tests/benchmark/bench_gptvq_quant_memory.py --threads 8 --device cuda \
  --save /tmp/gptvq_cuda_base.pt
```

The regression suite is
[tests/test_gptvq_quant_memory.py](../tests/test_gptvq_quant_memory.py).
On unmodified base `be290c437`, the 12 memory-bound nodes fail at their peak
assertions (`select` 37.25 MiB against 24 MiB, `pack` 32 MiB against 8 MiB,
`decode` 48.25 MiB against 28 MiB, `solve` 12.21 MiB against 9 MiB, fresh
merge 4 MiB against 1.5 MiB, and task quantize 24.93 MiB against 19 MiB; CPU
and CUDA pairs), while the boundary and oracle nodes pass.  After the change
all 19 nodes pass, including the independent FP64 loss oracle with a
non-symmetric Hessian, the independent decode oracle over minimal and
multi-chunk geometries, tie/empty selection boundaries, pack dtype
boundaries, and owned-Hessian diagonal restoration.  The benchmark's paired
payload comparison reported bitwise-equal indices, codebooks, scales,
decoded weights, packed bytes, selection distances and merged Hessians for
every scenario; only the loss scalar differed by FP64 chunk-boundary
rounding.

### Quantization scratch contract

| Field | Value |
| --- | --- |
| Operation | GPTVQ Hessian-weighted 2-D vector quantization, codebook packing, dense decode and FP64 calibration loss |
| Regimes | Quantization-time solver for projections with `in_features` divisible by 256 and `out_features` divisible by 8; k-means iterations >= 0; FP32 and FP64 work dtypes; 2-bit nominal `gptvq-d2-v1` layout |
| Dispatch domain | Unchanged public entry points: `solve_gptvq_weight`, `GPTVQ.quantize`, `GPTVQ.quantize_weight`, `pack_gptvq_indices`, `unpack_gptvq_indices`, `decode_gptvq_weight`, `select_gptvq_indices`; no AUTO or backend selection change |
| Layouts | Unchanged `gptvq-d2-v1` nibble order, INT8 codebooks, FP32 per-group scale and `[out, in]` decode layout; `GPTVQLinear` row-tile alignment unchanged |
| Numerics | Discrete payloads and decoded weights bitwise identical on CPU and CUDA; FP64 loss uses bounded chunks and matches the independent FP64 oracle within `1e-10` relative; `GPTVQLinear` forward keeps its FP32 decode/reduce/bias epilogue |
| Determinism | Stable tie selection, sorted device-chunk reduction and unchanged arithmetic order; no new sort, top-k or atomics |
| Arch coverage | CPU x86-64 and NVIDIA RTX 4090 (`sm_89`, CUDA) exercised; ROCm, other GPU architectures and MPS were not run |
| Resources | Inference decode bounds index and value chunk planes separately; selection direct path <= 262,144 elements; pack chunks 2 Mi elements; loss chunks 2 Mi FP64 elements; distance-weight chunks 2 Mi elements; no persistent scratch |
| Runtime contract | Quantization-only changes; no graph capture, compile, training or environment switch; `owns_hessian=True` is an explicit caller ownership argument and restores the diagonal before returning |
| Selectability | n/a: no backend or config switch added; decode chunk geometry is derived from tensor dtype and device |

## AQLM and GPTVQ inference scratch

`AQLMLinear.forward` and `GPTVQLinear.forward` decode bounded output-row tiles
and keep only packed codebooks, indices, scales and bias.  Their decode helpers
and output assembly still materialized whole-tile duplicates:

1. `decode_aqlm_weight` copied the codebook into FP32 work dtype on every call
   and retained the selected codebook plane while allocating the next one.
2. `AQLMLinear.forward` retained every tile output and then materialized a
   second full-size concatenation.
3. `decode_gptvq_weight` validated the codebook twice, used a whole-tile direct
   path for forward tiles, and copied the permuted gather result into a second
   contiguous weight plane.  Large standalone decodes unpacked INT64 indices
   and gathered a full-size value plane before the output copy.

The bounded paths keep the same arithmetic order and public dispatch:
`decode_aqlm_weight` keeps the stored codebook dtype on accelerators whenever
promotion into the FP32/FP64 work dtype is exact and releases each selected
plane immediately after accumulation; scales stay one FP32 copy per call.  CPU
keeps the FP32 codebook work copy because mixed-dtype additions are slower.
`AQLMLinear.forward` keeps a one-kernel concatenation for outputs up to 1 MiB;
larger outputs fill one preallocated tensor in two-tile concatenation batches,
with the adapter still applied once in wide precision.

`decode_gptvq_weight` validates once and always gathers bounded row-block
chunks directly into the preallocated output, so forward tiles and standalone
decodes share one bounded path.  Each chunk independently bounds its index
plane (2 MiB) and value plane (2 MiB on CPU, 3 MiB on accelerators).  CPU
unpacks with vectorized byte operations and INT64 indices; accelerators write
INT32 indices in place through even/odd views.  No second contiguous weight
copy survives the call.

### Old and new tensor lifecycle

```mermaid
flowchart LR
    subgraph OLD_AQLM["Before: AQLM decode and forward"]
        direction TB
        CB0["codebooks"] --> CPY0["full FP32 codebook copy"]
        SC0["scales"] --> SCPY0["FP32 scale copy per call"]
        T0["row tile codes"] --> IDX0["int64 index tile"]
        IDX0 --> SEL0["selected plane"]
        SEL0 --> DEC0["FP32 decoded tile"]
        CPY0 --> DEC0
        DEC0 --> W0["cast tile weight"]
        W0 --> L0["append tile output"]
        L0 --> CAT0["full-output torch.cat copy"]
    end
    style CPY0 fill:#ffccc7,stroke:#cf1322
    style SEL0 fill:#ffccc7,stroke:#cf1322
    style L0 fill:#ffccc7,stroke:#cf1322
    style CAT0 fill:#ffccc7,stroke:#cf1322
```

```mermaid
flowchart LR
    subgraph NEW_AQLM["After: bounded AQLM decode and staged forward"]
        direction TB
        CB1["codebooks"] --> CBW1["stored dtype on accelerators<br/>FP32 work copy on CPU"]
        SC1["scales"] --> SCW1["FP32 scale copy per call"]
        T1["row tile codes"] --> IDX1["tile int64 indices"]
        IDX1 --> SEL1["selected plane"]
        CBW1 --> SEL1
        SEL1 --> DEC1["decoded slice"]
        DEC1 --> REL1["release selected<br/>before next codebook"]
        DEC1 --> W1["cast tile weight"]
        W1 --> MORE1{"output <= 1 MiB?"}
        MORE1 -- yes --> CAT1["torch.cat tiles"]
        MORE1 -- no --> STAGE1["preallocated output<br/>two-tile cat batches"]
    end
    style CBW1 fill:#d9f7be,stroke:#237804
    style SEL1 fill:#d9f7be,stroke:#237804
    style CAT1 fill:#d9f7be,stroke:#237804
    style STAGE1 fill:#d9f7be,stroke:#237804
```

```mermaid
flowchart LR
    subgraph OLD_GPTVQ["Before: GPTVQ decode and forward"]
        direction TB
        V0["validate packed, table, scale"] --> V1["validate table and scale again"]
        P0["packed indices"] --> U0["full-chunk int64 unpack"]
        U0 --> G0["full-chunk gather"]
        G0 --> C0["permute then contiguous copy"]
        C0 --> W0["decoded tile or weight"]
        F0["forward tile direct path"] --> U0
    end
    style V1 fill:#ffccc7,stroke:#cf1322
    style U0 fill:#ffccc7,stroke:#cf1322
    style G0 fill:#ffccc7,stroke:#cf1322
    style C0 fill:#ffccc7,stroke:#cf1322
```

```mermaid
flowchart LR
    subgraph NEW_GPTVQ["After: one bounded GPTVQ decode path"]
        direction TB
        V1["validate once"] --> DT1["decode table once"]
        P1["packed row-block chunk"] --> U1["index plane <= 2 MiB"]
        U1 --> G1["value plane <= 2 MiB CPU<br/><= 3 MiB accelerator"]
        DT1 --> G1
        G1 --> W1["copy permuted chunk<br/>into weight view"]
        W1 --> OUT1["preallocated output"]
        F1["forward tile <= 1 Mi elements"] --> P1
    end
    style V1 fill:#d9f7be,stroke:#237804
    style DT1 fill:#d9f7be,stroke:#237804
    style U1 fill:#d9f7be,stroke:#237804
    style G1 fill:#d9f7be,stroke:#237804
    style W1 fill:#d9f7be,stroke:#237804
```

### Measured impact

Measured with `tests/benchmark/bench_aqlm_gptvq_forward_memory.py` against
base `62410f223` on an RTX 4090 (physical GPU 0, `CUDA_VISIBLE_DEVICES=0`,
Torch `2.15.0+cu132`, Python 3.14.4, Torch CUDA 13.2).  The host was shared
(`320` CPUs, load average 3-19 during the runs), so CPU timings were collected
single-threaded (`torch.set_num_threads(1)`) and CUDA timings use the default
threads.  Each scenario ran one warm-up and five timed calls.  Peak live is the
Torch dispatch probe peak excluding prepared inputs and module buffers; CUDA
peak is the allocator delta around one call.  All saved outputs matched the
base tree bit for bit on CPU and CUDA.

CPU, one thread, shared host:

| Scenario | Live peak before | Live peak after | Change | Median latency before | Median latency after |
| --- | ---: | ---: | ---: | ---: | ---: |
| AQLM decode 2048x2048, FP32 | 26.02 MiB | **22.02 MiB** | -15.4% | 8.67 ms | 8.75 ms |
| AQLM forward 4096x4096, M=1, FP16 | 16.26 MiB | **12.26 MiB** | -24.6% | 37.46 ms | 37.25 ms |
| AQLM forward 4096x4096, M=2048, FP16 | 32.00 MiB | **29.25 MiB** | -8.6% | 2546.79 ms | 2539.36 ms |
| GPTVQ decode 1024x1024, FP32 | 12.06 MiB | **8.06 MiB** | -33.2% | 1.98 ms | 1.91 ms |
| GPTVQ decode 2048x2048, FP32 | 24.25 MiB | **20.25 MiB** | -16.5% | 7.71 ms | 7.51 ms |
| GPTVQ forward 4096x4096, M=1, FP16 | 12.09 MiB | **8.09 MiB** | -33.1% | 32.36 ms | 31.04 ms |
| GPTVQ forward 4096x4096, M=2048, FP16 | 60.06 MiB | **56.06 MiB** | -6.7% | 762.87 ms | 772.39 ms |

The final GPTVQ M=2048 CPU median moved within the shared-host variance range
(an earlier interleaved run measured 755-767 ms on both sides).

CUDA, RTX 4090:

| Scenario | Live peak before | Live peak after | CUDA peak before | CUDA peak after | Median latency before | Median latency after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AQLM decode 2048x2048, FP32 | 26.02 MiB | **20.01 MiB** | 26.02 MiB | **20.01 MiB** | 0.199 ms | 0.197 ms |
| AQLM forward 4096x4096, M=1, FP16 | 16.26 MiB | **10.01 MiB** | 16.26 MiB | **10.13 MiB** | 1.374 ms | 1.331 ms |
| AQLM forward 4096x4096, M=2048, FP16 | 32.00 MiB | **27.00 MiB** | 32.00 MiB | **29.13 MiB** | 1.401 ms | 1.367 ms |
| GPTVQ decode 1024x1024, FP32 | 12.06 MiB | **8.56 MiB** | 12.06 MiB | **8.56 MiB** | 0.252 ms | 0.191 ms |
| GPTVQ decode 2048x2048, FP32 | 24.25 MiB | **20.75 MiB** | 24.25 MiB | **20.75 MiB** | 0.397 ms | 0.340 ms |
| GPTVQ forward 4096x4096, M=1, FP16 | 12.09 MiB | **8.59 MiB** | 12.15 MiB | 12.15 MiB | 4.242 ms | 3.208 ms |
| GPTVQ forward 4096x4096, M=2048, FP16 | 60.06 MiB | **56.56 MiB** | 62.13 MiB | 62.13 MiB | 6.351 ms | 5.124 ms |

The GPTVQ CUDA allocator delta is unchanged on forward because the caching
allocator's existing cuBLAS workspace dominates the probe floor; the live
scratch peak still drops.  A same-process paired AQLM M=2048 check puts the
staged two-tile concatenation within about 5% of the legacy single-cat path;
the recorded base comparison above is within shared-host variance.

```bash
# Base worktree then branch worktree:
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
  tests/benchmark/bench_aqlm_gptvq_forward_memory.py \
  --device cuda --save /tmp/aqlm_gptvq_cuda_base.pt

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
  tests/benchmark/bench_aqlm_gptvq_forward_memory.py \
  --device cuda --load /tmp/aqlm_gptvq_cuda_base.pt

PYTHONPATH=. /root/venv/bin/python \
  tests/benchmark/bench_aqlm_gptvq_forward_memory.py \
  --device cpu --threads 1 --save /tmp/aqlm_gptvq_cpu_base.pt
```

The regression suite is
[tests/test_aqlm_gptvq_forward_memory.py](../tests/test_aqlm_gptvq_forward_memory.py).
On base `62410f223`, all 12 memory-bound nodes fail at their peak assertions
while all 24 bitwise/oracle nodes pass; after the change all 36 nodes pass on
CPU and CUDA.

### Inference scratch contract

| Field | Value |
| --- | --- |
| Operation | AQLM and GPTVQ portable inference decode and linear forward |
| Regimes | Any positive batch or sequence length; AQLM FP16/BF16/FP32 activations and codebook storage dtypes; GPTVQ FP16/BF16/FP32 activations; FP32/FP64 explicit decode |
| Dispatch domain | Unchanged: `AQLMLinear` / `BACKEND.AQLM_TORCH` and `GPTVQLinear` / `BACKEND.GPTVQ_TORCH`; no AUTO, backend or kernel selection change |
| Layouts | Unchanged AQLM `[M, K, 1, g]` codebooks, signed `[O, J, M]` codes, `[O, 1, 1, 1]` scales and `gptvq-d2-v1` packed bytes, `[G, 16, 2]` INT8 codebooks and FP32 scales |
| Numerics | Outputs bitwise equal to base on CPU and CUDA across all benchmark scenarios; AQLM forward dtype, single rounding, wide reduction and adapter epilogue unchanged; GPTVQ FP32 decode/reduce/bias epilogue unchanged |
| Determinism | No sort, top-k or atomics; chunk and tile traversal is fixed row order; selected planes are released without reordering accumulation |
| Arch coverage | CPU x86-64 and NVIDIA RTX 4090 (`sm_89`, CUDA 13.2) exercised; ROCm, MPS and other CUDA architectures were not run |
| Resources | AQLM decode tiles <= 1M FP32 values, selected plane released per codebook, forward staging bounded by two tiles; GPTVQ chunks bound index plane 2 MiB and value plane 2 MiB CPU / 3 MiB accelerator; no persistent dense/dequantized cache |
| Runtime contract | Eager Torch only; forward dtype contract and no graph capture/compile/training claims unchanged; no environment switches |
| Selectability | n/a: no new backend or config switch; small-output AQLM cat path is selected by output byte size, GPTVQ index dtype by device |

## Rotation and Hadamard scratch

The rotation helpers (`gptqmodel/quantization/rotation/rotation.py`) and the
portable Hadamard helpers (`gptqmodel/quantization/rotation/hadamard_utils.py`)
materialized full planes for every intermediate transform:

1. **Portable Walsh butterfly.** `_TorchHadamardTransform.hadamard_transform`
   used `torch.cat((left + right, left - right), dim=-1)` at every stage.  A
   4096-column FP16 row therefore held the input, the previous FP32 result,
   both half-plane sums, the concatenated full plane and the scaled output at
   the same time.
2. **Portable `matmul_hadU`.** `matmul_hadU` cloned its operand twice
   (`input` and `output`), allocated a full factor plane for `K > 1`, and then
   allocated another full plane for `/ sqrt(n)`.
3. **Exact linear-weight Hadamard.** `apply_exact_had_to_linear` converted the
   whole linear weight to FP32, then ran `matmul_hadU_cuda` on the full plane.
   A mixed-width weight held the full FP32 weight, the full Walsh output and
   the full factor product together before the final cast.
4. **LayerNorm fold.** `fuse_ln_linear` created two full FP64 planes per linear
   weight (`linear.weight.data.double()` and `W_ * gain`) before casting back
   to the weight dtype.
5. **Repeated factor materialization.** `get_hadK` rebuilt the constant
   Hadamard factor from a Python literal on every call, including every weight
   rotation.

### Old and new tensor lifecycle

#### Portable Walsh butterfly

```mermaid
flowchart LR
    subgraph OLD_BUTTERFLY["Before: concatenating butterfly"]
        X0["x"] --> R0["result = x.to compute dtype"]
        R0 --> A0["left + right half plane"]
        R0 --> B0["left - right half plane"]
        A0 --> C0["torch.cat full plane"]
        B0 --> C0
        C0 --> N0["result * scale full plane"]
        N0 --> Y0["cast to input dtype"]
    end
```

```mermaid
flowchart LR
    subgraph NEW_BUTTERFLY["After: owned buffer and bounded scratch"]
        X1["x"] --> W1["owned work plane"]
        W1 --> S1["save left half to scratch"]
        S1 --> S2["write sum and difference in place"]
        S2 --> SC1["scale in place"]
        SC1 --> Y1["cast once to input dtype"]
        SCR["scratch <= 4 MiB"] --> S1
    end
```

#### Portable matmul and exact weight transform

```mermaid
flowchart LR
    subgraph OLD_HAD["Before: full Hadamard planes"]
        X0["operand or weight"] --> A0["clone or full FP32 plane"]
        A0 --> B0["full Walsh plane"]
        B0 --> C0["full factor plane"]
        C0 --> D0["full normalized or cast plane"]
    end
```

```mermaid
flowchart LR
    subgraph NEW_HAD["After: owned buffer and bounded tiles"]
        X1["operand or weight"] --> T1["owned buffer or <= 32 MiB tile"]
        T1 --> H1["in-place Walsh butterfly"]
        H1 --> F1["row-tiled factor or block transform"]
        F1 --> N1["in-place normalize or cast to output"]
        N1 --> MORE{"more tiles?"}
        MORE -- "yes" --> T1
        MORE -- "no" --> DONE["return or assign weight data"]
    end
```

#### LayerNorm fold

```mermaid
flowchart LR
    subgraph OLD_FUSE["Before: two full FP64 planes"]
        W0["linear weight"] --> D0["double full weight"]
        W0 --> M0["double * gain full plane"]
        M0 --> C0["cast full weight"]
        D0 --> B0["matmul with norm bias"]
    end
```

```mermaid
flowchart LR
    subgraph NEW_FUSE["After: row tiles"]
        W1["linear weight"] --> T1["row tile <= 16 MiB FP64"]
        T1 --> B1["tile bias dot product"]
        T1 --> M1["tile mul_ norm gain"]
        B1 --> CB1["copy cast into output bias"]
        M1 --> CW1["copy cast into output weight"]
        CW1 --> MORE{"more rows?"}
        MORE -- "yes" --> T1
        MORE -- "no" --> DONE["assign weight and bias data"]
    end
```

```mermaid
flowchart TD
    ENTRY["Hadamard helper entry"] --> GATE{"grad enabled and operand requires grad?"}
    GATE -- "yes" --> REF["differentiable full-plane path"]
    GATE -- "no" --> BOUNDED["bounded owned-buffer path"]
```

The forward-dtype and dispatch behavior are unchanged: outputs keep the input
dtype, the native `gptqmodel_hadamard` and Triton fallback selection is
unchanged, and the quantization path never retains a dense weight copy.  The
only retained new state is the read-only constant Hadamard factor cache (at
most 172 x 172 FP32 values).

| Area | Before | After | Code |
| --- | --- | --- | --- |
| Portable butterfly | `torch.cat` allocated a full plane beside two half planes at every stage | Owned work plane written in place with a bounded half-plane scratch; final scale in place | `hadamard_utils.py` `_inplace_walsh_butterfly` (`:28`), `_TorchHadamardTransform` (`:233`) |
| Portable `matmul_hadU` | Two clones, a full factor plane and a full normalization plane | One owned buffer, in-place butterfly, row-tiled factor multiply, in-place normalization | `hadamard_utils.py` `matmul_hadU` (`:132`) |
| Exact weight Hadamard | Full FP32 weight, full Walsh plane and full factor plane per weight | Weights fitting one tile keep the single call; larger weights stream 32 MiB row or column tiles | `hadamard_utils.py` `apply_exact_had_to_linear` (`:554`) |
| LayerNorm fold | Full FP64 weight copy plus full FP64 product plane | Row-tiled FP64 scale and bias dot product, cast into preallocated outputs | `rotation.py:119` |
| Constant factors | Rebuilt from Python literals per call | Read-only `lru_cache` per factor | `hadamard_utils.py` `get_hadK` (`:59`), cached `get_had12` (`:689`) |
| Retained state | None | Read-only factor constants only; no weight or activation cache | n/a |

### Measured impact

Peak extra memory is the transient above pre-existing live tensors:
`torch.profiler` CPU memory timeline (`max - start`) on CPU and
`torch.cuda.max_memory_allocated() - baseline` on CUDA.  Latencies are medians
of synchronized repeated calls after one warm-up.  CPU latencies used paired
alternating old/new runs with `OMP_NUM_THREADS=8` on the shared host; CUDA
latencies used `CUDA_VISIBLE_DEVICES=2` (RTX 5090, sm_120), torch
`2.15.0+cu132`, 10 repeats.

| Case | Device | Peak extra MiB before | Peak extra MiB after | Latency ms before | Latency ms after |
| --- | --- | ---: | ---: | ---: | ---: |
| `_TorchHadamardTransform` `4096x4096` FP16 | CPU | 224.0 | 96.0 | 325.6 | 38.1 |
| `matmul_hadU` `2048x4096` FP32 | CPU | 80.0 | 36.0 | 26.3 | 12.2 |
| `apply_exact_had_to_linear` `4096 -> 2048` FP16 | CPU | 128.0 | 68.0 | 182.1 | 24.4 |
| `fuse_ln_linear` `4096 -> 2048` FP16 | CPU | 144.0 | 48.1 | 26.6 | 13.0 |
| `apply_exact_had_to_linear` `11008 -> 4096` FP16 | RTX 5090 | 524.2 | 222.2 | 3.552 | 2.114 |
| `fuse_ln_linear` `11008 -> 4096` FP16 | RTX 5090 | 774.0 | 118.1 | 2.135 | 1.173 |
| `apply_online_hadamard` `4096x768` BF16 (unchanged path) | RTX 5090 | 20.1 | 20.1 | 0.077 | 0.080 |
| `get_hadK(11008)` repeated (per call) | CPU | n/a | n/a | 1.68 | 0.0003 |

The transient-memory assertions and bitwise-parity checks live in
[`tests/test_hadamard_scratch_memory.py`](../tests/test_hadamard_scratch_memory.py).
On unmodified base `9b473d5e6`, the peak-bound and cache tests fail; after the
change all nodes pass and every weight transform matches the removed full-plane
formulation bit for bit.

### Kernel contract

| Field | Value |
| --- | --- |
| Operation | Exact Walsh-Hadamard transforms and norm folds used by rotation; mixed-width factor multiplication is unchanged |
| Regimes | Quantization-time weight rotation and norm folding; portable online Hadamard fallback for CPU and non-native CUDA dtypes |
| Dispatch domain | Unchanged: native `gptqmodel_hadamard` op, TorchAO Triton fallback, and portable Torch butterfly keep their existing device and dtype selection |
| Layouts | Unchanged; weights remain in their existing `[out, in]` layout and biases in place |
| Numerics | Bitwise identical to the removed full-plane formulations for tested dtypes, shapes and branches; FP64 reference tests preserved; output dtype follows the input dtype |
| Determinism | Elementwise butterflies and row-independent tiles add no cross-tile reduction, atomics or ordering changes |
| Arch coverage | CPU x86-64 and NVIDIA RTX 5090 (sm_120) exercised; other CUDA architectures, ROCm and MPS were not rerun here |
| Resources | 4 MiB butterfly scratch, 32 MiB weight tile, 16 MiB FP64 norm tile; read-only constant factors <= 172 x 172; no dense weight cache |
| Runtime contract | Grad-requiring operands keep the differentiable reference path; graph capture and compile paths are unchanged; no environment switch or global registration |
| Selectability | No new backend or config field; existing rotation/online-Hadamard flags and `backend=` selections are unchanged |

## Dense rotation and folded-Hadamard weight tiles

The preceding Hadamard pass bounded the butterfly, factor and exact-weight
helpers. Two dense transforms still materialized full working planes:

- `rotation.py`'s `rotate_embeddings`, `rotate_attn_inputs`,
  `rotate_attn_output`, `rotate_mlp_input`, `rotate_mlp_output` and
  `rotate_head` converted each whole projection weight to FP64 on the rotation
  device, multiplied the full matrix by `Q`, and cast the full result back to
  the stored dtype on the CPU.
- `fold_online_hadamard_weight` (used by dense export and the Torch fallback's
  `effective_weight`) converted the whole weight to its work dtype, made a full
  transposed or permuted contiguous copy, transformed the full plane, and cast
  a full output plane.

Every output row of `W @ Q` and every output column of `Q.T @ W` is an
independent dot product over the full input width. Every output column of the
folded weight is an independent transform over the input width. Both paths now
stream only that independent axis in tiles; the reduction axis is never split.

### Old and new rotation weight flow

```mermaid
flowchart LR
    subgraph OLD_ROT["Before: full FP64 weight planes"]
        W0["weight W on CPU, stored dtype"] --> C0["to(rotation device, FP64) full plane"]
        C0 --> M0["full matmul W @ Q or Q.T @ W"]
        M0 --> O0["to(cpu, stored dtype) full plane"]
        O0 --> A0["replace module weight"]
    end
```

```mermaid
flowchart LR
    subgraph NEW_ROT["After: bounded row or column tiles"]
        W1["weight W on CPU, stored dtype"] --> T1["slice rows or columns into <= 32 MiB FP64 tile"]
        T1 --> M1["tile matmul with Q on rotation device"]
        M1 --> C1["cast tile to stored dtype on CPU"]
        C1 --> O1["copy into output slice"]
        O1 --> MORE{"more tiles?"}
        MORE -- "yes" --> T1
        MORE -- "no" --> A1["replace module weight"]
    end
```

The empty weight returns an empty tensor without touching `Q` or the device.
The bias transform (`Q.T @ bias`) stays one small vector operation and keeps
its original dtype and CPU placement.

### Old and new folded-Hadamard weight flow

```mermaid
flowchart LR
    subgraph OLD_FOLD["Before: full folded weight planes"]
        W0["weight W: in x out"] --> D0["to work dtype full plane"]
        D0 --> P0["full transpose or permute + contiguous copy"]
        P0 --> H0["full Hadamard transform"]
        H0 --> C0["cast full result to stored dtype"]
    end
```

```mermaid
flowchart LR
    subgraph NEW_FOLD["After: bounded output-column tiles"]
        W1["weight W: in x out"] --> T1["slice output columns into <= 8 MiB work plane"]
        T1 --> P1["tile transpose or group permute"]
        P1 --> H1["Hadamard transform on tile"]
        H1 --> C1["cast tile into output slice"]
        C1 --> MORE{"more columns?"}
        MORE -- "yes" --> T1
        MORE -- "no" --> DONE["return folded weight"]
    end
```

Unsupported partial widths still raise before any output tile is written. The
output tensor has the same shape, dtype and device as the input; no tile or
transposed copy outlives the call.

| Area | Before | After | Code |
| --- | --- | --- | --- |
| Dense model-wide rotation | Whole projection staged as full FP64 input and full FP64 product | Row or column tiles bounded by 32 MiB for two FP64 planes | `rotation.py` `_rotate_weight_tiles` (`:318`) |
| Rotation call sites | Six helpers each repeated the full `to(FP64)` / `matmul` / `to(CPU)` sequence | Embedding, attention input/output, MLP input/output and head share the bounded helper | `rotation.py:351`, `:357`, `:366`, `:377`, `:386`, `:410` |
| Folded online Hadamard | Full work plane, full transpose or permute copy, full transform, full cast | Output-column tiles bounded by 8 MiB work plane; output allocated once in stored dtype | `hadamard_utils.py:542`, `:595` |
| Partial Hadamard permutation | Full `permute(...).contiguous()` plane | Per-tile permutation inside the output-column loop | `hadamard_utils.py:607` |
| Retained state | Full work planes only for the call | Same; no new cache, buffer or module attribute | n/a |

### Measured impact

The benchmark is [`scripts/bench_rotation_scratch.py`](../scripts/bench_rotation_scratch.py).
It runs the removed full-plane formulation and the bounded implementation in
one process, alternating arm order each round. Peak is the transient above
pre-existing live tensors: `torch.profiler` CPU memory timeline (`max - start`)
on CPU and `torch.cuda.max_memory_allocated() - baseline` on CUDA. Latency is
the median of alternating synchronized rounds.

```bash
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. /root/venv/bin/python \
  scripts/bench_rotation_scratch.py --device cuda:0 --rounds 5
OMP_NUM_THREADS=8 PYTHONPATH=. /root/venv/bin/python \
  scripts/bench_rotation_scratch.py --device cpu --rounds 3
```

RTX 5090 (`CUDA_VISIBLE_DEVICES=2`, sm_120), torch `2.15.0+cu132`, FP16
weights, `Q` in FP64 on the GPU, five rounds. The host is shared, so latency
varies between runs; memory peaks are deterministic.

| Case | Shape | Before peak MiB | After peak MiB | Before ms | After ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Embedding rotation | 32768 x 4096 | 2056.1 | 40.1 | 1466.1 | 1722.0 |
| Attention input rotation | 4096 x 4096 | 264.1 | 40.1 | 185.6 | 161.7 |
| MLP input rotation | 11008 x 4096 | 696.1 | 40.1 | 500.4 | 487.1 |
| MLP output rotation | 4096 x 11008 | 696.1 | 40.1 | 493.8 | 388.9 |
| LM head rotation | 32768 x 4096 | 2056.1 | 40.1 | 1460.4 | 2296.8 |
| Folded online Hadamard | 11008 x 4096 | 696.1 | 134.0 | 2.4 | 2.3 |
| Folded online Hadamard | 4096 x 11008 | 516.0 | 118.0 | 1.4 | 0.8 |

The fold rows include the full output tensor (about 90 MiB for the first
shape), which is returned to the caller; the transient working planes are
bounded by the 8 MiB tile.

CPU (`OMP_NUM_THREADS=8`, shared host, three rounds, FP16):

| Case | Shape | Before peak MiB | After peak MiB | Before ms | After ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Embedding rotation | 8192 x 1024 | 144.0 | 52.0 | 63.2 | 51.1 |
| LM head rotation | 8192 x 1024 | 144.0 | 52.0 | 69.7 | 58.1 |
| Attention input rotation | 1024 x 1024 | 18.0 | 20.0 | 6.3 | 6.3 |
| MLP input rotation | 2048 x 1024 | 36.0 | 40.0 | 13.0 | 13.0 |
| MLP output rotation | 1024 x 2048 | 36.0 | 40.0 | 12.4 | 14.9 |
| Folded online Hadamard | 2048 x 1024 | 28.0 | 32.0 | 4.6 | 5.5 |

Shapes whose full FP64 or FP32 work plane already fits inside the tile budget
keep a single tile; their peak differs only by allocator bookkeeping. The
large embedding and projection rows are where the previous full planes
dominated.

### Numerics and scope

`_rotate_weight_tiles` compares against a full FP64 Torch matmul oracle.
FP16/BF16 results match bit for bit for the tested shapes; FP32/FP64 can differ
by at most one GEMM accumulation rounding step (`1.2e-7` on values near one for
FP32), within the quantization `1e-6` tolerance. The folded transform matches
the removed full-plane formulation bit for bit for FP16/BF16/FP64, and FP32
matches within `1e-5` (the only observed mismatch was a mixed-width FP32 GEMM
shape rounding). All four dtypes are covered on CPU and CUDA in
[`tests/test_rotation_weight_scratch.py`](../tests/test_rotation_weight_scratch.py).

The forward dtype contract is unchanged: weights keep their stored dtype and
CPU placement, `Q` remains FP64, and no dense weight or work plane is cached.
The rotation helper is quantization-only; `fold_online_hadamard_weight` serves
explicit dense export/dequantization and the dense Torch fallback, not the
quantized inference forward path.

The remaining `random_orthogonal_matrix` staging was audited and left
unchanged: a square FP64 QR factorization needs its input, Q and R factors and
the solver workspace at the same time (a 4096 matrix measured 896 MiB extra on
CUDA). Bounding it would require a different factorization algorithm and would
change the deterministic random rotation that is baked into checkpoints. The
Hadamard rotation matrix already builds its final buffer directly.

## Row-streamed Hadamard transforms

The portable widened butterfly and the mixed-width online Hadamard transform
still materialized full planes beside their outputs:

1. `_TorchHadamardTransform.hadamard_transform` computed FP16/BF16 inputs in a
   full FP32 work plane (twice the output plane) and then allocated the full
   cast plane while the work plane was still live.  A range-risky CPU FP32
   input did the same with an FP64 work plane.
2. `matmul_hadU_cuda` reshaped the operand to `(rows, K, inner)`, materialized
   a contiguous copy for non-contiguous inputs, allocated the full
   Walsh-transformed plane, and allocated the full factor product beside it.
   Mixed-width online prefill therefore held three full planes at once.
3. `fold_online_hadamard_weight` cast each folded tile into a temporary
   before copying it into the preallocated output, and
   `apply_exact_had_to_linear` kept the previous tile's `block` and `folded`
   tensors alive while the next tile allocated its own.

Every Walsh butterfly and mixed-width factor product is row-independent.  The
portable widened path now streams rows through a 32 MiB compute tile (with one
reused butterfly scratch) and writes each tile directly into a preallocated
output.  The mixed-width path keeps the original full-plane formulation for
decode-sized operands, differentiable calls, and CUDA planes at or below
64 MiB (CPU: 32 MiB), and otherwise streams rows through an 8 MiB CPU or
16 MiB CUDA tile, writing the factor product into the preallocated output
with `out=`.  Native repair runs per tile; the non-native FP64 repair tiles are
aligned to the same recovery row boundaries as the full-plane call so every
recovered row sees the identical batch arithmetic.  The folded weight casts
directly into its output tile, and both weight helpers release tile locals
before the next tile allocates.

### Old and new tensor lifecycle

```mermaid
flowchart LR
    subgraph OLD["Before: full-plane widened butterfly"]
        X0["x"] --> W0["full FP32 work plane"]
        W0 --> B0["in-place butterfly + scale"]
        B0 --> C0["full cast output plane"]
        C0 --> Y0["return"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: row tile and preallocated output"]
        X1["x"] --> O1["allocate output dtype plane"]
        O1 --> T1["row tile <= 32 MiB FP32 work"]
        T1 --> B1["butterfly with reused <= 4 MiB scratch"]
        B1 --> C1["cast tile into output slice"]
        C1 --> MORE{"more rows?"}
        MORE -- "yes" --> T1
        MORE -- "no" --> Y1["return output"]
    end
```

```mermaid
flowchart LR
    subgraph OLD_MIX["Before: full-plane mixed-width factor"]
        A0["operand X"] --> P0["reshape + contiguous copy"]
        P0 --> T0["full Walsh-transformed plane"]
        T0 --> M0["full factor product plane"]
        M0 --> R0["full-plane repair"]
        R0 --> Z0["return"]
    end
```

```mermaid
flowchart LR
    subgraph NEW_MIX["After: row-streamed mixed-width factor"]
        A1["operand X"] --> G1{"decode, grad, or plane <= limit?"}
        G1 -- "yes" --> F1["full-plane formulation"]
        G1 -- "no" --> O1["allocate result plane"]
        O1 --> T1["row tile: contiguous view or tile copy"]
        T1 --> H1["transform tile"]
        H1 --> M1["factor product into result slice"]
        M1 --> R1["native repair or aligned fallback tile"]
        R1 --> MORE{"more rows?"}
        MORE -- "yes" --> T1
        MORE -- "no" --> Z1["return result"]
    end
```

`torch.autocast(..., enabled=False)` wraps the factor product as before.  The
forward dtype contract is unchanged: the output keeps the input dtype and no
packed or dense weight is retained.  The tiled path adds no host
synchronization; the native repair kernel remains in-place per tile, and the
existing fallback scan is unchanged.

| Area | Before | After | Code |
| --- | --- | --- | --- |
| Portable widened butterfly | Full FP32/FP64 work plane plus full cast plane | Row tile bounded by 32 MiB, reused butterfly scratch, direct cast into preallocated output | `hadamard_utils.py` `_TorchHadamardTransform.hadamard_transform` (`:282`) |
| Mixed-width online transform | Full transformed plane plus full factor product, and a full contiguous copy for non-contiguous inputs | Rows streamed through an 8 MiB CPU or 16 MiB CUDA tile once the operand plane exceeds 32 MiB CPU / 64 MiB CUDA; decode and grad keep the full-plane path | `hadamard_utils.py` `matmul_hadU_cuda` (`:584`) |
| Repair alignment | Fallback FP64 recovery tiled across the whole result | Recovery row boundaries aligned with the per-tile transform; native repair runs per tile | `hadamard_utils.py` `matmul_hadU_cuda` (`:642`) |
| Folded weight | Each tile staged an extra cast plane | Tile casts directly into the preallocated output; tile locals released before the next | `hadamard_utils.py` `fold_online_hadamard_weight` (`:704`) |
| Exact weight Hadamard | Previous tile's block and folded planes stayed live during the next tile's allocations | Tiles release block and result before the next allocation | `hadamard_utils.py` `apply_exact_had_to_linear` (`:782`) |
| Retained state | None | None; no new cache or buffer | n/a |

The remaining Hadamard paths were audited and left unchanged: the native
`gptqmodel_hadamard` launcher and kernel already allocate only their output
(see [native fast Hadamard launcher staging](#native-fast-hadamard-launcher-staging)),
`matmul_hadU` already streams its factor multiply by rows, and the
`_TritonHadamardTransform` fallback was left full-plane because row tiling cut
its peak from 64 to 49 MiB at 4096 x 4096 but slowed that shape by 11% and
wider 4096/8192 shapes by 25-27%.

### Measured impact

The benchmark is
[`scripts/bench_hadamard_row_streaming.py`](../scripts/bench_hadamard_row_streaming.py).
The baseline arm loads `hadamard_utils.py` from a base checkout in the same
process, both arms alternate every round through `scripts/bench_ab.py`, and
every parity column is bitwise equality.  Peak is the transient above
pre-existing live tensors: a `TorchDispatchMode` live-storage probe on CPU and
`torch.cuda.max_memory_allocated() - baseline` on CUDA.

```bash
CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. OMP_NUM_THREADS=8 /root/venv/bin/python \
  scripts/bench_hadamard_row_streaming.py \
  --baseline-root /root/gptqmodel-agents/r11/hadamard_residual_base \
  --rounds 10 --iters 30 --cpu-rounds 6 --cpu-iters 2
```

RTX 5090 (`CUDA_VISIBLE_DEVICES=4`, sm_120), torch `2.15.0+cu132`, shared host,
selected GPU idle, 10 rounds and 30 iterations, FP16/BF16 operands:

| Case | Shape | Before peak MiB | After peak MiB | Before us | After us | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Mixed online decode | 1 x 11008 BF16 | 32.0 | 32.0 | 55.6 | 56.4 | within noise |
| Mixed online decode | 16 x 11008 BF16 | 32.7 | 32.7 | 53.6 | 54.6 | within noise |
| Mixed online prefill | 2048 x 11008 BF16 | 118.0 | 118.0 | 365.7 | 366.0 | within noise (below threshold) |
| Mixed online prefill | 4096 x 11008 BF16 | 204.0 | 134.0 | 733.2 | 739.4 | within noise |
| Portable widened butterfly | 4096 x 4096 FP16 | 96.0 | 68.0 | 1621.9 | 1631.6 | within noise |
| Exact weight Hadamard | 11008 -> 4096 FP16 | 246.1 | 214.1 | 1233.1 | 1237.2 | within noise |
| Folded online weight | 11008 x 4096 FP16 | 158.0 | 150.0 | 1795.2 | 1684.9 | 1.07x faster |

RTX 4090 (`CUDA_VISIBLE_DEVICES=0`, sm_89), same command and settings:

| Case | Shape | Before peak MiB | After peak MiB | Before us | After us | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Mixed online prefill | 4096 x 11008 BF16 | 180.1 | 110.1 | 734.4 | 683.0 | 1.08x faster |
| Portable widened butterfly | 4096 x 4096 FP16 | 96.0 | 68.0 | 1642.1 | 1597.3 | within noise |
| Exact weight Hadamard | 11008 -> 4096 FP16 | 222.2 | 190.2 | 1942.9 | 1932.2 | within noise |
| Folded online weight | 11008 x 4096 FP16 | 134.1 | 126.2 | 2344.3 | 2313.1 | within noise |

CPU (`OMP_NUM_THREADS=8`, shared host; latency noise floor reported per row):

| Case | Shape | Before peak MiB | After peak MiB | Before ms | After ms | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Portable widened butterfly | 4096 x 4096 FP16 | 96.0 | 68.0 | 26.2 | 20.6 | 1.27x faster, noise 3.5% |
| Mixed online prefill | 2048 x 11008 BF16 | 129.0 | 66.9 | 66.3 | 37.6 | 1.76x faster, noise 14.2% |

The transient assertions and bitwise parity checks live in
[`tests/test_hadamard_row_streaming.py`](../tests/test_hadamard_row_streaming.py).
On unmodified base `eefd731c2`, the six peak-bound nodes fail (portable CPU and
CUDA, mixed CPU and CUDA, and exact weight Hadamard); after the change all
seventeen nodes pass, with every parity case bitwise equal.

### Kernel contract

| Field | Value |
| --- | --- |
| Operation | Exact Walsh-Hadamard transforms, online rotation activation transform, folded weight transform, and mixed-width factor multiply/repair |
| Regimes | Decode `M <= 16` keeps the full-plane path; prefill streams rows when the mixed operand plane exceeds 32 MiB on CPU or 64 MiB on CUDA, and when the portable widened FP16/BF16 work plane exceeds 32 MiB |
| Dispatch domain | Unchanged backend selection (`gptqmodel_hadamard`, TorchAO Triton fallback, portable Torch). Tiling predicate is device class, operand plane bytes, and tile width; no new config or environment switch |
| Layouts | Unchanged; operands may be contiguous or row-strided, and non-contiguous 2-D inputs are copied one row tile at a time |
| Numerics | Bitwise identical to the removed full-plane formulations for FP16/BF16/FP32/FP64 on tested shapes and branches; output dtype follows the input dtype |
| Determinism | Rows are independent; no cross-row reduction, atomics, or ordering change |
| Arch coverage | CPU x86-64, NVIDIA RTX 4090 (SM89) and RTX 5090 (SM120) exercised; ROCm and MPS were not run here |
| Resources | Portable 32 MiB work tile + <= 4 MiB butterfly scratch; mixed 8 MiB CPU / 16 MiB CUDA tile; FP64 recovery aligned to 2M-element tiles; no retained scratch |
| Runtime contract | Grad-requiring operands and small planes keep the full-plane path; native repair stays in place and device-side; no new host sync; graph capture shape assumptions unchanged |
| Selectability | No new backend or config field; existing rotation/online-Hadamard flags and backend selections unchanged |

## Mixed Hadamard repair scratch

Mixed-width online Hadamard and weight rotation
(`matmul_hadU_cuda` in
[`hadamard_utils.py`](../gptqmodel/quantization/rotation/hadamard_utils.py))
apply a small Hadamard factor over the Walsh-transformed rows. FP16, BF16 and
FP32 cancellation can overflow individual outputs; those entries are
recomputed in FP64. On NVIDIA CUDA SM80+ the in-place kernel
`cutlass_hadamard_repair`
([`hadamard_repair.cu`](../gptqmodel_torch/csrc/hadamard_repair.cu)) repairs
only the failed entries and allocates no tensor scratch. The wrapper
([`hadamard_cuda.py`](../gptqmodel_torch/hadamard_cuda.py)) compiles the
kernel once per `(device, dtype)` and launches it on the current stream.

Everywhere else — CPU, non-NVIDIA CUDA, pre-SM80 and paths that cannot launch
the custom kernel — the previous fallback materialized a full `isfinite`
mask, then a full FP64 input copy, a full FP64 butterfly plane, the FP64
factor product, a cast plane and a `torch.where` plane while `transformed`
was still live. The new fallback releases `transformed` before repair and
streams rows through `_REPAIR_TILE_ELEMENTS` (2 Mi elements, 16 MiB per FP64
plane). CPU scans finiteness per tile and skips all-finite tiles; CUDA does
one device-side scan and then tiles only the FP64 recovery, avoiding a host
synchronization per tile.

### Old and new tensor lifecycle

```mermaid
flowchart LR
    subgraph OLD["Before: full-plane repair fallback"]
        A0["matmul_hadU_cuda"] --> B0["transformed = transform(original)"]
        B0 --> C0["result = factor @ transformed"]
        C0 --> D0{"CUDA SM80+?"}
        D0 -- "yes" --> E0["repair_mixed_output in place"]
        D0 -- "no" --> F0["finite = isfinite(result)<br/>full boolean plane"]
        F0 --> G0{"any nonfinite?"}
        G0 -- "no" --> Z0["return result"]
        G0 -- "yes" --> H0["wide = transform(original.double())<br/>full FP64 plane"]
        H0 --> I0["recovered = factor @ wide<br/>full FP64 plane"]
        I0 --> J0["torch.where full plane<br/>while transformed is live"]
        J0 --> Z0
        F0 -. "full-plane fallback" .-> X0["peak: result + transformed + full FP64 planes"]
        classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
        class X0 failure
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: bounded repair fallback"]
        A1["matmul_hadU_cuda"] --> B1["transformed = transform(original)"]
        B1 --> C1["result = factor @ transformed"]
        C1 --> D1["del transformed"]
        D1 --> E1{"CUDA SM80+?"}
        E1 -- "yes" --> F1["repair_mixed_output in place<br/>zero tensor scratch"]
        E1 -- "no" --> G1["_repair_mixed_fallback"]
        G1 --> H1{"device"}
        H1 -- "cpu" --> I1["per-tile isfinite<br/>skip finite tiles"]
        H1 -- "cuda" --> J1["one device-side isfinite scan<br/>return when all finite"]
        I1 --> K1["tile_rows = 2 Mi elements / width"]
        J1 --> K1
        K1 --> L1["FP64 tile butterfly, factor product and cast"]
        L1 --> M1["torch.where into result slice"]
        M1 --> N1{"more tiles?"}
        N1 -- "yes" --> K1
        N1 -- "no" --> Z1["return result"]
        F1 --> Z1
        L1 -. "nonfinite tile" .-> X1["tile scratch bounded by 16 MiB per FP64 plane"]
        classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
        class X1 failure
    end
```

### Scratch contract

| Area | Before | After | Code |
| --- | --- | --- | --- |
| Native CUDA repair | In-place kernel, no tensor scratch | Unchanged; audited zero tensor scratch | `hadamard_repair.cu` `cutlass_hadamard_repair`, `hadamard_cuda.py` `repair_mixed_output` |
| Transformed plane lifetime | Held through the fallback repair | Released after the factor product | `hadamard_utils.py` `matmul_hadU_cuda` |
| Finiteness scan | Full boolean mask and full-size CPU temporaries | CPU per-tile mask that skips finite rows; CUDA one device-side mask | `hadamard_utils.py` `_repair_mixed_fallback` |
| FP64 recovery | Full FP64 input copy, butterfly, factor product, cast and `where` planes | Row tiles of `_REPAIR_TILE_ELEMENTS` = 2 Mi elements (16 MiB per FP64 plane) | `hadamard_utils.py` `_repair_mixed_fallback` |
| BF16 cast | `cvt.rn.bf16.f64` fails to compile below SM90 | SM90+ keeps the native instruction; SM80/SM89 converts through FP32 with RNE | `hadamard_repair.cu` `cast_value` |
| Retained state | None | Only the read-only factor cache and compiled kernel modules; no tensor cache | `get_hadK`, `_kernel` |

### Kernel contract

| Field | Value |
| --- | --- |
| Operation | Repair nonfinite mixed-width factor outputs in place; fallback recomputes the affected rows in FP64 and preserves all finite bits |
| Regimes | Mixed-width online Hadamard and weight rotation; small-M decode and large-M prefill activation batches |
| Dispatch domain | Native kernel for contiguous FP16/BF16/FP32 CUDA tensors on SM80+ NVIDIA; CPU and non-native CUDA use the row-tiled fallback. No new config or environment switch |
| Layouts | Contiguous `(rows, K, inner)` original and output, `(K, K)` factor with arbitrary strides; input shapes and output dtype unchanged |
| Numerics | Native kernel preserves finite output bits and recomputes failed entries in FP64; CPU and tested CUDA fallback outputs match the removed full-plane formulation bit for bit; forward dtype contract preserved |
| Determinism | No atomics or split reductions; failed entries are processed in deterministic block order and each dot product reduces in fixed order |
| Arch coverage | RTX 5090 (sm_120) and RTX 4090 (sm_89) exercised; SM80 and ROCm were not run |
| Resources | Native kernel uses 96 bytes static shared memory and no tensor scratch; fallback tile uses at most 16 MiB per FP64 plane; no persistent dense cache |
| Runtime contract | Graph capture and replay tested on CUDA; no host sync or environment switch; CPU fallback scans finiteness in tiles and CUDA fallback does one device-side scan before tiled recovery |
| Selectability | Existing `backend=` and rotation flags are unchanged; native repair is selected by device/dtype/contiguity, with the tiled fallback as the documented fallback |

### Measured impact

Peak memory is the extra allocation above pre-existing inputs. CPU uses a
`TorchDispatchMode` live-storage probe with inputs excluded and 8 CPU threads;
CUDA uses `torch.cuda.max_memory_allocated() - baseline`. Latencies are the
`scripts/bench_ab.py` alternating medians and noise floors. The CUDA rows use
an RTX 5090 (sm_120, CUDA device 4) with torch `2.15.0+cu132`; the host was
shared with other jobs and the CPU results carry the measured noise floor.
The fallback rows disable `repair_mixed_output` for both arms to exercise the
CPU/ROCm/pre-SM80 path.

| Case | Device | Peak extra MiB before | Peak extra MiB after | Latency before | Latency after | Noise / verdict |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Online Hadamard FP16 M=16 W=5120 finite | RTX 5090 | 32.31 | 32.31 | 56.3 us | 56.5 us | 6.2%, within noise |
| Online Hadamard FP16 M=16 W=11008 overflow | RTX 5090 | 32.67 | 32.67 | 62.4 us | 62.4 us | 3.1%, within noise |
| Online Hadamard BF16 M=16 W=11008 finite | RTX 5090 | 32.67 | 32.67 | 55.2 us | 55.5 us | 4.4%, within noise |
| Online Hadamard FP16 M=2048 W=11008 finite | RTX 5090 | 118.00 | 118.00 | 297.9 us | 297.8 us | 3.0%, no change |
| Online Hadamard FP16 M=8192 W=11008 finite | RTX 5090 | 376.00 | 376.00 | 1549.3 us | 1549.6 us | 3.0%, no change |
| Online Hadamard FP16 M=8192 W=11008 overflow | RTX 5090 | 376.00 | 376.00 | 1825.8 us | 1824.2 us | 3.0%, no change |
| Online Hadamard FP32 M=2048 W=11008 finite | RTX 5090 | 204.00 | 204.00 | 468.8 us | 468.9 us | 3.0%, no change |
| Fallback repair FP16 M=2048 W=5120 finite | RTX 5090 | 90.00 | 72.00 | 137.8 us | 126.5 us | 4.2%, 1.09x faster |
| Fallback repair FP16 M=2048 W=5120 overflow | RTX 5090 | 242.01 | 97.96 | 2481.7 us | 2262.7 us | 3.0%, 1.10x faster |
| Fallback repair FP16 M=2048 W=11008 overflow | RTX 5090 | 494.50 | 150.50 | 8352.0 us | 8410.3 us | 3.0%, no change |
| Fallback repair FP32 M=2048 W=11008 overflow | RTX 5090 | 623.50 | 236.50 | 19051.9 us | 19013.1 us | 3.0%, no change |
| CPU repair FP32 M=16 W=5120 finite | CPU 8 threads | 0.70 | 0.62 | 522.2 us | 523.6 us | 4.7%, within noise |
| CPU repair FP16 M=16 W=5120 overflow | CPU 8 threads | 1.95 | 1.80 | 2237.8 us | 2214.3 us | 35.9%, within noise |
| CPU repair FP32 M=2048 11008 finite | CPU 8 threads | 193.50 | 172.00 | 78.03 ms | 57.72 ms | 3.5%, 1.35x faster |
| CPU repair FP32 M=2048 11008 overflow | CPU 8 threads | 623.50 | 258.00 | 313.60 ms | 199.76 ms | 6.5%, 1.57x faster |
| CPU repair FP16 M=2048 11008 overflow | CPU 8 threads | 494.50 | 129.00 | 1586.6 ms | 1477.2 ms | 3.0%, 1.07x faster |

The native CUDA repair kernel itself has zero tensor scratch, so its peak is
unchanged: the measured peak is the two mixed-width planes plus the 32 MiB
cuBLAS workspace that PyTorch allocates for the factor matmul. The CUDA
fallback rows (ROCm, pre-SM80 or tracing) drop from 90–624 MiB to 72–237 MiB.
CPU overflow rows drop because the full FP64 planes are gone; the remaining
258 MiB FP32 CPU peak is the portable transform's own FP64 widening for
extreme FP32 inputs, outside this repair scope.

The transient-memory, bitwise-parity and SM89 BF16 checks live in
[`tests/test_hadamard_repair_scratch.py`](../tests/test_hadamard_repair_scratch.py)
and the before/after harness is
[`scripts/bench_hadamard_repair_scratch.py`](../scripts/bench_hadamard_repair_scratch.py).

## Native fast Hadamard launcher staging

The native `gptqmodel_hadamard` ops
(`gptqmodel_ext/hadamard/hadamard.cpp` and
`fast_hadamard_transform_cuda.cu`) previously padded every width that was not a
multiple of 8 (plain) or `4 * K` (`12N`/`20N`/`28N`/`40N`) with
`torch::nn::functional::pad`, allocated a second padded output with
`empty_like`, and sliced the padded output back to the requested width. A
non-aligned call therefore held a padded input copy and a padded output plane
at once, and the returned tensor kept the padded storage. The kernel's vector
loads also assumed every row base was aligned, so a row-strided view could
raise `CUDA error: misaligned address`.

The launcher now allocates only the output. When the width is already
vector-aligned it allocates the exact contiguous shape. Otherwise it pads the
row stride only to the kernel's vector width (8 elements for 16-bit plain, 4
otherwise), copies only the valid columns into that same buffer when the input
rows are not already aligned, and lets the kernel mask the tail as zeros. The
kernel keeps vector loads and stores for full chunks and falls back to
element-wise accesses for a partial tail or a misaligned row.

```mermaid
flowchart LR
    subgraph OLD["Old: padded input copy and padded output"]
        X0["x: rows x W"] --> P0["pad to 8 or 4K<br/>alloc padded input, copy x"]
        P0 --> K0["kernel: read padded input, write padded output"]
        O0["empty_like padded input<br/>alloc padded output"] --> K0
        K0 --> S0["slice to W and reshape"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["New: output buffer only"]
        X1["x: rows x W"] --> Q1{"W vector-aligned?"}
        Q1 -- "yes" --> K1["kernel reads x and writes exact output"]
        Q1 -- "no" --> Q2{"input rows aligned?"}
        Q2 -- "yes" --> K2["kernel reads x and writes padded output"]
        Q2 -- "no" --> B1["allocate padded output<br/>copy valid columns into it"]
        B1 --> K3["kernel masks tail as zeros<br/>and writes in place"]
    end
```

| Area | Before | After |
| --- | --- | --- |
| Input staging | `torch::nn::functional::pad` allocated a padded input copy for every unaligned width | Copy only when input rows are not vector-aligned, into the padded output buffer; no second plane |
| Output allocation | `empty_like` of the padded input; the sliced result retained padded storage | Exact contiguous output when vector-aligned; otherwise padded only to the vector width |
| Peak extra | padded input + padded output (2x padded size) | one padded output buffer (or the exact output) |
| Strided rows | Vector loads assumed every row base was aligned and could fault | Per-row alignment check; aligned rows keep vector access, others use element-wise accesses |
| Kernel math | Padded zeros were loaded from the staging copy | The kernel zero-fills elements at and after the original width |

### Kernel contract

| Field | Value |
| --- | --- |
| Operation | Unnormalized Walsh-Hadamard transform over the last dimension, scaled by `scale`; `12N`/`20N`/`28N`/`40N` apply the matching order-K matrix and Walsh factor |
| Regimes | Small-M decode (M = 1..16 rows) and large-M prefill (M = 512..8192 rows); widths up to 32768 for plain and 12288/20480/28672/40960 for the special ops |
| Dispatch domain | CUDA only, FP16/BF16/FP32; the JIT `gptqmodel_hadamard` op; existing width limits and op names; `hadamard_align` selects 8 elements for 16-bit plain and 4 otherwise |
| Layouts | Input is contiguous along the last dimension; output is exact contiguous for vector-aligned widths, otherwise the last-dimension slice of a row-padded buffer |
| Numerics | Same float32 butterfly and scale multiply as before; bitwise identical to the previous padded path for every tested width and dtype; output dtype equals input dtype |
| Determinism | No cross-row or cross-thread reduction order changes and no atomics |
| Arch coverage | Run on NVIDIA RTX 4090 (sm_89); other CUDA architectures were not run here |
| Resources | Kernel shared memory is unchanged (32 KB plain; 24/40/28/40 KB special). The launcher allocates at most one padded output buffer. The rare FP32/BF16 non-finite repair path keeps its existing 128-byte per-thread local frame and allocates no tensor workspace |
| Runtime contract | Uses the current CUDA stream; copy and launch are on the same stream; no host sync; graph capture unchanged |
| Selectability | No new backend or config field; existing `hadamard_op` names and rotation dispatch are unchanged |

### Measured impact

Measured on a shared host with an idle NVIDIA RTX 4090 (CUDA device 3,
`nvidia-smi` GPU 4, 4 MiB used and 0% utilization at start), torch
`2.15.0+cu132`, 6 interleaved rounds and 6 iterations per arm via
`scripts/bench_hadamard_native_scratch.py --mode compare`. The baseline arm
emulates the removed launcher in Python (pad, aligned op, slice), so its
latency includes Python wrapper overhead; the decode speedups are upper bounds
and the peaks match the unmodified base checkout.

| Case | Peak before MiB | Peak after MiB | Latency before us | Latency after us | Noise / verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| decode FP16 W=4096 M=1 (aligned control) | 0.01 | 0.01 | 8.5 | 8.5 | 3.0%, within noise |
| decode FP16 W=4096 M=16 (aligned control) | 0.12 | 0.12 | 11.1 | 11.1 | 3.0%, within noise |
| prefill FP16 W=4096 M=2048 (aligned control) | 16.00 | 16.00 | 26.1 | 26.1 | 3.0%, within noise |
| prefill FP16 W=4096 M=8192 (aligned control) | 64.00 | 64.00 | 148.7 | 148.4 | 3.0%, within noise |
| decode FP16 W=4097 M=1 | 0.02 | 0.01 | 19.5 | 14.0 | 3.0%, 1.39x faster |
| decode FP16 W=4097 M=16 | 0.25 | 0.13 | 19.6 | 14.0 | 16.7%, 1.40x faster |
| prefill FP16 W=4097 M=512 | 8.02 | 4.01 | 27.1 | 24.3 | 3.0%, 1.11x faster |
| prefill FP16 12N W=60 M=2048 | 0.75 | 0.23 | 19.6 | 10.3 | 3.0%, 1.91x faster |
| prefill FP16 12N W=60 M=8192 | 3.00 | 0.94 | 26.2 | 17.7 | 3.0%, 1.48x faster |
| prefill FP16 12N W=100 M=8192 | 4.50 | 1.56 | 31.1 | 20.1 | 9.8%, 1.55x faster |
| prefill FP16 20N W=100 M=8192 | 5.00 | 1.56 | 39.2 | 30.5 | 3.0%, 1.29x faster |
| decode FP16 12N W=100 M=16 | 0.01 | 0.00 | 27.2 | 11.5 | 3.0%, 2.36x faster |
| decode FP16 20N W=100 M=16 | 0.01 | 0.00 | 19.5 | 9.2 | 3.0%, 2.12x faster |
| decode FP32 W=100 M=16 | 0.01 | 0.01 | 19.6 | 8.3 | 3.0%, 2.35x faster |
| prefill FP32 W=100 M=2048 | 1.62 | 0.78 | 19.6 | 8.7 | 3.0%, 2.26x faster |

The aligned control rows call the same op in both arms and stay within the
noise floor. The unaligned rows cut peak extra memory by half to two thirds
and preserve bitwise parity. The transient-memory, padded-tail parity,
FP64-oracle and strided-row regressions live in
[`tests/test_hadamard_native_staging.py`](../tests/test_hadamard_native_staging.py);
the before/after harness is
[`scripts/bench_hadamard_native_scratch.py`](../scripts/bench_hadamard_native_scratch.py).

## ADMM-Q solve scratch

`ADMMQ._admm_weight_solve` runs entirely during quantization. It retains no
Hessian, eigenvector, or iterate after the layer returns: `_quantize_impl`
clears `self.H` in its `finally` block, and the packed GPTQ checkpoint is the
only persisted result. The solve therefore has to bound transient VRAM/RAM
rather than cache any of these planes for reuse.

### Old tensor flow

The old solve built the FP32 preconditioned Hessian, the scaled weight plane,
and `W' H'` before the FP64 eigendecomposition, then allocated full iteration
planes per step and used a float-sized PairSwap code plane with full-batch
scoring.

```mermaid
flowchart TD
  A["_prepare_admm_system"] --> B["hessian_scaled<br/>FP32 C x C"]
  B --> C["weight_scaled<br/>FP32 R x C"]
  C --> D["hessian_weight<br/>FP32 R x C"]
  B --> E["hessian64<br/>FP64 C x C"]
  E --> F["linalg eigh"]
  F --> G["eigenvectors64 + eigenvalues64"]
  G --> H["FP32 eigen copy"]
  H --> I["_admm_solve_with_norm"]
  I --> J["rtn + discrete + previous"]
  J --> K["per-iteration continuous, RHS, target_scaled, target_weight, projected"]
  K --> L["_pairswap: FP32 code plane + full-batch scoring"]
```

### New tensor flow

```mermaid
flowchart TD
  A["_prepare_admm_system"] --> B["Row-chunked FP64 fill<br/>hessian64 only"]
  B --> C["linalg eigh"]
  C --> D["eigenvectors64 to weight dtype"]
  D --> E["Build hessian_scaled and weight_scaled"]
  E --> F["hessian_weight; release scaled planes"]
  F --> G["_admm_solve_with_norm<br/>reused buffers and double-buffered D"]
  G --> H["Row-chunk RHS, continuous solve, dual update"]
  H --> I["In-place objective and early-stop scratch"]
  I --> J["_pairswap: INT16 codes and 128-pair score chunks"]
  J --> K{"Final objective <= RTN baseline?"}
  K -->|yes| L["Return quantized weights and grids"]
  K -->|no| M["Recompute RTN projection and return it"]
  L --> N["_quantize_impl clears self.H"]
  M --> N
  C -.->|eigh error or non-finite spectrum| X["_AdmmNumericalFailure<br/>GPTQ RTN fallback"]
  G -.->|non-finite iterate| X
  classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
  class X failure
```

`_prepare_admm_system` fills the FP64 Hessian from bounded FP32 row chunks and
defers `W'` and `W' H'` until after the factorization, so the eigensolver does
not overlap with those FP32 planes. `_admm_solve_with_norm` reuses one set of
full-shape buffers, double-buffers the discrete iterate, computes the RHS,
continuous update, and dual update row chunk by row chunk, and passes scratch
buffers into `_objective`, `_project`, and `projection_objective`. The RTN
projection is recomputed only when the fallback is actually selected.
`_pairswap` stores integer codes in `INT16`, writes each combo into a
preallocated stack, and scores at most `_PAIRSWAP_SCORE_CHUNK = 128` pairs at a
time while preserving the first-winner tie rule.

### Scratch contract

| Plane | Before | After | Lifetime |
| --- | --- | --- | --- |
| FP64 eigensolver input | Full FP32 `hessian_scaled` copied to FP64 | FP64 filled from bounded FP32 row chunks | Until `eigh` returns; released before the weight products |
| `W'` and `W' H'` | Built before `eigh` and retained | Built after `eigh`; `W'` released immediately | `W' H'` only for the solve attempt |
| Iteration planes | Per-iteration `continuous`, RHS, target, projection, dual temporaries; cloned previous iterate | One reused buffer set, double-buffered discrete iterate, in-place RHS/dual/objective scratch | Solve call only |
| RTN projection | Retained for the whole solve | Recomputed from the same grids only on fallback | Fallback branch |
| PairSwap codes | FP32 full-width code plane | `INT16` code plane in bounded group blocks | `_pairswap` call only |
| PairSwap scoring | Full-batch four-combo stack | At most 128 pairs per scoring chunk | One batch at a time |

The reduction order of `_objective` and the early-stop metric is unchanged, and
the tie/NaN behavior of `torch.stack(...).min(dim=0)` is retained. Outputs and
diagnostics match the old implementation bit for bit; only `eigh_seconds`
timing changes. No config field, environment switch, global registration, or
persistent cache is added.

### Measured impact

Measured on a 4096 x 4096 FP32 layer (64 MiB matrix), 10 ADMM iterations,
`pairswap_mode="off"`, CUDA device 2 on an NVIDIA RTX 5090 while idle; CPU
measurements used a shared AMD 640-thread host (load 92-230) with fresh
processes per arm.

| Case | Before | After | Change |
| --- | --- | --- | --- |
| CUDA 4096 x 4096 solve peak workspace, 10 iters | 961.0 MiB | 772.3 MiB | -19.6% |
| CUDA 4096 x 4096 solve latency, 10 iters (2 interleaved rounds) | 0.803-0.830 s | 0.792-0.810 s | ~-1.9% |
| CUDA PairSwap peak, width 1024, 64 pairs (default) | 16.6 MiB | 14.1 MiB | -15.1% |
| CUDA PairSwap latency, width 1024, 64 pairs, 20-call mean | 1.00 ms | 0.98 ms | unchanged |
| CUDA PairSwap peak, width 1024, 512 pairs | 48.1 MiB | 19.7 MiB | -59.0% |
| CUDA PairSwap latency, width 1024, 512 pairs, one batch | 1.9 ms | 3.8 ms | bounded-memory tradeoff |
| CPU 2048 x 2048 solve peak RSS delta, 2 iters (2 fresh runs) | 79.9-101.6 MiB | 43.0-50.0 MiB | ~-44% median |
| CPU 2048 x 2048 solve latency, 2 iters (shared host) | 13.56 s | 13.57 s | equal on low-load pair |

The solver peak is dominated by the FP64 eigendecomposition workspace at this
width; the PairSwap peak is bounded by chunking. The
[`tests/test_admmq.py`](../tests/test_admmq.py) regression nodes
`test_admmq_solve_workspace_is_bounded_by_row_chunks` and
`test_pairswap_workspace_bounds_large_pair_batches` fail on the unmodified base
(12.02x and 13.04x matrix bytes) and pass after the change (8.89x and 5.92x).
### PairSwap gradient residual

The PairSwap refinement initializes its gradient with `(weight - quantized) @
hessian`.  That expression materialized the full residual plane beside the
gradient.  The gradient is now preallocated and the residual is built one
bounded row chunk at a time with the matmul output written into the gradient
slice.  The chunk width uses the existing `_WORK_CHUNK_BYTES` budget, so the
solver's other scratch and the 32 MiB tile policy stay unchanged.

```mermaid
flowchart LR
    subgraph OLD["Before: full residual then matmul"]
        A["weight - quantized<br/>FP32 rows x columns"] --> B["matmul with H"]
        B --> C["full gradient"]
    end
    subgraph NEW["After: chunked residual into preallocated gradient"]
        D["empty_like gradient"] --> E["Loop over bounded row chunks"]
        E --> F["residual = weight[chunk] - quantized[chunk]"]
        F --> G["matmul out=gradient[chunk]"]
        G --> E
    end
```

| Plane | Before | After |
| --- | --- | --- |
| Gradient | Full FP32 `rows x columns` | Full FP32 `rows x columns` (unchanged) |
| Residual | Full FP32 `rows x columns` | At most `_WORK_CHUNK_BYTES` (32 MiB) row chunk |

Measured on the same shared host and GPU lock, with an FP32 8192 x 2048
PairSwap call on CUDA and a 131072 x 128 call on CPU; the pair-swap seed and
output digest matched bit for bit.

| Case | Before peak | After peak | Peak change | Before median | After median |
| --- | ---: | ---: | ---: | :---: | ---: |
| PairSwap 8192 x 2048, CUDA | 232.25 MiB | **200.25 MiB** | -32.00 MiB (-13.8%) | 3.06-5.66 ms | 2.99-3.17 ms |
| PairSwap 131072 x 128, CPU RSS | 232.35 MiB | **200.15 MiB** | -32.20 MiB (-13.9%) | 78.96 ms | 79.32 ms |

The CPU latency was dominated by shared-host load; the CUDA call was unchanged
across two interleaved rounds within the observed noise.  The benchmark case
takes `--dtype float32`; with the default FP16 dtype the 32 MiB residual plane
already fits one `_WORK_CHUNK_BYTES` chunk, so no peak change is expected.  The
regression
[`tests/test_admmq.py`](../tests/test_admmq.py) adds
`test_pairswap_gradient_residual_is_chunked`, which shrinks
`_WORK_CHUNK_BYTES` and asserts that the largest subtraction output is one
chunk, then compares the result and flip count with the independent
full-gradient host-decision reference on CPU and CUDA.  On unmodified base
`d80f3ba6c` both device cases fail because the subtraction reaches the full
`rows x columns` plane.

## SignRound calibration and solver scratch

SignRound is a GPTQ-family weight-only quantizer whose calibration loop only
needs the per-column input energy to identify dead columns and a bounded
uniform reservoir of calibration rows. The previous implementation inherited
GPTQ's full `[columns, columns]` Hessian capture for every linear layer,
widened each captured batch to CPU FP32 before reservoir sampling, cloned the
module weight into a full FP32 plane, and ran the solver over full
`[rows, columns]` dequantization, error and gradient planes. The calibration
capture and solver now keep those transient planes bounded without changing
exported codes, scales, zeros or best-snapshot selection.

### Capture lifecycle

```mermaid
flowchart LR
    subgraph OLD["Old: full Gram and batch-wide FP32 reservoir"]
        A1["add_batch on Linear"] --> H1["GPTQ process_batch"]
        H1 --> G1["X^T X partial<br/>FP32 [C, C] per layer"]
        A1 --> R1["rows.to CPU FP32<br/>whole calibration batch"]
        R1 --> B1["Algorithm R reservoir"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["New: column energy and streamed reservoir"]
        A2["SignRound.add_batch"] --> E2["512-row chunks<br/>sum x^2 per column"]
        E2 --> V2["FP32 [C] energy vector"]
        A2 --> R2["256-row chunks to CPU<br/>keep FP16 or BF16 precision"]
        R2 --> B2["Algorithm R reservoir"]
        E2 -. "magr, DRQ, non-Linear or staged Hessian" .-> F2["GPTQ full capture fallback"]
    end
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class F2 failure
```

The diagonal capture keeps one FP32 vector per source device, waits on the
same stream events as GPTQ capture, and reduces with GPTQ's `2 / total_samples`
weighting. It is only used for plain `nn.Linear` modules with default FP32
Hessian staging and without MagR or DRQ, which still require the full Gram.
SmoothMSE fallback and the dead-column mask read the same reduced diagonal.

### Solver lifecycle

```mermaid
flowchart LR
    subgraph OLD["Old: full-size planes per iteration"]
        W0["weight -> FP32 [R, C]"] --> D0["decode [R, C]"]
        D0 --> X0["error [R, C]"]
        X0 --> G0["autograd graph<br/>rounded, codes, sub, dequant, error"]
        G0 --> S0["full gradient [R, C]"]
        S0 --> P0["SignSGD update"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["New: row-chunked decode and sign buffer"]
        W1["weight [R, C] in source dtype"] --> C1["row chunk [r, C]<br/>cast to work dtype"]
        C1 --> D1["decode [r, C]"]
        D1 --> L1["batch projection and chunk loss"]
        L1 --> G1["autograd.grad for chunk"]
        G1 --> S1["FP16 sign buffer [R, C]"]
        S1 --> P1["chunked SignSGD update"]
        P1 --> B1["lazy best snapshot copy"]
        D1 --> F1["chunked final decode<br/>direct INT32 codes"]
        L1 -. "non-finite loss" .-> X1["break before update"]
        W1 -. "empty output rows" .-> X2["ValueError"]
    end
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class X1,X2 failure
```

Each chunk targets 4M elements and the solver caps at eight chunks, so a large
layer keeps at most one bounded chunk's decode, error and autograd planes live.
The calibration reservoir stays on CPU and only sampled batches and the
step-zero/final full-reservoir guards materialize `x` on the compute device.
The final selected weights and INT32 codes are filled chunk by chunk into
preallocated output tensors; no full float-code plane is materialized before
the INT32 cast. The best snapshot is allocated lazily on the first improving
step and holds only the solver parameters.

### Measurement and contract

Peak is the additional process RSS (`VmHWM`) or `torch.cuda.max_memory_allocated()`
delta above the caller's weight and calibration inputs; latency is the median
of three interleaved A/B rounds on the same host. CPU runs use four Torch
threads on a shared host. CUDA runs use an idle NVIDIA GeForce RTX 4090
(GPU 3, 0% utilization and 1 MiB before and after every run; GPU 0 was shared
by another worker and was not used), torch 2.15.0+cu132.

| Case | Peak before | Peak after | Latency before | Latency after |
| --- | --- | --- | --- | --- |
| CPU 2048x2048 FP32, 128 rows, 10 iters | 126.9 MiB | 101.9 MiB | 501.6 ms | 550.2 ms |
| CPU 4096x4096 FP16, 256 rows, 5 iters | 645.5 MiB | 326.6 MiB | 1987.0 ms | 1812.2 ms |
| CPU SignRound task 4096x4096 FP16, 512 rows, 2 iters | 635.4 MiB | 337.9 MiB | 1188.0 ms | 1075.2 ms |
| CPU `add_batch` 4096 columns, 4096 rows, capacity 512 | 79.6 MiB | 15.1 MiB | 67.5 ms | 4.3 ms |
| CUDA 2048x2048 FP16, 128 rows, 2 iters | 154.4 MiB | 125.7 MiB | 13.7 ms | 19.1 ms |
| CUDA 4096x4096 FP16, 256 rows, 10 iters | 617.3 MiB | 336.9 MiB | 74.6 ms | 82.2 ms |
| CUDA 4096x11008 FP16, 512 rows, 3 iters | 1658.9 MiB | 665.5 MiB | 67.6 ms | 57.2 ms |
| CUDA SignRound task 4096x4096 FP16, 512 rows, 2 iters | 625.3 MiB | 306.0 MiB | 355.9 ms | 314.0 ms |
| CUDA `add_batch` 4096 columns, 4096 rows, capacity 512 | 72.1 MiB | 8.0 MiB | 77.6 ms | 78.5 ms |

The largest reduction comes from removing the per-layer `[C, C]` Hessian
partials and the full FP32 weight copy; the solver's remaining peak is mostly
the required `v`/best snapshot and output `quantized_weight`/`codes` planes.
Some solver shapes pay 10-40% more latency for chunked autograd (CPU
2048x2048, CUDA 2048x2048 and CUDA 4096x4096 with 10 iterations), while the
CPU 4096x4096 solver, CUDA 4096x11008 solver and both end-to-end SignRound task
rows are faster.

The regressions live in
[tests/test_signround_memory.py](../tests/test_signround_memory.py). On the
unmodified base commit `8ebf7ce83`, the capture-size, reservoir-precision,
reservoir-streaming, reservoir-ordering, solve-precision, CPU peak and CUDA
peak tests fail, as does the updated CPU-reservoir OOM retry assertion in
[tests/test_signround.py](../tests/test_signround.py); the weighted-energy,
reference-parity, boundary, empty and FP64-oracle tests pass on both trees.

Contracts:

- A plain linear SignRound capture retains only a per-column FP32 input-energy
  vector, never an `[C, C]` Hessian partial; the dead-column mask and the
  SmoothMSE fallback energy are derived from that same vector.
- The reservoir stores calibration rows on CPU in the source FP16/BF16 dtype
  when possible, streams captures in bounded row chunks, and preserves the
  Algorithm R draw order and row values across batch or chunk boundaries.
- The solver never allocates a full FP32 weight copy or full-plane decode,
  error and autograd scratch; its per-chunk planes target 4M elements and the
  chunk count is capped at eight.
- The solver retains only one FP16 sign buffer and one lazily allocated best
  snapshot; final `quantized_weight` and INT32 `codes` are filled chunk-wise
  without materializing a full float-code plane.

## RCO reconstruction scoring and interpolation scratch

`relative_reconstruction_error` and `reconstruction_scores` in
[`gptqmodel/quantization/rco_formats.py`](../gptqmodel/quantization/rco_formats.py)
score AWQ, EXL3 and GGUF width options against the original matrix and an
optional input Hessian. The pre-change path widened the whole reference,
reconstruction, error and Hessian to FP64 and held both `err @ H` and `ref @ H`
planes at once; `reconstruction_scores` repeated the reference cast and the
`ref @ H` denominator for every option. Each FP64 plane is eight bytes per
element, so a 4096x11008 projection kept several 360 MiB planes beside a
970 MiB FP64 Hessian.

`_reconstruction_chunks` now bounds both row chunks and Hessian-column chunks
to 4M FP64 elements (32 MiB per plane). `_reconstruction_energies` accumulates
the error and reference energies in one pass for a single score;
`reconstruction_scores` computes the reference denominator once and then
accumulates each option's numerator through `_error_energy`. The FP64 reduction
order changes at chunk boundaries, so results are validated against an
independent FP64 oracle rather than claimed bitwise identical.

```mermaid
flowchart LR
    subgraph OLD["Before: full FP64 planes per option"]
        R0["reference + dequantized"] --> W0["reference.to float64<br/>full plane"]
        R0 --> E0["error = dequantized.to float64 - reference<br/>full planes"]
        H0["hessian"] --> HF0["hessian.to float64<br/>full plane"]
        W0 --> P0["err @ H and ref @ H<br/>full-size products"]
        E0 --> P0
        HF0 --> P0
        P0 --> S0["option loop repeats reference cast and ref @ H"]
    end
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    S0 -. "several full FP64 planes live at once" .-> X0["peak grows with layer size"]
    class X0 failure
```

```mermaid
flowchart LR
    subgraph NEW["After: bounded FP64 chunks"]
        R1["reference + dequantized"] --> RC1["row chunks of at most 4M elements"]
        H1["hessian"] --> HC1["column chunks of at most 4M elements"]
        RC1 --> REF1["_reference_energy<br/>one denominator per module"]
        HC1 --> REF1
        RC1 --> ERR1["_error_energy per option<br/>error_chunk = dequantized_chunk - reference_chunk"]
        HC1 --> ERR1
        REF1 --> SC1["reconstruction_scores"]
        ERR1 --> SC1
        RC1 --> BOTH1["_reconstruction_energies<br/>single score: numerator + denominator"]
        HC1 --> BOTH1
    end
```

The RCO search also installs the reference candidate as the parametrization's
original weight. `InterpolatedLlamaLayers.setup` previously cloned that
candidate, retaining one extra full module-dtype plane per projection while the
search ran. It now wraps the stored reference candidate directly; cleanup still
restores the parameter in place and device/dtype moves still re-home the
candidates.

```mermaid
flowchart LR
    subgraph OLD2["Before: duplicate reference plane"]
        C0["stored candidates<br/>reference last"] --> CL0["reference.clone<br/>full module-dtype copy"]
        CL0 --> P0["parametrized original weight"]
        C0 --> W0["_WeightMix candidates"]
    end
```

```mermaid
flowchart LR
    subgraph NEW2["After: shared reference storage"]
        C1["stored candidates<br/>reference last"] --> P1["parametrized original weight<br/>same storage as reference candidate"]
        C1 --> W1["_WeightMix candidates"]
        P1 --> M1["_WeightMix.forward<br/>module-dtype convex mix"]
        W1 --> M1
    end
```

### Measurement and contract

Peak is the `torch.cuda.max_memory_allocated()` delta or the process `VmHWM`
delta above the created reference, reconstruction and Hessian inputs; latency
is the median of the listed repeats after warmup. Runs used torch
2.15.0+cu132, four Torch CPU threads on a shared 640-vCPU AMD host (load
38-88), and CUDA device 2, an NVIDIA RTX 5090 shared with other agents (0%
utilization, 1-1937 MiB used by others during runs). Inputs are 4096x4096
BF16 reference and reconstruction with an FP32 identity Hessian, seed 0;
`reconstruction_scores` scores three options.

| Case | Peak before | Peak after | Latency before | Latency after |
| --- | ---: | ---: | ---: | ---: |
| CPU single score | 772.5 MiB | 106.7 MiB | 1961.4 ms | 1821.5 ms |
| CPU three options | 809.6 MiB | 157.0 MiB | 4955.9 ms | 4679.1 ms |
| CUDA single score | 768.0 MiB | 120.1 MiB | 225.6 ms | 226.1 ms |
| CUDA three options | 800.0 MiB | 160.0 MiB | 677.9 ms | 454.6 ms |
| CUDA 4096x11008 single score | 2644.5 MiB | 112.0 MiB | 1619.8 ms | 1721.0 ms |
| CUDA interpolation setup, three 4096x4096 BF16 candidates | 128 MiB | 96 MiB | n/a | n/a |

CPU single and three-option latency used 1 warmup and 3 repeats; CUDA used 2
warmups and 5 repeats. The 4096x11008 case used 1 warmup and 3 repeats. The
small latency increase on the wide CUDA shape is the cost of splitting the
FP64 products into bounded chunks; `reconstruction_scores` still runs faster
because its reference denominator is computed once.

The regressions live in [tests/test_rco_memory.py](../tests/test_rco_memory.py).
On the unmodified base commit `13c98f46c`, the CPU peak test fails at 769.8 MiB
against its 220 MiB bound, the CUDA peak test fails at 768.0 MiB against its
192 MiB bound, and the interpolation storage test fails because the original
parameter does not share the reference candidate's data pointer. The FP64
oracle and boundary tests pass on both trees. After the change all six tests
pass on CPU and CUDA device 2.

Contracts:

- Reconstruction error and score energies accumulate in FP64 over row chunks
  and Hessian-column chunks of at most 4M elements; no full FP64 weight or
  Hessian plane is allocated.
- `reconstruction_scores` computes the reference energy once per module and
  reuses it for every option, while each option's reconstruction tensor remains
  call-local and is released after its score.
- The single-score path accumulates numerator and denominator in one bounded
  pass and releases each chunk before the next.
- `InterpolatedLlamaLayers.setup` shares the stored reference candidate with the
  parametrized original weight; no extra full-size clone is retained, and
  cleanup or device/dtype moves preserve the existing restore behavior.

## QuantEase solver and objective scratch

`quantease_solve` and `quantease_objective` run only during quantization.
`QuantEase._quantize_impl` clears `self.H` in its `finally` block and persists
only the packed GPTQ checkpoint; the solver scratch is transient. The previous
sweep kept a full working weight plane, a full residual product plane, and,
when the input dtype differed, full casts of both the weight and Hessian beside
the output plane. The objective then materialized three more full
`[rows, columns]` planes for `W - Wq`, `(W - Wq) H`, and the weighted product
before reducing to one scalar.

### Old tensor flow

```mermaid
flowchart TD
  W0["weight R x C"] --> W1["w = weight.to(work dtype)"]
  H0["hessian C x C"] --> H1["sigma = hessian.to(work dtype)"]
  W1 --> B0["b = w.clone()<br/>R x C"]
  B0 --> R0["residual = zeros_like(b)<br/>R x C"]
  B0 --> S0["column sweep"]
  R0 --> S0
  S0 --> Q0["quantized R x C work dtype"]
  Q0 --> D0["delta = W - Q<br/>R x C"]
  D0 --> G0["delta @ H<br/>R x C"]
  G0 --> P0["delta * product<br/>R x C"]
  P0 --> L0["scalar loss"]
```

### New tensor flow

```mermaid
flowchart TD
  W1["weight R x C"] --> C1["balanced row chunks<br/>at most 10M elements per plane"]
  C1 --> B1["output plane slice used as b"]
  B1 --> R1["bounded residual chunk"]
  H1["hessian C x C"] --> H2["column read plus chunk diagonal"]
  H2 --> S1["column sweep per row chunk"]
  B1 --> S1
  R1 --> S1
  S1 --> Q1["result plane work dtype"]
  Q1 --> O1["objective row chunks<br/>at most 2M elements per plane"]
  H1 --> O1
  O1 --> L1["accumulated scalar loss"]
  Q1 --> P1["in-place chunked column reorder"]
```

`quantease_solve` processes independent output-row chunks. Each chunk reuses
its slice of the result plane as the working weight, keeps a bounded residual
product, and reads the Hessian one column at a time. A dtype or device mismatch
casts only the current column. The
result is bitwise identical to the full-plane sweep because every coordinate
update and residual rank-one product is independent per output row. When
fixed-point stopping is enabled for strict projection with multiple rounds,
the chunk also keeps two boolean row masks (one byte per row each). Before
the final round, a scalar reduction checks whether any coordinate changed.
If every coordinate is unchanged, a second scalar reduction checks whether
the existing residual product is finite.

`quantease_objective` accumulates the same quadratic form over balanced row
chunks. Each chunk owns at most its delta, Gram product, and weighted product
planes; the final scalar differs only in floating-point reduction order.
`QuantEase._quantize_impl` reorders owned weight and quantized columns in
place through bounded row slices for `desc_act`; the retry-preserved
`module_copy` path keeps the out-of-place copy. A dead-column mask is applied
in place only on an owned clone.

### Scratch contract

| Plane | Before | After | Lifetime |
| --- | --- | --- | --- |
| Solver working weight | Full `[rows, columns]` clone | Result-plane row slice | One row chunk |
| Solver residual product | Full `[rows, columns]` plane | One bounded row-chunk plane | One row chunk |
| Fixed-point stop masks | None | Two `[chunk_rows]` boolean vectors | One row chunk in opt-in strict multi-round solves |
| Hessian cast | Full `[columns, columns]` copy when dtype differs | Per-column cast vector, zero copy when dtype matches | One column step |
| Objective intermediates | Full delta, Gram product and weighted product planes | Three bounded row-chunk planes, at most 2M elements each | One objective chunk |
| `desc_act` reorder | Full `weight[:, perm]` and `quantized[:, inv]` copies | Chunked in-place column reorder for owned tensors | One row chunk |
| Dead-column mask | Out-of-place full `masked_fill` | In-place on an owned clone; out-of-place only for retry-owned `module_copy` | Call only |

The solver keeps a full work-dtype output plane and a bounded residual chunk
(10M elements), plus the optional fixed-point masks. The objective keeps up
to three bounded chunk planes (2M elements each).

### Measured impact

Measured on the same host with `torch 2.15.0+cu132` and Triton 3.9.0, fresh
processes per arm, 4 CPU threads, median of repeated calls after warmup.
CUDA measurements used GPU 3 (NVIDIA GeForce RTX 4090), idle at 0% utilization
and 4 MiB allocated before and after each arm; GPU 0 was shared with another
worker and was not used. The CPU host was shared (load average 84-94 on 320
threads).

| Case | Before | After | Change |
| --- | --- | --- | --- |
| CPU `quantease_objective` 4096 x 2048 FP32 peak RSS | 95.9 MiB | 19.8 MiB | -79.4% |
| CPU `quantease_objective` 4096 x 2048 FP32 latency | 158.4 ms | 133.2 ms | -15.9% |
| CPU `quantease_solve` 16384 x 1024 FP32, 1 round, peak RSS | 128.1 MiB | 96.1 MiB | -25.0% |
| CPU `quantease_solve` 16384 x 1024 FP32, 1 round, latency | 1320.8 ms | 1481.6 ms | +12.2% |
| CUDA `quantease_objective` 4096 x 4096 FP32 peak allocated | 192.0 MiB | 22.4 MiB | -88.3% |
| CUDA `quantease_objective` 4096 x 4096 FP32 latency | 2.9 ms | 3.3 ms | +13.8% |
| CUDA `quantease_solve` 4096 x 4096 FP32, 1 round, peak allocated | 129.1 MiB | 96.6 MiB | -25.2% |
| CUDA `quantease_solve` 4096 x 4096 FP32, 1 round, latency | 358.0 ms | 383.6 ms | +7.2% |

Peak is the additional process RSS (CPU, sampled at 1 ms during the first full
call) or `torch.cuda.max_memory_allocated()` delta above the caller's weight
and Hessian inputs; latency is the median of 5 repeats (CPU objective), 3
repeats (CPU solve), 7 repeats (CUDA objective) and 5 repeats (CUDA solve)
after 1-3 warmups. The solver trades a small latency increase for bounded
residual scratch; the objective is both smaller and faster on CPU because the
chunk planes stay cache-resident.

The regression is [tests/test_quantease_memory.py](../tests/test_quantease_memory.py).
On unmodified base commit `13c98f46c`, the four peak assertions fail with
97956 KiB (CPU objective, limit 49152), 131188 KiB (CPU solve, limit 114688),
201326592 bytes (CUDA objective, limit 67108864), and 135368704 bytes (CUDA
solve, limit 120586240). After the change all 10 nodes pass, including bitwise
chunked-vs-full-plane solver parity on CPU and CUDA and FP64 objective parity
within `1e-12`.

## Qronos first-column scratch

Qronos keeps the GPTQ checkpoint layout and changes only the offline rounding
trajectory. Its first-column solve needs three full-width products: the cross
term `w @ D_T^T`, the two trailing-factor products, and the source-tail
`w - error * factor[0]` base. The previous implementation cloned the weight,
cast the whole Hessian only to read `H[0, 0]` and its diagonal, validated the
whole inverse factor with a full `torch.tril` copy and full boolean finiteness
masks, then kept four output-sized planes live during the tail solve. The
solver now derives the dead-column mask and `h00` from the source Hessian,
scans validation in 1M-element tiles, aliases the read-only first-column
input when no copy is needed, and reuses two output-sized buffers for the
three full-width products. The update path still tiles by output rows.

### Old and new tensor lifecycle

```mermaid
flowchart TD
    A["qronos_first_column / qronos_solve"] --> B["_prepare_inputs"]
    B --> C["weight.to(dtype).clone()<br/>full working copy"]
    B --> D["torch.isfinite(all)<br/>full boolean masks"]
    B --> E["torch.tril(factor, -1)<br/>full lower-triangle copy"]
    C --> F["_correct_tail<br/>per row tile or full width"]
    F --> G["tail = w - error * f0<br/>full output plane"]
    F --> H["rhs = w @ delta.T<br/>full product plane"]
    H --> I["rhs @ f.T then @ f<br/>two more full temporaries"]
    G --> J["return tail or copy into working weight"]
    I --> J
    D -. "non-finite" .-> X["ValueError"]
    E -. "lower entry" .-> X
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class X failure
```

```mermaid
flowchart TD
    A["qronos_first_column / qronos_solve"] --> B["_prepare_inputs"]
    B --> C["weight alias or one private copy"]
    B --> D["1M-element finiteness tiles"]
    B --> E["1M-row lower-triangle probe"]
    C --> F["_correct_tail"]
    F --> G["tail = w @ delta.T<br/>reuses output buffer"]
    G --> H["tmp = tail @ f.T<br/>one scratch buffer"]
    H --> I["tail = tmp @ f<br/>reuses output buffer"]
    I --> J["tmp = w - error * f0"]
    J --> K["tail.add_(tmp)"]
    K --> L["qronos_solve releases tail<br/>before quantized output"]
    D -. "non-finite" .-> X["ValueError"]
    E -. "lower entry" .-> X
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class X failure
```

When `delta` is absent the tail path uses one output-sized buffer: the product
is written into the tail buffer, negated, and added to the source tail. When
an operand requires gradients, `_correct_tail` keeps the out-of-place formula
because `out=` products do not support autograd; quantization runs under
inference mode and uses the bounded path.

### Measurement and contract

Peak is the additional memory above the caller's inputs: CPU uses
`torch.profiler` memory events and CUDA uses
`torch.cuda.max_memory_allocated()`. Latency is the median of ten repeats after
two warmups. CPU runs use eight Torch threads on the shared host. CUDA runs
use GPU 0 (`CUDA_VISIBLE_DEVICES=0`), an NVIDIA GeForce RTX 4090 with driver
615.71.10; that GPU is shared with other agents (earlier runs saw 96-98%
utilization from another process; the reported run started at 0% and ended at
9% with another process holding 2248 MiB). The peaks are allocation-based and
stable across runs; the latency medians include shared-host noise. Environment:
AMD Eng Sample 100-000001458-01 (640 logical CPUs, 754 GiB RAM), Python 3.14.4,
torch 2.15.0+cu132, Triton 3.9.0.

| Case | CPU peak before -> after | CPU median before -> after | CUDA peak before -> after | CUDA median before -> after |
| --- | --- | --- | --- | --- |
| `_prepare_inputs` validation, 2048x2048 FP32 | 36.00 -> 23.00 MiB | 8.57 -> 6.37 ms | 36.00 -> 23.00 MiB | 1.83 -> 2.00 ms |
| `qronos_first_column`, 4096x1024 FP32, delta | 79.98 -> 32.02 MiB | 55.94 -> 52.41 ms | 88.11 -> 40.14 MiB | 2.37 -> 2.66 ms |
| `qronos_first_column`, 4096x4096 FP32, delta | 319.98 -> 128.02 MiB | 785.58 -> 650.66 ms | 328.11 -> 136.14 MiB | 14.21 -> 12.03 ms |
| `qronos_solve`, 16384x128 FP32, delta | 47.94 -> 24.06 MiB | 74.34 -> 57.99 ms | 56.06 -> 32.19 MiB | 7.99 -> 8.48 ms |
| `estimate_spectral_norm`, 4096x4096 FP32, 30 iters | 16.00 -> 1.00 MiB | 120.62 -> 89.59 ms | 112.00 -> 8.22 MiB | 4.05 -> 2.08 ms |

CUDA peaks include the ~8.1 MiB cuBLAS workspace used by each `matmul`. The
largest reductions remove the full working-weight clone, the full Hessian cast
and finiteness masks, the full `torch.tril` probe, and the two extra full-width
GEMM temporaries. A half-precision spectral-norm Hessian still casts once to
FP32, and mixed-dtype inputs still upcast `delta`/`factor` once; the
spectral-norm matvec stays at full row width for bitwise parity.

The regression lives in
[tests/test_qronos_memory.py](../tests/test_qronos_memory.py). On the
unmodified base commit `13c98f46c`, its six peak-bound cases fail at
`prepare_inputs` 36.0 MiB > 28 MiB, first-column 80.0 MiB (CPU) and 88.1 MiB
(CUDA) > 44 MiB, and solve 47.9 MiB (CPU) and 56.1 MiB (CUDA) > 38 MiB; its
ten parity, validation, mutation and signed-zero cases pass. After the
change all sixteen pass, as do `tests/test_qronos.py` (31 tests),
`tests/test_qronos_processor.py`, `tests/qcfg/test_qronos_config.py` and
`tests/test_token_loss_scaling.py` (85 passed, 2 skipped). A separate
42-tensor comparison of base and fixed outputs across CPU and CUDA found zero
bitwise differences, including first-column tails, solve codes, mixed-dtype
preparation and spectral norms.

Scratch contract:

- Finiteness and lower-triangle validation scan at most 1M elements per tile;
  no full boolean plane or full `torch.tril` copy is allocated.
- `_prepare_inputs` reads the dead-column mask and `h00` from the source
  Hessian without a full Hessian cast, keeps one private weight copy when
  needed, and only aliases the input on the read-only first-column path.
- `_correct_tail` holds at most two output-sized planes (tail and one scratch)
  and keeps the caller's row width for every full-width GEMM, so CPU and CUDA
  results are bitwise identical to the old four-plane implementation.
- `qronos_solve` releases its first-column tail before allocating the
  quantized output and tiles each per-column outer-product update to at most
  1M elements.
- Validation order and error messages are unchanged; the gradient-enabled
  path keeps out-of-place products when any operand requires gradients.

## OWQ codec, forward and quantization scratch

OWQ persists packed 3/4-bit codes, per-row scale and zero metadata, and a
high-precision weak tail.  The previous codec widened every packed word to
INT64, selected full `[rows, groups, 32]` INT64 low and high planes for the
whole projection, and reconstructed through a full FP64 plane.  The decoder
then materialized a full FP64 weight before casting to the requested dtype.
The quantizer widened the whole weight to FP64, masked a second full FP64
trial plane, retained a full trial-decoded plane, widened full permuted weight
and Hessian copies, and reconstructed the final weight and loss through
additional full FP64 planes.

```mermaid
flowchart LR
    subgraph OLD["Before: full projection planes"]
        direction TB
        Q0["packed int32 words"] --> W0["full int64 words"]
        W0 --> L0["full int64 low plane"]
        W0 --> H0["full int64 high plane"]
        L0 --> C0["uint8 codes"]
        H0 --> C0
        C0 --> D0["full FP64 decode"]
        D0 --> O0["dtype output"]
    end
    style W0 fill:#ffccc7,stroke:#cf1322
    style L0 fill:#ffccc7,stroke:#cf1322
    style H0 fill:#ffccc7,stroke:#cf1322
    style D0 fill:#ffccc7,stroke:#cf1322
```

```mermaid
flowchart LR
    subgraph NEW["After: bounded codec and decode tiles"]
        direction TB
        Q1["packed int32 words"] --> U1["group-chunked int32 unpack<br/>4 MiB scratch budget"]
        U1 --> C1["uint8 code plane"]
        C1 --> D1["row-chunked FP64 reconstruct<br/>8 MiB tile budget"]
        D1 --> O1["dtype output<br/>4M-value decode tiles"]
    end
    style U1 fill:#d9f7be,stroke:#237804
    style D1 fill:#d9f7be,stroke:#237804
```

```mermaid
flowchart LR
    subgraph OLD["Before: quantizer full FP64 planes"]
        W0["weight FP16 or FP32"] --> A0["full FP64 weight64"]
        A0 --> B0["full masked trial weight"]
        B0 --> C0["full trial decoded"]
        C0 --> E0["full FP64 error plane"]
        A0 --> P0["full permuted weight"]
        H0["FP32 Hessian"] --> PH0["full permuted Hessian FP64"]
        P0 --> Q0["full FP64 quantized plane"]
        Q0 --> L0["full FP64 loss plane"]
    end
    style A0 fill:#ffccc7,stroke:#cf1322
    style C0 fill:#ffccc7,stroke:#cf1322
    style Q0 fill:#ffccc7,stroke:#cf1322
    style L0 fill:#ffccc7,stroke:#cf1322
```

```mermaid
flowchart LR
    subgraph NEW["After: tiled quantizer scratch"]
        W1["weight FP16 or FP32"] --> T1["FP64 trial plane"]
        T1 --> TF1["1M-element row work blocks"]
        TF1 --> E1["in-place error and column sum"]
        W1 --> G1["column-tiled permuted weight"]
        H1["FP32 Hessian"] --> GH1["row-tiled permuted Hessian"]
        G1 --> F1["1M-element fit tiles"]
        GH1 --> I1["Cholesky inverse"]
        I1 --> R1["release permuted Hessian"]
        R1 --> FB1["feedback addmm into tail slice"]
        W1 --> O1["source-dtype output"]
        O1 --> L1["in-place FP64 loss tiles"]
    end
    style G1 fill:#d9f7be,stroke:#237804
    style GH1 fill:#d9f7be,stroke:#237804
    style L1 fill:#d9f7be,stroke:#237804
```

The codec now unpacks signed `int32` words in bounded group chunks using one
reusable `int32` plane, reconstructs rows in 8 MiB FP64 tiles, writes each
decode row tile directly in the requested dtype, and fills packed words
group-by-group.  The quantizer keeps exact FP64 arithmetic where it decides
codes, but converts work in 1M-element row blocks, reuses one candidate-score
FP64 plane, skips code and decoded outputs for internal fits that do not
consume them, gathers permuted weight and Hessian in bounded tiles, releases
the permuted Hessian before feedback, updates the trailing working slice with
`addmm`, and fills the final quantized weight and loss in 1M-value row tiles.
The intrinsic full FP64 trial, permutation, Hessian and inverse planes and the
API outputs remain; no new cache or persistent state is added.

| Stage | Before | After |
| --- | --- | --- |
| Packed code unpack | Full INT64 words plus full low and high INT64 planes for all groups | Signed int32 words; group-chunked int32 scratch bounded by the 4 MiB element budget |
| Code reconstruction | Full FP64 `(code - zero) * scale` plane before the output cast | 8 MiB FP64 row chunks written into the caller dtype |
| Full projection decode | One full FP64 decoded plane, then a dtype cast | 4M-value row tiles; each tile unpacks, reconstructs and writes directly in the output dtype |
| OWQLinear forward | Full projection unpack and reconstruction inside each 1M-value weight tile | Same 1M-value weight tile with bounded unpack and reconstruct scratch; no dense weight retained |
| Grid fit | Full FP64 work copy, full trial code and decoded planes, per-row-chunk final outputs | 1M-element work blocks, one reused candidate-score plane, work-block vectorized codes and decoded, internal callers skip unused outputs |
| Trial weak selection | Full `weight64`, masked trial weight, trial decoded, difference and square planes | Full trial FP64 plane masked in place, decoded in row chunks, error reduced in place; extra full copies removed |
| Permuted gather | Full FP32 `index_select` and FP64 cast for weight and Hessian | 1M-element column and row gather tiles into preallocated FP64 outputs |
| Quantized weight and loss | Full FP64 code and scale plane, source-dtype plane, then full FP64 loss planes | Source-dtype output filled in 1M-value row tiles; per-tile FP64 loss accumulation; weak slots overridden per tile |
| Packing | Full INT64 padded code plane | Group-tiled INT64 padding bounded by the 1M-element budget |

### Measured impact

Measured on NVIDIA GeForce RTX 4090 GPU 0 (`CUDA_VISIBLE_DEVICES=0`, CUDA
13.2, Torch `2.15.0+cu132`, Triton 3.9.0) and on the same host's AMD
`100-000001458-01` CPU.  Peak is the additional allocation around one call:
`torch.cuda.max_memory_allocated` for CUDA and the maximum live `Total
Allocated` from `torch.profiler` for CPU, excluding prepared inputs.  Latency
is the median of three interleaved A/B rounds; each round used 20 synchronized
repeats for CUDA (7 for quantization) and 9 repeats on one CPU thread (5 for
quantization).  The host was shared with other agents: GPU 0 had another
resident workload (586-2248 MiB used) while its fixed 64 MiB copy sentinel
measured 0.143 ms, and the 320-thread CPU was shared.  Latency ratios are
therefore provisional; peak reductions are allocator-local and repeated
exactly.

CPU, FP16 weights, 3-bit codes:

| Case | Peak before | Peak after | Latency before | Latency after |
| --- | ---: | ---: | ---: | ---: |
| Pack `512 x 512` | 4.00 MiB | 4.09 MiB | 5.39 ms | 5.36 ms |
| Unpack `512 x 512` | 12.19 MiB | **2.50 MiB** | 3.29 ms | 0.54 ms |
| Decode FP16 `512 x 512` | 12.20 MiB | **3.76 MiB** | 7.39 ms | 1.71 ms |
| Decode FP32 `512 x 512` | 12.20 MiB | **5.26 MiB** | 7.26 ms | 1.73 ms |
| `OWQLinear` forward, 2 rows | 12.19 MiB | **5.27 MiB** | 4.15 ms | 1.13 ms |
| Grid fit `512 x 512`, steps 4 | 12.04 MiB | **8.55 MiB** | 108.0 ms | 52.2 ms |
| Quantize `256 x 256` | 6.96 MiB | **2.59 MiB** | 38.85 ms | 36.56 ms |

CUDA:

| Case | Peak before | Peak after | Latency before | Latency after |
| --- | ---: | ---: | ---: | ---: |
| Pack `2048 x 2048` | 64.00 MiB | **25.50 MiB** | 41.55 ms | 39.46 ms |
| Unpack `2048 x 2048` | 195.00 MiB | **16.00 MiB** | 0.482 ms | 0.306 ms |
| Decode FP16 `2048 x 2048` | 195.00 MiB | **36.05 MiB** | 1.875 ms | 1.884 ms |
| Decode FP32 `2048 x 2048` | 195.00 MiB | **52.05 MiB** | 1.864 ms | 1.885 ms |
| `OWQLinear` forward, 2 rows | 48.78 MiB | **21.05 MiB** | 1.815 ms | 1.869 ms |
| Grid fit `2048 x 2048`, steps 4 | 100.17 MiB | **72.06 MiB** | 40.76 ms | 41.37 ms |
| Quantize `1024 x 1024` | 57.20 MiB | **41.09 MiB** | 116.65 ms | 112.58 ms |

The full-projection decode output itself is 8 MiB in the CUDA FP16 case, 16
MiB in the CUDA FP32 case, and 0.5/1 MiB in the CPU cases; the remaining peak
is bounded unpack, reconstruct and validation scratch.  The large CPU speedups
come from replacing per-group INT64 planes and full FP64 reconstruction with
group and row tiles; CUDA decode latency is dominated by validation and stays
within 1% of base.  The quantizer's remaining peak is dominated by the
required FP64 trial, permuted weight, Hessian and Cholesky inverse planes,
which are not removed.

The regression suite is
[tests/test_owq_memory.py](../tests/test_owq_memory.py).  On unmodified base
`13c98f46c`, 10 tests fail at the peak assertions: CPU and CUDA unpack peaks
are 12.19 MiB and 195.00 MiB against 6/48 MiB limits; the separate decode
benchmark measured 12.20/195.00 MiB against 6/64 MiB (FP16) and 7.5/80 MiB
(FP32) limits, forward peaks are
12.19/48.78 MiB against 7.5/32 MiB, grid-fit peaks are 12.04/22.06 MiB on CPU
and 100.17/112.14 MiB on CUDA against 10/90 MiB, and quantize peaks are
6.96/57.20 MiB against 5/50 MiB.  All 10 parity tests pass on the base.  After
the change all 20 new tests pass, together with the existing OWQ families (66
tests in `test_owq.py`, `test_owq_codec.py`, `test_owq_linear.py` and
`test_owq_memory.py`, plus the 2 end-to-end tests).  Independent base/branch
dumps for fit and 1024x1024/2048x2048 quantization show bitwise-identical
codes, scales, zeros, weak indices, weak weights and `quantized_weight`; the
multi-tile average loss differs by 1.5e-16 relative (one FP64 ulp).

Limitations: measured on one RTX 4090 and CPU only; ROCm, other GPU
architectures and non-default grid-search step counts were not re-run here.
The chunk budgets are fixed element counts, not occupancy or architecture
thresholds.  The full FP64 trial decoded plane and Cholesky inverse workspace
remain full-size by design; only their duplicate planes and intermediate
copies are bounded.


## QEP, LPCD and QESC quantization scratch

QEP and residual LPCD correct a layer weight before the GPTQ or JointQ
projection ([qep.py](../gptqmodel/quantization/qep.py)), and QESC calibrates a
router copy against frozen-teacher Top-K targets before the routed-expert
capture ([qesc.py](../gptqmodel/quantization/qesc.py)). Both are
quantization-time paths: their scratch is local to the call and no dequantized
or expanded weight cache is retained.

### QEP and LPCD

`corrected_weight` solves `(H + λI) ΔWᵀ = α Cᵀ Wᵀ + β Γ` for `[out, in]`
weights. The old path cloned the damped Gram, materialized a full
`[in, out]` RHS and correction, added a full result plane, then scanned the
whole result with a full `isfinite` mask. `QEP._prepare_target` also allocated
a second `[in, out]` residual plane to sum the per-device
`_residual_products` before the solve.

```mermaid
flowchart LR
    subgraph OLD["Before: full residual and solve planes"]
        A0["QEP._prepare_target"] --> B0["residual = new_zeros(in, out)"]
        B0 --> C0["add each _residual_products entry"]
        C0 --> D0["clone_module to solve_device"]
        D0 --> E0["corrected_weight"]
        E0 --> F0["damped = gram.clone and Cholesky factor"]
        F0 --> G0["full rhs = C^T W^T"]
        G0 --> H0["full correction = cholesky_solve"]
        H0 --> I0["full result = weight + correction"]
        I0 --> J0["full isfinite(result) mask"]
    end
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d;
    J0 -. "non-finite result" .-> X0["raise ValueError"]
    class X0 failure
```

The solve now streams output rows through `_corrected_weight_into`. Chunk
geometry comes from `_CORRECTION_CHUNK_ELEMENTS` (16M elements), and large
layers are forced to at least two chunks so a single-chunk call cannot exceed
the previous full-plane peak. `QEP._prepare_target` writes the result into its
own `clone_module` weight via `out=weight`, reuses the first per-device
residual product in place, and preserves the deterministic device order. The
public `corrected_weight` still returns a new tensor and leaves all caller
inputs untouched.

```mermaid
flowchart LR
    subgraph NEW["After: residual reuse and row-chunked solve"]
        A1["QEP._prepare_target"] --> B1["pop first _residual_products device"]
        B1 --> C1["scale product in place"]
        C1 --> D1["add remaining devices in order"]
        D1 --> E1["clone_module to solve_device"]
        E1 --> F1["_corrected_weight_into out=weight"]
        F1 --> G1["Cholesky factor from damped gram"]
        G1 --> H1["output-row chunk budget"]
        H1 --> I1["chunk rhs and cholesky_solve"]
        I1 --> J1["torch.add into weight chunk"]
        J1 --> K1{"chunk finite?"}
        K1 -- Yes --> L1{"more chunks?"}
        L1 -- Yes --> I1
        L1 -- No --> M1["module_copy is the owned weight"]
        K1 -- No --> X1["raise ValueError"]
    end
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d;
    class X1 failure
```

### QESC router calibration

`qesc_calibrate_router` previously widened full `[tokens, features]` student
and teacher inputs, formed a full `design` plane, evaluated a full
`[tokens, experts]` student logits plane, allocated a second full
`zeros_like(student)` delta plane every step, and checked finiteness with full
size masks. `qesc_teacher_mask` likewise cast and sorted whole `[tokens,
experts]` logits, while `_extract_logits` materialized a full projected plane
and masked copies, and the frozen capture path copied `inputs[valid]` even
though frozen payloads store only Top-K targets.

```mermaid
flowchart LR
    subgraph OLD["Before: full-batch optimizer, mask and capture copies"]
        A0["qesc_calibrate_router"] --> B0["full isfinite masks and full casts"]
        B0 --> C0["full design = student - teacher"]
        C0 --> D0["full student = design @ W^T"]
        D0 --> E0["delta = zeros_like(student)"]
        E0 --> F0["full grad = delta.T @ design"]
        F0 --> G0["weight = weight - alpha * grad"]
        G0 --> H0["qesc_teacher_mask full cast or sort"]
        H0 --> I0["_extract_logits full projection and allclose"]
        I0 --> J0["frozen capture copies inputs[valid]"]
    end
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d;
    B0 -. "non-finite" .-> X0["raise ValueError"]
    I0 -. "no matching projection" .-> X1["raise TypeError"]
    class X0 failure
    class X1 failure
```

The optimizer now streams token rows through `_QESC_INPUT_CHUNK_ELEMENTS`
(8M elements), reuses the `student` buffer for the sparse `delta`, and
accumulates the gradient into one weight-sized plane before the in-place
`weight.sub_(grad)` update. `_isfinite_all` bounds finiteness masks,
`_teacher_mask_from_logits` and `qesc_teacher_mask` stream Top-K rows with
`_QESC_MASK_CHUNK_ELEMENTS` (1M elements) while keeping stable sort and
`deterministic_topk` tie order, and `_extract_logits` verifies projections in
row chunks. The frozen capture path no longer copies masked inputs.

```mermaid
flowchart LR
    subgraph NEW["After: token-row streaming and bounded masks"]
        A1["qesc_calibrate_router"] --> B1["_isfinite_all bounded chunks"]
        B1 --> C1["_teacher_mask_from_logits streamed top-k"]
        C1 --> D1["for each token chunk"]
        D1 --> E1["cast student chunk and optional teacher subtraction"]
        E1 --> F1["chunk student = design @ W^T"]
        F1 --> G1["student.zero_ then scatter diff"]
        G1 --> H1["grad.addmm_(delta.T, design)"]
        H1 --> I1{"more token chunks?"}
        I1 -- Yes --> D1
        I1 -- No --> J1["grad scaled and weight.sub_(grad)"]
        J1 --> K1["_isfinite_all updated"]
        K1 --> L1["qesc_teacher_mask row chunks"]
        L1 --> M1["_extract_logits chunked projection"]
        M1 --> N1["frozen capture keeps inputs unmasked"]
    end
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d;
    B1 -. "non-finite" .-> X1["raise ValueError"]
    K1 -. "non-finite" .-> X1
    M1 -. "no matching projection" .-> X2["raise TypeError"]
    class X1 failure
    class X2 failure
```

### Measurement and contract

Measured on 2026-12-29 on a shared host (`load average` about 248 while
sampling). `CUDA_VISIBLE_DEVICES=4` resolved to an idle NVIDIA GeForce RTX
5090 (32 GiB, SM120); torch 2.15.0+cu132, Triton 3.9.0. CUDA peak is the delta
of `torch.cuda.max_memory_allocated()` after two warmups,
`torch.cuda.empty_cache()`, and `reset_peak_memory_stats()`; CUDA latency is
the median of three runs after two warmups. CPU peak is the RSS delta of one
un-warmed call after `malloc_trim(0)` (allocator overhead included); CPU
latency is single-thread (`torch.set_num_threads(1)`) process CPU time, median
of three runs. Command:

```bash
python scripts/bench_qep_qesc_scratch.py --repo <tree> --mode <mode> \
    --device <cpu|cuda> --shape <shape> --warmups 2 --repeats 3
```

| Device | Case | Peak before | Peak after | Latency before | Latency after |
| --- | --- | ---: | ---: | ---: | ---: |
| CUDA | QEP `_prepare_target` 4096x11008 FP32 | 817.0 MiB | 428.0 MiB | 22.9 ms | 24.8 ms |
| CUDA | QEP `_prepare_target` 4096x4096 FP32 | 384.0 MiB | 256.0 MiB | 10.0 ms | 11.7 ms |
| CUDA | QESC calibrate frozen 4096x4096, E=64, K=8, 1 step | 112.0 MiB | 34.9 MiB | 0.83 ms | 1.33 ms |
| CUDA | QESC calibrate `shared_w`, same shape | 130.5 MiB | 66.9 MiB | 0.93 ms | 1.43 ms |
| CUDA | QESC teacher mask FP64 8192x256, K=20 | 32.0 MiB | 18.5 MiB | 0.30 ms | 0.37 ms |
| CPU | QEP `_prepare_target` 4096x11008 FP32 | 1441.6 MiB | 869.1 MiB | 9963.7 ms | 9708.6 ms |
| CPU | QEP `_prepare_target` 4096x4096 FP32 | 821.7 MiB | 695.3 MiB | 3877.8 ms | 4089.3 ms |
| CPU | QESC calibrate frozen 4096x4096, E=64, K=8, 1 step | 123.8 MiB | 88.4 MiB | 160.0 ms | 118.3 ms |
| CPU | QESC calibrate `shared_w`, same shape | 163.6 MiB | 121.3 MiB | 199.3 ms | 135.3 ms |
| CPU | QESC teacher mask FP64 8192x256, K=20 | 41.2 MiB | 29.4 MiB | 104.7 ms | 102.1 ms |
| CPU | QESC frozen capture 2x1024x2048, E=64, K=4 | 35.5 MiB | 21.6 MiB | 14.8 ms | 14.0 ms |

The largest gains come from eliminating the duplicate residual plane and the
full RHS/correction planes in QEP, and from streaming the QESC optimizer,
finiteness masks, teacher Top-K and teacher capture instead of materializing
full `[tokens, features]` or `[tokens, experts]` planes. CUDA QESC capture peak
is unchanged at about 33 MiB because the router's cuBLAS workspace dominates
that fixture; CPU capture peak still falls as shown.

Contracts:

- QEP `corrected_weight` leaves caller inputs unchanged; `QEP._prepare_target`
  writes the solve into its own cloned weight through the private `out=weight`
  path, and both paths check finiteness per output chunk rather than with a
  full-size mask.
- LPCD residual accumulation reuses the first per-device
  `_residual_products` buffer in place, adds remaining devices in
  `ordered_partial_devices` order, and clears the product map before packing.
- QESC calibration streams token rows with one bounded `design`/`student`
  chunk, reuses `student` for the sparse delta, keeps one weight-sized
  gradient plane, and updates the weight in place only after all chunks.
- QESC finiteness checks, teacher Top-K, and projection verification stream
  row chunks; ties still resolve by stable sort / `deterministic_topk` on every
  device, and frozen teacher capture no longer materializes masked inputs.
- No scratch survives the call: `QEP.free` and the calibration processor clear
  residual products and teacher caches, and QESC keeps no expanded weight or
  router cache.

The regressions live in
[tests/test_qep_qesc_memory.py](../tests/test_qep_qesc_memory.py). On the
unmodified base commit `13c98f46c`, the QEP residual-reuse tests and all peak
bounds fail (11 failures: QEP CPU 38.0 MiB vs 30 MiB and CUDA 160.0 MiB vs
128 MiB; QESC calibration 112.0/130.5 MiB vs 60/95 MiB on CPU and CUDA; QESC
teacher mask 32.0 MiB vs 24 MiB on CPU and CUDA; frozen capture 9.7 MiB vs
5 MiB), while the 24 oracle, tie, finiteness and capture-parity tests pass.
With the change all 35 tests pass.

## TSGO quantization scratch

TSGO (`gptqmodel/quantization/tsgo.py`) runs three calibration-time stages on
one projection: a per-row/per-group beta grid search, a frozen-grid GPTQ
feedback pass, and an optional Hessian/drift scale refinement.  The pre-change
solver validated every input with a full-size `torch.isfinite` scan (which
materializes an FP32 abs plane and boolean masks), kept five `[C, C]` planes
live through Hessian inversion, computed a reconstruction plane that the solver
immediately discarded, held both the reconstruction and residual planes through
scale refinement, and evaluated the final loss with error, product and drift
planes alive while packing replay.

### Old and new tensor lifecycle

```mermaid
flowchart LR
    subgraph OLD["Before: unbounded TSGO scratch"]
        direction TB
        S0["fit_stage1_grid"] --> F0["full isfinite scan<br/>FP32 abs + bool planes"]
        S0 --> B0["beta loop planes<br/>ratio, code, decoded, error, score"]
        A0["assign_codes_gptq"] --> F1["full isfinite scans<br/>weight and Hessian"]
        A0 --> C0["damped, chol, inverse, lower, upper<br/>five C x C planes"]
        A0 --> R0["full recon plane discarded by TSGO"]
        R0 --> Q0["refine_scales: q and residual planes<br/>plus full objective error, product and drift"]
        Q0 --> L0["final loss: error and product planes<br/>drift and codes alive through packing"]
    end
    style F0 fill:#ffccc7,stroke:#cf1322
    style C0 fill:#ffccc7,stroke:#cf1322
    style Q0 fill:#ffccc7,stroke:#cf1322
    style L0 fill:#ffccc7,stroke:#cf1322
```

```mermaid
flowchart LR
    subgraph NEW["After: bounded TSGO scratch"]
        direction TB
        S1["fit_stage1_grid"] --> F2["finite checks in 262k-element row chunks"]
        S1 --> B1["two reused rows x group planes<br/>in-place code, error and score"]
        A1["assign_codes_gptq"] --> F3["chunked finite and integral checks"]
        A1 --> C1["damped plane released before inverse<br/>inverse, lower and upper never overlap"]
        A1 --> R1["codes tail is the block-update scratch<br/>solver skips the discarded recon plane"]
        R1 --> Q1["refine_scales: residual only during sweeps<br/>q rebuilt from final grid; objective in 1M chunks"]
        Q1 --> L1["drift and codes released before loss<br/>error product in place; Hessian released before pack"]
    end
    style F2 fill:#d9f7be,stroke:#237804
    style C1 fill:#d9f7be,stroke:#237804
    style Q1 fill:#d9f7be,stroke:#237804
    style L1 fill:#d9f7be,stroke:#237804
```

`_all_finite`, `_all_integral`, and `_validate_finite` slice the tensor along
its leading dimension and reduce at most 262,144 elements at a time.
`fit_stage1_grid` reuses two `[rows, group]` planes across the beta ladder
instead of allocating a new ratio, code, decoded, error and score plane per
candidate.  `_factor_damped_hessian` releases the damped matrix before
`torch.cholesky_inverse`, then releases each factor plane as soon as its
consumer finishes.  `_assign_codes_gptq` writes the block propagation product
into the not-yet-written `codes` tail instead of a full-width temporary, and
TSGO passes `need_recon=False` because the solver discards `recon`.
`refine_scales` keeps only the residual during sweeps, rebuilds `q` from the
final grid for the return value, deletes the residual before scoring, and
evaluates the objective in bounded row chunks.  The solver computes the drift
norm and drops `R` before reconstruction, drops `codes` after filling the
reconstruction, multiplies the loss term in place, and releases `H` before
packing replay.

### Measurement and contract

Measured with `tests/benchmark/bench_tsgo_quant_memory.py` on a shared host
(load average 52-90 on 320 CPUs), CPU with 8 Torch threads and CUDA on NVIDIA
RTX 4090 device 3 (`CUDA_VISIBLE_DEVICES=3`, 0% utilization and 4 MiB used at
the start of the runs), Torch `2.15.0+cu132`, Triton `3.9.0`.  Helper scenarios
use a 4096 x 4096 FP32 weight, group size 128, `beta_steps=5`; the task scenario
uses a 2048 x 4096 layer.  Warmups: 1; measured repeats: 3 (median reported).
Peak is the live-storage probe (CPU and CUDA) or
`torch.cuda.max_memory_allocated()` delta above the caller's inputs; probe and
CUDA numbers differ by the allocator block overhead.

| Scenario | Probe before | Probe after | CUDA peak before | CUDA peak after | Latency before | Latency after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU `fit_stage1_grid` 4096 x 4096 | 112.0 MiB | **5.47 MiB** | n/a | n/a | 181.2 ms | **137.2 ms** |
| CPU `assign_codes_gptq` 4096 x 4096 | 368.0 MiB | **265.0 MiB** | n/a | n/a | 1863.8 ms | **1685.0 ms** |
| CPU `refine_scales` 4096 x 4096, drift | 322.8 MiB | **86.7 MiB** | n/a | n/a | 1722.0 ms | **1691.0 ms** |
| CPU `TSGO.quantize` 2048 x 4096 | 368.6 MiB | **229.0 MiB** | n/a | n/a | 1976.5 ms | **1711.9 ms** |
| CUDA `fit_stage1_grid` 4096 x 4096 | 112.0 MiB | **5.47 MiB** | 112.0 MiB | **13.5 MiB** | 32.3 ms | 36.0 ms |
| CUDA `assign_codes_gptq` 4096 x 4096 | 368.0 MiB | **265.0 MiB** | 368.0 MiB | **269.2 MiB** | 329.5 ms | 354.3 ms |
| CUDA `refine_scales` 4096 x 4096, drift | 322.8 MiB | **86.7 MiB** | 322.8 MiB | **94.9 MiB** | 39.3 ms | 45.7 ms |
| CUDA `TSGO.quantize` 2048 x 4096 | 368.6 MiB | **229.0 MiB** | 464.5 MiB | **352.5 MiB** | 398.9 ms | **381.0 ms** |

The helper latencies pay for the bounded validation and objective chunks on
CUDA (up to +16% for the standalone refinement call); the end-to-end task is
faster on both CPU and CUDA because it drops the discarded reconstruction and
releases drift, codes and Hessian before packing.  Every exported tensor
(codes, reconstruction, scales, zeros, replay, `g_idx`) and `avg_loss` matched
the base tree bit for bit in the benchmark parity checks on CPU and CUDA; only
the diagnostic objective scalars are accumulated per chunk and match the
independent FP64 objective within `1e-5` relative.

```bash
# Base tree (ebf1ce0e0) then branch tree, CPU:
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. /root/venv/bin/python \
  tests/benchmark/bench_tsgo_quant_memory.py --threads 8 \
  --save /tmp/tsgo_cpu_base.pt
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. /root/venv/bin/python \
  tests/benchmark/bench_tsgo_quant_memory.py --threads 8 \
  --load /tmp/tsgo_cpu_base.pt

# CUDA on RTX 4090 device 3:
CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. /root/venv/bin/python \
  tests/benchmark/bench_tsgo_quant_memory.py --device cuda \
  --save /tmp/tsgo_cuda_base.pt
CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. /root/venv/bin/python \
  tests/benchmark/bench_tsgo_quant_memory.py --device cuda \
  --load /tmp/tsgo_cuda_base.pt
```

The regression suite is
[tests/test_tsgo_memory.py](../tests/test_tsgo_memory.py).  On unmodified base
`ebf1ce0e0`, nine peak nodes fail at their assertions (`fit_stage1_grid`
29,360,128 bytes against 4 MiB, `assign_codes_gptq` 96,471,048 against 72 MiB,
`refine_scales` 85,194,768 against 40 MiB, the task 96,618,521 against 64 MiB,
and CUDA `max_memory_allocated` 29,360,128 against 14 MiB), while the
buffer-reuse factor parity, refinement parity/FP64-objective, and validation
boundary nodes pass on both trees.  After the change all 12 nodes pass.

| Field | Value |
| --- | --- |
| Operation | TSGO beta-ladder grid selection, frozen-grid GPTQ feedback, Hessian/drift scale refinement and final reconstruction loss |
| Regimes | Quantization-time 2-D projections; group sizes 1..columns (including whole-row); 2-8 bits; CPU and CUDA |
| Dispatch domain | Unchanged public entry points `fit_stage1_grid`, `assign_codes_gptq`, `refine_scales`, `TSGO.quantize`; no AUTO or backend change |
| Layouts | Unchanged GPTQ packing, `g_idx` and exported dtypes; every working plane is call-local and released before return |
| Numerics | Exported codes, reconstruction, scales, zeros, replay, `g_idx` and `avg_loss` bitwise identical to base on CPU and CUDA; diagnostic objective scalars match the FP64 oracle within `1e-5` relative |
| Determinism | No new sort, top-k, atomics or parallel reduction; chunked reductions keep input order per row |
| Arch coverage | CPU x86-64 and NVIDIA RTX 4090 (`sm_89`, CUDA) device 3 exercised; ROCm, MPS and other CUDA architectures not rerun here |
| Resources | Finite/integral chunks 262,144 elements; objective chunks 1,048,576 elements; stage-1 uses two `[rows, group]` planes; `_factor_damped_hessian` peaks at 256 MiB for 4096 x 4096 (one factor plane plus the three-plane inverse workspace); solver skips `recon`; no persistent scratch |
| Runtime contract | Quantization-only; no graph capture, compile, environment switch or global registration; no persistent cache |
| Selectability | n/a: no backend or config field added; bitwise A/B is the base commit comparison above |

## VQRound solver scratch

VQRound runs entirely during calibration: a GPTQ-style residual sweep,
vector-quantized k-means hardening, code assembly and grid decoding. The
previous implementation materialized each intermediate as a full weight-shaped
plane. On a 2048x2048 FP32 layer (16 MiB per plane) it held up to six planes
during residual initialization and up to six more during assembly/decoding,
allocated full-size boolean finiteness masks, and kept the loss product and a
second elementwise product alive beside the weight, reconstruction and delta.
The solver now bounds every elementwise stage with a fixed 1M-element work
chunk, reuses owned output planes for hardening and code assembly, releases
intermediates at their last use, and leaves the k-means chunk budget and
accumulation order unchanged.

### Old and new tensor lifecycle

```mermaid
flowchart TD
    A["vqround_solve"] --> B["rtn / hessian residual init"]
    B --> B1["full work cast or clone<br/>full block / floor / clamp planes"]
    B1 --> C["vector_quantize_rounding"]
    C --> C1["full residual clamp and alpha"]
    C1 --> C2["log, log1p, two logaddexp<br/>and subtraction planes"]
    C2 --> C3["full centers.index_select<br/>rebuild plane"]
    C3 --> D["harden_rounding<br/>full new mask plane"]
    D --> E["assemble_codes<br/>full casts, block and clamp planes"]
    E --> F["decode_codes<br/>full cast, block and output planes"]
    A --> G["loss path"]
    G --> G1["full delta, delta @ H<br/>and delta * product planes"]
    G1 --> G2["full isfinite boolean mask"]
```

```mermaid
flowchart TD
    A["vqround_solve"] --> B["rtn / hessian residual init"]
    B --> B1["1M-element tiles into two<br/>preallocated output planes"]
    B1 --> C["_vector_quantize_rounding"]
    C --> C1["reuse owned residual plane<br/>or padded alpha plane"]
    C1 --> C2["1M-element inverse sigmoid tiles<br/>in-place log and log1p"]
    C2 --> C3["kmeans unchanged<br/>chunked gather into alpha"]
    C3 --> D["alpha.ge_(0) in place"]
    D --> E["_assemble_codes_into<br/>reuses base plane as codes"]
    E --> F["decode_codes<br/>1M-element tiles into output"]
    A --> G["loss path"]
    G --> G1["delta = weight - quantized<br/>release weight"]
    G1 --> G2["product = delta @ H<br/>delta.mul_(product)"]
    G2 --> G3["delta.sum()<br/>release delta"]
```

The public helpers keep their signatures and return new tensors; the solver
uses private in-place paths only on planes it already owns. `harden_rounding`
still returns a fresh mask for callers, while the solver's owned rounding plane
is hardened with `ge_`. The k-means assignment and centroid-update chunking is
unchanged, so deterministic seeding, tie resolution and accumulation order
stay identical.

### Measurement and contract

Peak is the additional memory above the caller's inputs: CPU uses
`torch.profiler` memory events and CUDA uses
`torch.cuda.max_memory_allocated()`. Latency is the median of ten repeats after
two warmups with eight Torch CPU threads. CUDA runs use GPU 1
(`CUDA_VISIBLE_DEVICES=1`), an NVIDIA GeForce RTX 4090 with driver 615.71.10;
the shared host reported GPU 1 at 0% utilization and 1 MiB used before and
after the run. Environment: AMD Eng Sample 100-000001458-01 (640 logical
CPUs), Python 3.14.4, torch 2.15.0+cu132, Triton 3.9.0, sccache 0.19.0. The
shared-host latency medians include other-agent noise; the allocation peaks
are stable. The CUDA Hessian row includes the ~8 MiB cuBLAS workspace, which
masks the saved subtraction plane.

| Case | CPU peak before -> after | CPU median before -> after | CUDA peak before -> after | CUDA median before -> after |
| --- | --- | --- | --- | --- |
| `inverse_rectified_sigmoid`, 2048x2048 FP32 | 48.00 -> 33.00 MiB | 9.01 -> 3.12 ms | 48.00 -> 33.00 MiB | 0.10 -> 0.22 ms |
| `rtn_residual_init`, 2048x2048 FP32 | 96.00 -> 48.00 MiB | 11.92 -> 11.98 ms | 96.00 -> 48.00 MiB | 0.03 -> 0.13 ms |
| `assemble_codes` + `decode_codes`, 2048x2048 FP32 | 64.00 -> 40.00 MiB | 20.90 -> 0.97 ms | 64.00 -> 40.00 MiB | 0.06 -> 0.20 ms |
| `vector_quantize_rounding`, 2048x2048 FP32, K=16, 1M chunk | 64.00 -> 33.00 MiB | 66.36 -> 64.17 ms | 64.00 -> 33.00 MiB | 8.90 -> 9.39 ms |
| `vqround_solve`, 2048x2048 FP32, RTN, K=2 | 132.00 -> 92.00 MiB | 72.46 -> 42.92 ms | 132.00 -> 92.00 MiB | 14.45 -> 15.85 ms |
| `hessian_residual_init`, 1024x1024 FP32, block 64 | 20.03 -> 16.28 MiB | 86.36 -> 83.78 ms | 24.41 -> 24.41 MiB | 93.90 -> 86.70 ms |

The regression lives in
[tests/test_vqround_memory.py](../tests/test_vqround_memory.py). On the
unmodified base commit `a66b546f7`, its ten peak-bound cases fail at 48.0 >
40 MiB (`inverse_rectified_sigmoid`), 96.0 > 64 MiB (`rtn_residual_init`),
64.0 > 48 MiB (`assemble_codes`/`decode_codes`), 64.0 > 48 MiB
(`vector_quantize_rounding`) and 132.0 > 112 MiB (`vqround_solve`), on both
CPU and CUDA; its 22 parity, padding, dtype and oracle cases pass. After the
change all 32 pass, together with `tests/test_vqround.py` (105 tests, 137
total).

Scratch contract:

- Every elementwise stage processes at most 1M elements per work chunk
  (`_WORK_CHUNK_ELEMENTS`); `rtn_residual_init`, `assemble_codes` and
  `decode_codes` allocate only their required output planes plus chunk scratch.
- The finiteness checks scan the same 1M-element budget instead of allocating
  a full boolean plane.
- The solver reuses its owned residual plane as the rounding plane, hardens it
  in place, reuses the base plane as the code plane, and releases residual,
  rounding and encoded planes before decoding.
- `hessian_residual_init` keeps one private working copy and one per-block
  propagation product, subtracting into the working plane in place.
- The loss path multiplies into `delta` in place, releases the weight before
  the product, and releases `delta` before returning.
- The k-means chunk budget (`_KMEANS_CHUNK_ELEMENTS`) and accumulation order
  are unchanged; deterministic seeding, stable label sorting and tie rules are
  untouched. Public signatures, dispatch, dtype contracts and persistent state
  are unchanged.
- Elementwise add, multiply, divide, floor and clamp stages are bitwise
  identical to the full-plane formulas. Transcendental `log`/`log1p`/
  `logaddexp` tiles can differ by a few ulps on multithreaded CPU runs, within
  the `1e-6` quantization oracle tolerance; exact half ties (`residual == 0.5`
  with symmetric bounds) remain exactly zero, and the tested CPU/CUDA solver
  codes and reconstructions matched the base commit bitwise.

## DRQ refinement scratch

DRQ (`gptqmodel/quantization/drq.py::refine_drq`) refines integer codes on a
fixed grid. The solver is offline and keeps no scratch across calls. Scales,
zeros, code bounds, and offsets stay at their group shape
`[out_features, groups]`; validation, decode, changed-code counting, and the
final decoded-weight fill run in 8 MiB-bounded row chunks, and `current_error`
is released before `refined_weight` is filled.

The solver previously kept additional full-size scratch: `int64` codes, a
retained `[columns, columns]` Hessian beside separate covariance, Cholesky,
identity, and inverse planes, a full `[rows, columns]` `e_a` product, and a
`base_basis` copy plus a per-prefix clone and `[prefix, columns]` update
planes. The revised solver stores 2-4-bit codes in `int8`, builds and
factorizes covariance in one reusable square buffer, forms the triangular
inverse in the identity buffer, rebuilds the Hessian into each round's
`a_mat`, computes `e_a` in 8 MiB row blocks, and applies nested prefix updates
to one candidate basis in 8 MiB row chunks. Sparse-delta and projection updates
reuse their working buffers in place, and projection updates are row-chunked.

### Old and new tensor lifecycle

```mermaid
flowchart TD
    A["refine_drq"] --> B["codes_w int64<br/>full R x C plane"]
    A --> C["hessian<br/>full C x C plane retained"]
    C --> D["covariance, Cholesky, identity, inverse<br/>up to four C x C planes"]
    C --> E["a_mat = hessian + alpha outer(direction)<br/>full C x C plane"]
    E --> F["e_a = current_error @ a_mat<br/>full R x C plane"]
    F --> G["_choose_row_updates"]
    A --> H["base_basis = current_error @ inverse_transpose"]
    H --> I["per prefix: basis = base_basis.clone<br/>plus prefix x C update planes"]
    I --> J["_max_singular"]
    A --> K["_update_projection<br/>prefix x check-row plane"]
    V["validate codes, rows"] -. "non-finite or out of bounds" .-> X["ValueError"]
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class X failure
```

```mermaid
flowchart TD
    A["refine_drq"] --> B["codes_w int8<br/>full R x C plane"]
    A --> C["_fill_covariance(factor, search_rows, beta)"]
    C --> D["_safe_cholesky_inplace(factor)<br/>reuses the covariance buffer"]
    D --> E["solve_triangular(factor.T, identity, out=identity)"]
    E --> F["inverse_transpose"]
    A --> G["round loop"]
    G --> H["_hessian_matrix -> a_mat<br/>a_mat.addr_(direction, direction, alpha)"]
    H --> I["_choose_row_updates<br/>e_a in 8 MiB row blocks<br/>scores in 8 MiB row chunks"]
    I --> J["_sparse_delta_loss<br/>in-place dp and term buffers"]
    I --> K["_update_projection<br/>8 MiB row chunks"]
    G --> L["_update_basis_rows(basis_work)<br/>incremental nested prefixes, 8 MiB row chunks"]
    L --> M["_max_singular(basis_work)"]
    A -. "non-finite or out of bounds" .-> X["ValueError"]
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class X failure
```

### Measurement and contract

Peak is additional memory above the caller's inputs. CPU peaks use
`torch.profiler` memory events; CUDA peaks use
`torch.cuda.max_memory_allocated()`. CPU latency is the median of 3-7 repeats
after 1-3 warmups with four Torch threads; CUDA latency is the median of 3-10
repeats after 1-3 warmups. Runs used a shared host and a shared GPU: AMD Eng
Sample 100-000001458-01 (640 logical CPUs, 754 GiB RAM), Python 3.14.4, torch
2.15.0+cu132, Triton 3.9.0, and GPU 2 (NVIDIA GeForce RTX 5090, 32,607 MiB,
`CUDA_VISIBLE_DEVICES=2`), which was idle at 4 MiB and 0% utilization at
measurement start. Shared-host load average ranged from 16 to 192 during runs;
peaks were stable across runs, while latency medians include host noise.

| Case (FP64, 4-bit, 128 calibration rows) | CPU peak before -> after | CPU median before -> after | CUDA peak before -> after | CUDA median before -> after |
| --- | --- | --- | --- | --- |
| decode-only, 4096x1024, group 64, alpha 0, rounds 0 | 117.0 -> 81.0 MiB | 169 -> 148 ms | 117.0 -> 81.0 MiB | 8.6 -> 8.9 ms |
| one round, 1024x1024, group 64, alpha 0.3 | 99.0 -> 52.0 MiB | 541 -> 547 ms | 131.2 -> 99.8 MiB | 63 -> 62 ms |
| one round, 2048x2048, group 64, alpha 0.3 | 292.4 -> 128.8 MiB | 2.93 -> 3.00 s | 292.4 -> 177.0 MiB | 144 -> 147 ms |
| one round, 4096x4096, group 64, alpha 0.3 | 1160.8 -> 432.8 MiB | 11.94 -> 12.35 s | 1160.8 -> 481.5 MiB | 672 -> 641 ms |
| one round, 4096x11008, group 172, alpha 0.3 | not measured | not measured | 4409.0 -> 2315.4 MiB | 5.32 -> 5.25 s |

The largest measured reduction is the down-projection shape (4096x11008):
CUDA peak falls 2093.6 MiB (-47.5%) because the four live square planes and
the per-prefix full basis planes are replaced by two square planes and one
incremental basis plane. Decode-only peak falls 36.0 MiB (-30.8%) from `int8`
codes and the in-place solver buffers. CPU latency is within shared-host noise
except for the decode-only case, where fewer square-plane allocations make the
run faster; CUDA latency is within noise across the measured shapes.

The regressions live in
[tests/test_drq_memory.py](../tests/test_drq_memory.py). On the unmodified base
commit `5d565b0f2`, the two new refinement tests fail at CPU and CUDA peak
292.4 MiB (limits 192 and 224 MiB); after the change they pass at 128.8 and
177.0 MiB. The jitter test in
`tests/test_drq_memory.py::test_safe_cholesky_inplace_retries_with_jitter`
covers the in-place Cholesky retry path. `tests/test_drq.py`,
`tests/test_drq_memory.py`, `tests/test_drq_packing.py`,
`tests/qcfg/test_drq_config.py`, and `tests/test_drq_e2e.py` pass (226 tests).
A comparison of base and fixed outputs over eleven configurations (plain,
calibration rows, offsets, code bounds, `g_idx`, FP32/FP64, 2-4 bits, shortlist
8 and 64, one and two rounds) on CPU and CUDA found zero code or decoded-weight
differences; diagnostics differ by at most 6.1e-7 relative in FP32 and 4.2e-15
in FP64 because `addr_` and chunked products reassociate floating accumulation.

Scratch contract:

- Scales, zeros, code bounds and offsets stay at `[out_features, groups]`;
  only an 8 MiB-bounded row chunk is expanded at a time.
- Decode, error refresh, output fill, validation masks and changed-code
  comparison operate in row chunks bounded by 8 MiB; no full-size boolean mask
  or full expanded metadata plane is allocated.
- `codes_w` stores 2-4-bit codes in `int8`; index arithmetic widens to `int64`.
- Covariance is built in one square buffer, Cholesky is factorized in place,
  and the triangular inverse reuses the identity buffer; the factor buffer is
  released before the round loop.
- Each round builds `a_mat` from `search_rows` (or identity) and adds the
  rank-one direction in place; no Hessian plane is retained across rounds.
- `_choose_row_updates` computes `e_a` in 8 MiB row blocks and bounds its score
  scratch by an 8 MiB per-chunk budget, reusing the delta plane for scores.
- One `basis_work` plane serves all nested prefixes in a round; prefix updates
  are applied incrementally in 8 MiB-bounded row chunks. `_update_projection`
  and `_sparse_delta_loss` reuse their working buffers in place.
- `current_error` is released before the returned `refined_weight` is filled.
- Validation order, error messages, public API, dtype handling and deterministic
  ordering are unchanged.

## Norm-tuning distillation scratch

`tune_norm_params` in [norm_tuning.py](../gptqmodel/quantization/norm_tuning.py)
distills teacher log-probabilities into a student by training only the selected
normalization parameters. The teacher target and the per-token KL loss both
scale with `tokens * vocabulary`, so their FP32 scratch dominates a large
vocabulary tuning run.

The previous path materialized the whole teacher target through a full
`logits.float()` plane beside the full `log_softmax` result. `_TokenKLDivergence`
then kept `student_log_probs`, `teacher_probs` and the subtraction temporary
live during the forward, saved two full FP32 planes for backward, and allocated
a third full FP32 gradient plane before casting to the logit dtype.

```mermaid
flowchart LR
    subgraph OLD["Before: full-plane target and KL"]
        T0["teacher logits"] --> T1["float full FP32 plane"]
        T1 --> T2["log_softmax full target"]
        S0["student logits"] --> S1["float and log_softmax full plane"]
        T2 --> D0["teacher minus student full plane"]
        S1 --> D0
        D0 --> P0["multiply by exp of teacher full plane"]
        P0 --> K0["sum over vocabulary"]
        S1 -. "saved for backward" .-> B0["student_log_probs full plane"]
        T2 -. "exp saved" .-> B1["teacher_probs full plane"]
        B0 --> B2["backward exp, sub, mul, cast"]
        B1 --> B2
        K0 --> B2
    end
```

`_TokenKLDivergence` now flattens the leading token dimensions through a
zero-copy view when contiguous, or gathers bounded rows with
`torch.unravel_index` when strided. Forward and backward walk the rows in
chunks whose two FP32 planes stay within `_NORM_SCRATCH_BYTES` (16 MiB total).
Forward fills the small token-KL vector and saves the original student logits
and teacher target instead of derived full planes. Backward recomputes the
log-probabilities and probability difference per chunk and writes each cast
chunk into the single required gradient plane. `_log_softmax_fp32` uses the
direct operator when the source is already FP32 on the target device, and
otherwise chunks the cast, log-softmax and cross-device copy of the teacher
target.

```mermaid
flowchart LR
    subgraph NEW["After: bounded row chunks"]
        T0["teacher logits"] --> T1["_log_softmax_fp32"]
        T1 --> T2["FP32 target plane"]
        S0["student logits"] --> K1["_TokenKLDivergence forward"]
        T2 --> K1
        K1 --> C1["row chunk: log_softmax, subtract, multiply, sum"]
        C1 --> K2["token KL vector"]
        C1 --> C2["at most 16 MiB of FP32 chunk planes"]
        K1 -. "save logits and target" .-> B0["backward recomputes chunks"]
        T2 -. "target reused per chunk" .-> B0
        B0 --> B1["write one cast gradient plane"]
    end
```

### Measurement and contract

Measured on 2026-12-29 on a shared host (`/proc/loadavg` 90.99, 640 logical
CPUs). CPU peaks are `torch.profiler` `self_cpu_memory_usage` live-sum peaks
with `torch.set_num_threads(8)`; CUDA peaks are the delta of
`torch.cuda.max_memory_allocated()` on GPU 0 (`CUDA_VISIBLE_DEVICES=0`, NVIDIA
GeForce RTX 4090, 49.1 GiB, driver 615.71.10; GPU 0 held 512 MiB and 0%
utilization before and after, while GPU 2 gained about 508 MiB during the
run). Latency is the median of seven timed calls after two warmups, or five
after one warmup for `tune_norm_params`. Environment: AMD Eng Sample
100-000001458-01, Python 3.14.4, torch 2.15.0+cu132, Triton 3.9.0.

| Case | CPU peak before -> after | CPU median before -> after | CUDA peak before -> after | CUDA median before -> after |
| --- | ---: | ---: | ---: | ---: |
| `_TokenKLDivergence` forward + backward, 1x256x65536, CPU FP32 / CUDA BF16 | 128.00 -> 64.00 MiB | 56.36 -> 59.95 ms | 224.00 -> 56.00 MiB | 1.45 -> 1.05 ms |
| Teacher target log-softmax, 1x256x65536 BF16 logits | 128.00 -> 80.00 MiB | 21.74 -> 35.59 ms | 128.00 -> 80.00 MiB | 0.26 -> 0.26 ms |
| `tune_norm_params`, 1 step, tiny Llama vocab 65536, 256 tokens | 256.02 -> 192.02 MiB | 136.88 -> 118.45 ms | 320.03 -> 208.03 MiB | 4.36 -> 4.23 ms |

The teacher-target row shows the CPU cost of the extra chunked copy and
chunked log-softmax; the integrated tuning run still completes faster on the
shared host, and CUDA latency is unchanged.

Scratch contract:

- `_TokenKLDivergence` holds at most two bounded FP32 chunk planes in forward
  and two in backward beside the required logit-gradient output plane; no full
  log-probability, probability or difference plane is saved or allocated.
- `_log_softmax_fp32` keeps the direct FP32 same-device path and bounds the
  cast, log-softmax and cross-device copy planes for every other input dtype
  or device pair.
- Chunk width is `_NORM_SCRATCH_BYTES / (2 * 4 * vocabulary)` rows, at least
  one row, so the two-plane budget is 16 MiB for vocabularies wide enough to
  need chunking and a single row is the floor for extremely wide vocabularies.
- Contiguous inputs use zero-copy flattened views; strided inputs gather
  bounded rows with `torch.unravel_index`; no full contiguous copy is added.
- Forward values and gradients are bitwise identical to the full-plane path
  across contiguous and strided inputs, FP16/BF16/FP32 logits, and masked
  non-finite teacher padding. Multi-step tuning histories and final norm
  weights match the base tree bitwise on CPU and CUDA.
- No persistent scratch, cache or state is added; the teacher-target cache and
  its 16 MiB bound are unchanged.

The regression lives in
[tests/test_norm_tuning_memory.py](../tests/test_norm_tuning_memory.py). On the
unmodified base commit `3b36139b2`, its six peak-bound cases fail at KL scratch
192.0 MiB (CPU) and 224.0 MiB (CUDA) against 96/64 MiB bounds, teacher target
128.0 MiB (CPU and CUDA) against 88 MiB, and full tuning 328.0 MiB (CPU) and
320.0 MiB (CUDA) against 256/240 MiB; the 26 parity cases pass. With the change
all 32 pass. The regression's CPU peak uses a `TorchDispatchMode` live-storage
probe, so its absolute values differ from the `torch.profiler` table above.

## JointQ solver scratch

JointQ is an offline GPTQ refinement, so its persistent outputs remain the
packed checkpoint tensors and the solver's working Hessian, weight, codes and
scales. The previous solver still materialized several full-width planes at
once while producing those outputs:
`_codes_from_reconstruction` expanded the full scale table, cast the full
reconstruction to FP32, allocated a full zero-scale mask and built a second
INT64 plane for `torch.where`; `_dequantize` held a full centered plane and a
full expanded-scale plane beside its result; `_local_search` retained a full
`difference` plane and a full `updated` plane across group work; and `_refine`
kept the GPTQ reconstruction while allocating a full FP64 reconstruction and
then casting it to the module dtype. `_finalize_storage` also allocated full
boolean masks and replacement code planes, while `_relative_weight_error` cast
both operands to FP32 and held several full FP32 planes.

The solver now writes elementwise planes into row tiles of `_SCRATCH_ROWS =
512` rows. The tile width does not change any arithmetic: every operation
inside a tile is elementwise or row-independent. `_dequantize` fills its
output plane in place per tile, `_codes_from_reconstruction` writes directly
into its INT64 output, `_finalize_storage` performs one tiled code update, and
`_relative_weight_error` computes its peak, numerator and denominator from one
FP32 terms plane. `_refine` clears the warm-start candidate list, releases the
GPTQ reconstruction once the codes are recovered, and reconstructs the module
dtype tile by tile. `_row_objectives` optionally casts the reconstruction per
512-row chunk for the final loss. Full-width temporaries that remain necessary
for GEMM shapes (`reconstruction` in local search, `difference` during each
group proposal, `hessian_weight` and chunk projections in the joint solve) are
released as soon as their consumer finishes.

### Old and new tensor lifecycle

```mermaid
flowchart TD
    A["JointQ._refine and _local_search"] --> B["_codes_from_reconstruction<br/>full FP32 cast, expanded scale, zero mask and INT64 where"]
    B --> C["_dequantize<br/>full centered and expanded scale planes"]
    C --> D["_local_search<br/>full difference and updated planes retained across groups"]
    D --> E["_joint_scale_solve<br/>chunk projections and reconstruction live through solve"]
    E --> F["_refine<br/>GPTQ reconstruction retained; full FP64 reconstruction then module cast"]
    F --> G["_finalize_storage<br/>full mask and replacement code plane"]
    G --> H["_relative_weight_error<br/>full FP32 casts, difference and normalized planes"]
```

```mermaid
flowchart TD
    A["JointQ._refine and _local_search"] --> B["_codes_from_reconstruction<br/>INT64 output plus 512-row tile"]
    B --> C["_dequantize<br/>in-place output fill per 512-row tile"]
    C --> D["_local_search<br/>release difference before group search; release updated after objective"]
    D --> E["_joint_scale_solve<br/>release chunk temporaries before solve and candidate"]
    E --> F["_refine<br/>clear candidate list; release GPTQ reconstruction after codes; tiled module-dtype cast"]
    F --> G["_finalize_storage<br/>one output code plane with tile mask updates"]
    G --> H["_relative_weight_error<br/>one FP32 terms plane with tiled casts"]
```

### Measurement

Peak is the additional memory above the caller's pre-allocated inputs: CPU
uses `torch.profiler` memory events and CUDA uses
`torch.cuda.max_memory_allocated()` minus the pre-call allocation. Latency is
the median of seven repeats after two warmups each; CPU base/new repeats were
interleaved, while CUDA runs were consecutive processes under the same shared
GPU. The
host is shared: CPU runs were taken with load average 65-84 on an AMD Eng
Sample 100-000001458-01 (640 logical CPUs, 754 GiB RAM); CUDA runs used GPU 0
(`CUDA_VISIBLE_DEVICES=0`), an NVIDIA GeForce RTX 4090 (SM89) with driver
615.71.10, while other agents held 1.2 GiB and briefly 0-14% utilization. CPU
latencies are sensitive to that shared load; peaks are allocation-stable.
Environment: Python 3.14.4, torch 2.15.0+cu132, Triton 3.9.0.

| Case | CPU peak before -> after | CPU median before -> after | CUDA peak before -> after | CUDA median before -> after |
| --- | --- | --- | --- | --- |
| `_codes_from_reconstruction`, 2048x2048 FP64 reconstruction + FP32 scales, group 64 | 132.00 -> 57.00 MiB | 38.88 -> 18.14 ms | 132.00 -> 57.00 MiB | 0.33 -> 0.27 ms |
| `_dequantize`, 2048x2048 FP64, group 64 | 96.00 -> 40.00 MiB | 34.87 -> 34.55 ms | 96.00 -> 40.00 MiB | 0.19 -> 0.13 ms |
| `_relative_weight_error`, 2048x2048 FP16 | 48.00 -> 32.00 MiB | 11.24 -> 13.07 ms | 48.00 -> 32.00 MiB | 0.14 -> 0.33 ms |
| `_joint_scale_solve`, 1024x1024 FP64, group 64 | 37.34 -> 17.33 MiB | 69.84 -> 81.76 ms | 41.47 -> 25.39 MiB | 9.34 -> 9.33 ms |
| `_local_search`, 1024x1024 FP64, group 64, 1 pass, cap 1 | 70.50 -> 41.49 MiB | 196.74 -> 209.79 ms | 74.63 -> 49.55 MiB | 22.39 -> 22.43 ms |

The `_codes_from_reconstruction` peak includes its 32 MiB INT64 output plus
the 512-row tile scratch; `_dequantize` includes its 32 MiB output plus one
tiled expanded-scale plane. The `_relative_weight_error` and `_local_search`
latency changes are dominated by shared-host variance and the extra per-tile
launches on microbenchmarks; `_joint_scale_solve` keeps the same 512-row GEMM
shape, so its CUDA median is unchanged. The regression lives in
[tests/test_jointq_memory.py](../tests/test_jointq_memory.py). On the
unmodified base commit `a66b546f7`, its eight peak-bound cases fail at
`_codes_from_reconstruction` 132 MiB > 64 MiB, `_dequantize` 96 MiB > 64 MiB,
`_joint_scale_solve` 37.3 MiB CPU and 41.5 MiB CUDA > 32 MiB, and
`_local_search` 70.5 MiB CPU and 74.6 MiB CUDA > 60 MiB; the 22 parity,
validation, mutation and end-to-end cases pass and the 6 tiled-cast cases skip
because the optional `reconstruction_dtype` keyword is new. After the change
all 36 cases pass.

Scratch contract:

- Elementwise full-width planes in `_codes_from_reconstruction`,
  `_dequantize`, `_finalize_storage`, and `_relative_weight_error` are bounded
  to `_SCRATCH_ROWS = 512` row tiles. The tile width does not change results;
  tests compare full-plane references and a 2- or 3-row tile bitwise.
- `_dequantize` fills one output plane in place; `_codes_from_reconstruction`
  writes its INT64 output directly; zero-scale lanes still pin to the fixed
  zero point, and FP32 packer arithmetic is unchanged.
- `_finalize_storage` allocates one code output plane when a fallback or
  zero-scale correction is needed, applies masks per tile, and never mutates
  its caller's codes or fallback codes.
- `_local_search` still keeps the full reconstruction and one full difference
  plane for the group GEMM, but releases `difference` before the integer search
  and `updated` after the row objective; no result changes.
- `_joint_scale_solve` keeps `row_chunk=512` GEMM shapes for bitwise parity
  with the previous implementation and releases chunk projections,
  reconstructions and solve inputs as soon as they are consumed.
- `_refine` clears the warm-start candidate list, releases the GPTQ
  reconstruction after recovering its codes, and fills the module-dtype
  reconstruction in 512-row tiles so an FP64 solver does not hold a full FP64
  plane beside an FP16/BF16 result.
- `_relative_weight_error` uses one FP32 terms plane for contiguous model
  weights; non-contiguous views retain the full-plane path so their layout and
  reduction order stay identical.
- `_row_objectives` accepts `reconstruction_dtype` and casts only the current
  512-row objective chunk; solver callers with matching dtypes do not cast.

## G2PTQ quantization scratch

The G²PTQ solver in `gptqmodel/quantization/g2ptq.py` is quantization-time only:
it consumes the block-refresh Hessian and weight gradient, returns the packed
solution fields, and retains no solver scratch on the module.  Its quantization
peak previously came from full `[groups, rows, columns]` and
`[groups, columns, columns]` planes coexisting:

1. `trust_region_beta` computed `diag(U^T U)` with `torch.einsum("gij,gij->gj")`,
   which materialized two full `[groups, columns, columns]` clones, then kept
   full-size `ghinv`, `quant_err`, loss, curvature, budget, denominator and
   ratio planes alive together.
2. `g2ptq_compensate` retained the full `M` and `F` planes, full `Q` and `error`
   planes, a full `loss_terms` plane and full block-boundary temporaries.
3. `_solve_grouped_quantization` allocated a second full `[groups, columns,
   columns]` symmetric plane beside the captured Hessian, then two more full
   copies for `hessians[:, perm][:, :, perm]`, then a full `factors` plane while
   the symmetric plane was still alive.
4. The symmetric Hessian was released only after `trust_region_beta`, so it
   stayed resident through the trust-region pass.

The optimized path keeps the captured Hessian storage when the task owns it
exclusively, otherwise it allocates one replacement plane and leaves the caller's
tensor untouched.  Symmetrization and permutation are written in bounded strips
or cycle chunks; group factorization overwrites each owned group slice in place
and resumes at the failed group after a CPU allocation fallback.  The trust
region reduces its diagonal in bounded strips and evaluates the row-wise
Eq. 13/14/56 arithmetic in row chunks.  The compensation pass forms `F` once,
drops the full `M`, recomputes only the current block's `M` slice, retains a
block-local error when the caller asks only for `Q`, and accumulates the loss
scalar instead of a full loss plane.

### Old and new tensor lifecycle

```mermaid
flowchart LR
    subgraph OLD["Before: full factor and solver planes"]
        direction TB
        H0["captured grouped Hessian"] --> S0["symmetric copy<br/>second full plane"]
        S0 --> P0["permuted copy<br/>two full indexing planes"]
        P0 --> F0["full factor allocation<br/>beside symmetric Hessian"]
        F0 --> T0["trust_region_beta<br/>einsum clones two full factors<br/>full loss and curvature planes"]
        T0 --> C0["g2ptq_compensate<br/>full M, F, Q, error and loss planes"]
        C0 --> W0["weight update"]
    end
    style S0 fill:#ffccc7,stroke:#cf1322
    style P0 fill:#ffccc7,stroke:#cf1322
    style F0 fill:#ffccc7,stroke:#cf1322
    style T0 fill:#ffccc7,stroke:#cf1322
    style C0 fill:#ffccc7,stroke:#cf1322
```

```mermaid
flowchart LR
    subgraph NEW["After: owned factor and bounded scratch"]
        direction TB
        H1["captured Hessian"] --> O1{"storage exclusively owned?"}
        O1 -- "yes" --> S1["in-place strip symmetrize<br/>at most 2 Mi elements"]
        O1 -- "no" --> S1B["one owned symmetric copy"]
        S1 --> P1["in-place cycle permutation<br/>bounded index chunks"]
        S1B --> P1
        P1 --> F1["in-place group factorization<br/>resume on CPU retry"]
        F1 --> R1["release Hessian before trust region"]
        R1 --> T1["trust_region_beta<br/>bounded strip diagonal and row chunks"]
        T1 --> C1["g2ptq_compensate<br/>block M, block error, scalar loss"]
        C1 --> W1["weight update"]
        F1 -.->|"group not positive definite"| RTN["RTN fallback"]
    end
    style S1 fill:#d9f7be,stroke:#237804
    style P1 fill:#d9f7be,stroke:#237804
    style F1 fill:#d9f7be,stroke:#237804
    style T1 fill:#d9f7be,stroke:#237804
    style C1 fill:#d9f7be,stroke:#237804
    style RTN fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
```

| Tensor or plane | Before | After |
| --- | --- | --- |
| `diag(U^T U)` | `torch.einsum` cloned two full factor planes | Row strips of at most 2 Mi elements per group |
| Trust-region intermediates | Full `ghinv`, `quant_err`, loss, curvature, budget, denominator and ratio planes | `ghinv` keeps its original full GEMM shape; all Eq. 13/14/56 arithmetic runs in row chunks of at most 2 Mi elements |
| `M` plane | Full `[groups, rows, columns]` plane retained through the column loop | Formed once to build `F`, then released; each column block recomputes only its own `[groups, rows, block]` slice |
| `error` plane | Full `[groups, rows, columns]` plane | Current block only; `None` when `return_error=False`, as used by the solver |
| `loss_terms` plane | Full `[groups, rows, columns]` plane | One-element scalar accumulator when the caller passes a scalar |
| Block-boundary temporaries | Fresh `count * F` and matmul planes at every block end | One reused trailing product buffer plus a block-sized `work` buffer |
| Symmetrization | Second full `[groups, columns, columns]` plane | In-place row strips when storage is exclusively owned; one owned copy otherwise |
| Column permutation | `hessians[:, perm][:, :, perm]` built two full indexing copies | In-place row/column cycle permutation in bounded index chunks |
| Hessian factorization | Full `factors` plane beside the symmetrized Hessian | Each owned group slice is overwritten by its factor; an allocation failure resumes at the failed group on CPU |
| Hessian release | After `trust_region_beta` | Immediately after factorization, before the trust-region pass |
| Retained state | None | Unchanged: none |

### Measured impact

Measured with `tests/benchmark/bench_g2ptq_quant_memory.py` on a shared host
with `torch.set_num_threads(8)` on CPU and one RTX 4090
(`CUDA_VISIBLE_DEVICES=1`) on CUDA, torch `2.15.0+cu132`.  CPU peak is the
maximum `Total Allocated` from the `torch.profiler` memory timeline; CUDA peak
is `torch.cuda.max_memory_allocated() - baseline`.  Latencies are medians of
synchronized repeated calls after one warm-up, with base and candidate rounds
alternated.  The host was shared with other agents (load average 28-108 during
the run); GPU device 1 was idle at the start and end of each round, while GPU 0
was busy.

CPU, 8 threads, shared host:

| Scenario | Peak before | Peak after | Peak change | Latency before | Latency after | Latency change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `trust_region_beta` G=2, R=256, C=2048 | 68.02 MiB | **12.04 MiB** | -55.98 MiB (-82.3%) | 51.38 ms | **20.37 ms** | -60.4% |
| `g2ptq_compensate` G=4, R=512, C=512 | 23.51 MiB | **20.51 MiB** | -3.00 MiB (-12.8%) | 99.35 ms | 112.19 ms | +12.9% |
| `solver_small` G=4, Rpg=64, C=512 | 18.03 MiB | **4.75 MiB** | -13.28 MiB (-73.7%) | 57.13 ms | 65.85 ms | +15.3% |
| `solver_medium` G=4, Rpg=128, C=1024 | 72.05 MiB | **19.01 MiB** | -53.04 MiB (-73.6%) | 260.47 ms | 258.11 ms | -0.9% |
| `solver_large` G=4, Rpg=256, C=2048 | 288.10 MiB | **49.09 MiB** | -239.01 MiB (-83.0%) | 1191.23 ms | 1226.33 ms | +2.9% |

CUDA, RTX 4090 device 1:

| Scenario | Peak before | Peak after | Peak change | Latency before | Latency after | Latency change |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `trust_region_beta` G=2, R=256, C=2048 | 76.14 MiB | **28.03 MiB** | -48.11 MiB (-63.2%) | 0.86 ms | **0.69 ms** | -19.8% |
| `g2ptq_compensate` G=4, R=512, C=512 | 31.63 MiB | **28.63 MiB** | -3.00 MiB (-9.5%) | 33.36 ms | **32.47 ms** | -2.7% |
| `solver_small` G=4, Rpg=64, C=512 | 20.65 MiB | **9.90 MiB** | -10.75 MiB (-52.1%) | 62.61 ms | 72.41 ms | +15.7% |
| `solver_medium` G=4, Rpg=128, C=1024 | 58.18 MiB | **15.01 MiB** | -43.17 MiB (-74.2%) | 126.98 ms | 139.50 ms | +9.9% |
| `solver_large` G=4, Rpg=256, C=2048 | 208.23 MiB | **33.22 MiB** | -175.01 MiB (-84.1%) | 255.65 ms | 272.18 ms | +6.5% |

The solver's large-shape peak drops because the owned captured Hessian becomes
the factor in place instead of coexisting with a second factor plane.  The
remaining solver latency increase is from recomputing each column block's `M`
slice instead of retaining a full `M` plane, plus the bounded in-place
symmetrization and permutation loops.  The `solver_large` CPU row is one
alternating round; all other rows are medians of two alternating rounds.

```bash
# Base worktree then branch worktree, CPU (shared host):
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. /root/venv/bin/python \
  tests/benchmark/bench_g2ptq_quant_memory.py \
  --device cpu --scenario solver_large --repeats 2 --threads 8

# CUDA on RTX 4090 device 1:
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. /root/venv/bin/python \
  tests/benchmark/bench_g2ptq_quant_memory.py \
  --device cuda --scenario solver_large --repeats 5
```

The regression suite is
[tests/test_g2ptq_memory.py](../tests/test_g2ptq_memory.py).  On the unmodified
base `50ecb6168` (the same `g2ptq.py` as the requested base `13c98f46c`), 10 of
its 11 nodes fail at the peak assertions: `trust_region_beta` 17.01 MiB against
8 MiB on CPU and CUDA; `g2ptq_compensate` 23.51 MiB against 22 MiB on CPU and
CUDA; and the three ordering variants of the full solver 13.5-14.0 MiB (CPU)
and 20.65 MiB (CUDA) against 12 MiB.  The caller-held-Hessian control node and
all oracle assertions pass on both trees.  After the change all 11 nodes pass;
the full solver `Q`, `scale`, `zero` and `g_idx` outputs match the base
bitwise across natural, `desc_act` and `act_group_aware` runs (including
`static_groups` and zero-alpha), and the scalar `avg_loss` differs by at most
`1.2e-10` from summation order.

### Quantization scratch contract

| Field | Value |
| --- | --- |
| Operation | G²PTQ grouped Fisher trust-region solve and Eq. 16/17/19 block compensation |
| Regimes | Quantization-time solver for GPTQ-family linear modules with `num_groups` dividing output channels; FP32 grouped statistics, FP64 direct-call oracle support; any block size >= 1 |
| Dispatch domain | Unchanged public entry points `trust_region_beta`, `g2ptq_compensate` and `G2PTQ.quantize`; no backend or AUTO selection change |
| Layouts | Unchanged `[groups, rows, columns]` weight/gradient/error planes, `[groups, columns, columns]` upper factor, and `[groups, rows, 1]` trust factors |
| Numerics | Quantized `Q`, `scale`, `zero` and `g_idx` are bitwise identical to the pre-change solver across tested ordering/config variants; `trust_region_beta` matches the independent dense FP64 oracle within `1e-10`; `g2ptq_compensate` matches the Eq. 15/16 oracle within `1e-9`; scalar `avg_loss` summation differs by at most `1.2e-10` |
| Determinism | Unchanged stable `argsort`/`argsort(..., stable=True)` ordering and deterministic block loop; no new sorting or atomics |
| Arch coverage | CPU x86-64 and NVIDIA RTX 4090 (`sm_89`, CUDA) exercised; ROCm, other GPU architectures and MPS were not run |
| Resources | Trust-region strips, row chunks, diagonal strips, permutation index chunks and block work buffers target at most 2 Mi elements; factor and Hessian share one owned `[groups, columns, columns]` plane; no persistent scratch |
| Runtime contract | Quantization-only; no graph capture, compile, training or environment switch; in-place ownership check falls back to a copy when the caller retains a reference |
| Selectability | n/a: no backend, config or environment switch added; existing `backend=` and config APIs unchanged |

## MagR solver scratch

MagR (`gptqmodel/quantization/magr.py`) solves each output row independently:
the Hessian term `(U - W0) @ H` is a per-row matrix product and every group
`l-infinity` projection operates within one row, so row chunks never interact.
The previous solver still materialized three full `[rows, columns]` work planes
(`w0`, `u`, `delta`) beside the returned copy, validated finiteness with
full-size boolean masks, and, for per-channel grouping, ran
`prox_l_infinity` over the entire weight, whose sort and scan temporaries also
scaled with the whole matrix. The solver now processes output rows in bounded
chunks, fills one preallocated source-dtype result tensor chunk by chunk, and
bounds every proximal block and finiteness scan.

### Old and new tensor lifecycle

```mermaid
flowchart TD
    A["magr_preprocess"] --> B["safe_move_to weight<br/>full work plane"]
    B --> C["safe_move_to Hessian<br/>full Hessian plane"]
    C --> D["torch.isfinite full boolean masks"]
    D --> E["eigvalsh and lambda_max"]
    E --> F["w0, u, delta<br/>three full work planes live"]
    F --> G["per iteration: sub, addmm, prox"]
    G --> H["prox_l_infinity on whole rows<br/>full-size sort and scan scratch"]
    H --> I["safe_move_to u<br/>full result copy and finite mask"]
    I --> J["return result"]
    D -. "non-finite" .-> X["ValueError"]
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class X failure
```

```mermaid
flowchart TD
    A["magr_preprocess"] --> B["finiteness tiles<br/>at most 4 MiB boolean mask"]
    B --> C["safe_move_to Hessian and eigvalsh"]
    C --> D{"zero Hessian?"}
    D -- Yes --> R["return source weight clone"]
    D -- No --> E["allocate source-dtype result"]
    E --> F["row chunk with work plane<br/>at most 8 MiB"]
    F --> G["w0, u, delta for one chunk"]
    G --> H["iteration loop: sub, addmm, prox"]
    H --> I["prox block at most 8 MiB input"]
    I --> K["cast chunk, check finite<br/>copy into result rows"]
    K --> J{"more row chunks?"}
    J -- Yes --> F
    J -- No --> L["return result"]
    B -. "non-finite" .-> X["ValueError"]
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class X failure
```

The Hessian normalization copy (`h / lambda_max`) and the `eigvalsh` solver
workspace remain full-size: every row's `addmm` consumes the normalized
Hessian, and the normalization must happen before the product to keep the
paper's rounding order. The chunked weight path therefore removes the three
full weight-sized planes, the full result-copy overlap, the full boolean masks
and the full-size projection scratch, while the Hessian-sized storage remains
the floor when it is larger.

### Measurement and contract

Peak is additional memory above the caller's weight and Hessian: CUDA uses
`torch.cuda.max_memory_allocated()` after a one-iteration warmup; CPU uses
sampled `VmRSS` (0.2 ms sampler) after a one-iteration warmup, max over three
repeats. Latency is the median of four to eight interleaved A/B rounds in one
process. CUDA runs use GPU 3 (`CUDA_VISIBLE_DEVICES=3`), an idle NVIDIA GeForce
RTX 4090 (49140 MiB, driver 615.71.10, 4 MiB used before and after). CPU runs
use four Torch threads on the shared host (AMD Eng Sample 100-000001458-01,
640 logical CPUs, 754 GiB RAM, load average 84 at measurement time). Python
3.14.4, torch 2.15.0+cu132, Triton 3.9.0.

| Case | Device | Peak before | Peak after | Median latency before | Median latency after |
| --- | --- | --- | --- | --- | --- |
| 11008x4096 FP16, group 128, 5 iters | CUDA | 601.8 MiB | 322.1 MiB | 0.1262 s | 0.1381 s |
| 11008x4096 FP16, per-channel, 5 iters | CUDA | 1268.3 MiB | 322.1 MiB | 0.1350 s | 0.1270 s |
| 16384x1024 FP16, group 128, 5 iters | CUDA | 228.4 MiB | 92.4 MiB | 0.0208 s | 0.0217 s |
| 2048x2048 FP16, per-channel, 3 iters | CPU | 135.9 MiB | 71.9 MiB | 0.7066 s | 0.7167 s |
| 4096x4096 FP16, group 128, 1 iter | CPU | 261.9 MiB | 131.8 MiB | 1.6715 s | 1.6378 s |
| 16384x1024 FP16, group 128, 2 iters | CPU | 235.9 MiB | 67.8 MiB | 0.9637 s | 0.8915 s |

The CUDA `11008x4096` floor of 322.1 MiB is the `eigvalsh` workspace for the
4096x4096 Hessian, not weight scratch; the base peak adds three full 172 MiB
FP32 weight planes for group 128 and adds the full-size projection scratch for
per-channel. Chunked and unchunked results agree bitwise on CPU for every tested
shape. On CUDA they agree bitwise for many shapes; where cuBLAS picks a
different GEMM tile for the smaller row count the maximum observed absolute
drift was 1.6e-5 on a 16384x512 FP16 case (a couple of FP16 ULPs at small
magnitudes) and 1.0e-6 on FP32 work. The FP64 oracle tests pass with
`atol=rtol=1e-5` (FP32 work) and `1e-10` (FP64 work).

The regression lives in [tests/test_magr_memory.py](../tests/test_magr_memory.py).
On the unmodified base commit `aa40e0be3`, its three peak-bound cases fail:
CPU profiler largest allocation 64.0 MiB > 40 MiB, CPU RSS peak 251,128 KiB
(245.2 MiB) > 150 MiB, and CUDA peak 228.4 MiB > 150 MiB; the seven parity,
strided-weight and non-finite guard cases pass on both trees. After the change
all ten cases pass.

Scratch contract:

- Solver work planes (`w0`, `u`, `delta`) exist for one output-row chunk at a
  time, with each work plane bounded by 8 MiB (`_WORK_CHUNK_BYTES`); the chunk
  is released before the next one is allocated.
- Finiteness validation of the source weight, source Hessian, converted chunk
  and result chunk uses boolean tiles of at most 4 MiB; no full-size boolean
  plane is allocated.
- Every `prox_l_infinity` call receives at most 8 MiB of input across the
  grouped, per-channel and tail paths, so sort, margin and gather temporaries
  stay bounded independently of the layer size.
- The returned tensor is preallocated once in the caller's dtype and device;
  each row chunk is cast, validated and copied into it before the next chunk,
  so no full work plane and full result copy overlap.
- Per-row arithmetic and group order are unchanged. Deterministic
  `stable=True` sorting in `prox_l_infinity`, zero-Hessian fallback, early
  returns and all error messages are preserved.
- The full normalized Hessian and `eigvalsh` workspace remain live; they are
  required by every row's `addmm` and by the eigenvalue solve, respectively.

## OSAQ spectral and row scratch

OSAQ's preprocessor (`gptqmodel/quantization/osaq.py::osaq_preprocess`) runs
after Hessian finalization and before GPTQ or AWQ grid fitting.  The previous
implementation allocated a second full FP64 Hessian for `h + h.T`, validated
the eigenvectors, selected basis and corrected weight with full-size boolean
masks, and held five row-chunk planes for the softmax (`abs`, `logits`,
`exp`, the unnormalized weights and the normalized replacement).  It then
allocated a separate matmul product and add result, followed by a source-dtype
cast plane.  GPTQ and AWQ also kept a corrected weight beside their disposable
working weight, and AWQ built its FP64 Gram and then handed `osaq_preprocess`
a second full copy.

The solver now keeps the same arithmetic and ordering while bounding that
scratch.  It symmetrizes the Hessian's lower triangle in row blocks using one
scratch buffer of at most 16 MiB and at most one quarter of the matrix.  Every
finiteness check on a 2-D tensor uses 4 MiB row tiles instead of a full boolean
plane.  Each output-row chunk computes the softmax in place on one work plane,
reuses that plane for `torch.mm(..., out=weights)` and the in-place correction
add, and copies into the source dtype directly on the same device.  GPTQ hands
its disposable working weight slice as the output buffer; AWQ hands its
disposable FP64 Hessian as an owned input.  Public `osaq_preprocess` calls keep
their default copy semantics and never mutate caller tensors.

```mermaid
flowchart TD
    A["osaq_preprocess"] --> B["copy Hessian to FP64"]
    B --> C["h + h.T full second plane"]
    C --> D["eigh with full boolean masks"]
    D --> E["row chunk: abs, logits, exp, weights"]
    E --> F["matmul product, corrected plane and cast"]
    F --> G["new corrected weight beside working copy"]
    D -. "non-finite" .-> X["ValueError"]
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class X failure
```

```mermaid
flowchart TD
    P["GPTQ working weight"] --> O{"Owned buffers?"}
    Q["AWQ disposable FP64 Hessian"] --> O
    O -- "output buffer" --> A["osaq_preprocess"]
    O -- "owned Hessian" --> A
    O -- "public call" --> A
    A --> B["block lower-triangle symmetrize<br/>scratch at most 16 MiB"]
    B --> C["eigh and tiled finite checks"]
    C --> D["row chunk: in-place softmax plane"]
    D --> E["torch.mm out=weights then add_ w_chunk"]
    E --> F["copy rows directly in source dtype"]
    F --> G["return owned working weight or new copy"]
    C -. "non-finite" .-> X["ValueError"]
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class X failure
```

The full FP64 `eigh` workspace still scales with the Hessian order, and the
row correction uses PyTorch's fixed cuBLAS GEMM workspace on CUDA.  Those
floors are unchanged; at wide inputs the eigensolve still dominates the peak.
The bounded paths remove the extra FP64 Hessian copy, full boolean masks,
row-chunk plane duplication, source-dtype cast plane and duplicate corrected
weight where the caller transfers ownership.

Measured on an NVIDIA GeForce RTX 4090 (physical GPU 3, `CUDA_VISIBLE_DEVICES=2`,
driver 615.71.10, Torch 2.15.0+cu132) and the shared AMD Eng Sample
100-000001458-01 host (4 Torch threads for CPU; the shared host was loaded
throughout).
GPU peak is the delta of `torch.cuda.max_memory_allocated()` around one solver
call; CPU peak is sampled `VmRSS` with a 1 ms sampler.  GPU latency is the
median of alternating baseline/candidate subprocess runs (seven rounds for
`11008x1024`, three otherwise); CPU latency is the median of three alternating
runs.  Other GPUs on the host were active, while GPU 3 was idle before each
arm; latency has shared-host variance.

| Case | Device | Peak before | Peak after | Peak change | Latency before | Latency after |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GPTQ OSAQ, 2048x1024 FP16 weight | CUDA | 99.3 MiB | **49.3 MiB** | -50.0 MiB (-50.4%) | 1.077 s | 1.129 s |
| GPTQ OSAQ, 11008x1024 FP16 weight | CUDA | 136.6 MiB | **53.7 MiB** | -82.9 MiB (-60.7%) | 5.007 s | 5.213 s |
| GPTQ OSAQ, 11008x4096 FP16 weight | CUDA | 772.3 MiB | 772.3 MiB | 0 (eigensolve floor) | 3.593 s | 3.596 s |
| AWQ OSAQ, 11008x4096 weight, 8192 feature rows | CUDA | 900.3 MiB | **772.3 MiB** | -128.0 MiB (-14.2%) | 4.927 s | 4.935 s |
| OSAQ solver, 4096x1024 FP16 weight | CPU | 206.9 MiB | **104.2 MiB** | -102.7 MiB (-49.6%) | 0.376 s | 0.364 s |
| AWQ OSAQ, 2048x1024 weight, 2048 feature rows | CPU | 172.2 MiB | **86.4 MiB** | -85.8 MiB (-49.8%) | 0.228 s | 0.218 s |

The 11008x1024 CUDA latency ranges overlapped heavily (baseline minimum
4.735 s, candidate minimum 4.833 s), and the 2048x1024 arm's single fastest
runs were 1.052 s and 1.059 s; the median differences are shared-host noise,
not a kernel regression.  A later three-round confirmation reproduced every
peak value exactly, while shared-host contention produced multi-second latency
outliers (up to 18 s).  The row-chunk microbenchmark was faster in the
candidate (`0.231 ms` versus `0.254 ms` per chunk), and the extra blockwise
symmetrization kernels cost less than `0.1 ms` at order 1024.

The regression is [tests/test_osaq_memory.py](../tests/test_osaq_memory.py).
On the unmodified base commit `5d565b0f2`, the three peak-budget nodes fail at
their intended assertions (CPU RSS 206.8 MiB > 150 MiB, CUDA peak 123.1 MiB >
90 MiB, AWQ CPU RSS 172.2 MiB > 120 MiB), and the unpadded GPTQ ownership
node fails because the returned tensor does not share the working weight's
storage.  The TP-padded ownership case is a control because the baseline
already returned the padded working tensor; it stays green.  After the change
all ten nodes pass, including an autograd parity guard for public calls.  The public solver remains bitwise identical to the base
on CPU and CUDA for FP32 and FP64 work dtypes, and owned-buffer calls match the
public result bitwise.

Scratch contract:

- The symmetrization scratch is bounded by `min(16 MiB, size^2 * 8 / 4)`; the
  lower triangle is updated in place and the upper entries required by later
  blocks are untouched until read.
- Row work uses one `_WORK_BYTES` budget of 16 MiB for the cast weight chunk
  and one reused work plane; no full-size boolean plane is allocated for the
  weight, Hessian, eigenvectors, basis or output.
- Public `osaq_preprocess` keeps a new output tensor and never mutates its
  arguments.  The GPTQ and AWQ processors opt into ownership only for tensors
  they discard after the call.  A public call whose inputs require grad keeps
  the out-of-place differentiable path.
- The FP64 `eigh` workspace, the selected basis and the fixed cuBLAS GEMM
  workspace are unchanged; the wide-input peak remains the eigensolve floor.

## OmniQuant quantization and block-training scratch

OmniQuant's block trainer in `gptqmodel/quantization/omniquant.py` keeps a
float32 training copy of each decoder block and calls `fake_quant_weight` in
every projection's forward during AdamW training.  The previous path
materialized and autograd-retained several full `[out, in]` planes per linear:

1. `fake_quant_weight` built full `work`, `scale_col`, `zero_col`, `scaled`,
   `rounded`, `codes`, `codes - zero_col`, `quantized` and FP16 `limit` planes
   at once.  Autograd saved `work`, `scale_col`, the clamp input and both
   multiply operands per linear across the whole block until backward.
2. `fold_linear_parameters` allocated a fresh full folded weight per call and
   then another full plane for each LET channel scale; `fold_let_scales`
   allocated a full FP32 product beside the FP32 weight before casting back.
3. `_clone_block` deep-copied the source block and then cast each parameter
   with `.to(float32).clone()`, keeping a source-dtype copy and a second
   float32 copy beside the converted tensor; `_OmniLinear` then cloned each
   linear weight again.

### Old and new tensor lifecycle

```mermaid
flowchart LR
    subgraph OLD["Before: full-plane fake quant and block copies"]
        W0["block weights"] --> C0["deepcopy source dtype"] --> C1["to float32 then clone"]
        W0 --> L0["_OmniLinear full weight clone"]
        L0 --> F0["fold_linear_parameters full work plane"]
        F0 --> Q0["fake_quant_weight full planes"]
        Q0 --> S0["autograd saves work, scale_col, clamp input and mul operands per linear"]
        W0 --> FC0["fold_let_scales FP32 product plane"]
    end
    style C0 fill:#ffccc7,stroke:#cf1322
    style C1 fill:#ffccc7,stroke:#cf1322
    style L0 fill:#ffccc7,stroke:#cf1322
    style F0 fill:#ffccc7,stroke:#cf1322
    style Q0 fill:#ffccc7,stroke:#cf1322
    style S0 fill:#ffccc7,stroke:#cf1322
    style FC0 fill:#ffccc7,stroke:#cf1322
```

```mermaid
flowchart LR
    subgraph NEW["After: bounded row tiles and reused storage"]
        W1["block weights"] --> M1["deepcopy memo with float32 tensors"] --> C2["float32 training copy"]
        C2 --> L1["_OmniLinear reuses cloned weight storage"]
        L1 --> F1["fold_linear_parameters in place on one owned plane"]
        F1 --> T1["fake_quant row tile at most 4M elements"]
        T1 --> V1["tile finite check without a full mask"]
        T1 --> CK1["checkpointed tile forward"]
        CK1 --> Q1["quantized output plane"]
        Q1 --> R1["backward recomputes one tile at a time"]
        W1 --> FC1["fold_let_scales in place then cast"]
    end
    style M1 fill:#d9f7be,stroke:#237804
    style L1 fill:#d9f7be,stroke:#237804
    style F1 fill:#d9f7be,stroke:#237804
    style T1 fill:#d9f7be,stroke:#237804
    style V1 fill:#d9f7be,stroke:#237804
    style CK1 fill:#d9f7be,stroke:#237804
    style R1 fill:#d9f7be,stroke:#237804
    style FC1 fill:#d9f7be,stroke:#237804
```

Each `fake_quant_weight` row tile contains whole output rows, so every
per-group min/max, scale, zero point and STE/clamp operation is independent of
other tiles.  The tile forward is checkpointed with `use_reentrant=False` and
`preserve_rng_state=False` when any input requires grad, so the backward pass
recomputes one bounded tile at a time instead of retaining full-size autograd
planes.  Forward outputs and gradients are bitwise identical to the full-plane
formulation on CPU and CUDA in FP32; FP64 CUDA gradients can differ by at most
one ULP from PyTorch's shape-dependent `index_select` reduction order.

### Scratch contract

| Plane or copy | Before | After | Lifetime |
| --- | --- | --- | --- |
| Finite check mask | Full `[out, in]` boolean plane | Row-tile boolean mask | One validation tile |
| Work cast | Full `[out, in]` work-dtype plane | Per-tile cast | One tile |
| Fake-quant elementwise | Full `work`, `scale_col`, `zero_col`, `scaled`, `rounded`, `codes`, `codes - zero_col`, `limit`, `quantized` planes plus autograd saves | One tile of those planes plus the required quantized output | One tile and one output |
| LET linear fold | Up to two full folded-weight planes per call | One owned plane updated in place | One forward call |
| LET block fold | Full FP32 product plus cast output beside the source | One owned FP32 plane updated in place then cast | One parameter |
| Block clone | Deepcopy source dtype, cast, and redundant clone | Float32 conversion memoized into the deepcopy; no source-dtype copy | Trainer lifetime |
| Linear wrapper buffer | Second full clone beside the cloned block | Reuses cloned block storage | Trainer lifetime |

The tile budget is `_FAKE_QUANT_TILE_ELEMENTS = 4 * 1024 * 1024` elements
(16 MiB FP32 or 32 MiB FP64 per plane).  No dense weight copy, cache or
environment switch is added; the trainer still retains only its float32
training copy, and the exported GPTQ checkpoint is unchanged.

### Measured impact

Measured on a shared host with `torch 2.15.0+cu132`, Triton 3.9.0, an
AMD Eng Sample 100-000001458-01 (640 logical CPUs; 4 CPU threads for CPU runs)
and an NVIDIA GeForce RTX 4090 (`CUDA_VISIBLE_DEVICES=4`).  The host was
shared (load average 34-102) and GPU 4 was shared with other workers (observed
0-10% utilization and wide wall-clock outliers).  CPU peak is the additional
process RSS in a fresh process, sampled at 1 ms during the first full call;
CPU latency is the median of repeated calls after warmup.  CUDA peak is
`torch.cuda.max_memory_allocated()` above live inputs after warmup; CUDA
latency uses `torch.profiler` GPU kernel totals (three repeats) where wall
medians were unstable under co-tenant contention.  Warmups: 2; repeats: 7 for
forward-only and clone cases, 5 for forward+backward, 3 for trainer cases.

| Case | Device | Peak before | Peak after | Peak change |
| --- | --- | ---: | ---: | ---: |
| `fake_quant_weight` 4096x4096 FP32, learn, FP16 replay, forward | CPU | 716.0 MiB | **264.2 MiB** | -63.1% |
| same, forward | RTX 4090 | 713.5 MiB | **211.4 MiB** | -70.4% |
| `fake_quant_weight` 4096x4096 FP32, forward + backward | CPU | 816.7 MiB | **542.0 MiB** | -33.6% |
| same, forward + backward | RTX 4090 | 778.5 MiB | **438.2 MiB** | -43.7% |
| `OmniQuantBlockTrainer` LWC, 2048/4096, seq 64 | CPU | 869.6 MiB | **571.2 MiB** | -34.3% |
| same, LWC | RTX 4090 | 811.4 MiB | **547.3 MiB** | -32.5% |
| same, LWC + LET | CPU | 981.8 MiB | **699.7 MiB** | -28.7% |
| same, LWC + LET | RTX 4090 | 943.5 MiB | **676.4 MiB** | -28.3% |
| trainer LWC, seq 512 | RTX 4090 | 859.6 MiB | **596.3 MiB** | -30.6% |
| trainer LWC + LET, seq 512 | RTX 4090 | 998.7 MiB | **732.4 MiB** | -26.7% |
| `_clone_block` 2048/4096 FP16 block | CPU | 240.5 MiB | **152.4 MiB** | -36.6% |
| same, FP16 block | RTX 4090 | 208.0 MiB | **160.0 MiB** | -23.1% |
| `fold_let_scales` FP16 2048/4096 block | CPU | 103.5 MiB | **78.2 MiB** | -24.5% |

| Case | Device | Latency before | Latency after | Change |
| --- | --- | ---: | ---: | ---: |
| `fake_quant_weight` 4096x4096 forward, wall median | CPU | 207.5 ms | **140.9 ms** | -32.1% |
| same, GPU kernel total | RTX 4090 | 1.375 ms | **0.917 ms** | -33.3% |
| `fake_quant_weight` 4096x4096 forward + backward, wall median | CPU | 646.0 ms | **583.3 ms** | -9.7% |
| same, wall median | RTX 4090 | 5.53 ms | 9.67 ms | +74.9% |
| same, GPU kernel total | RTX 4090 | 4.75 ms | **5.02 ms** | +5.7% |
| `OmniQuantBlockTrainer` LWC, seq 64, first call | CPU | 1524.7 ms | 1946.2 ms | +27.6% |
| same, LWC + LET, seq 64, first call | CPU | 1746.7 ms | 2156.0 ms | +23.4% |
| trainer LWC, seq 512, GPU kernel total | RTX 4090 | 15.77 ms | **17.72 ms** | +12.4% |
| trainer LWC + LET, seq 512, GPU kernel total | RTX 4090 | 19.06 ms | **21.01 ms** | +10.2% |
| `_clone_block` 2048/4096 FP16 block, wall median | CPU | 34.48 ms | **17.64 ms** | -48.8% |
| `_clone_block` 2048/4096 FP16 block, wall median | RTX 4090 | 0.81 ms | **0.76 ms** | -6.2% |
| `fold_let_scales` FP16 block, wall | CPU | 74.25 ms | **57.72 ms** | -22.3% |

The bounded path trades tile recomputation for peak scratch: CPU forward and
backward are faster or close, while the per-tile Python/autograd dispatch adds
host time to small CUDA calls.  On the shared GPU, trainer wall medians ranged
from 22.5-190.4 ms before and 30.8-127.7 ms after depending on co-tenant load,
so the stable GPU kernel totals above are used for the latency comparison.
All forward outputs and float32 gradients matched the full-plane formulation
bitwise on CPU and CUDA; FP64 CUDA gradients differed by at most 2.2e-16
(one ULP) because `index_select` backward reduction order depends on tensor
shape.

The regression is [tests/test_omniquant_memory.py](../tests/test_omniquant_memory.py).
On unmodified base commit `d1efccf77`, four peak assertions fail: CPU fake
quant forward 692.5 MiB against 380 MiB, CUDA fake quant forward 713.5 MiB
against 360 MiB, CUDA trainer 210.9 MiB against 190 MiB, and CUDA block clone
208.0 MiB against 185 MiB.  The other 26 nodes pass, covering tile-vs-full
parity across devices, dtypes, learn and replay branches, partial groups,
gradients, trainer parameter parity, in-place LET fold parity, clone privacy
and FP64 oracle checks.  After the change all 30 nodes pass.

## OmniQuant LET fold scratch

`_OmniLinear._weight_bias` in
[omniquant.py](../gptqmodel/quantization/omniquant.py#L585) prepares the weight
that `fake_quant_weight` quantizes on every block-training forward.  The old
path delegated to `fold_linear_parameters`, which first cast the owned float32
weight and then unconditionally called `.clone()` before applying LET scales
in place.  That allocated a full `[out, in]` float32 plane even when neither
LET scale existed, and with LET scales the in-place `div_`/`mul_` kept both the
pre-fold clone and the intermediate plane in autograd while the checkpointed
fake-quant tile kept the folded plane.  Every projection therefore retained
one or more extra full-size planes for the whole backward pass.

The no-LET path now returns the owned `self.weight` and `self.bias` buffers
directly.  The scaled path folds out of place: `weight / output_scale[:, None]`
and `weight * input_scale[None, :]` save the already-resident base buffer and
the one-dimensional scale vectors instead of a cloned full plane.  The bias is
scaled out of place only when an output scale exists.  The fake-quant tile
policy and the packed GPTQ checkpoint are unchanged.

```mermaid
flowchart LR
    subgraph OLD["Before: fold helper clones and saves full planes"]
        W0["_OmniLinear.weight"] --> F0["fold_linear_parameters<br/>clone full out x in plane"]
        F0 --> D0{"LET scales?"}
        D0 -- none --> Q0["fake_quant_weight on clone"]
        D0 -- input --> M0["in-place mul saves pre-mul clone"]
        D0 -- output and input --> P0["in-place div saves clone<br/>in-place mul saves intermediate"]
        M0 --> Q1["checkpoint saves folded plane"]
        P0 --> Q1
    end
    style F0 fill:#ffccc7,stroke:#cf1322
    style M0 fill:#ffccc7,stroke:#cf1322
    style P0 fill:#ffccc7,stroke:#cf1322
```

```mermaid
flowchart LR
    subgraph NEW["After: reuse the owned buffer and out-of-place 1-D scales"]
        W1["_OmniLinear.weight"] --> D1{"LET scales?"}
        D1 -- none --> Q2["fake_quant_weight on owned weight<br/>no full clone"]
        D1 -- input --> S1["weight * input_scale<br/>saves base weight + 1-D scale"]
        D1 -- output and input --> S2["weight / output_scale then * input_scale<br/>saves base weight and 1-D scales"]
        S1 --> Q3["checkpoint saves folded tile input"]
        S2 --> Q3
        Q3 --> V{"non-finite folded tile?"}
        V -- yes --> X["ValueError"]
        V -- no --> R["quantized plane for F.linear"]
    end
    style Q2 fill:#d9f7be,stroke:#237804
    style S1 fill:#d9f7be,stroke:#237804
    style S2 fill:#d9f7be,stroke:#237804
    style X fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
```

| Plane or copy | Before | After | Lifetime |
| --- | --- | --- | --- |
| No-LET fold | Unconditional full `[out, in]` clone per linear per forward | Quantize the owned float32 buffer directly | One forward call |
| Input-only LET fold | Pre-fold full clone plus checkpointed folded plane | Base buffer (already resident), one 1-D scale, plus checkpointed folded plane | Forward and backward of one block step |
| Input and output LET fold | Pre-fold clone, intermediate plane, and folded plane | Base buffer, 1-D scales, intermediate plane, and folded plane | Forward and backward of one block step |
| Bias | Cloned full 1-D bias on every call | Owned bias buffer; divided out of place only with an output scale | One forward call |

The per-linear savings equal one full `[out, in]` float32 plane; for a
Llama-3-8B-shaped block (hidden 4096, MLP 14336) the seven projections retain
800 MiB less at the peak.  Outputs, gradients, and trained parameters remain
bitwise identical on CPU and CUDA because the elementwise arithmetic and
reduction shapes are unchanged.

### Measured impact

Measured on an idle NVIDIA GeForce RTX 4090 (`CUDA_VISIBLE_DEVICES=0`, driver
615.71.10) with Python 3.14.4, torch 2.15.0+cu132 and Triton 3.9.0 on a shared
host (load average 56-64).  The harness is
[scripts/bench_omniquant_scratch.py](../scripts/bench_omniquant_scratch.py); it
loads the base checkout's `omniquant.py` in the same process, alternates the
two arms through `scripts/bench_ab.py`, and reports both the
`TorchDispatchMode` live-storage peak and `torch.cuda.max_memory_allocated`
delta above resident inputs.  The block is hidden 2048, MLP 4096, sequence 32,
one epoch; latency is the median wall time for a full trainer step.

| Case | Peak before | Peak after | Peak change | Latency before | Latency after | Noise |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LWC, 2048/4096, seq 32, live peak | 540.03 MiB | **412.03 MiB** | -128.00 MiB (-23.7%) | 108.2 ms | 104.6 ms | 27.6%, within noise |
| LWC + LET, 2048/4096, seq 32, live peak | 668.59 MiB | **540.59 MiB** | -128.00 MiB (-19.1%) | 118.0 ms | 88.9 ms | 31.9%, 1.33x faster |
| LWC, 2048/4096, seq 32, CUDA allocated peak | 539.78 MiB | **411.78 MiB** | -128.00 MiB | - | - | - |
| LWC + LET, 2048/4096, seq 32, CUDA allocated peak | 668.34 MiB | **540.34 MiB** | -128.00 MiB | - | - | - |
| LWC, 4096/14336, seq 8, CUDA peak | 2765.5 MiB | **1965.5 MiB** | -800.0 MiB (-28.9%) | - | - | - |
| LWC + LET, 4096/14336, seq 8, CUDA peak | 3469.9 MiB | **2669.9 MiB** | -800.0 MiB (-23.1%) | - | - | - |
| LWC, 1024/2048, seq 8, CPU live peak | 158.98 MiB | **126.98 MiB** | -32.00 MiB (-20.1%) | - | - | - |
| LWC + LET, 1024/2048, seq 8, CPU live peak | 191.07 MiB | **159.07 MiB** | -32.00 MiB (-16.7%) | - | - | - |

CPU trainer latency was dominated by shared-host load (noise floor 48-222%)
and stayed within noise.  The regression is
[tests/test_omniquant_memory.py](../tests/test_omniquant_memory.py): on the
unmodified base, `test_let_fold_saves_no_cloned_full_plane` (all six device and
mode cases), `test_no_let_linear_quantizes_owned_weight` (both devices), and
both `test_trainer_large_block_peak_bounded_cuda` cases fail; after the change
all 14 new nodes pass, and the full-plane oracle cases match outputs and every
gradient bitwise.

## AWQ packing, affine rounding and repack scratch

The AWQ checkpoint packers and standalone affine quantizer keep only the
packed checkpoint tensors and bounded scratch. The previous implementations
materialized full-width code planes while selecting packed fields, narrowing
bit streams, rounding affine codes, repairing overflowing groups and
repacking ExLlama layouts.

| Helper | Previous full-width scratch | Current bounded scratch |
| --- | --- | --- |
| `_pack_contiguous` (`gptqmodel_torch/awq.py:27`) | Masked full INT32 code copy, padded full copy and per-word `torch.where` fields | `as_strided` view over 32-code blocks, one masked/shifted INT32 field copy per word, tiny 32-column tail only |
| `pack_awq_columns` (`gptqmodel_torch/awq.py:67`) | Full masked lane and shifted lane planes before OR | One reusable owned INT32 lane buffer copied from the strided input, masked and shifted in place, then ORed into the packed words |
| `pack_exllama` (`gptqmodel/quantization/awq/utils/packing_utils.py:54`) | Full INT64 shifted plane for all eight INT4 lanes, then narrow to INT32 | Lane-by-lane INT32 shift and accumulate; modulo 2^32 matches the narrowed INT64 sum |
| `unpack_reorder_pack` (`gptqmodel/quantization/awq/utils/packing_utils.py:75`) | Full INT64 code plane, `reverse_awq_order` column gather and separate mask | Reverse extraction offsets emit natural column order directly; INT32 codes mask in place before `pack_exllama` |
| `_awq_round_affine_codes` (`gptqmodel_torch/awq_quantize.py:131`) | Full FP32 quotient plane, then clamp and full output cast | Row tiles; FP32 output slices receive the FP64-rounded quotient directly; FP64 sources keep one expression |
| `_awq_bound_affine_codes` (`gptqmodel_torch/awq_quantize.py:118`) | Full-plane multiply, two full `torch.where` planes and clamp | Row tiles update a cloned/owned output in place; dense repair uses `_awq_bound_affine_codes_inplace` to avoid a second code plane |
| `awq_affine_codes` (`gptqmodel_torch/awq.py:119`) | Irregular group maps gather full divisor and zero planes at weight shape | Irregular maps gather metadata per row tile and convert zero points per tile; regular integer groups keep the broadcast path |
| `_awq_round_quotient` (`gptqmodel_torch/awq.py:93`) | Broadcast divisor to full numerator shape before a device move | Slice the matching leading dimension and release each FP64 quotient tile |
| `_unpack_columnwise` (`gptqmodel_torch/awq.py:150`) | Full masked INT64 assignment for non-INT4 widths | Copy into the word slice and mask in place |
| `quantize_awq_weight` (`gptqmodel_torch/awq_quantize.py:173`) | Full `.to(torch.int32)` copy of the codes before `pack_awq` | Pass the float code view to `pack_awq`; packers cast each field or lane |

The diagrams below show the old full-plane flow and the shipped bounded flow.
The repack path also keeps the NPU `pack_exllama` powers branch and all
public function signatures unchanged.

```mermaid
flowchart LR
    subgraph OLD["Before: full-plane AWQ pack and repack"]
        V0["_pack_contiguous values"] --> M0["mask full INT32 code copy"]
        M0 --> P0["pad full copy to 32-code blocks"]
        P0 --> W0["torch.where fields and sum per word"]
        C0["pack_awq_columns codes"] --> L0["mask full lane plane"]
        L0 --> S0["shift full lane plane"]
        S0 --> O0["OR into packed words"]
        E0["pack_exllama INT4 codes"] --> I0["shift full INT64 plane"]
        I0 --> R0["sum lanes and narrow to INT32"]
        U0["unpack_reorder_pack packed"] --> U1["unpack INT64 code plane"]
        U1 --> U2["reverse_awq_order column gather"]
        U2 --> U3["mask and pack_exllama"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: bounded AWQ pack and repack"]
        V1["_pack_contiguous values"] --> A1{"count == 0?"}
        V1 -. "bits outside 2..8" .-> X1["raise ValueError"]
        A1 -- yes --> E1["return empty words"]
        A1 -- no --> B1["as_strided view over 32-code blocks"]
        B1 --> C1["copy one INT32 field per word"]
        C1 --> D1["mask and shift in place; sum into words"]
        D1 --> T1{"remainder columns?"}
        T1 -- yes --> T2["32-column tail only"]
        T1 -- no --> R1["return packed words"]
        T2 --> R1
        C2["pack_awq_columns codes"] --> L2["copy strided lane into reused INT32 buffer"]
        C2 -. "codes dim under 2" .-> X2["raise ValueError"]
        L2 --> S2["mask and shift buffer in place"]
        S2 --> O2["OR into packed words"]
        E2["pack_exllama INT4 codes"] --> I2["lane loop: INT32 shift and add"]
        I2 --> R2["return ExLlama words"]
        U2["unpack_reorder_pack packed"] --> S3["_derive_awq_shifts reverse offsets"]
        S3 --> D3["_unpack_columnwise INT32 natural codes"]
        D3 --> P3["pack_exllama; no column gather"]
    end
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class X1,X2 failure
```

```mermaid
flowchart LR
    subgraph OLD_AFFINE["Before: full-plane affine rounding and metadata"]
        W0["_awq_round_affine_codes weight"] --> Q0["_awq_round_quotient full FP32 plane"]
        Q0 --> A0["add zeros and clamp full plane"]
        A0 --> C0["cast full plane to weight dtype"]
        B0["_awq_bound_affine_codes codes"] --> D0["multiply full plane"]
        D0 --> E0["two full torch.where planes"]
        G0["awq_affine_codes irregular"] --> H0["index_select full divisor"]
        G0 --> I0["index_select full zero points"]
        H0 --> J0["round and clamp full plane"]
        I0 --> J0
    end
```

```mermaid
flowchart LR
    subgraph NEW_AFFINE["After: row-tiled affine rounding and metadata"]
        W1["_awq_round_affine_codes weight"] --> S1{"weight ndim 0 or small?"}
        S1 -- yes --> Q1["_awq_round_quotient single expression"]
        S1 -- no --> R1["row tile loop"]
        R1 --> F1{"FP32 direct path?"}
        F1 -- yes --> D1["FP64 quotient into FP32 result slice"]
        F1 -- no --> T1["_awq_round_quotient tile"]
        D1 --> Z1["add zeros and clamp in place"]
        T1 --> Z1
        Z1 --> O1["copy into FP16/BF16 result slice"]
        B1["_awq_bound_affine_codes codes"] --> B2["clone codes; row tiles"]
        B2 --> B3["_awq_bound_affine_into tile"]
        B4["_awq_bound_affine_codes_inplace codes"] --> B3
        B3 --> B5["decode, add/subtract masks in place, clamp"]
        G1["awq_affine_codes irregular"] --> G2{"weight ndim 2 and rows > tile?"}
        G2 -- no --> G3["single expression fallback"]
        G2 -- yes --> G4["row tile: gather divisor and zeros"]
        G4 --> G5["round, add zeros, clamp, copy to output"]
    end
    classDef fallback fill:#fff4ce,stroke:#986800,color:#111
    class Q1,G3 fallback
```

The regression tests live in
[tests/test_awq_pack_rounding_scratch.py](../tests/test_awq_pack_rounding_scratch.py)
and the benchmark lives in
[scripts/bench_awq_utils_memory.py](../scripts/bench_awq_utils_memory.py).
Every packed, rounded, repaired and gathered value is compared with an
independent scalar bit-stream or full-plane oracle on CPU and CUDA. On the
unmodified base commit `ea1f5c1cc`, the eight memory-bound assertions fail
(full-width INT32/INT64/FP32 code planes exceed the bounds) while the 160
oracle and parity cases pass; with this change all 168 cases pass and the
CUDA-gated test skips when no GPU is present.

Measured on 2026-12-29 on a shared host with concurrent agents. CUDA used
`CUDA_VISIBLE_DEVICES=3`, one idle RTX 4090 (SM89), torch `2.15.0+cu132`; the
load average was about 90-100 during the final pair of runs. CPU used
`--threads 8` with the same shared host load; latency is noisy while other
agents run, while peak bytes are deterministic. The commands were:

```bash
PYTHONPATH=. /root/venv/bin/python scripts/bench_awq_utils_memory.py \
    --device cpu --size 4096 --threads 8 --iters 5
CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. /root/venv/bin/python \
    scripts/bench_awq_utils_memory.py --device cuda:0 --size 4096 --iters 7
```

CUDA 4096x4096 FP16 weights and INT32 code fixtures (peak delta in MiB,
median latency in ms):

| Operation | Peak before | Peak after | Latency before | Latency after |
| --- | ---: | ---: | ---: | ---: |
| `quantize_awq_weight` 4-bit, group 128 | 121.00 | 49.00 | 1.262 | 0.987 |
| `quantize_awq_weight` 8-bit, group 128 | 209.00 | 57.00 | 1.862 | 1.497 |
| `pack_awq_columns` 4-bit | 24.00 | 16.00 | 0.793 | 0.686 |
| `_pack_contiguous` 8-bit INT32 | 112.00 | 24.00 | 0.951 | 0.556 |
| `_pack_contiguous` 8-bit INT64 | 128.00 | 24.00 | 1.165 | 0.685 |
| `unpack_reorder_pack` 4-bit | 273.00 | 80.50 | 1.562 | 0.413 |
| `pack_exllama` 4-bit | 144.00 | 16.00 | 0.423 | 0.241 |
| `_awq_round_affine_codes` FP16 | 96.00 | 48.00 | 0.481 | 0.306 |
| `_awq_bound_affine_codes` FP16 | 144.00 | 44.00 | 0.530 | 0.278 |
| `awq_affine_codes` regular group | 64.50 | 64.50 | 0.443 | 0.444 |
| `awq_affine_codes` irregular group | 128.50 | 74.03 | 0.850 | 0.692 |
| `_awq_round_quotient` FP32 | 32.01 | 24.01 | 0.160 | 0.170 |

CPU 4096x4096 FP16 fixtures (peak delta in MiB, median latency in ms):

| Operation | Peak before | Peak after | Latency before | Latency after |
| --- | ---: | ---: | ---: | ---: |
| `quantize_awq_weight` 4-bit, group 128 | 121.00 | 49.00 | 72.573 | 30.144 |
| `quantize_awq_weight` 8-bit, group 128 | 209.00 | 57.00 | 81.705 | 32.014 |
| `pack_awq_columns` 4-bit | 24.00 | 16.00 | 2.941 | 2.314 |
| `_pack_contiguous` 8-bit INT32 | 112.00 | 24.00 | 34.756 | 8.044 |
| `_pack_contiguous` 8-bit INT64 | 128.00 | 24.00 | 46.778 | 9.717 |
| `unpack_reorder_pack` 4-bit | 273.00 | 80.50 | 99.876 | 13.859 |
| `pack_exllama` 4-bit | 144.00 | 16.00 | 49.176 | 0.871 |
| `_awq_round_affine_codes` FP16 | 96.00 | 48.00 | 20.305 | 7.261 |
| `_awq_bound_affine_codes` FP16 | 128.00 | 44.00 | 66.793 | 13.823 |
| `awq_affine_codes` regular group | 64.50 | 64.50 | 35.746 | 13.003 |
| `awq_affine_codes` irregular group | 128.50 | 74.03 | 144.401 | 72.942 |
| `_awq_round_quotient` FP32 | 32.01 | 24.01 | 8.432 | 0.513 |

The CPU latency column was sampled while other agents loaded the shared host;
the bounds and bitwise parity are stable. The largest reductions come from
removing full-width INT32/INT64 code planes from packing and repacking, and
from row-tiling affine rounding and irregular group metadata. The regular
group path is intentionally unchanged (its equal peak and differing latency
are shared-host variance), and the NPU `pack_exllama` powers path is retained.

Contracts:

- Every public AWQ helper keeps its existing signature and returns the same
  bit pattern as the previous implementation on CPU and CUDA.
- `_pack_contiguous` reads full 32-code blocks through a stride view and only
  allocates one word-sized field copy per packed word plus a 32-column tail
  when the last block is partial; an empty width returns an empty packed
  tensor.
- `pack_awq_columns` copies each strided lane into one reusable owned INT32
  buffer before masking and shifting, so it never mutates caller codes and
  never keeps a second full lane plane.
- `pack_exllama` INT4 lanes and `unpack_reorder_pack` decode codes as INT32;
  their modulo-2^32 sums and natural column order match the previous INT64
  path. Non-INT4 widths continue through `_pack_contiguous`.
- `_awq_round_affine_codes`, `_awq_bound_affine_codes` and `_awq_bound_affine_codes_inplace`
  bound row scratch by `_AWQ_AFFINE_TILE_ELEMENTS` / `_AWQ_CODE_TILE_ELEMENTS`
  (1M and 4M elements), write into an owned result, and leave inputs
  unchanged except for the explicit in-place helper used on freshly owned
  repair codes.
- `awq_affine_codes` keeps the regular integer-group broadcast path and tiles
  only irregular 2-D group maps; scalar, small and non-2-D shapes retain the
  single-expression path.
- No scratch is cached between calls; only the existing device-local
  `_AWQ_SHIFTS_CACHE` extraction table is retained.

The regressions are in
[tests/test_awq_pack_rounding_scratch.py](../tests/test_awq_pack_rounding_scratch.py).
The benchmark is
[scripts/bench_awq_utils_memory.py](../scripts/bench_awq_utils_memory.py).

## AWQ quantization uint8 code plane

`quantize_awq_weight` rounds every group into integer codes in `[0, 2^bits - 1]`
and immediately packs them into `qweight` and `qzeros`. The previous packer
kept the full code plane in the source weight dtype even though the codes fit
in `uint8`: a 4096x4096 FP16 weight materialized a 32 MiB FP16 code plane
beside the 16 MiB FP32 rounding tile, while the packed output itself is only
8 MiB. The standalone path now asks `_quantize_affine_groups` for
`codes_dtype=torch.uint8`, so the code plane is half the FP16 size (a quarter
of FP32) and the packers still cast each field or lane to INT32 exactly as
before.

The boundary-repair helper `_awq_bound_affine_into` decodes a code against its
zero point and scale to detect an overflowing endpoint. It previously cast
that decoded value back to the code dtype before comparing with `±inf`, which
is wrong for `uint8` codes because the value is outside the code grid. The
decoded value now stays in the scale/zero dtype for `uint8` codes; all other
code dtypes keep the existing cast.

```mermaid
flowchart LR
    subgraph OLD["Before: full float code plane"]
        W0["weight [out, in] FP16"] --> F0["_awq_affine_qparams: scales, zeros"]
        W0 --> R0["_awq_round_affine_codes<br/>row tile FP32 16 MiB"]
        R0 --> C0["codes [out*groups, group]<br/>FP16 32 MiB"]
        F0 --> C0
        C0 --> P0["pack_awq: qweight 8 MiB<br/>plus INT32 lane buffer 8 MiB"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: compact uint8 code plane"]
        W1["weight [out, in] FP16"] --> F1["_awq_affine_qparams: scales, zeros"]
        W1 --> R1["_awq_round_affine_codes<br/>row tile FP32 16 MiB"]
        R1 --> C1["codes [out*groups, group]<br/>uint8 16 MiB"]
        F1 --> C1
        C1 --> P1["pack_awq: qweight 8 MiB<br/>plus INT32 lane buffer 8 MiB"]
        P1 --> Q1["qweight, qzeros, scales"]
    end
```

| Path | Before | After |
| --- | --- | --- |
| Full code plane for 4096x4096 FP16 | `weight.dtype` FP16: 32 MiB | `uint8`: 16 MiB |
| Full code plane for 4096x4096 FP32 | FP32: 64 MiB | `uint8`: 16 MiB |
| Rounding scratch | One FP32 tile (16 MiB at the 4M-element budget) | Same FP32 tile |
| `quantize_awq_weight` peak, 4096x4096 FP16 4-bit | 49 MiB | 33 MiB |
| `quantize_awq_weight` peak, 4096x4096 FP16 8-bit | 57 MiB | 41 MiB |
| Packed checkpoint bytes | unchanged | unchanged (bitwise identical) |
| `_awq_bound_affine_into` on `uint8` codes | decoded cast to `uint8`, overflow mask lost | decoded compared in scale/zero dtype |

Measured on 2026-12-31 on a shared host with one idle RTX 4090
(`CUDA_VISIBLE_DEVICES=1`), torch `2.15.0+cu132`, load average about 78.
CUDA peak is the synchronized `torch.cuda.max_memory_allocated` delta; CPU
peak is live storage from the `TorchDispatchMode` probe. Latency uses the
alternating A/B protocol in `scripts/bench_ab.py`; the CUDA noise floor was
3.0% and the CPU noise floor was 3.0-4.3%. Commands:

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. /root/venv/bin/python \
  scripts/bench_awq_quantize_code_plane.py --device cuda:0 --size 4096 --rounds 6 --iters 10
PYTHONPATH=. /root/venv/bin/python \
  scripts/bench_awq_quantize_code_plane.py --device cpu --size 4096 --rounds 6 --iters 5 --threads 8 --skip-infer
```

| Device | Operation | Peak before | Peak after | Latency before | Latency after |
| --- | --- | ---: | ---: | ---: | ---: |
| RTX 4090 | `quantize_awq_weight`, 4-bit, 4096x4096 FP16 | 49.00 MiB | 33.00 MiB | 876.1 us | 884.0 us |
| RTX 4090 | `quantize_awq_weight`, 8-bit, 4096x4096 FP16 | 57.00 MiB | 41.00 MiB | 1355.5 us | 1367.5 us |
| CPU, 8 threads | `quantize_awq_weight`, 4-bit, 4096x4096 FP16 | 49.00 MiB | 33.00 MiB | 34227.4 us | 28247.0 us |
| CPU, 8 threads | `quantize_awq_weight`, 8-bit, 4096x4096 FP16 | 57.00 MiB | 41.00 MiB | 37420.5 us | 34455.4 us |

The CUDA latency differences are inside the 3.0% noise floor. CPU latency
improves because the packed code plane is half the previous write/read
volume. The inference path is unchanged: on the same RTX 4090,
`AwqTorchLinear` 4096x4096 forward measured 0.350 -> 0.351 ms at `M=1` decode,
0.412 -> 0.410 ms at `M=512` prefill and 0.713 -> 0.715 ms at `M=2048` prefill
on the base and candidate trees (forward outputs are untouched; differences
are within the 3.0% noise floor).

Contracts:

- `quantize_awq_weight` keeps `qweight`, `qzeros` and `scales` bitwise equal
  to the previous FP16/BF16/FP32 code-plane path for every bit width and
  overflow-repair fixture; the independent scalar oracle covers bits
  2,3,4,5,8 and CUDA bitwise parity covers bits 2-8, FP16/BF16/FP32 weights
  and the overflow-repair fixtures.
- `_awq_round_affine_codes(..., result_dtype=...)` defaults to the source
  weight dtype, so `_awq_round_affine_codes` and `_quantize_affine_groups`
  keep their existing dtype and results for looper and GPTQ callers.
- `_quantize_affine_groups` accepts `codes_dtype=torch.uint8` only for the
  standalone packer; repair still uses the same monotone endpoint rules, and
  the repair path decodes `uint8` codes in the scale/zero dtype.
- No dense code plane, packed word plane or dequantized weight is retained
  after the call, and no inference module or checkpoint layout changes.

Regression tests are in
[tests/test_awq_pack_rounding_scratch.py](../tests/test_awq_pack_rounding_scratch.py)
and the benchmark is
[scripts/bench_awq_quantize_code_plane.py](../scripts/bench_awq_quantize_code_plane.py).

## AWQ search replay and statistics scratch

AWQ scale search previously had three transient scratch paths whose size
followed the captured or replayed chunk instead of a fixed tile:

- `activation_mean` built a full chunk-wide `|x|` plane on CUDA. For a 32,768 ×
  4,096 FP16 capture that plane was 256 MiB; FP32 doubled it.
- `weight_mean` only tiled same-device FP16/BF16 CUDA groups. FP32 weights, and
  CPU groups, still copied the complete normalized weight before reducing it.
- `replay_mse` widened the complete replay chunk to FP64 for BF16 and FP32
  (or FP32 for FP16). A 1 GiB replay budget could therefore create a 4 GiB
  scoring plane.

The bounded flow uses a CUDA L1 vector norm for activation statistics, tiles
`weight_mean` for FP16/BF16/FP32 on CPU and CUDA, and scores each replay chunk
in one-million-element tiles. The CUDA L1 norm is bitwise equal to the old
`abs().sum(dim=0)` result; CPU keeps the old activation reduction because its
L1 norm uses a different summation. The FP64 overflow retry for extreme BF16 or
FP32 activation sums also uses one-million-element tiles.

```mermaid
flowchart LR
    subgraph OLD["Before: chunk-wide AWQ search scratch"]
        X0["captured x chunk"] --> A0["abs(x): full chunk plane"]
        A0 --> S0["sum FP32 over rows"]
        W0["FP32 weight"] --> WN0["copy full normalized matrix"]
        WN0 --> WS0["sum dim 0 in FP32"]
        R0["reference + replay chunk"] --> D0["widen full chunk to FP64"]
        D0 --> L0["subtract, square, sum"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: bounded AWQ search scratch"]
        X1["captured x chunk"] --> V1["CUDA L1 vector norm<br/>bounded reduction workspace"]
        X1 --> F1["FP32 sum overflow?"]
        F1 -- yes --> T1["1M-element FP64 row tiles"]
        T1 --> F1S["FP64 channel sum"]
        V1 --> F1S
        W1["large FP32 or FP16/BF16 weight"] --> WT1["2M-element row tile"]
        WT1 --> WF1["normalize FP32; sum FP64"]
        WF1 --> WN1{"more rows?"}
        WN1 -- yes --> WT1
        WN1 -- no --> WRES["divide and cast"]
        R1["reference + replay chunk"] --> RT1["1M-element tile"]
        RT1 --> RD1["widen FP64 or FP32; subtract, square, sum"]
        RD1 --> RA1["accumulate FP64 scalar"]
        RA1 --> RN1{"more tiles?"}
        RN1 -- yes --> RT1
        RN1 -- no --> RRES["divide by max elements, floor"]
    end
```

| Operation | Before | After |
| --- | --- | --- |
| `activation_mean` on CUDA | Materializes the full chunk `abs(x)` (up to the chunk budget) | `torch.linalg.vector_norm(ord=1)` with a bounded workspace; FP64 retry tiles at 1M elements |
| `activation_mean` on CPU | Chunk-wide `abs(x)` | Unchanged exact reduction |
| `weight_mean` FP32 on CUDA | Copies and normalizes the complete matrix | 2M-element row tiles, FP64 channel accumulation |
| `weight_mean` FP16/BF16 on CPU | Full-matrix FP32 copy | 2M-element row tiles, FP64 channel accumulation |
| `replay_mse` | Widens the complete replay chunk (up to 4x its bytes) | 1M-element tiles; FP64 scalar accumulator across tiles |
| Search selection | Full-chunk reduction | Same candidates, first-minimum tie rule, and FP64 oracle tolerance |

Measured on 2026-12-30 on a shared host with an idle RTX 4090 (SM89),
`torch 2.15.0+cu132`, load average 13-29, CPU thread count 8. Commands were run
on the base and candidate trees:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
  scripts/bench_awq_search_memory.py --device cuda:0 --warmup 1 --iters 3
PYTHONPATH=. /root/venv/bin/python \
  scripts/bench_awq_search_memory.py --device cpu --warmup 1 --iters 3 --threads 8
```

CUDA, columns=4096, capture rows=32768, weight rows=16384, replay rows=43690
(peak delta in MiB, median latency in ms):

| Operation | Peak before | Peak after | Latency before | Latency after |
| --- | ---: | ---: | ---: | ---: |
| `activation_mean` FP16 | 352.03 | 96.03 | 0.874 | 0.306 |
| `activation_mean` FP32 | 608.03 | 96.03 | 1.744 | 0.599 |
| `weight_mean` FP32 | 352.03 | 24.06 | 2.304 | 2.043 |
| `weight_mean` FP16 (control) | 24.06 | 24.06 | 1.949 | 1.949 |
| `replay_mse` FP16 | 682.66 | 8.00 | 5.309 | 4.346 |
| `replay_mse` BF16 | 1366.01 | 16.00 | 9.934 | 5.588 |
| `replay_mse` FP32 | 1366.01 | 16.00 | 11.263 | 5.599 |

CPU, columns=1024, capture rows=32768, weight rows=16384, replay rows=4096
(peak delta in MiB, median latency in ms):

| Operation | Peak before | Peak after | Latency before | Latency after |
| --- | ---: | ---: | ---: | ---: |
| `activation_mean` FP16 | 64.01 | 64.01 | 35.503 | 39.163 |
| `activation_mean` FP32 | 128.01 | 128.01 | 23.356 | 25.816 |
| `weight_mean` FP32 | 64.50 | 8.07 | 12.601 | 7.412 |
| `weight_mean` FP16 | 64.50 | 8.07 | 12.377 | 6.608 |
| `replay_mse` FP16 | 16.00 | 8.00 | 6.798 | 0.323 |
| `replay_mse` BF16 | 32.00 | 16.00 | 11.921 | 0.461 |
| `replay_mse` FP32 | 32.00 | 16.00 | 12.383 | 0.465 |

The `weight_mean` FP16 CUDA control is unchanged because it was already tiled
at the same 2M-element budget. CPU activation statistics intentionally retain
the previous reduction; the slight latency differences are shared-host noise.

Contracts:

- `activation_mean` keeps its output dtype, device and chunk-boundary
  semantics. CUDA L1 norm matches the old FP32 reduction bitwise on the tested
  FP16/BF16/FP32, non-contiguous and extreme-value fixtures.
- `weight_mean` tiles FP16, BF16 and FP32 weights on CPU and CUDA at
  `_AWQ_WEIGHT_STAT_TILE_ELEMENTS` (2M elements), accumulates channel sums in
  FP64, and casts the completed mean back to the first member's dtype.
- `replay_mse` tiles contiguous replay chunks at
  `_AWQ_REPLAY_TILE_ELEMENTS` (1M elements); non-contiguous inputs are tiled by
  leading rows when one row fits. FP16 scores use FP32 subtraction/squaring and
  an FP64 scalar accumulator; BF16 and FP32 use FP64 operands. MPS retains its
  host-accumulated FP32 path.
- No scratch is cached between calls and no persistent dequantized or dense
  weight copy is introduced.

The regression tests are in
[tests/test_awq_search_scratch.py](../tests/test_awq_search_scratch.py) and the
benchmark is
[scripts/bench_awq_search_memory.py](../scripts/bench_awq_search_memory.py).

## EXL3 held-out scoring scratch

`BestOf` scores each candidate with `held_out_error(weight, quantized,
hessian)` in FP64. The previous implementation cast the whole held-out Hessian
to FP64 and materialized a whole FP64 weight difference, then split the output
columns into 1024-column blocks. For a square 4096 projection that held a
128 MiB FP64 Hessian, a 128 MiB FP64 difference, a 64 MiB FP32 difference and
two 32 MiB product planes at once; an 8192 projection held 1.25 GiB. The scorer
now keeps the single-pass path only when both full FP64 operands fit a 64 MiB
tile. Larger layers stream one bounded Hessian tile and one bounded column
tile at a time, releasing both before the next tile. The smaller operand is
converted once: Hessian row tiles when `rows <= columns`, output-column tiles
otherwise. The fitted Hessian passed to `solve(candidate, total - held_out)`
remains one full-size FP32 plane because the solve callback consumes it.
[Implementation](../gptqmodel/quantization/exl3_solver.py#L235)

### Old and new tensor lifecycle

```mermaid
flowchart TD
    A["choose_exl3_solver"] --> B["fitted = total - held_out<br/>full FP32 Hessian per candidate"]
    B --> C["solve(candidate, fitted)"]
    C --> D["held_out_error(weight, quantized, held_out)"]
    D --> E["held_out.to(float64)<br/>full N x N FP64 copy"]
    D --> F["(weight - quantized).to(float64)<br/>full N x M FP64 copy and FP32 difference"]
    E --> G["hessian @ 1024-column block"]
    F --> G
    G --> H["total += ((product * block).sum())"]
    E -. "OOM on wide layers" .-> X["RuntimeError"]
    F -. "OOM on wide layers" .-> X
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class X failure
```

```mermaid
flowchart TD
    A["choose_exl3_solver"] --> B["fitted = total - held_out<br/>full FP32 Hessian per candidate"]
    B --> C["solve(candidate, fitted)"]
    C --> D["held_out_error(weight, quantized, held_out)"]
    D --> E{"Both FP64 operands fit 64 MiB?"}
    E -- Yes --> F["Single-pass full-plane FP64 scoring"]
    E -- No --> G["row_tile and col_tile bounded to 64 MiB"]
    G --> H{"rows at most columns?"}
    H -- Yes --> I["Convert one Hessian row tile"]
    H -- No --> J["Convert one column tile of the difference"]
    I --> K["Score and release each paired tile"]
    J --> K
    F --> L["Return FP64 held-out error"]
    K --> L
    D -. "shape mismatch" .-> X["ValueError"]
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class X failure
```

| Scratch | Previous lifetime | Current lifetime |
| --- | --- | --- |
| FP64 Hessian | Full `N x N` copy held through every column block | One bounded Hessian tile (at most 64 MiB), released before the next tile |
| FP64 weight difference | Full `N x M` copy held through scoring | One bounded column tile (at most 64 MiB), released with its product |
| FP32 difference and FP64 product | Full output-sized planes; the product had a second out-of-place plane | One tile each; the product is multiplied in place and released with the difference |
| Fitted Hessian in `choose_exl3_solver` | One full FP32 `total - held_out` per candidate | Unchanged: the `solve` callback consumes one full plane |

### Measurement

Peak is the additional memory above the caller's pre-allocated inputs: CPU
uses `torch.profiler` memory events and CUDA uses
`torch.cuda.max_memory_allocated()` minus the pre-call allocation. Latency is
the median of five interleaved base/new repeats after two warmups. CPU runs
use eight Torch threads on the shared host; the load average was 34-58 during
the measured run on an AMD Eng Sample 100-000001458-01 (640 logical CPUs,
754 GiB RAM), so CPU latencies include contention. CUDA runs use GPU 0
(`CUDA_VISIBLE_DEVICES=0`), an NVIDIA GeForce RTX 4090 (SM89) with driver
615.71.10; another agent held up to 8.7 GiB on that GPU near the end of the
run. Peaks are allocation-stable. Environment: Python 3.14.4, torch
2.15.0+cu132, Triton 3.9.0.

| Case | CPU peak before -> after | CPU median before -> after | CUDA peak before -> after | CUDA median before -> after |
| --- | --- | --- | --- | --- |
| `held_out_error`, 4096x4096 FP32 | 320.00 -> 112.00 MiB | 493.72 -> 489.09 ms | 320.00 -> 120.12 MiB | 113.26 -> 113.84 ms |
| `held_out_error`, 4096x14336 FP32 | 800.00 -> 112.00 MiB | 1666.86 -> 1725.55 ms | 800.00 -> 120.12 MiB | 402.47 -> 398.04 ms |
| `held_out_error`, 8192x1024 FP32 | 704.00 -> 136.00 MiB | 527.06 -> 591.85 ms | 704.00 -> 144.12 MiB | 113.14 -> 112.90 ms |

On CUDA, `held_out_error` for 8192x8192 FP32 drops from 1280.00 to 160.00 MiB
with medians 1008.13 -> 926.12 ms in this run (900 -> 908 ms in an earlier
idle run). Small layers stay on the single-pass path: 1024x1024 is unchanged
at 32.12 MiB CUDA, and 2048x2048 is unchanged at 96.00 MiB. The peak limit for
the new regression is 192 MiB, which still catches the base 320 MiB, 704 MiB
and 800 MiB cases. CPU and CUDA latencies are shared-host noisy; the peaks are
allocation-stable.

The regression lives in
[tests/test_exl3_solver_memory.py](../tests/test_exl3_solver_memory.py). On the
unmodified base commit `6e974c1bb`, eight peak-bound cases fail at 320 MiB
(4096x4096), 800 MiB (4096x14336) and 704 MiB (8192x1024) CPU and CUDA, and
`choose_exl3_solver` at 320 MiB, all above the 192 MiB limit; the 19 parity,
boundary, empty-shape and winner controls pass; the shape-validation case fails
with `RuntimeError` instead of `ValueError`. After the change all 28 cases pass,
including FP32/FP16/BF16 full-plane parity within `rel=1e-12` and the exact
64 MiB tile boundary.

Scratch contract:

- Each FP64 scoring tile is bounded to `_HELD_OUT_TILE_ELEMENTS = 1 << 23`
  elements (64 MiB) with output-column width capped at `_HELD_OUT_MAX_COLUMNS
  = 1024`. The fast path runs only when both full FP64 operands fit that
  budget, so small layers keep the previous arithmetic and allocations.
- Tiled scoring converts the smaller operand once and streams the larger one
  in bounded tiles, deleting each tile before the next allocation. The
  product is multiplied in place, so no second product plane is allocated.
- Accumulation stays in FP64. The tiled result differs from the full-plane
  reference only at FP64 rounding (measured relative difference at most
  `4.7e-16`), and the selected `BestOf` candidate is unchanged.
- Shape mismatches raise `ValueError` before any tile is allocated; empty
  dimensions return `0.0`.
- `choose_exl3_solver` still materializes one full FP32 fitted Hessian per
  candidate for the `solve` callback; only the held-out scoring scratch is
  bounded here.

## Residual quantizer encode and solver scratch

This section covers the quantization-time helpers behind MDBF, MACaQ and
A-SINQ.  It does not change inference kernels or public entry points.

The MDBF encoder previously ran `torch.linalg.qr` and a rectangular
`torch.linalg.svd` inside randomized subspace iteration.  On this CUDA 13 /
cuSOLVER build the rectangular SVD reserves a large fixed workspace: encoding
a `1024x2048` FP32 weight (8 MiB) peaked at 271.98 MiB on the base commit.  The
encoder now orthonormalizes with Cholesky triangular solves (Householder QR
remains the fallback for rank-deficient matrices), obtains the small singular
subspace from the smaller Gram matrix with `eigh`, applies packed or boolean
sign masks in bounded row chunks, packs sign bits in 1M-bit tiles, and reuses
one ADMM input plane instead of materializing three.  Only the factor output
planes remain full-size; no encoder scratch survives the call.

```mermaid
flowchart LR
    subgraph OLD["Before: full QR, rectangular SVD and sign planes"]
        W0["weight [N,K]"] --> R0["residual FP32 copy"]
        R0 --> Q0["torch.linalg.qr x4"]
        Q0 --> S0["rectangular torch.linalg.svd"]
        S0 --> D0["decode_factor full sign mask and FP32 sign plane"]
        D0 --> P0["_pack_signs full uint8 bit plane"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: Cholesky basis, Gram eigh and bounded sign tiles"]
        W1["weight [N,K]"] --> R1["residual FP32 copy"]
        R1 --> Q1["_orthonormal_basis: Cholesky solve, QR fallback"]
        Q1 --> S1["_gram_svd: eigh on smaller Gram matrix"]
        S1 --> D1["_apply_packed_signs / _apply_negative_mask row chunks"]
        D1 --> P1["_pack_signs 1M-bit tiles"]
    end
```

MACaQ's exponent screen, greedy flip sweep and FP64 reconstruction metric
previously materialized full `[out, in]` FP32 candidate, dequantized and
residual planes for each of the three offsets, a full-weight sweep plane for
each greedy move, and full FP64 weight, delta and product planes for the
metric.  The screen now walks bounded row tiles and derives the winning
`scale_element` once from the winning exponent instead of carrying one full
scale plane per candidate.  The flip sweep processes independent output-row
tiles; each tile computes its own Hessian products and sweep planes, and the
full-matrix sweep is no longer retained.  The reconstruction metric accumulates
FP64 error and reference energies in bounded row chunks.  The pre-scaled
weight is released before the Hessian rotation and the pre-scaled Hessian is
released before the rotation result is copied.

```mermaid
flowchart LR
    subgraph OLD2["Before: full-weight MACaQ planes"]
        A0["weight"] --> B0["screen: 3 candidates x full index, scale, residual, delta planes"]
        B0 --> C0["flip: full Hessian products and full delta planes"]
        C0 --> D0["metric: full FP64 weight, delta and product planes"]
    end
```

```mermaid
flowchart LR
    subgraph NEW2["After: row-tiled MACaQ planes"]
        A1["weight"] --> B1["screen row tiles: candidate tile, winning scale once"]
        B1 --> C1["flip row tiles: per-tile Hessian products and delta planes"]
        C1 --> D1["metric row chunks: FP64 error and reference energy"]
    end
```

A-SINQ's proxy step score folded the full weight into a second FP32 plane,
and its AWQ weight-mean helper copied the whole weight into FP32 before
normalizing. Both now process row tiles: the proxy writes the full
per-(row, group) maxima and minima (small metadata) from bounded folded
tiles, preserving the score arithmetic, and the weight mean calls the existing
`weight_mean` tiler over row chunks.  On CPU and MPS the half-precision
weights are tiled too; CUDA FP16/BF16 weights keep `weight_mean`'s own
FP64-accumulating tiler so the accumulation policy is unchanged.

```mermaid
flowchart LR
    subgraph OLD3["Before: full-weight A-SINQ planes"]
        S0["weight"] --> F0["_candidate_step_error_tensor full folded plane"]
        S0 --> W0["_awq_weight_mean full float copy and normalize"]
    end
```

```mermaid
flowchart LR
    subgraph NEW3["After: row-tiled A-SINQ planes"]
        S1["weight"] --> F1["folded row tiles and small group extrema"]
        S1 --> W1["weight_mean over row chunks"]
    end
```

Scratch contract:

- MDBF encode keeps only the returned factor planes; sign application uses at
  most a 16 MiB FP32 sign plane per row chunk, sign packing uses 1M-bit tiles,
  and the ADMM RHS reuses one input plane instead of three.
- MACaQ screen and flip tiles use a 2M-element (8 MiB FP32) row budget; the
  reconstruction metric chunks at 8 MiB of FP64 work; the pre-scaled weight,
  pre-scaled Hessian and intermediate rotated Hessian are released as soon as
  the rotation consumes them.
- A-SINQ proxy folds at most 2M elements per row tile and retains only the
  per-(row, group) maxima and minima; the weight-mean path passes row chunks
  to `weight_mean`, preserving its CUDA FP16/BF16 FP64-accumulation policy.
- No scratch survives the call, no persistent dense copy is introduced, and
  the tile budgets are module constants rather than environment switches.

### Measured impact

Measured with [`scripts/bench_residual_quant_scratch.py`](../scripts/bench_residual_quant_scratch.py)
on a free RTX 4090 (`CUDA_VISIBLE_DEVICES=1`, device `cuda:0`, torch
2.15.0+cu132, Triton 3.9.0) and the same host's CPU with
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`.  The host was shared and its 1-minute
load average was ~490 during the runs, so the single-threaded CPU medians
carry run-to-run noise; the peak deltas repeated.  Peak is
`torch.cuda.max_memory_allocated` delta on CUDA and the Torch dispatch live
storage peak on CPU; latency is the median of 7 CUDA rounds and 3 CPU rounds
after warmup.

| Case (shape) | Device | Peak before | Peak after | Median before | Median after |
| --- | --- | ---: | ---: | ---: | ---: |
| MDBF encode `1024x2048` rank 971 | CUDA | 271.98 MiB | 89.80 MiB | 75.03 ms | 23.78 ms |
| MACaQ exponent screen `1024x4096` | CUDA | 146.63 MiB | 66.06 MiB | 1.67 ms | 2.67 ms |
| MACaQ flip sweep `1024x4096`, 2 iters | CUDA | 252.08 MiB | 126.04 MiB | 4.69 ms | 4.77 ms |
| MACaQ reconstruction metric `1024x4096` | CUDA | 256.00 MiB | 160.13 MiB | 55.31 ms | 55.29 ms |
| A-SINQ proxy `2048x4096` | CUDA | 32.50 MiB | 8.56 MiB | 0.11 ms | 0.26 ms |
| A-SINQ weight mean `2048x4096` | CUDA | 96.03 MiB | 8.08 MiB | 0.11 ms | 0.20 ms |
| MDBF encode `1024x2048` rank 971 | CPU | 96.84 MiB | 89.25 MiB | 1902.29 ms | 1490.64 ms |
| MACaQ exponent screen `1024x4096` | CPU | 132.62 MiB | 57.06 MiB | 436.75 ms | 358.93 ms |
| MACaQ flip sweep `1024x4096`, 2 iters | CPU | 252.08 MiB | 126.04 MiB | 1532.03 ms | 1493.24 ms |
| MACaQ reconstruction metric `1024x4096` | CPU | 256.00 MiB | 160.00 MiB | 1486.22 ms | 1513.48 ms |
| A-SINQ proxy `2048x4096` | CPU | 32.50 MiB | 8.56 MiB | 4.95 ms | 2.76 ms |
| A-SINQ weight mean `2048x4096` | CPU | 32.27 MiB | 8.08 MiB | 9.20 ms | 3.55 ms |

The screen, sweep and A-SINQ tile budgets use 2M elements (8 MiB FP32) per
working plane. The extra launches cost about 0.2 to 1 ms on CUDA for the
smaller helpers, while the screen trades each candidate's full scale plane
for a row-tiled loop and one final winning-scale materialization; the MDBF
encode path is faster because it no longer allocates the cuSOLVER workspace.
The CPU timings above are single-threaded and the shared-host load makes the
median differences noisy; the peak deltas repeated.

The regression suite is
[tests/test_residual_quant_memory_scratch.py](../tests/test_residual_quant_memory_scratch.py).
It pins the tiled output against independent references (including forced
small-tile runs), MDBF decode/pack chunking and peak bounds, the Gram/QR
basis helpers, the MDBF encode peak and determinism, the MACaQ screen, flip
and metric peak bounds, and the A-SINQ proxy and weight-mean peak bounds
(including CPU half-precision weight means). On the unmodified base commit,
16 of the 32 tests fail at the peak assertions (for example CUDA MDBF encode
`272.0 > 110` MiB, flip `252.1 > 140` MiB, decode `208.0 > 140` MiB,
pack `104.0 > 24` MiB, A-SINQ proxy `32.5 > 12` MiB, CPU half-precision weight
mean `32.3 > 12` MiB); the eight helper-parity tests for `_gram_svd` and
`_orthonormal_basis` also fail only because those helpers are new. All 32
pass after the change.

Limitations: the CUDA cuSOLVER workspace behaviour is specific to this torch
build; other builds may not show the same fixed allocation, and the Gram
`eigh` path still allocates its own dense eigenvectors for large layers.  The
MDBF encoder's singular vectors can differ in low bits from the previous
Householder QR path, so checkpoint factor bytes are not bitwise identical to
the previous encoder.  On `512x1024` and `1024x2048` FP32 fixtures the
reconstructed relative error changed by at most `5.3e-6` (two seeds each),
and the existing MDBF quality tests pass.

## Quantization helper scratch

The shared quantization helpers materialized full-size FP32 planes for the
whole activation or weight block before applying a pointwise or per-row
operation.  On a 2048x4096 NVFP4 activation, the block-scale search and QDQ
kept the full FP32 cast plus every candidate plane; a 2048x2048 SmoothMSE block
held expanded saliency and per-candidate residuals; `quantize_prepared` kept
the rounded codes and the scaled output in separate planes; and FEED cast the
whole router weight to FP32 before selecting one `(i, j)` pair.  Held-out NVFP4
producer measurement decoded the entire carrier and compared full FP32
reference, decoded, delta and squared planes at once.

The helpers now bound those planes by the unit their math is independent of:
blocks for NVFP4 block-scale selection, output rows for SmoothMSE and held-out
measurement, and selected router pair rows for FEED.  `quantize_prepared`
reuses its rounding plane for the affine result.  No helper retains a scratch
plane after the call, and all per-row or per-block arithmetic and tie order are
unchanged.

```mermaid
flowchart TD
    subgraph OLD["Old: full-size helper planes"]
        N1["nvfp4_block_qdq and _nvfp4_mse_quantize_blocks"] --> N2["x.float() plus every candidate plane sized to all blocks"]
        N2 --> N3["search, QDQ and output cast over the full tensor"]
        S1["mse_optimal_quant"] --> S2["_normalize_weights expands 1-D saliency to all rows"]
        S2 --> S3["_eval_mse holds full row-candidate planes for every step"]
        Q1["quantize_prepared"] --> Q2["x / scale plane, then separate clamp and result planes"]
        F1["iter_feed_chunks"] --> F2["router weight cast to one full FP32 tensor"]
        F2 --> F3["index pair rows and subtract into another plane"]
        C1["measure_nvfp4_producers"] --> C2["full FP32 reference, full decode, delta and square planes"]
        N1 -. "non-finite input" .-> X1["ValueError"]
        C1 -. "non-finite decoded" .-> X1
    end
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class X1 failure
```

```mermaid
flowchart TD
    subgraph NEW["New: bounded helper scratch"]
        N1["nvfp4_block_qdq"] --> N2{"Blocks exceed 2M elements?"}
        N2 -- Yes --> N3["slice to _NVFP4_QDQ_CHUNK_ELEMENTS and fill one output"]
        N2 -- No --> N4["_nvfp4_mse_quantize_block_chunk"]
        N3 --> N4
        N5["_nvfp4_mse_quantize_blocks"] --> N6{"Blocks exceed 4M elements?"}
        N6 -- Yes --> N7["slice leading blocks and fill preallocated outputs"]
        N6 -- No --> N8["single block chunk"]
        N7 --> N8
        S1["mse_optimal_quant"] --> S2{"rows x columns exceeds 2M elements?"}
        S2 -- Yes --> S3["normalize 1-D saliency once and evaluate bounded row chunks"]
        S2 -- No --> S4["single _mse_optimal_quant_chunk"]
        S3 --> S4
        Q1["quantize_prepared"] --> Q2["q = x / scale"]
        Q2 --> Q3["round, clamp, add/sub and multiply in place"]
        F1["iter_feed_chunks"] --> F2["index pair rows only and cast those to FP32"]
        F2 --> F3["subtract in place and validate the pair chunk"]
        C1["measure_nvfp4_producers"] --> C2["_measurement_chunks yields 1M-element FP32 rows"]
        C2 --> C3["decode, delta, energy and amax per chunk"]
        N4 -. "no finite candidate" .-> X2["ValueError"]
        F3 -. "non-finite difference" .-> X2
        C2 -. "non-finite decoded" .-> X2
    end
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class X2 failure
```

| Helper | Previous transient | Current transient | Arithmetic contract |
| --- | --- | --- | --- |
| NVFP4 QDQ and block search | Full FP32 cast plus every candidate plane for all blocks | 2M-element QDQ chunks and 4M-element block-search slices, filled into preallocated outputs | Per-block candidate ranking and cast are bitwise identical |
| SmoothMSE shrink search | Expanded saliency and full candidate planes per search step | One owned normalized 1-D vector and 2M-element row chunks; owned copy is normalized in place | Per-row ternary search, tie order and output are bitwise identical |
| `quantize_prepared` | Division, rounding, affine clamp and final scale multiply in separate planes | One work plane reused through round, clamp, add/subtract and scale | Bitwise identical for tensor or scalar grids and tensor code bounds |
| FEED pair construction | Whole router weight copied to FP32 before selecting a pair | Only selected `(i, j)` pair rows are cast, subtracted in place and validated | Same FP32 differences and deterministic pair order |
| Held-out NVFP4 measurement | Full reference, decoded, delta, square and energy planes | 1M-element FP32 row chunks, with decode, delta, square and energy released per chunk | Same statistics within FP32 reduction order; nonfinite values still raise |

### Measurement

Peak is additional memory above pre-allocated inputs: CPU uses the live-storage
peak of a `TorchDispatchMode` probe and CUDA uses
`torch.cuda.max_memory_allocated()` minus the pre-call allocation.  Latency is
the median wall-clock time per call after warmup.  Both arms run the same
benchmark script on the same host and device.  CPU runs used four Torch threads
on a shared AMD Eng Sample 100-000001458-01 host (640 logical CPUs, 754 GiB
RAM; load average 89-191 during the runs), so CPU latencies include contention.
CUDA runs used GPU 3 (`CUDA_VISIBLE_DEVICES=3`), an NVIDIA GeForce RTX 4090
(SM89) with driver 615.71.10.  Environment: Python 3.14.4, torch
2.15.0+cu132, Triton 3.9.0.

```bash
PYTHONPATH=. /root/venv/bin/python scripts/bench_quant_helpers_memory.py \
  --device cpu --threads 4 --iters 5 --warmup 1
CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. /root/venv/bin/python \
  scripts/bench_quant_helpers_memory.py --device cuda:0 --iters 5 --warmup 2
```

The benchmark lives at
[scripts/bench_quant_helpers_memory.py](../scripts/bench_quant_helpers_memory.py).
CPU NVFP4 QDQ used 2048x2048 BF16 and CUDA used 2048x4096 BF16; CPU
`quantize_prepared` used 512x1024 BF16 and CUDA used 2048x4096 BF16.  The other
shapes match across devices: 600,000 NVFP4 blocks, 2048x2048 FP16 SmoothMSE
with channel saliency, a 512x4096 FP16 router with `chunk_rows=128`, and a
4096x512 token-scaled held-out NVFP4 carrier.

| Operation | CPU peak before -> after | CPU median before -> after | CUDA peak before -> after | CUDA median before -> after |
| --- | --- | --- | --- | --- |
| NVFP4 block QDQ, `least_squares` | 173.25 -> 110.75 MiB | 437.00 -> 309.05 ms | 346.50 -> 118.75 MiB | 6.77 -> 7.30 ms |
| NVFP4 block-scale search, `least_squares` | 359.92 -> 210.69 MiB | 1054.28 -> 809.79 ms | 359.92 -> 210.69 MiB | 8.02 -> 7.46 ms |
| SmoothMSE shrink search | 224.23 -> 128.15 MiB | 581.38 -> 341.19 ms | 224.23 -> 128.15 MiB | 6.21 -> 8.17 ms |
| `quantize_prepared`, groupwise False | 6.00 -> 2.00 MiB | 0.116 -> 0.091 ms | 96.00 -> 32.00 MiB | 0.198 -> 0.121 ms |
| `quantize_prepared`, groupwise True | 4.00 -> 2.00 MiB | 0.071 -> 0.064 ms | 64.00 -> 32.00 MiB | 0.131 -> 0.085 ms |
| FEED first pair chunk | 14.00 -> 10.00 MiB | 3.78 -> 3.28 ms | 14.00 -> 10.00 MiB | 0.71 -> 0.74 ms |
| Held-out NVFP4 producer measurement | 24.00 -> 8.00 MiB | 1.50 -> 3.57 ms | 24.00 -> 8.00 MiB | 0.15 -> 0.28 ms |

The CPU and CUDA peaks are allocation-stable.  The chunked row paths add loop
and launch overhead on some shapes, most visibly for held-out measurement and
2048-row SmoothMSE on CUDA, while the larger CPU runs benefit from better
cache locality.  Shared-host CPU timings and CUDA timings taken while another
agent held a GPU varied by more than 10x in one run; the table reports the
stable rerun, and the peaks are the acceptance metric.

The regressions live in
[tests/test_quant_helper_scratch_memory.py](../tests/test_quant_helper_scratch_memory.py).
On the unmodified base commit `d80f3ba6c`, 17 of the 45 cases fail at the
intended peak assertions: six NVFP4 QDQ peak limits, both SmoothMSE peaks, the
element-saliency plane, four `quantize_prepared` peaks, both FEED pair-cast
peaks, and both held-out producer peaks.  The remaining 28 parity, boundary,
non-contiguous, scalar-grid, code-bound, mixed-dtype, grad-fallback and
token-scaled controls pass on the base.  After the change all 45 cases pass,
including bitwise parity with unchunked row or block slices across every NVFP4
recipe.

Scratch contract:

- `nvfp4_block_qdq` uses `_NVFP4_QDQ_CHUNK_ELEMENTS = 2 << 20` elements and
  `_nvfp4_mse_quantize_blocks` uses `_NVFP4_SEARCH_CHUNK_ELEMENTS = 4 << 20`
  elements.  Both skip the chunked path for grad-requiring operands.
- `mse_optimal_quant` uses `_MSE_ROW_CHUNK_ELEMENTS = 2 << 20` elements.  A
  1-D saliency vector is normalized once and broadcast; tensor value limits
  are aligned on the row axis for each chunk.  Grad-requiring saliency keeps
  the out-of-place path.
- `quantize_prepared` performs rounding, clamping and affine reconstruction in
  one work plane when inputs do not require grad; the differentiable
  out-of-place path remains for grad-requiring inputs.
- `iter_feed_chunks` casts only the selected pair rows to FP32 and subtracts
  in place; it never materializes the whole router weight in FP32.
- `measure_nvfp4_producers` yields 1M-element FP32 row chunks for NVFP4
  carriers and releases each decoded, delta and squared plane before the next
  chunk.  Non-NVFP4 modes retain the full decode.

## Quantization helper smooth and FP8 scratch

`smooth_block` in
[fallback_smooth.py](../gptqmodel/quantization/fallback_smooth.py) cast an
entire weight block to FP32 and then materialized several full-size planes for
its row/column statistics.  A `group_size=-1` weight block therefore held
multiple full-weight FP32 planes at once, and `SmoothRowCol`'s `_safe_rms`
built full-size `pow`, `abs`, `div` and `pow` planes on top of the output.  The
same problem hit `fp8_token_qdq` in
[activation_floatx.py](../gptqmodel/quantization/activation_floatx.py): a
half-precision activation was widened to a full FP32 plane beside the FP8 code
plane and the cast output.

Both helpers are independent per output row (and `SmoothRowCol(axis="col")` is
independent per input column), so they now evaluate bounded chunks that write
into one preallocated output plane.  The chunk boundaries never split a row or
column reduction, so every arithmetic order and tie decision is unchanged.

```mermaid
flowchart TD
    subgraph OLD["Old: full-block and full-activation FP32 planes"]
        S1["smooth_block"] --> S2["block.float()<br/>full-size FP32 cast"]
        S2 --> S3["_safe_rms full-size pow, abs and div planes"]
        S2 --> S4["median, percentile or kthvalue over every row"]
        S3 --> S5["output plane beside all transient planes"]
        F1["fp8_token_qdq"] --> F2["x.float() full-size FP32 plane"]
        F2 --> F3["vector_norm amax and host finiteness check"]
        F3 --> F4["rounded float8 plane and output cast"]
        F2 -. "non-finite" .-> X1["ValueError"]
    end
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class X1 failure
```

```mermaid
flowchart TD
    subgraph NEW["New: bounded row and column chunks"]
        S1["smooth_block"] --> S2{"SmoothRowCol?"}
        S2 -- "axis row" --> S3["row chunks: _safe_rms(dim=1) into one factor"]
        S2 -- "axis col" --> S4["column chunks: _safe_rms(dim=0) into one vector"]
        S2 -- "other smoothers" --> S5{"block.numel() > 2M?"}
        S5 -- Yes --> S6["row chunks: _smooth_rows into preallocated output"]
        S5 -- No --> S7["single _smooth_rows pass"]
        S3 --> S8["output = block / scale_factor"]
        S4 --> S8
        F1["fp8_token_qdq"] --> F2{"FP32 input, 1-D, or <= 8M elements?"}
        F2 -- Yes --> F3["single _fp8_token_qdq_work pass"]
        F2 -- No --> F4["leading-axis row chunks: _fp8_token_qdq_work"]
        F4 --> F5["copy each FP32 work plane into one output"]
        F4 -. "non-finite in any chunk" .-> X1["ValueError"]
        F3 -. "non-finite" .-> X1
    end
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class X1 failure
```

`_SMOOTH_CHUNK_ELEMENTS = 2 << 20` bounds the smoother work planes (the
`SmoothRowCol` column path still copies one column chunk at a time), and
`_FP8_QDQ_CHUNK_ELEMENTS = 8 << 20` bounds the FP8 FP32 work plane to 32 MiB.
The FP8 chunk is deliberately larger so its per-chunk launch cost stays below
the original single pass on large activations.  Grad-requiring FP8 inputs keep
the differentiable out-of-place path, and FP32 inputs keep the single pass
because the output plane already doubles as the work plane.

Measured with `scripts/bench_quant_helpers_memory.py` on an idle NVIDIA
GeForce RTX 4090 (SM89, GPU 3, driver 615.71.10, torch 2.15.0+cu132) and on a
shared AMD Eng Sample 100-000001458-01 host (four Torch threads, load average
18-38).  The benchmark shapes were a `2048x4096` FP16 `smooth_block` (and an
`8192x128` typical group for the unchanged control) and a `4096x4096` BF16
`fp8_token_qdq`.

| Helper | CPU peak before -> after (MiB) | CPU median before -> after (ms) | CUDA peak before -> after (MiB) | CUDA median before -> after (ms) |
| --- | ---: | ---: | ---: | ---: |
| `smooth_block` `SmoothMAD`, wide | 128.05 -> 48.01 | 103.76 -> 63.63 | 128.05 -> 48.01 | 0.917 -> 0.859 |
| `smooth_block` `SmoothMAD`, group 128 | 16.19 -> 16.19 | 7.55 -> 8.13 | 16.19 -> 16.19 | 0.131 -> 0.134 |
| `smooth_block` `SmoothRowCol(axis="col")`, wide | 32.02 -> 16.01 | 24.41 -> 14.15 | 80.03 -> 20.02 | 0.133 -> 0.567 |
| `fp8_token_qdq`, BF16 | 112.03 -> 72.02 | 47.80 -> 43.96 | 112.03 -> 72.02 | 0.542 -> 0.335 |

The row-independent smoothers and FP8 QDQ are faster as well as smaller.  The
column-axis `SmoothRowCol` path pays per-chunk `_safe_rms` launches for the
fivefold CUDA scratch reduction; it runs only at quantization time, and a
`group_size=-1` weight is one block per layer.  The `8192x128` group is below
the chunk threshold and its peak is unchanged.

The regressions live in
[tests/test_quant_helper_scratch_memory.py](../tests/test_quant_helper_scratch_memory.py).
On the base commit six new scratch-bound cases fail (three CPU and three CUDA
limits for `SmoothMAD`, `SmoothRowCol(axis="col")` and `fp8_token_qdq`), while
the 60 parity, non-contiguous, non-finite and unchanged-group controls pass.
After the change all 111 tests in the file pass, including bitwise equality
with independent row-slice formulas across FP16, BF16 and FP32.

## OSTQuant training and fusion scratch

OSTQuant in `gptqmodel/quantization/ost/` trains the orthogonal and scaling
transformations with a straight-through fake-quantized student, then fuses the
learned transforms into the source weights before the GPTQ solve. The previous
implementation widened complete projections and outer matrices at once:

- `fake_quantize_weight` converted the entire weight to FP32 and fit every
  group in full-width chunks before allocating a second FP32 result plane and
  casting back. With `mse > 0` on CUDA, the shrink search could also allocate
  its default 256 MiB candidate workspace for a full-width batch.
- `_layer_weight_tensors` held all seven FP32 effective projections together
  before casting and fake-quantizing each one.
- `effective_outer_parameters` widened the whole embedding and LM head
  matrices at once, and `fuse_state` did the same while rotating them in place.
- When the teacher cache was disabled, `train_ost_transforms` kept the full
  teacher logits alive across the student forward before computing the
  KL-Top loss.
- `OstOptimizer.step` allocated out-of-place symmetrization, tangent-projection,
  update and retraction planes on every step.

Contiguous fake-quant weights are now split by complete input groups and
bounded rows, at most 4M elements per tile, with the short tail group kept at
its actual width. Small contiguous weights (at most the same 4M elements) keep
the single-pass layout to avoid per-tile dispatch overhead. When `grid_budget`
is unset, the MSE candidate workspace is capped at 32 MiB; candidate order,
first-minimum tie breaking and the selected scale/zero are unchanged.
Non-contiguous and strided inputs retain the previous column-major layout path
so their reduction order stays identical.

Each effective layer projection is folded, scaled, rotated, cast and
fake-quantized in place before the next projection is widened. Outer embedding
and head transforms tile rows at 4M elements into one output plane, and
`fuse_state` rotates each row tile in place. Training compacts the teacher's
top-k rows before the student forward and releases the full teacher logits;
the cached and uncached paths share the same chunked KL loss. Optimizer
symmetrization, Stiefel projection, update, QR retraction and orthogonality
checks reuse or mutate owned planes instead of allocating a second full
matrix.

### Old and new tensor lifecycle

```mermaid
flowchart LR
    subgraph OLD["Before: full-width FP32 scratch"]
        FQ0["fake_quantize_weight"] --> FQ1["weight.float full FP32 plane"]
        FQ1 --> FQ2["full-width group fit and FP32 result"]
        LW0["_layer_weight_tensors"] --> LW1["all seven FP32 projections resident"]
        LW1 --> LW2["cast all seven, then fake-quantize"]
        OU0["effective_outer_parameters"] --> OU1["full embedding and head FP32 products"]
        TR0["train_ost_transforms"] --> TR1["teacher logits held through student forward"]
        OP0["OstOptimizer.step"] --> OP1["out-of-place symmetrize, project, update, retract"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: bounded row and group tiles"]
        FQ3["fake_quantize_weight"] --> FQ4["4M-element row and group tiles<br/>32 MiB MSE candidate cap"]
        FQ4 --> FQ5["storage-dtype output plane"]
        LW3["_layer_weight_tensors"] --> LW4["one projection folded and rotated in place"]
        LW4 --> LW5["cast and fake-quantize before the next"]
        OU3["effective_outer_parameters"] --> OU4["4M-element row tiles into one output plane"]
        OU4 --> OU5["fuse_state rotates rows in place"]
        TR3["train_ost_transforms"] --> TR4["compact top-k, release full teacher logits"]
        TR4 --> TR5["student forward and shared chunked KL loss"]
        OP3["OstOptimizer.step"] --> OP4["in-place symmetrize, projection, update and retraction"]
    end
```

### Residual fusion, WOMI and retraction lifecycle

Three remaining call-local copies survived the first bounded-scratch pass:
`fuse_state` built the complete seven-projection effective layer before copying
it into the model, `_womi_matrix` kept the centered projection, covariance,
eigenvectors and random orthogonal matrix alive together, and the optimizer's
square Stiefel retraction called `torch.linalg.qr`, whose workspace grows with
the matrix order.

```mermaid
flowchart LR
    subgraph OLD["Before: retained fusion, eigensolve and QR scratch"]
        F0["fuse_state"] --> F1["layer_effective_weights returns all seven projections"]
        F1 --> F2["seven storage copies live beside the FP32 working plane"]
        W0["_womi_matrix"] --> W1["centered copy and covariance stay live through eigh"]
        W1 --> W2["random orthogonal allocated beside eigenvectors and covariance"]
        Q0["retract_qr 2048x2048"] --> Q1["torch.linalg.qr workspace 224 MiB"]
        Q1 --> Q2["full Q and R output planes"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: one projection, released eigensolve inputs, Cholesky retraction"]
        F3["fuse_state"] --> F4["_iter_layer_weight_tensors yields one projection"]
        F4 --> F5["copy into the parameter and drop before the next"]
        W3["_womi_matrix"] --> W4["release centered rows each iteration"]
        W4 --> W5["release eigenvalues and covariance before orthogonal"]
        W5 --> W6["multiply eigenvectors and orthogonal, then release both"]
        Q3["retract_qr square n > 128"] --> Q4{"diagonal ratio >= 0.25?"}
        Q4 -- Yes --> Q5["Cholesky QR: X^T X = R^T R<br/>Q = X R^-1 via triangular solve"]
        Q4 -- No --> Q6["Householder QR fallback"]
        Q5 -. Cholesky failure .-> Q6
        Q5 --> Q7["canonicalize column signs"]
        Q6 --> Q7
    end
```

| Mechanism | Before | After |
| --- | --- | --- |
| Layer fusion | `layer_effective_weights` retained all seven storage-dtype projections until all were copied | `_iter_layer_weight_tensors` yields one projection; `fuse_state` copies and releases it before the next |
| WMI initialization | Widened centered rows, covariance, eigenvalues, eigenvectors and random orthogonal matrix overlapped through eigensolve | Each centered row is released after `addmm`; eigenvalues and covariance are released before the orthogonal matrix; eigenvectors and orthogonal are released after the product |
| Stiefel retraction | `torch.linalg.qr` allocated a full Householder workspace for every square matrix | Cholesky QR with a conservative diagonal-ratio guard; ill-conditioned inputs fall back to Householder QR |
| Fusion precision | Each projection was cast to storage dtype before copying | Fusion keeps the active projection in FP32 and lets `copy_` perform the single storage-dtype cast, preserving the same result bits |

Measured on the same shared RTX 4090 host with the alternating A/B harness
(`scripts/bench_ostquant_memory.py --baseline-root ... --rounds 4 --iters 3`,
noise floor 3-72%):

| Case | Live peak before -> after (MiB) | CUDA peak before -> after (MiB) | Latency before -> after |
| --- | ---: | ---: | ---: |
| `_womi_matrix` 11008x4096 FP16, one projection | 492.0 -> **256.0** | 558.1 -> **386.1** | 234.7 -> 193.9 ms (within 71.6% noise) |
| `fuse_state` one 2048/8192 layer FP16 | 340.1 -> **316.1** | 224.1 -> **200.1** | 46.7 -> 46.1 ms (within 3.0% noise) |
| `OstOptimizer.step` retraction 2048x2048 FP32 | 96.0 -> **64.0** | 256.0 -> **56.1** | 10.14 -> **3.47 ms** (2.92x faster) |
| `_layer_weight_tensors` 2048/8192 FP16, fake-quant | 216.0 -> 216.0 | 224.1 -> 224.1 | 11.75 -> 11.42 ms (within 5.5% noise) |
| `train_ost_transforms` 1 uncached step, 4 layers FP16 | 483.7 -> 483.7 | 483.7 -> 483.7 | 63.1 -> 62.3 ms (within 3.0% noise) |

The regression is [tests/test_ostquant_memory.py](../tests/test_ostquant_memory.py).
On base commit `2c086d070`, the five added scratch bounds fail (fusion CPU
196.0 vs 180 MiB and CUDA 128.1 vs 112 MiB; WOMI 129.1 vs 115 MiB; optimizer
CPU 24.0 vs 20 MiB and CUDA 212.0 vs 32 MiB). The four retraction
parity/fallback controls pass on base; all nine nodes pass after the change. The Cholesky
retraction is checked against an independent Householder oracle within 1e-5
and against `torch.linalg.qr` for ill-conditioned fallback.

### Measurement and contract

Measured on 2026-12-30 on a shared host (AMD Eng Sample 100-000001458-01,
640 logical CPUs, `/proc/loadavg` 52.5) with Python 3.14.4, Torch
`2.15.0+cu132`, Triton 3.9.0, and an idle NVIDIA GeForce RTX 4090
(49,140 MiB, driver 615.71.10, `CUDA_VISIBLE_DEVICES=0`). Peak live is the
`TorchDispatchMode` storage probe over tensors created by the call, excluding
resident inputs; CUDA peak is the `torch.cuda.max_memory_allocated` delta.
Latency is the median from the alternating A/B protocol in
`scripts/bench_ab.py` (5 rounds, 3 iterations, 1.5 s GPU warmup). The
benchmark is `scripts/bench_ostquant_memory.py` with
`--baseline-root` pointed at base commit `d80f3ba6c`.

| Case | Live peak before -> after (MiB) | CUDA peak before -> after (MiB) | Latency before -> after |
| --- | ---: | ---: | ---: |
| `fake_quantize_weight` 4096x4096 FP16, `group_size=-1` | 256.1 -> **112.0** | 256.1 -> **112.0** | 1.43 -> 1.43 ms (within noise) |
| `fake_quantize_weight` 2048x8192 FP16, group 128, `mse=2.4` | 383.6 -> **127.0** | 383.6 -> **127.0** | 129.8 -> **47.9 ms** (2.71x faster) |
| `_layer_weight_tensors` 2048/8192 FP16, plain | 360.0 -> **216.0** | 360.0 -> **224.1** | 6.19 -> **5.71 ms** |
| `_layer_weight_tensors` 2048/8192 FP16, fake-quant | 707.5 -> **232.9** | 707.5 -> **232.9** | 11.85 -> 11.93 ms (within noise) |
| `effective_outer_parameters` 32768x2048 FP16 | 640.0 -> **288.0** | 648.1 -> **296.1** | 11.73 -> **11.37 ms** |
| `project_stiefel` 2048x2048 FP32 | 48.0 -> **32.0** | 48.0 -> **40.1** | 0.725 -> 0.720 ms (within noise) |
| `train_ost_transforms` 1 step, vocab 65536, seq 256, 4 layers FP16, uncached | 547.7 -> **483.7** | 547.7 -> **483.7** | 60.2 -> 67.3 ms (within 15.4% noise) |

The CPU host was shared during the run (noise floors up to 300% on individual
cases), so the CPU table reports stable peak-live numbers only. The CPU layer
and outer cases use 1024/4096 and 16384x512 shapes:

| Case | CPU live peak before -> after (MiB) |
| --- | ---: |
| `fake_quantize_weight` 4096x4096 FP16, plain | 256.1 -> **112.0** |
| `fake_quantize_weight` 1024x2048 FP16, group 128, `mse=2.4` | 39.5 -> 39.5 |
| `_layer_weight_tensors` 1024/4096 FP16, plain | 90.0 -> **54.0** |
| `_layer_weight_tensors` 1024/4096 FP16, fake-quant | 176.9 -> **94.9** |
| `effective_outer_parameters` 16384x512 FP16 | 80.0 -> **64.0** |
| `project_stiefel` 1024x1024 FP32 | 12.0 -> **8.0** |
| `train_ost_transforms` 1 step, vocab 8192, seq 128, 2 layers FP32 | 34.2 -> **30.4** |

The CPU `mse=2.4` case is unchanged because the CPU default MSE budget is
already 16 MiB; the CUDA default is 256 MiB.

Scratch contract:

- Contiguous fake-quant weights at most 4M elements keep the single-pass
  layout; larger weights tile by complete input groups and bounded rows at
  most 4M elements, with a short tail group at its actual width. Every tile
  contains whole groups, so per-group min/max, scale/zero selection and the
  straight-through gradient are independent of the tile boundary.
- An unset `grid_budget` caps the fake-quant MSE candidate workspace at
  32 MiB. Candidate order and the first-minimum tie break are unchanged;
  outputs match explicit 0, 1 MiB, 16 MiB and 256 MiB budgets bitwise, and
  large-weight plain and MSE outputs match the base tree bitwise.
- Non-contiguous and strided inputs keep the previous column-major path so
  reductions preserve their order; they still widen the full input once.
- `_layer_weight_tensors` widens, folds, scales, rotates, casts and
  fake-quantizes one projection at a time. The seven returned storage-dtype
  projections match the base implementation bitwise.
- Outer embedding and head transforms tile rows at 4M elements into one
  storage-dtype output plane; single-tile inputs keep the direct path.
  `fuse_state` rotates embedding and head row tiles in place. Results match
  the FP64 oracle within 1e-5; FP16 output can differ from the untiled base by
  a few ulps where a GEMM tile lands on the other side of a cast midpoint.
- Teacher top-k extraction preallocates compact `[valid_tokens, top_k]` value
  and index rows, releases full teacher logits before the student forward, and
  both cached and uncached training share `_kl_top_cached_loss`. Masked chunks
  and top-k ties match the independent stable-sort oracle and `kl_top_loss`.
- `OstOptimizer.step` keeps the projection, update, QR retraction and
  orthogonality-check math identical to the previous implementation while
  reusing owned planes. No optimizer scratch survives the step.

The regression is [tests/test_ostquant_memory.py](../tests/test_ostquant_memory.py).
On unmodified base commit `d80f3ba6c`, 16 behavioral nodes fail: twelve
scratch bounds (plain 256.1 MiB and MSE 191.0/383.6 MiB fake-quant against
160 MiB; layer 90.0 MiB plain against 75 MiB and 176.9 MiB fake-quant against
130 MiB; outer 160.0/168.1 MiB against 145 MiB; `project_stiefel` 48.0 MiB
against 44 MiB), the teacher-logits liveness check on CPU and CUDA, the
uncached-training CPU peak (80.0 MiB against 64.0 MiB cached), and the
verification-logits liveness check. The remaining 26 parity and control nodes
pass on base, except three new helper checks that require the added
`_teacher_topk_bundle` / zero-valid-token guard. All 45 pass after the change.

## Vendored Mamba and causal-conv1d reference scratch

The Torch reference implementations in `gptqmodel/hf_kernels/` used to
materialize sequence-wide intermediate planes.  The selective scan built
`deltaA` and `deltaB_u` over `[batch, dim, seqlen, dstate]` and repeated
grouped `B`/`C` over the full sequence; the `seq_idx` causal-convolution path
built `[batch, dim, seqlen, width]` windows, masks and products; chunk scan
and selective state update held full output/state copies beside their working
temporaries; and RMSNorm materialized several FP32 activation-sized products.
These paths now bound their transient scratch while keeping bitwise results.

```mermaid
flowchart LR
    subgraph OLD["Old: full-sequence scratch"]
        S1["selective_scan_ref"] --> S2["deltaA and deltaB_u<br/>[B, D, L, N] FP32"]
        S1 --> S3["repeat B and C<br/>over the full L"]
        S1 --> S4["outputs list + torch.stack"]
        C1["_causal_conv1d_seq_idx_ref"] --> C2["x_windows, mask and product<br/>[B, D, L, W]"]
        M1["mamba_chunk_scan_combined"] --> M2["outputs list + torch.stack"]
        R1["rmsnorm_fn"] --> R2["out-of-place FP32 products"]
        U1["selective_state_update"] --> U2["dA, dB and updated_state copies"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["New: bounded call-local scratch"]
        S1["selective_scan_ref"] --> S2["_SCAN_CHUNK_ELEMENTS<br/>4M elements per plane"]
        S2 --> S3["scan chunk deltaA/deltaB_u<br/>released after each chunk"]
        C1["_causal_conv1d_seq_idx_ref"] --> C2["_SEQ_IDX_CHUNK_ELEMENTS<br/>4M elements or single-chunk path"]
        M1["mamba_chunk_scan_combined"] --> M2["preallocated out<br/>_OUTPUT_CHUNK_ELEMENTS staging"]
        R1["rmsnorm_fn"] --> R2["owned FP32 plane<br/>mutated in place"]
        U1["selective_state_update"] --> U2["dA released before dB;<br/>dB multiplied and added in place"]
    end
```

The `_causal_conv1d_seq_idx_ref` path uses `F.pad`/`unfold` windows only over
one bounded time chunk at a time and writes into one preallocated output.  The
selective scan casts and processes one bounded time chunk of `delta`, `u`, and
grouped `B`/`C` at a time, accumulates `state` in place for real inputs, and
keeps complex inputs on the out-of-place path that matches the complex
multiply rounding.  `mamba_chunk_scan_combined` preallocates the output and
stages at most `_OUTPUT_CHUNK_ELEMENTS` values per copy for large prefill
outputs; small outputs write each step directly.  `rmsnorm_fn` clones only the
caller's FP32 tensor, then mutates its owned plane for the square, scale,
bias and gate stages.  `selective_state_update` drops `dA` before allocating
`dB`, multiplies `dB` by `x` in place, and adds into `updated_state`.

All of these paths remain bitwise identical to the previous full-plane
implementation for the measured CPU and CUDA cases, including complex
selective scan and indexed state updates.  The scratch limits are covered by
`tests/test_hf_kernels_scratch.py` (22 nodes on CPU and CUDA; 18 memory-bound
nodes fail on the base commit and all 22 pass after the change).

Measured with `scripts/bench_hf_kernels_scratch.py` on an NVIDIA GeForce RTX
4090 (48 GiB, idle shared host), torch 2.15.0+cu132, FP32, `--length 1024
--iters 10`, median of three runs; peak is
`torch.cuda.max_memory_allocated` above the inputs and latency is median
CUDA-event time.  Every output digest matches between the base and candidate
runs.

| Case | Shape | Peak before (MiB) | Peak after (MiB) | Latency before (ms) | Latency after (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| `seq_idx_64` | B=1, D=2048, L=64, W=4 | 4.52 | 4.52 | 0.068 | 0.065 |
| `seq_idx` | B=1, D=2048, L=1024, W=4 | 72.04 | 44.03 | 0.154 | 0.160 |
| `conv_update` | B=16, D=2048, state_len=8, seqlen=1 | 3.00 | 2.00 | 0.096 | 0.091 |
| `scan_1` | B=1, D=2048, N=16, L=1 | 8.51 | 8.51 | 0.109 | 0.114 |
| `scan_16` | B=1, D=2048, N=16, L=16 | 12.38 | 12.38 | 0.666 | 0.635 |
| `scan` | B=1, D=2048, N=16, L=1024 | 384.12 | 57.13 | 36.280 | 33.735 |
| `chunk_1` | B=1, H=64, P=64, N=16, L=1 | 1.26 | 1.27 | 0.104 | 0.103 |
| `chunk` | B=1, H=64, P=64, N=16, L=1024 | 32.76 | 18.76 | 76.935 | 76.316 |
| `state_update_1` | B=1, H=64, P=64, N=16 | 8.91 | 8.41 | 0.125 | 0.117 |
| `state_update_16` | B=16, H=64, P=64, N=16 | 20.75 | 12.75 | 0.119 | 0.117 |
| `rmsnorm` | B=1, L=1024, D=2048 | 24.00 | 16.00 | 0.054 | 0.059 |

The contract and selectability details for these reference kernels are in
[Vendored Mamba and causal-conv1d kernels](hf-kernels.md).

## TWLA column-feedback scratch

`twla_block_quantize` propagates each block's GPTQ error into the columns that
have not been fitted yet.  The sequential column loop runs in the native
`gptqmodel_twla_feedback.column_feedback` op on CPU and CUDA/ROCm.  The native
kernel itself keeps no global scratch: CPU allocates one value/error pair per
worker, and the CUDA kernel uses a fixed `4 * 1024 + 1024` bytes of shared
memory per launch.  Two caller-side paths still materialised large transients:
blocks wider than 1024 columns on CUDA/ROCm fell back to a Torch loop that
allocated one full `[rows, columns - end]` rank-one product per column, and
the final block of every layer ran that feedback pass even though no columns
remain to update.

```mermaid
flowchart TD
    subgraph OLD["Before: wide-block fallback and dead final pass"]
        B0["block start..end"] --> Q0{"CUDA/ROCm and end - start > 1024?"}
        Q0 -- No --> N0["native column_feedback"]
        Q0 -- Yes --> F0["Torch loop: one [rows, tail] product per column"]
        F0 --> R0["allocate up to rows x columns FP32 per column"]
        N0 --> E0{"end == cols?"}
        R0 --> E0
        E0 -- Yes --> D0["feedback runs although no later columns exist"]
        E0 -- No --> C0["trailing columns updated"]
    end
```

```mermaid
flowchart TD
    subgraph NEW["After: native chunking, bounded fallback, no final pass"]
        B1["block start..end"] --> E1{"end == cols?"}
        E1 -- Yes --> S1["skip feedback"]
        E1 -- No --> Q1{"native op available?"}
        Q1 -- Yes --> N1["column_feedback: <=1024-column chunks inside the CUDA launcher"]
        Q1 -- No --> F1["Torch fallback: row-chunked rank-one updates"]
        F1 --> R1["transient product capped at 8 MiB"]
        N1 --> C1["trailing columns updated"]
        R1 --> C1
    end
```

| Mechanism | Before | After |
| --- | --- | --- |
| Final block of a layer | Ran the full feedback pass even though `end == cols` leaves no trailing columns | Skipped: `w` is not returned and later blocks never read the final columns |
| CUDA/ROCm block wider than 1024 columns | Torch fallback allocated one `[rows, columns - end]` FP32 product per column, up to 32 MiB at `4096 x 4096` | Native CUDA launcher consumes the block in consecutive 1024-column chunks with identical per-column arithmetic; no global scratch |
| Torch fallback rank-one update | Full `error[:, None] * factor[None, :]` product per column | Rows processed in chunks bounded by an 8 MiB product budget |
| Whole-row group (`group_size=-1`) | Single block triggered the full fallback pass for no effect | No feedback call at all |

Scratch contract:

- The native op consumes columns `[start, end)` to compute the sequential
  errors and writes only columns at and beyond `end`.  Columns inside
  `[start, end)` are intermediate scratch; callers must not rely on their final
  contents.  The final block of a layer is skipped by the caller.
- The CUDA/ROCm launcher splits a block wider than 1024 columns into
  consecutive chunks of at most 1024 columns.  Each chunk writes its trailing
  columns before the next chunk reads them, so the per-element multiply and
  subtract order matches the sequential Torch loop bit for bit.
- The Torch fallback (non-CPU/CUDA devices, extension unavailable, or
  `use_native_feedback=False` for A/B validation) keeps the same per-element
  arithmetic but chunks the rows of each rank-one update under
  `_FEEDBACK_UPDATE_BYTES = 8 MiB`.  No full `[rows, columns]` product survives
  a column step.
- No scratch survives the call, no dense weight cache is introduced, and the
  row budget is a module constant rather than an environment switch.

### Measured impact

Measured with [`scripts/bench_twla_feedback_scratch.py`](../scripts/bench_twla_feedback_scratch.py)
on a shared host with an idle NVIDIA RTX 4090 (`CUDA_VISIBLE_DEVICES=4`,
device `cuda:0`, torch 2.15.0+cu132, CUDA 13.2).  Both arms ran in one process
through `scripts/bench_ab.py` with four alternating rounds; the A/A noise floor
was 3.0-3.5%.  Peak is the CUDA allocator delta above the preallocated inputs
and work tensors.  `end` is the block boundary (columns `[0, end)` receive
feedback); `columns > end` gives observable trailing columns.

| Rows | Columns | End | Peak before | Peak after | Before | After | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 4096 | 2048 | 16.0 MiB | 0.0 MiB | 175.086 ms | 36.033 ms | 4.86x |
| 4096 | 4096 | 2048 | 32.0 MiB | 0.0 MiB | 308.252 ms | 69.768 ms | 4.42x |
| 4096 | 2048 | 1024 | 16.0 MiB | 0.0 MiB | 77.143 ms | 19.920 ms | 3.87x |
| 2048 | 2048 | 1024 | 8.0 MiB | 0.0 MiB | 64.525 ms | 10.389 ms | 6.21x |

The baseline arm is the pre-change Torch fallback; the candidate arm is the
shipped native op.  Trailing columns were checked bitwise equal before timing.

The final-block skip also removes the dead pass from the full
`twla_block_quantize` call.  For a `2048 x 2048` layer with
`group_size=-1`, `e2m_iters=0` and `metadata_dtype=torch.float16` on the same
GPU, the base commit took 54.7 ms and this tree 0.5 ms; both peaked at
116.0 MiB because the E2M stage's full-block temporaries dominate the whole
pass.  The feedback step's own transient and latency are what this change
bounds.

The regressions are in
[`tests/test_twla.py`](../tests/test_twla.py)
(`test_twla_feedback_wide_block_matches_independent_serial`,
`test_twla_block_quantize_wide_block_dispatches_native_chunks`,
`test_twla_single_group_skips_feedback_entirely`) and
[`tests/kernels/test_twla_memory_scratch.py`](../tests/kernels/test_twla_memory_scratch.py)
(`test_torch_fallback_bounds_rank_one_feedback_scratch`).  On the base commit
the wide-block nodes fail with the 1024-column limit, the dispatch nodes see
the Torch fallback or a second final-block call, and the fallback probe
reports 12.0 MiB of rank-one scratch growth against the 10.0 MiB bound.

## VPTQ CUDA dense decode scratch

VPTQ's native dense path reconstructs weight rows from packed codebook indices
before a GEMM. Two transients previously escaped the decode tiling:
FP32 activations over an FP16 codebook decoded to a full FP16 weight and then
staged a second full FP32 copy for the GEMM, and the wide FP16-overflow path
materialized a full FP32 weight for every batch size. Both now stay bounded
for decode-sized batches.

### Old flow

```mermaid
flowchart TD
    subgraph OLD["Before: full weight and second activation-dtype copy"]
        A0["VPTQCudaLinear.forward"] --> B0{"needs_wide?"}
        B0 -->|yes| C0["_dequantize_cuda full FP32 weight"]
        B0 -->|no| D0["_dequantize_cuda(out_dtype=rounding_dtype)"]
        D0 --> E0["weight.to(dtype=x.dtype) second full copy"]
        C0 --> F0["linear_wide_bias"]
        E0 --> G0["linear_fp32_reduce"]
    end
```

The FP16-overflow path also kept one full FP32 weight for decode-sized
batches, and the widened-activation path staged both an FP16 and an FP32
weight even when the layer exceeded the tile threshold.

### New flow

```mermaid
flowchart TD
    subgraph NEW["After: single-pass widened decode and bounded FP32 tiles"]
        A1["VPTQCudaLinear.forward"] --> B1{"needs_wide?"}
        B1 -->|yes| C1{"rows <= 64 and weight > 80 MiB?"}
        C1 -->|yes| D1["_dequantize_cuda(preserve_half_range=True, index range)"]
        C1 -->|no| E1["_dequantize_cuda full FP32 weight"]
        D1 --> F1["linear_wide_bias per tile; concatenate"]
        E1 --> G1["linear_wide_bias"]
        B1 -->|no| H1{"rows <= 64 and weight > 80 MiB?"}
        H1 -->|yes| I1["_dequantize_cuda(out_dtype=x.dtype,<br/>preserve_half_range=rounding != x.dtype, index range)"]
        H1 -->|no| J1["single-pass _dequantize_cuda(out_dtype=x.dtype,<br/>preserve_half_range=rounding != x.dtype)"]
        I1 --> K1["linear_fp32_reduce per tile; concatenate"]
        J1 --> L1["linear_fp32_reduce"]
        G1 --> M1["adapter.apply once"]
        F1 --> M1
        K1 --> M1
        L1 --> M1
    end
```

`preserve_half_range=True` with an explicit `out_dtype` rounds each
reconstructed codebook sum to the codebook storage dtype inside the kernel and
writes the activation dtype directly, keeping finite FP16 overflow values
wide. The FP32 tiles reserve 8 bytes per element in the 96 MiB tile budget
(twice the 4-byte output, covering reduction staging), so 14336x4096 decode
tiles stay near 56 MiB instead of 104 MiB or 233 MiB. Layers below the 80 MiB
weight threshold and batches above 64 rows keep one full-width GEMM so small
layers and large prefills do not pay extra launches.

### Measurements

Measured with `scripts/bench_vptq_cuda_scratch.py` on an NVIDIA GeForce RTX
4090 (SM 8.9), torch 2.15.0+cu132, `CUDA_VISIBLE_DEVICES=3`, 20 iterations,
shared host with other jobs on other GPUs and GPU 3 idle at 0% utilization.
Peak is `torch.cuda.max_memory_allocated` above the module's packed weights;
latency is the median CUDA-event time. Shape: `in_features=14336`,
`out_features=4096`, `vector_len=8`, `num_centroids=16`, FP16 codebook.

| Case | Rows | Peak before | Peak after | Latency before | Latency after |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 activation, no residual | 8 | 104.04 MiB | 55.92 MiB | 0.846 ms | 0.583 ms |
| FP32 activation, no residual | 64 | 104.79 MiB | 56.66 MiB | 0.934 ms | 0.658 ms |
| FP32 activation, no residual (prefill) | 512 | 352.12 MiB | 240.12 MiB | 2.153 ms | 1.800 ms |
| Wide FP16 overflow, 4 residual centroids | 8 | 232.69 MiB | 56.32 MiB | 0.739 ms | 0.631 ms |
| Wide FP16 overflow, 4 residual centroids | 64 | 236.62 MiB | 59.84 MiB | 0.750 ms | 0.708 ms |
| Wide FP16 overflow, 4 residual centroids (prefill) | 512 | 268.12 MiB | 268.12 MiB | 1.739 ms | 1.740 ms |
| FP16 activation, no residual (control) | 8 | 40.13 MiB | 40.13 MiB | 0.485 ms | 0.487 ms |

The 4096x4096 FP32-activation decode is below the tile threshold and keeps one
GEMM, but the single-pass kernel still cuts its peak from 104.25 MiB to
72.25 MiB and latency from 0.270 ms to 0.182 ms. Tiled wide-path graph capture
and replay are covered by
`tests/kernels/test_vptq_cuda_wide_scratch.py`; the four tiled-decode and
single-pass nodes fail on the pre-change tree and pass after the change. The full kernel
contract and numerics are in [VPTQ CUDA dense decode tiling](vptq.md#cuda-dense-decode-tiling).

## Native NFX CPU prefill scratch

`gptqmodel_ext/nfx/nfx_cpu.cpp` runs the AVX-512 VBMI prefill kernel over
output-column panels.  Each worker used to allocate a `[m, width]` partial
buffer sized by the complete batch, so the transient host scratch grew
linearly with M even though only a bounded output panel is live at once.
The prefill loop now walks the batch in `1024`-row tiles, keeps one
`[tile_rows, width]` partial per worker, and adds each tile's bias while
copying it to the output.  Full-size decode and small-M prefill keep their
previous paths; every row still follows the same K-block accumulation order,
so outputs are bitwise identical to the untiled implementation.

```mermaid
flowchart LR
    subgraph OLD["Old: partial sized by the full batch"]
        A["prefill_vbmi<br/>one output-panel range per worker"] --> B["partial = m * width"]
        B --> C["for each panel: decode K block"]
        C --> D["multiply_panel writes full m rows"]
        D --> E["copy partial + bias to output"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["New: bounded 1024-row tiles"]
        A["prefill_vbmi<br/>one output-panel range per worker"] --> B["tile_rows = min(m, 1024)"]
        B --> C["partial = tile_rows * width"]
        C --> D["for each tile: decode K block per panel"]
        D --> E["multiply_panel writes tile rows"]
        E --> F["copy tile partial + bias to output"]
        F -->|"next tile"| D
    end
```

`scripts/bench_nfx_native_scratch.py` runs each measurement in a fresh CPU
worker after `malloc_trim(0)`.  `Peak Δ` is the `VmHWM` increment during the
first forward above resident layer and input bytes; it includes the output
and call-local scratch.  The 16-thread run below measured `4096 × 4096`
projections on the shared AMD EPYC host, Torch `2.15.0+cu132`, and reports
the default harness for `M=1` and the median of three alternating
before/after rounds for `M=4096` and `M=8192`.

| Format | M | Peak Δ before (MiB) | Peak Δ after (MiB) | Median before (ms) | Median after (ms) |
|---|---:|---:|---:|---:|---:|
| NF28 | 1 | 0.03 | 0.01 | 0.15 | 0.14 |
| NF28 | 4096 | 80.97 | 69.01 | 91.67 | 85.70 |
| NF28 | 8192 | 160.97 | 133.00 | 197.44 | 167.27 |
| NF57 | 1 | 0.01 | 0.01 | 0.20 | 0.21 |
| NF57 | 4096 | 146.01 | 134.01 | 166.18 | 140.01 |
| NF57 | 8192 | 290.00 | 262.00 | 372.00 | 275.13 |

The row tile caps the per-worker partial at 256 KiB for both precisions; the
decoded weight panel is 64 KiB (NF28) or 128 KiB (NF57).  The regression
`tests/test_nfx_cpu_prefill_scratch.py` fails the bounded-peak assertion on
the previous `m * width` allocation and checks tiled output against an
independent FP64 oracle plus bitwise row-tile invariance.

## Portable Torch helper scratch

The portable Torch helpers in `gptqmodel_torch/mx.py`,
`gptqmodel_torch/bitnet_ops.py`, `gptqmodel_torch/gptq.py` and
`gptqmodel_torch/nn.py` previously materialized full-tensor intermediate planes
beside their returned output: nibble/code planes, FP32 casts, expanded scale
planes, FP32 BitNet work planes, full INT32 packing planes, full output lists
and a full decoded GPTQ grid for finiteness validation.  They now allocate one
owned output and fill it from bounded row or output-column tiles, releasing
each tile before the next.

```mermaid
flowchart LR
    subgraph OLD["Old: full-tensor intermediate planes"]
        W0["packed FP4/FP8 weights"] --> C0["full nibble or code plane"]
        C0 --> V0["full table-gather or FP32 cast"]
        V0 --> P0["full scale product plane"]
        P0 --> O0["full output cast"]
        B0["BitNet input or weights"] --> F0["full FP32 abs/scale plane"]
        F0 --> R0["full rounded plane"]
        Q0["GPTQ codes"] --> I0["full INT32 cast and shift plane"]
        I0 --> K0["full packed plane"]
        G0["GPTQ qweight and scales"] --> D0["tile decode plus full output list"]
        D0 --> T0["full torch.cat output"]
        D0 --> X0["full decoded grid check"]
        X0 -. nonfinite .-> E0["ValueError"]
    end
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class E0 failure
```

```mermaid
flowchart LR
    subgraph NEW["New: bounded row and output tiles"]
        W1["packed FP4/FP8 weights"] --> L1{"row tile budget reached?"}
        L1 -- no --> R1["next row tile"]
        R1 --> V1["gather or cast into bounded tile"]
        V1 --> P1["in-place scale multiply"]
        P1 --> O1["write output slice"]
        O1 --> L1
        L1 -- yes --> DONE["release tile; return one output"]
        B1["BitNet input or weights"] --> F1["one owned FP32 plane"]
        F1 --> R1B["in-place abs, scale, round and clamp"]
        R1B --> O1B["release plane; write result"]
        Q1["GPTQ codes"] --> P1B["pack row tile; shift and sum in place"]
        P1B --> O1Q["write packed slice"]
        G1["GPTQ layer"] --> T1["decode one output tile"]
        T1 --> G1B["group up to eight tile outputs"]
        G1B --> O1G["write output slice"]
        G1B --> F1B["endpoint grid finiteness check"]
        F1B -. nonfinite .-> E1["ValueError"]
    end
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class E1 failure
```

| Helper | Old transient planes | Current lifetime |
| --- | --- | --- |
| `decode_e2m1_rows` | Full nibble codes, full wide table gather and full scaled output | 4M-output-element row tiles; wide dtypes write the tile directly into the returned output |
| `decode_weight` (`fp4=False`) | Full FP32 cast, full factor plane and full product | FP32 output is multiplied in place; narrower outputs fill 8M-element row tiles |
| `decode_mxfp8_rows` | Full FP32 cast, full expanded E8M0 factor plane and product | FP32 output is multiplied in place; narrower outputs fill 4M-element row tiles |
| `nearest_e2m1` | Full magnitude, uint8 code and seven mask planes | 4M-element row tiles; masks fill one FP32 tile in place and copy into the returned output |
| `E8M0Linear.forward` | Per-tile outputs collected in a list and concatenated into a second full output | Preallocated output written in up to four-tile staging groups; one decoded weight tile lives at a time |
| `ternary_weights` | Full FP32 copy, abs, scaled, rounded, clamped and divided planes | One owned FP32 abs plane for the scalar scale, released before 2M-element row tiles |
| `bitnet_input` | Full FP32 value and rounded planes beside the activation output | One owned FP32 plane mutated in place, then cast to the input dtype; straight-through gradient is preserved (wide inputs are further bounded by the follow-up section below) |
| `_pack_last` | Full INT32 code plane plus full shift and sum planes | 8M-code row tiles copied before the in-place shift/sum, leaving caller codes untouched |
| `GPTQLinear.forward` | Full decoded tile plus full output list and final concatenation | One output tile decoded and released at a time; outputs are staged in groups of eight into a preallocated result |
| `quantize_gptq_weight` | Full decoded `(code - zero) * scale` plane for the finiteness check | Input finiteness plus finite decoded min/max code endpoints per group; no full decoded plane (input finiteness is tiled in the follow-up section below) |
| `fixed_row_projection` | Per-row-tile output list followed by a full concatenation | Preallocated result filled row tile by row tile |

The forward dtype contract is unchanged: decoders return the requested dtype,
`nearest_e2m1` keeps its promoted FP32/FP64 result, and `bitnet_input` returns
the activation dtype.  Math and reduction order are unchanged, so outputs and
gradients stay bitwise identical to the previous implementation.  No dense
weight, decoded grid or tile scratch is cached; no environment switch, global
monkeypatch or regular-expression dependency is added.

The peak-memory tests in
`tests/test_torch_helpers_scratch_memory.py` fail on the base commit and pass
after the change.  They use a `TorchDispatchMode` live-storage probe that
excludes resident inputs and module buffers, and cover both CPU and CUDA where
the shapes fit in memory.  Independent FP64 oracles and the old full-plane
formulas verify bitwise parity across chunk boundaries, non-contiguous views,
empty inputs, signed zero, NaN, infinities, tie boundaries, FP64 accumulation
and autograd.

Measured with `scripts/bench_torch_helpers_scratch.py` on an NVIDIA GeForce RTX
4090 (48 GiB), torch 2.15.0+cu132, CUDA 13.2, five alternating candidate/base
rounds of 40 CUDA-event iterations after 8 warmups on GPU 1.  The host was
shared and loaded (load average 8-13 during the final rounds; other agents ran
on other GPUs).
`Peak` is the probe's live-storage peak in MiB; `cuda_peak_mib` in the JSON
includes any allocator or cuBLAS workspace and is reported separately.

| Case | Peak before (MiB) | Peak after (MiB) | Latency before (ms) | Latency after (ms) |
| --- | ---: | ---: | ---: | ---: |
| `mx_decode_e2m1_bf16_4096` | 208.00 | 56.00 | 0.665 | 0.182 |
| `mx_decode_e2m1_fp64_4096` | 276.00 | 136.00 | 0.807 | 0.267 |
| `mx_decode_weight_fp8_bf16_4096` | 160.00 | 64.00 | 0.310 | 0.149 |
| `mx_decode_mxfp8_bf16_4096` | 130.00 | 48.50 | 0.302 | 0.139 |
| `mx_nearest_e2m1_fp32_4096` | 272.00 | 104.00 | 1.842 | 0.755 |
| `mx_e8m0_linear_bf16_m2048` | 66.02 | 53.02 | 3.673 | 3.729 |
| `bitnet_ternary_bf16_4096` | 128.00 | 64.00 | 1.040 | 0.480 |
| `bitnet_input_bf16_m2048` | 96.01 | 64.01 | 0.205 | 0.148 |
| `gptq_linear_bf16_m1` | 14.09 | 8.09 | 4.342 | 4.543 |
| `gptq_linear_bf16_m2048` | 118.06 | 72.03 | 5.289 | 5.313 |
| `gptq_quantize_bf16_2048x4096` | 80.38 | 56.62 | 0.585 | 0.592 |
| `gptq_quantize_bf16_14336x4096` | 562.62 | 393.75 | 4.991 | 3.227 |

The decoders, `nearest_e2m1`, `ternary_weights` and `bitnet_input` are faster
as well as smaller.  `E8M0Linear` and the GPTQ matmul paths stay within the
shared-host noise floor on latency (within a few percent) while cutting peak
scratch; the wide 14336x4096 GPTQ packing case also drops latency.  The
benchmark JSON includes both `peak_live_mib` and `cuda_peak_mib` for every
case.

A follow-up change further bounds wide BitNet activation planes and GPTQ input
finiteness; see [portable helper wide-plane checks and activation
tiles](#portable-helper-wide-plane-checks-and-activation-tiles).

## Portable helper wide-plane checks and activation tiles

The first portable-helper pass bounded the returned output tiles, but two
whole-tensor transient planes remained in the wide path:

* `quantize_gptq_weight` called `torch.isfinite(grouped).all()` after
  allocating the full code plane.  The comparison decomposed into a full BF16
  absolute-value plane and three full boolean planes before the full code plane
  was even packed.
* `bitnet_input` cast the entire activation to FP32 and then materialized a
  second full FP32 absolute-value plane for `value.abs().amax(-1)`, even when
  the activation was a multi-thousand-token prefill.

Both paths now consume bounded row tiles and release each tile before the
next.  `quantize_gptq_weight` validates input finiteness in 8M-element tiles
before allocating codes, accumulating one scalar maximum with `amax`; the
decoded min/max endpoint check still uses only per-group metadata.
`bitnet_input` keeps one FP32 tile of at most 8M elements, derives the per-row
maximum from `amax`/`amin` once the input exceeds 4M elements, writes each
activation-dtype slice directly, and preserves the straight-through gradient.

```mermaid
flowchart LR
    subgraph OLD["Old: whole-tensor validation and activation planes"]
        W0["GPTQ weight"] --> G0["reshape group rows"]
        G0 --> Q0["quantize affine groups"]
        Q0 --> C0["full code plane retained"]
        G0 --> F0["torch.isfinite on full grouped weight"]
        F0 --> A0["full BF16 abs plane"]
        A0 --> B0["full boolean comparison planes"]
        B0 --> E0{"all finite?"}
        E0 -- yes --> P0["pack codes and return"]
        E0 -- no --> X0["ValueError after codes allocated"]
        X1["BitNet activation"] --> V1["full FP32 value plane"]
        V1 --> S1["full FP32 abs plane"]
        S1 --> R1["rounded FP32 plane"]
        R1 --> O1["activation-dtype output"]
    end
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class X0 failure
```

```mermaid
flowchart LR
    subgraph NEW["New: bounded input validation and activation row tiles"]
        W1["GPTQ weight"] --> G1["reshape group rows"]
        G1 --> L1{"next 8M-element row tile?"}
        L1 -- yes --> A1["abs tile and scalar amax"]
        A1 --> M1["accumulate scalar maximum"]
        M1 --> L1
        L1 -- done --> F1{"finite?"}
        F1 -- no --> E1["ValueError before codes allocate"]
        F1 -- yes --> Q1["quantize affine groups"]
        Q1 --> P1["pack codes and return"]
        X2["BitNet activation"] --> B2{"input elements at most 4M?"}
        B2 -- yes --> V2["one FP32 value plane with abs row max"]
        V2 --> O2["cast to activation dtype"]
        B2 -- no --> B3{"rows fit one 8M tile?"}
        B3 -- yes --> V3["one FP32 value plane with amax and amin row max"]
        V3 --> O3["cast to activation dtype"]
        B3 -- no --> L3["next 8M-element row tile"]
        L3 --> V4["tile FP32 value with amax and amin row max"]
        V4 --> W4["write activation-dtype output slice"]
        W4 --> L3
    end
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class E1 failure
```

| Helper | Old transient planes | New lifetime |
| --- | --- | --- |
| `quantize_gptq_weight` | Full BF16 absolute-value plane plus three full boolean planes for input finiteness, while the full code plane stayed live | 8M-element row tiles reduced to one scalar maximum; checked before code allocation |
| `bitnet_input` | Full FP32 value plane plus full FP32 absolute-value plane | One FP32 value plane per row tile; `amax`/`amin` row bound above 4M elements; activation-dtype output slice written directly |

The forward dtype contract is unchanged: `bitnet_input` still returns the
activation dtype, and `quantize_gptq_weight` still returns the same packed
GPTQ v1/v2 payloads.  Math and reduction order per row are unchanged, so both
outputs stay bitwise identical to the previous implementation.  No dense
weight, decoded grid or tile scratch is cached; no environment switch, global
monkeypatch or regular-expression dependency is added.

`tests/test_torch_helpers_scratch_memory.py` adds chunk-boundary parity against
the old full-plane formulas (including NaN, infinities, signed zero and a
gradient check), large-tile packing parity, nonfinite rejection across tile
boundaries, and peak-memory bounds for CPU and CUDA.  On base commit
`0a373b5b7`, the tightened BitNet bounds and the new wide GPTQ bound fail at
their memory assertions: `bitnet_input_bounds_scratch` reports 64.0 MiB
(limit 56), `bitnet_input_prefill_bounds_scratch` reports 128.0 MiB (limit 80)
and `quantize_gptq_weight_wide_bounds_scratch` reports 112.5 MiB (limit 90),
on both CPU and CUDA.  The candidate commit reports 48.0, 64.1 and 77.3 MiB.
The parity and nonfinite tests pass on both commits, as expected for control
cases.

Measured with `scripts/bench_torch_helpers_scratch_round2.py` on an NVIDIA
GeForce RTX 4090 (48 GiB), GPU 1 (idle at measurement time), torch 2.15.0+cu132,
CUDA 13.2, on a shared host with load average about 66 during the final run.
The `bench_ab.py --self-check` A/A control reported 1.00x with a 3.0% noise
floor; each case ran five alternating rounds of 20 calls after 5 warmups, and
per-case noise floors ranged from 3.0% to 3.6%.  `Peak` is the
`TorchDispatchMode` live-storage peak in MiB excluding resident inputs, and
every arm was bitwise equal.  Latency is the round median in milliseconds.

| Case | Peak before (MiB) | Peak after (MiB) | Latency before (ms) | Latency after (ms) | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| `bitnet_input_m1` | 0.031 | 0.031 | 0.0451 | 0.0460 | within noise |
| `bitnet_input_m16` | 0.500 | 0.500 | 0.0450 | 0.0456 | within noise |
| `bitnet_input_m512` | 16.002 | 16.002 | 0.0584 | 0.0587 | within noise |
| `bitnet_input_m2048` | 64.008 | 48.000 | 0.1565 | 0.1376 | 1.14x faster |
| `bitnet_input_m8192` | 256.031 | 96.031 | 1.9865 | 0.5592 | 3.55x faster |
| `gptq_quantize_2048x4096` | 56.625 | 56.625 | 0.5578 | 0.5639 | within noise |
| `gptq_quantize_8192x2048` | 112.500 | 77.250 | 0.9625 | 0.8461 | 1.14x faster |
| `gptq_quantize_14336x4096` | 393.750 | 180.375 | 3.1901 | 2.5591 | 1.25x faster |

Small decode (`M = 1`, `16`) and medium prefill (`M = 512`) stay within the
noise floor with identical peak; wide prefill drops peak by 16-160 MiB and
gets faster because the FP32 plane now fits in cache.  GPTQ packing keeps the
2048 x 4096 peak unchanged because the existing 8M-code pack tile still
dominates that case, while the 8192 x 2048 and 14336 x 4096 shapes drop
35 MiB and 213 MiB.

Command:

```bash
CUDA_VISIBLE_DEVICES=1 /root/venv/bin/python scripts/bench_ab.py --self-check --rounds 5 --iters 20
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. /root/venv/bin/python scripts/bench_torch_helpers_scratch_round2.py --rounds 5 --iters 20 --warmup 5
CUDA_VISIBLE_DEVICES=1 /root/venv/bin/python -m pytest tests/test_torch_helpers_scratch_memory.py -q
```

## Planar packing scratch

The split-plane (`gptq_p`) packers previously widened every logical code and
every output word to `int64`, built a full `int64` result, masked it and cast
it to a second full `int32` result. `planar_pack_cols` also transposed and
contiguous-copied the whole input and the whole packed output. On a 4096 x
14336 7-bit layer that held about 2.1 GiB of transient storage for a 50 MiB
result.

```mermaid
flowchart LR
    subgraph OLD["Old: full int64 planes and full transposes"]
        C0["values [n, cols]"] --> I0["to int64<br/>full widened input"]
        I0 --> Q0["shift and mask<br/>full int64 plane"]
        Q0 --> W0["reshape, shift, sum<br/>full int64 words"]
        W0 --> M0["mask 32 bits, reshape, cast<br/>second int32 result"]
        C0 --> T0["transpose and contiguous<br/>full column copy"]
        T0 --> R0["planar_pack_rows"]
        R0 --> T1["transpose and contiguous<br/>full column output copy"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["New: bounded int32 tiles and direct column writes"]
        C1["values [n, cols]"] --> B1{"rows or columns?"}
        B1 -- "rows" --> T1["row-block tiles<br/>up to 8 MiB of int32 codes"]
        B1 -- "cols" --> T2["row tiles<br/>up to 8 MiB of int32 codes"]
        B1 -. "not divisible by 32" .-> E1["ValueError"]
        T1 --> S1["int32 plane shift and wrapping sum"]
        T2 --> S2["int32 plane shift and wrapping sum"]
        S1 --> D1["write destination row block"]
        S2 --> D2["write destination column groups"]
        D1 --> O1["one int32 result"]
        D2 --> O1
    end
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class E1 failure
```

| Mechanism | Before | After |
| --- | --- | --- |
| Row pack | Full `int64` input, plane, shift and sum tensors, then a full mask/cast copy | Up to 8 MiB `int32` input tiles; each plane is written directly into the preallocated `int32` result |
| Column pack | Full transposed input copy, row pack, then full transposed output copy | Row tiles of up to 8 MiB packed directly into the `[rows, n * bits // 32]` result |
| Plane arithmetic | `int64` shifts and sums, masked at the end | The same shifts and sums in `int32`; disjoint bit fields wrap without carries, preserving every output bit |
| Tile lifetime | Whole-call intermediates | One tile and its plane intermediates; released before the next tile |
| Retained state | None | None; shift vectors and tile slices are call-local |

The packers keep the same `gptq_p` layout and bitwise output for every width.
The byte-level regression compares against an independent NumPy layout
reference across 2/3/4/5/6/7/8-bit widths, row and column orientations, wide
inputs and multiple partial tiles. On the base commit the CUDA scratch tests
fail with 524-604 MiB peaks for a 4096 x 4096 matrix; the candidate peaks at
30.5-39.0 MiB (the returned packed plane plus at most a 32 MiB tile budget).
[Tests](../tests/test_planar_pack_scratch.py)

Measured with `scripts/bench_planar_pack_scratch.py` on a shared host with an
idle RTX 4090 (CUDA index 1, SM89), torch 2.15.0+cu132 and CUDA 13.2.  The
baseline arm emulates the previous full `int64`/transpose implementation; the
candidate arm is the shipped tile packer.  Both arms run in one process with
five alternating rounds of eight synchronized calls after two warmups.  Peak is
the `torch.cuda.max_memory_allocated` delta around one call.  The measured noise
floor was 3.0%, and every output was bitwise equal across arms.

Command:
`CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. /root/venv/bin/python scripts/bench_planar_pack_scratch.py --device cuda --rounds 5 --iters 8 --warmup 2`

| Shape | Bits / orientation | Peak before (MiB) | Peak after (MiB) | Median before (ms) | Median after (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| 4096 x 4096 | 3-bit rows | 524.00 | 30.50 | 2.294 | 0.441 |
| 4096 x 4096 | 3-bit cols | 588.00 | 30.50 | 2.440 | 0.555 |
| 4096 x 4096 | 5-bit rows | 532.00 | 35.00 | 2.331 | 0.446 |
| 4096 x 4096 | 5-bit cols | 596.00 | 35.00 | 2.478 | 0.558 |
| 4096 x 4096 | 7-bit rows | 540.00 | 39.00 | 3.366 | 0.641 |
| 4096 x 4096 | 7-bit cols | 604.00 | 39.00 | 3.515 | 0.816 |
| 4096 x 14336 | 3-bit rows | 1834.00 | 42.44 | 8.004 | 1.715 |
| 4096 x 14336 | 3-bit cols | 2058.00 | 45.45 | 8.585 | 1.881 |
| 4096 x 14336 | 5-bit rows | 1862.00 | 56.88 | 8.226 | 1.679 |
| 4096 x 14336 | 5-bit cols | 2086.00 | 59.95 | 8.821 | 1.892 |
| 4096 x 14336 | 7-bit rows | 1890.00 | 70.88 | 11.954 | 2.451 |
| 4096 x 14336 | 7-bit cols | 2114.00 | 73.95 | 12.597 | 2.772 |

The CPU `TorchDispatchMode` live-storage probe reports the same 524-604 MiB to
30.5-39.0 MiB reduction for the 4096 x 4096 cases.  CPU wall-clock samples were
unstable under the shared host load, so only the CUDA latency above is reported
as speed evidence.

## AAAC solver, capture and linear scratch

AAAC quantization and inference previously materialized full-width intermediate
planes around every stage: calibration squared the whole batch in FP64, scale
encoding padded the whole weight in FP64, the solver copied the weight to FP64
and sorted its normalized matrix with a multi-plane sort workspace, assignment
built full INT64 code matrices, the final objective decoded and widened the
whole layer, and `AAACLinear.forward` held an FP32 output beside its activation
dtype cast.  The revised path bounds each stage to row chunks or output tiles
while keeping the packed payload and forward results bitwise identical.

```mermaid
flowchart LR
    subgraph OLD["Old: full-width AAAC planes"]
        W0["weight"] --> WF0["full FP64 weight copy"]
        WF0 --> N0["full FP64 normalized matrix"]
        N0 --> S0["full FP64 stable-sort workspace"]
        N0 --> C0["full INT64 code matrix"]
        C0 --> P0["full FP32 decoded weight"]
        P0 --> D0["full FP64 diff and weighted planes"]
        B0["calibration batch"] --> BQ0["full FP64 rows and squared plane"]
        E0["weight"] --> EC0["full FP64 padded copy for scales"]
        T0["INT64 codes and table selector"] --> G0["INT64 gather and expanded scale plane"]
        G0 --> O0["full FP32 output, then cast"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["New: bounded AAAC scratch"]
        W1["weight rows"] --> C1["2M-element FP64 chunk"]
        C1 --> N1["owned FP64 normalized matrix"]
        N1 --> H1["16384-bin histogram"]
        H1 --> CAND1["target bins only"]
        CAND1 --> TAB1["initial tables"]
        N1 --> A1["one table distance plane at a time"]
        A1 --> PACK1["uint8 nibbles packed per chunk"]
        N1 --> U1["uint8 stable argsort and per-column segment sum"]
        PACK1 --> TILE1["1M-element decode tiles"]
        TILE1 --> OBJ1["500k-element FP64 objective chunks"]
        B1["calibration rows"] --> BC1["2M-element FP64 chunks"]
        E1["weight rows"] --> SC1["2M-element scale chunks"]
        T1["INT32 code and selector planes"] --> G1["in-place group-scale product"]
        G1 --> TILE2["bounded output-row tile"]
        TILE2 --> OUT1["activation-dtype output slice"]
    end
```

| Mechanism | Previous transient | Current lifetime |
| --- | --- | --- |
| `AAAC.add_batch` | Whole batch in FP64 plus a same-size squared plane | 2M-element FP64 row chunks summed into one per-column vector |
| `encode_scales` | Whole weight in FP64, padded by concatenation | 2M-element FP64 row chunks written into preallocated payload outputs |
| `_initial_tables` | Full FP64 stable sort and its multi-plane workspace | 16,384-bin histogram; only the bins holding the requested order statistics (at most 58) are collected and sorted; concentrated distributions fall back to the direct sort |
| `_assign` | Both tables' distances, codes and weighted planes at once; final full INT64 code matrix | One table distance plane at a time with in-place code buffers; final codes packed into uint8 nibbles per chunk |
| `_update_tables` | INT64 codes, stacked two-column source and sorted copy across table iterations | Uint8 stable bucket sort and per-column `segment_reduce`; gathered planes are released before the next reduction and per-chunk locals are dropped |
| Final decode and `aaac_objective` | Full FP32 decode, full FP64 difference and weighted planes | 1M-element decode tiles; 500k-element FP64 objective chunks (reused from the required decoded result in `aaac_solve`) |
| `AAACLinear.forward` | INT64 codes and selector, expanded scale plane, full FP32 output then dtype cast | INT32 codes and selector, in-place group-scale multiply, bounded output-row tile written directly into the activation-dtype output with FP32 bias added once per tile |

The packed indices, scales, BF16 tables, selection bitmap and decoded weight
remain bitwise identical to the previous implementation; the chunked FP64
objective matches the full reduction within `1e-12` relative error.  No dense
weight, decoded tile or solver plane is cached on the module or between calls.
The forward dtype contract and the deterministic ordering contract are
unchanged: the stable sort and `segment_reduce` keep tie order fixed, and the
linear output dtype still equals the activation dtype.

Measured with `scripts/bench_aaac_scratch.py` on an RTX 4090 (GPU 3, SM89,
torch 2.15.0+cu132) on a shared host whose load average was 180-244 during the
rounds.  Baseline and candidate ran in alternating separate processes; each
cell is the median of 3 rounds of 15 iterations after warm-up, and peak is the
synchronized `torch.cuda.max_memory_allocated` delta around one call.  Peak
includes the returned payload or output tensor.

| Case | Peak before (MiB) | Peak after (MiB) | Median before (ms) | Median after (ms) |
| --- | ---: | ---: | ---: | ---: |
| Solver `1024x1024`, `g=128`, `S=16`, `outer=3`, `inner=10` | 90.32 | 34.21 | 190.81 | 58.43 |
| `AAAC.add_batch` `1024x4096`, weighted FP32 | 128.04 | 30.56 | 0.631 | 0.650 |
| Forward `4096x4096` FP16 `g=128`, `S=16`, `M=1` | 28.13 | 16.12 | 3.504 | 3.378 |
| Forward `4096x4096` FP16 `g=128`, `S=16`, `M=16` | 28.59 | 16.47 | 3.742 | 3.454 |
| Forward `4096x4096` FP16 `g=128`, `S=16`, `M=2048` | 92.09 | 64.09 | 5.185 | 4.996 |
| Forward `4096x4096` BF16 `g=128`, `S=16`, `M=2048` | 92.09 | 64.09 | 5.341 | 5.078 |
| Forward `4096x4096` FP16 `g=16`, `S=4`, `M=2048` | 92.50 | 64.50 | 5.346 | 5.127 |

The decode and prefill medians stay within the shared-host noise floor or
improve; the solver is faster as well as smaller because its table update now
sorts uint8 bucket codes instead of INT64 keys.  `tests/test_aaac_scratch_memory.py`
pins the bounded peaks and bitwise parity: its memory nodes fail on the base
commit at 35.29 MiB (solver 640x640), 96.01 MiB (`add_batch` 1024x4096) and
28.63/32.62 MiB (linear forward `M=1`/`M=512` at 1024x1024), and pass after the
change.

## SliM-LLM solver and inference scratch

SliM-LLM's solver builds a FP32 working weight copy, searches SBA and SQC
candidates, and packs per-group codes; its portable linear decodes bounded
output-row tiles in FP32 before a GEMM.  Several intermediates were not bounded
by the existing decode tile: SBA held three full-width quantized planes plus a
concatenated candidate, encoding retained every group's INT64 codes until the
end of the loop, SQC evaluated all output rows at once for each tau block, and
prefill converted the whole activation batch to FP32 and staged a whole FP32
output before casting.

```mermaid
flowchart LR
    subgraph SOLVER_OLD["Old solver scratch"]
        A0["fit_slim_llm_weight"] --> B0["work FP32 copy"]
        A0 --> C0["separate quantized_weight FP32 plane"]
        A0 --> D0["SBA: 3 width planes + concat per p"]
        A0 --> E0["SQC: whole-row tau candidates"]
        A0 --> F0["codes list: INT64 for every group"]
        A0 --> G0["finiteness: full-size mask"]
    end
    subgraph FORWARD_OLD["Old forward scratch"]
        X0["SlimLLMLinear.forward"] --> F0A["whole-batch FP32 activation"]
        F0A --> O0["whole-batch FP32 output"]
        O0 --> C0A["cast to activation dtype"]
    end
```

```mermaid
flowchart LR
    subgraph SOLVER_NEW["New solver scratch"]
        A1["fit_slim_llm_weight"] --> B1["owned work plane reused as quantized_weight"]
        A1 --> D1["SBA: one mutable candidate plane"]
        A1 --> E1["SQC: row chunks capped at 4M FP32 elements"]
        A1 --> F1["streaming uint8 pack per group"]
        A1 --> G1["finiteness: 256K-element row chunks"]
        G1 -. nonfinite .-> X1["ValueError"]
        A1 --> H1["Hessian: release candidate before inverse"]
    end
    subgraph FORWARD_NEW["New forward scratch"]
        X1A["SlimLLMLinear.forward"] --> Q1{"rows <= 16?"}
        Q1 -- Yes --> D1A["decode FP32 staging"]
        Q1 -- No --> P1["prefill: 4M-element activation row chunks"]
        P1 --> W1["reused weight tile across chunks"]
        W1 --> O1["activation-dtype output with FP32 bias"]
    end
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class X1 failure
```

| Mechanism | Before | After |
| --- | --- | --- |
| SBA candidate search | Three full-width quantized planes plus `torch.cat` per candidate | One mutable candidate plane; the two swapped groups are quantized on demand |
| Quantized weight plane | Separate `torch.empty_like(work)` FP32 plane | `work` is reused as `quantized_weight`; error feedback reads each column before overwriting it |
| Packed codes | Per-group INT64 tensors retained in a list until the loop ends | Each group is packed into a preallocated `uint8` payload and released |
| SQC tau search | `tau_chunk x rows x columns` FP32 candidates for all output rows | Output rows are chunked so one candidate block is at most 4M FP32 elements |
| Finiteness validation | Full-size `isfinite` mask for weight, activation and Hessian | 256K-element first-axis chunks |
| Hessian factorization | Damped copy, Cholesky factor, inverse and upper factor overlapped; retry cloned while old copy lived | Candidate is released before inversion; retries rebuild from the source Hessian |
| Prefill forward | Whole-batch FP32 activation and FP32 output, then one cast | Rows chunked at 4M activation elements; prefill weight tiles cap at 2M elements; FP32 bias is added per tile and copied into the activation-dtype output |
| Decode forward | Full FP32 staging for the tiny batch | Kept for `rows <= 16`; prefill tile selection and row chunks apply above it |
| Processor replay | Solver FP32 plane held through optional `w_wq_diff` | Released immediately after the replay dtype cast |

Scratch contract:

- The solver keeps no decoded weight cache and returns only packed codes,
  group bits, FP16 scales/zeros, and the replay weight plane that the processor
  releases after casting.
- SBA's in-place candidate contains the same group values, in the same
  contiguous layout, as the old concatenated candidate; selected bit widths and
  KL scores are bitwise identical on CPU and CUDA.
- SQC row chunks are independent per output row, so scale and zero results are
  bitwise identical to the whole-row search; the finiteness chunks preserve the
  same ValueError on nonfinite input.
- Forward writes the activation-dtype output directly.  For `rows <= 16` the
  original single FP32 cast path is retained; above it, activation and weight
  tiles are bounded, the decoded weight tile is reused across row chunks, and
  the FP32 bias is added before the dtype copy.  Chunked and single-chunk
  outputs are bitwise identical to each other and to the dense FP32 oracle on
  CPU and CUDA.
- No environment switch, monkeypatch, regular-expression dependency or
  persistent dense weight cache is added; the forward dtype contract is
  unchanged.

Measured with [`scripts/bench_slim_llm_memory.py`](../scripts/bench_slim_llm_memory.py)
on an otherwise idle NVIDIA GeForce RTX 4090 (CUDA 13.2, torch 2.15.0+cu132,
CUDA device pinned by UUID to physical GPU 4 on a shared host; other agents ran
on other GPUs).  Peak is `torch.cuda.max_memory_allocated` delta around one
call; the solver peak includes the returned replay weight plane, and forward
scratch excludes the returned output bytes.  Medians are over five to seven
rounds after two to three warmups; latency on the shared host has several
percent run-to-run noise.

| Workload | Peak before | Peak after | Latency before | Latency after |
| --- | ---: | ---: | ---: | ---: |
| Solver `2048 x 4096`, tau 50 | 416.0 MiB | 288.0 MiB | 816.6 ms | 640.1 ms |
| Solver `4096 x 512`, tau 50 | 162.6 MiB | 76.6 MiB | 68.1 ms | 70.9 ms |
| Solver `8192 x 512`, tau 50 | 324.2 MiB | 85.5 MiB | 92.6 ms | 82.5 ms |
| Forward `4096 x 4096` g128, M=1 | 12.1 MiB | 12.1 MiB | 84.955 ms | 78.117 ms |
| Forward `4096 x 4096` g128, M=16 | 12.5 MiB | 12.5 MiB | 84.979 ms | 78.292 ms |
| Forward `4096 x 4096` g128, M=512 | 24.6 MiB | 20.6 MiB | 85.031 ms | 79.005 ms |
| Forward `4096 x 4096` g128, M=2048 | 64.0 MiB | 34.1 MiB | 86.819 ms | 41.327 ms |
| Forward `4096 x 4096` g128, M=8192 | 256.0 MiB | 34.1 MiB | 91.839 ms | 49.207 ms |

Small-M decode runs the unchanged single-cast path, so its peak is unchanged
and the latency difference is shared-host noise.  Prefill at M=2048 and M=8192
keeps one 2M-element weight tile and 4M-element activation chunks live, cutting
transient scratch by 3.8x to 7.5x while also reducing latency in this run.

The regression tests are in
[`tests/test_slim_llm_memory.py`](../tests/test_slim_llm_memory.py).  On the base
commit the four memory tests fail (`fit` full-size planes, SQC row scratch, and
the CPU/CUDA prefill forward plane checks); the six parity/oracle tests pass
both before and after, pinning bitwise selection, packing and forward outputs.

## AffineQuant codec, forward and trainer scratch

AffineQuant's packed codec, portable inference forward and block trainer each
materialized whole-projection planes that did not survive the call. The codec
cast packed rows to `int64` and expanded per-group scales back to full
`[rows, in_features]` planes; `AffineQuantLinear.forward` cast the entire
`in_features x in_features` inverse to FP32, built `(x - shift) @ inverse` in
one pass, accumulated output tiles in a list and concatenated them before the
output cast; `fake_quantize_weight` materialized every full-width intermediate
and the processor cloned clean inputs and replay kwargs before the trainer
cloned them again.

The current path keeps only bounded row or output-column tiles live and writes
into preallocated results. `encode_weight` and `decode_weight` stream rows in
`_CHUNK_ELEMENTS` slices, use `int32` stream unpacking, validate padding on the
final byte only, and expand group metadata over a reshaped group view instead
of a full column plane. `AffineQuantLinear.forward` casts the inverse in
column chunks, transforms rows in bounded chunks, subtracts the shift in place
on the FP32 activation copy, and fills one preallocated output in the input
dtype. The trainer computes the group grid once, runs the straight-through
quantizer in checkpointed row chunks, and reuses already prepared inputs and
targets when the clean stream is the same object.

```mermaid
flowchart LR
    subgraph OLD["Old: full-projection transient planes"]
        W0["weight [out, in]"] --> I0["full int64 packed stream"]
        I0 --> S0["full scale-column plane"]
        S0 --> D0["full decoded FP32 plane"]
        X0["input [rows, in]"] --> T0["full FP32 work and shifted planes"]
        T0 --> M0["full inverse FP32 cast"]
        M0 --> R0["full transformed plane"]
        R0 --> C0["per-tile output list"]
        C0 --> K0["full concatenation and dtype cast"]
        F0["fake quant"] --> Q0["all full-width intermediate planes"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["New: bounded row and column tiles"]
        W1["packed rows"] --> E1["encode row chunk"]
        E1 --> G1["grid scales and zeros"]
        G1 --> P1["packed codes and decoded slice"]
        P1 --> O1["preallocated payload"]
        P2["packed rows"] --> U1["unpack int32 row chunk"]
        U1 --> G2["grouped reshape decode"]
        G2 --> O2["preallocated decoded rows"]
        X1["input rows"] --> T1["FP32 row chunk and in-place shift"]
        T1 --> M1["inverse column tile"]
        M1 --> R1["transformed row/column slice"]
        R1 --> O3["preallocated output dtype"]
        F1["fake-quant chunk"] --> B1["checkpointed straight-through"]
        B1 --> O4["preallocated fake-quant output"]
    end
```

| Area | Previous lifetime | Current lifetime |
| --- | --- | --- |
| Codec stream packing | Full `int64` shifted, low/high and buffer planes per stream chunk | `int32` chunk and buffer planes, high byte only for widths whose bit span crosses a byte |
| Codec encode | Full `int16` codes plus full scale-column, code-cast and zero-column FP32 planes | Row chunks fill preallocated packed codes, scales, zero points and decoded output; group math runs over reshaped groups |
| Codec decode | Full `int64` unpacked codes and full FP32 scale/zero column planes | Row-chunk `int32` unpack into grouped reshape, cast directly into the requested dtype |
| `AffineQuantLinear.forward` | Full FP32 inverse cast, full shifted copy, full transformed plane, output chunk list and concatenated copy | Column-chunked inverse cast, row-chunked transform with in-place shift, preallocated output in the input dtype |
| Fake quant | Full-width scaled, rounded, clamped, code and product planes | Grid bounds computed once; checkpointed row chunks fill one preallocated output |
| Trainer inputs and kwargs | Processor cloned clean inputs and replay kwargs; trainer cloned them again | Clean inputs/targets reuse the trainer's prepared batches when identical; replay kwargs are cloned once by the trainer |

The codec and quantization math are bitwise identical to the previous full-plane
path, including fake-quant values and gradients across chunk boundaries. The
inference transform uses bounded GEMM tiles for large projections, so large
batch outputs are checked against an independent FP64 oracle within the
inference tolerance rather than bitwise against the previous GEMM shape. The
forward dtype contract, deterministic ordering and persistent packed storage are
unchanged: no decoded weight or FP32 inverse plane is cached between calls.

Measured with [`scripts/bench_affinequant_scratch.py`](../scripts/bench_affinequant_scratch.py)
on an NVIDIA GeForce RTX 4090 (48 GiB), torch 2.15.0+cu132, CUDA 13.2, GPU 0,
six alternating A/B rounds of three calls after warmup. `Peak` is the live
storage probe in MiB; latency is the alternating median in milliseconds. The
host was shared (other agents on other GPUs; load average about 28 during the
final run), and the benchmark reported a 3% noise floor.

| Case | Peak before (MiB) | Peak after (MiB) | Latency before (ms) | Latency after (ms) |
| --- | ---: | ---: | ---: | ---: |
| `encode_4096` | 299.48 | 101.93 | 10.264 | 3.203 |
| `decode_4096` | 385.03 | 96.21 | 2.561 | 0.965 |
| `forward_m1` | 116.21 | 32.05 | 3.963 | 3.913 |
| `forward_m16` | 116.66 | 32.64 | 4.056 | 3.969 |
| `forward_m4096` | 256.02 | 144.02 | 8.928 | 8.807 |
| `fake_quant_4096` | 517.28 | 125.28 | 2.733 | 2.506 |
| `trainer_2048` | 565.62 | 466.88 | 248.971 | 252.987 |

The CUDA `max_memory_allocated` deltas were 116.21 -> 40.18 MiB at `M=1`,
116.66 -> 40.77 MiB at `M=16`, 264.14 -> 152.14 MiB at `M=4096`, and
565.59 -> 498.85 MiB for the trainer. Inference latency stayed within the
shared-host noise floor at `M=1`, `M=16` and `M=4096`. The codec and fake
quantizer are faster as well as smaller. The trainer's measurement window
includes the AdamW step and remained within noise.

The peak bounds and parity checks are in
[`tests/test_affinequant_scratch_memory.py`](../tests/test_affinequant_scratch_memory.py).
On the base commit the eight peak nodes fail at their peak assertions (for
example 187.4 MiB encode, 116.2 MiB `M=1` forward, 129.3 MiB fake quant and
141.6 MiB trainer against 70, 60, 90 and 130 MiB bounds); the parity nodes
exercise the chunked path against the full formula and an FP64 oracle.

## QUIK codec, forward and quantization scratch

QUIK's packed `quik-v1` layout stores low-bit codes, row scales, the kept
full-precision tail, the column permutation and the activation row sum.  The
quantizer, codec and portable `QUIKLinear` kernel previously allocated several
full-layer planes beside the payload:

* `pack_codes` widened the whole code matrix to INT64 twice and packed a full
  INT64 plane before casting to INT32.
* `decode_quik_rows` built full FP64 low, kept, permuted and scatter planes
  before casting to the requested dtype, even for FP32 targets.
* `compute_row_scales` and `quantize_codes` widened full weights to FP64 and
  scanned the full matrix for finiteness before reducing.
* `QUIK._calibrated_payload` built the permuted working weight and Hessian by
  triple advanced-indexing copies, kept both Hessians and the Cholesky factor
  alive through the column loop, and `_make_payload` held full FP64 difference
  and square planes for the reported loss.
* `QUIKLinear` A16 cast the whole input to FP32 before its output-column tiles;
  A4 materialized full FP64 `x_low` and FP32 `e`/`origin`/`x_kept` planes for
  every token, with a second FP32 plane for each broadcast product.

```mermaid
flowchart LR
    subgraph OLD["Before: full-layer transient planes"]
        P0["pack_codes: full INT64 codes and padded planes"] --> P1["shift, sum, cast to INT32"]
        D0["decode_quik_rows: full FP64 low, kept, scatter and cast"] --> D1["decoded tile"]
        Q0["compute_row_scales / quantize_codes: full FP64 planes"] --> Q1["row scales or INT8 codes"]
        F0["A4 forward: full FP64 x_low plus FP32 e, origin and x_kept"] --> F1["FP32 dot products"]
        F1 --> F2["dtype output"]
        A0["A16 forward: full FP32 flat32"] --> A1["FP32 linear per output tile"]
        W0["quantize: triple-gather working weight and Hessian"] --> W1["full FP32 working and factor"]
        W1 --> W2["full FP64 loss planes"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: bounded row chunks"]
        P1["pack_codes: 4M-value row chunks"] --> P2["write packed INT32 slice"]
        D1["decode_quik_rows: 4M-value row chunks"] --> D2{"target dtype is FP32?"}
        D2 -- yes --> D3["FP32 code times scale; one rounding"]
        D2 -- no --> D4["FP64 code times scale, then cast"]
        D3 --> D5["write decoded slice"]
        D4 --> D5
        Q1["compute_row_scales / quantize_codes: 4M-value row chunks"] --> Q2["write row slice"]
        F1["A4 forward: 2^22 activation chunks, 2^23 row chunks"] --> F2["reuse FP32 y and tmp buffers"]
        F2 --> F3["write output slice"]
        A1["A16 forward: 2^25-value row chunks"] --> A2["cast input chunk once"]
        A2 --> A3["decode output tile, matmul, write slice"]
        W1["quantize: chunked weight and Hessian gathers"] --> W2["release Hessian before factor; release factor and working before loss"]
        W2 --> W3["chunked scatter and FP64 loss"]
        Q1 -. nonfinite weight or scale .-> E["ValueError"]
        W3 -. nonfinite quantized weight .-> E
    end
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class E failure
```

| Stage | Before | After | Retained after call |
| --- | --- | --- | --- |
| `pack_codes` | Full INT64 code and padded planes, full packed INT64 plane | 4M-value row chunks write directly into the preallocated INT32 words | Packed words only |
| `decode_quik_rows` | Full FP64 low, kept, scatter and cast planes | 4M-value row chunks; FP32 targets compute one FP32 rounding plane, narrower targets keep FP64 until the final cast | Returned dtype plane |
| `compute_row_scales` / `quantize_codes` | Full FP64 abs/quotient planes and a full finiteness scan | 4M-value row chunks; finiteness checked per source-dtype chunk | Row-scale vector or INT8 codes |
| `QUIK._calibrated_payload` | Triple-gather FP32 weight and Hessian; Hessian, factor and working weight live through the loss; full FP64 loss planes | Chunked gathers; original and permuted Hessians, factor and working weight released before payload loss; chunked scatter and FP64 loss | `QUIKQuantResult` payload only |
| `QUIKLinear` A16 | Full FP32 input cast beside each decoded output tile | Input cast and matmul row chunks capped at `2^25` values (128 MiB FP32); shapes within one chunk keep the single GEMM | Output only |
| `QUIKLinear` A4 | Full FP64 `x_low`, FP32 `e`, `origin` and `x_kept`, per-tile broadcast temporaries | `2^22`-value activation sub-chunks, `2^23`-value row chunks, reused FP32 `y` and `tmp` buffers | Output only |
| `QUIK.process_batch` | Full activation abs plane for the column maximum | Row-chunked column maximum | Per-device activation partial |

`QUIKLinear` still retains only the `quik-v1` packed buffers, scales, kept
tail, permutation, row sum and canonical bias.  No decoded weight, FP64
activation plane or loss plane survives the call; the only new buffers are
call-local row-chunk scratch and the bounded `2^25`-value input cast budget.

### Measurement and tests

Measured on a shared host with `CUDA_VISIBLE_DEVICES=4` on an NVIDIA GeForce
RTX 4090 (48 GiB reported), Torch `2.15.0+cu132`, Python 3.14.4, and
`tests/benchmark/bench_quik_memory.py --rounds 9` on a `4096 x 4096` FP16
projection (`bits=4`, `kept=256`, `M` rows).  Peak is the live allocator delta
around one call excluding resident inputs; latency is the median of
synchronized rounds after warmup.  The host was shared (load average 8-104 on
320 cores) and GPU 4 was used by other agents during part of the session.

| CUDA case | Peak before | Peak after | Peak change | Latency before | Latency after |
| --- | ---: | ---: | ---: | ---: | ---: |
| `codec_pack` | 375.00 MiB | **111.48 MiB** | -70.3% | 0.684 ms | 0.411 ms |
| `codec_decode_f32` | 463.03 MiB | **125.03 MiB** | -73.0% | 1.041 ms | 0.348 ms |
| `codec_scales` | 240.00 MiB | **32.04 MiB** | -86.7% | 0.561 ms | 0.529 ms |
| `codec_codes` | 360.03 MiB | **111.01 MiB** | -69.2% | 0.731 ms | 0.443 ms |
| `forward_a16_m1` | 36.02 MiB | 36.02 MiB | 0% | 1.448 ms | 1.315 ms |
| `forward_a16_m4096` | 136.00 MiB | 136.00 MiB | 0% | 3.656 ms | 3.137 ms |
| `forward_a16_m8192` | 236.00 MiB | 236.00 MiB | 0% | 5.821 ms | 5.513 ms |
| `forward_a16_m16384` | 436.00 MiB | **300.00 MiB** | -31.2% | 10.896 ms | 11.074 ms |
| `forward_a4_m1` | 49.14 MiB | 48.06 MiB | -2.2% | 0.500 ms | 0.506 ms |
| `forward_a4_m4096` | 213.53 MiB | **123.27 MiB** | -42.3% | 4.402 ms | 4.315 ms |
| `forward_a4_m8192` | 380.09 MiB | **155.27 MiB** | -59.2% | 8.693 ms | 8.615 ms |
| `forward_a4_m16384` | 743.09 MiB | **219.27 MiB** | -70.5% | 17.992 ms | 17.061 ms |
| `quantize_rtn` | 685.10 MiB | **235.08 MiB** | -65.7% | 3.440 ms | 2.492 ms |
| `quantize_calibrated` | 883.17 MiB | **337.20 MiB** | -61.8% | 228.477 ms | 241.337 ms |

CPU (`1024 x 1024`, `torch.set_num_threads(8)`, five rounds, shared host)
shows the same bounded peaks on small shapes: `codec_decode_f32`
28.95 -> 11.76 MiB (3.17 -> 0.49 ms), `codec_scales`
15.00 -> 7.52 MiB, `forward_a16_m2048` 36.95 -> 20.00 MiB
(14.18 -> 12.03 ms), `forward_a4_m2048` 56.10 -> 31.78 MiB
(28.94 -> 16.07 ms) and `quantize_rtn` 42.84 -> 31.21 MiB
(17.73 -> 12.49 ms).  At this smaller shape some codec helpers fall below the
4M-value chunk budget, so their single-chunk peaks stay close to the old
values (for example `codec_pack` 23.44 -> 23.91 MiB and `codec_codes`
22.51 -> 23.45 MiB); shared-host latency for those two helpers was slower
and noisy (`codec_pack` 2.48 -> 3.45 ms, `codec_codes` 5.08 -> 5.94 ms).

Quantized payload tensors (`codes`, `scales`, `kept_weight`, `perm`,
`inv_perm`, `rows_sum`, `quantized_weight` and `avg_loss`) remain bitwise
identical to the previous implementation at `1024 x 1024` and `4096 x 4096`.
The FP32 decode fast path and the A16 forward remain bitwise identical to the
FP64 decode and previous forward on the tested shapes.  A4 forward is bitwise
identical to the rebased base at `1024 x 1024` (`M=1024`) and `4096 x 4096`
(`M=4096`) even where the row budget splits the GEMM; larger-M prefill was
checked against the FP64 oracle rather than for bitwise identity.  The chunked
FP64 loss sum matches the full-plane value bitwise on the tested shapes.

The regression suite is
[tests/test_quik_memory.py](../tests/test_quik_memory.py).  It pins CPU and
CUDA peaks for codec, A16/A4 forward, RTN and calibrated quantization, checks
chunked bitwise parity against independent full-plane formulas, and checks the
FP64 A16/A4 oracle with forced row chunks.  On base `a7df33383`, 10 of its 11
tests fail at the intended peak assertions (the CUDA A16 forward control keeps
the same peak); all 11 pass on the branch.  The affected suite
`tests/test_quik.py tests/test_quik_codec.py tests/test_quik_linear.py
tests/test_quik_e2e.py` reports 81 passed and 2 hardware skips; including
`tests/test_quik_memory.py` the combined run reports 92 passed and 2 hardware
skips.  The benchmark harness is
[tests/benchmark/bench_quik_memory.py](../tests/benchmark/bench_quik_memory.py).

```bash
# CUDA and CPU measurements (run the same command in base and branch trees):
CUDA_VISIBLE_DEVICES=4 PYTHONPATH=$PWD /root/venv/bin/python \
  tests/benchmark/bench_quik_memory.py --device cuda --size 4096 \
  --ms 1,16,1024,4096,8192,16384 --rounds 9
PYTHONPATH=$PWD /root/venv/bin/python \
  tests/benchmark/bench_quik_memory.py --device cpu --size 1024 \
  --ms 1,16,1024,2048 --rounds 5 --skip-calibrated

# Affected tests:
CUDA_VISIBLE_DEVICES=4 PYTHONPATH=$PWD /root/venv/bin/python -m pytest \
  tests/test_quik.py tests/test_quik_codec.py tests/test_quik_linear.py \
  tests/test_quik_e2e.py tests/test_quik_memory.py -q -rs
```

Limitations: ROCm, MPS and other GPU architectures were not run here.  The
CPU latencies were collected on a shared host and are not a controlled
single-tenant benchmark.  A16 prefill peaks are unchanged while the input cast
fits in one `2^25`-value chunk (up to `M=8192` at `K=4096`) and fall once it
does not.  A4 prefill above the row budget splits the GEMM along `M`, which can
change low output bits within the oracle tolerance.  Chunk budgets are module
constants, not environment switches, and no dense weight or decoded plane is
cached between calls.

## MixLLM quantization and inference scratch

MixLLM's global salience pass and output-channel mixed-precision quantizer
previously widened whole layers to FP64 and retained decoded planes beside the
packed payload; its portable linear staged whole-batch FP32 activations and an
FP32 output before the final dtype cast.

```mermaid
flowchart LR
    subgraph OLD["Before: full-layer transient planes"]
        Q0["MixLLM.quantize: full FP64 weight"] --> Q1["full FP64 low and high decoded rows"]
        Q1 --> Q2["full FP64 scatter plane and dtype cast"]
        C0["low_bit_delta: full FP64 weight, codes and decoded rows"] --> C1["full FP64 delta"]
        S0["collect_mixllm_scores: full FP64 weight gradient, delta copy and product"] --> S1["per-row salience"]
        F0["MixLLMLinear.forward: full FP32 activation"] --> F1["FP64 tile decode then FP32 tile"]
        F1 --> F2["full FP32 output, bias add and dtype cast"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: bounded row chunks and direct dtype output"]
        Q1["MixLLM.quantize: 3M-element source row chunks"] --> Q2["one FP64 trial plane per clipping ratio"]
        Q2 --> Q3["write packed codes, scales and zeros directly"]
        Q2 --> Q4["cast each replay chunk into the source-dtype plane"]
        C1["low_bit_delta: 3M-element FP64 row chunks"] --> C2["write returned FP64 delta"]
        S1["collect_mixllm_scores: 1M-element output-row chunks"] -->|standard W4 callback| S2["recompute row-slice delta on device"]
        S1 -->|arbitrary callback| S4["precompute full FP64 delta on host"]
        S4 --> S2
        S2 --> S5["bounded weight gradient and product"]
        S5 --> S3["per-row salience"]
        F3["MixLLMLinear.forward"] --> F4{"rows <= 16?"}
        F4 -- yes --> F5["decode: one FP32 staging pass"]
        F4 -- no --> F6["prefill: 16M-element FP32 activation chunks"]
        F6 --> F7["decode one 2**20-value weight tile per chunk"]
        F7 --> F8["add gathered FP32 bias and write dtype output"]
        Q4 -. nonfinite weight or replay .-> X["ValueError"]
        Q3 --> X
    end
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class X failure
```

| Mechanism | Before | After | Retained after call |
| --- | --- | --- | --- |
| Quantization | Full FP64 source weight, per-row-set FP64 decoded planes, a full FP64 scatter plane and per-ratio full-layer FP64 codes/decoded planes | 3M-element FP64 row chunks; one reused FP64 trial plane per clipping ratio; packed and replay outputs filled chunk-wise | Packed payload, indices, bias and replay weight |
| Low-bit delta | Full FP64 weight, code and decoded planes beside the returned FP64 delta | 3M-element FP64 row chunks write into the returned delta plane | Returned FP64 delta |
| Salience scoring | Full `[O, K]` FP64 weight gradient, full host delta plane, device delta copy and elementwise product per projection | 1M-element output-row chunks; standard row-local W4 callbacks recompute each delta slice on device, while arbitrary callbacks keep full-input precompute | Per-row FP64 score accumulation; arbitrary-callback deltas only during collection |
| Forward decode | FP64 tile decode then FP32 cast; full FP32 output and final cast | FP32 decode for forward; FP32 staging and output retained only for at most 16 rows | Packed buffers, canonical bias, returned output |
| Forward prefill | Whole-batch FP32 activation and FP32 output before one cast | 16M-element FP32 activation chunks, `2**20`-value weight tiles, gathered FP32 bias and direct activation-dtype output | Packed buffers, canonical bias, returned output |

Scratch contract:

- `_ROW_CHUNK_ELEMENTS` bounds quantizer and `low_bit_delta` FP64 work to 3M
  elements. The clipping loop reuses one trial plane and removes the unused
  best-ratio plane; packed codes, FP16 scales, uint8 zeros, row indices and the
  replay weight remain bitwise identical to the full-plane implementation.
- `_SCORE_CHUNK_ELEMENTS` bounds the collector's weight-gradient, delta and
  product planes to 1M elements. For the standard row-local W4 callback, the
  collector recomputes each delta slice from the unchanged source weight row
  slice and never retains a full host delta plane. Arbitrary callbacks still
  receive the whole weight once. Scores, ties and global row choices match the
  full-plane path bitwise across partial chunks, multiple projections and
  repeated calls.
- Forward decodes FP32 targets directly because an integer code times an FP16
  scale is exactly representable in FP32; FP64 remains the fallback for other
  requested `dequantize_weight` dtypes. `decode_w4_codes` and `decode_w8_codes`
  are bitwise identical between the FP32 and FP64-to-FP32 paths.
- The small decode path is unchanged except for the direct FP32 decode. Large
  prefill chunks activation and partial planes at 16M FP32 elements, keeps one
  weight tile live, gathers bias by original output-row index, and writes the
  activation-dtype output directly. Chunked and single-chunk prefill agree
  within floating GEMM tolerance and match the FP64 oracle; no dense weight
  cache or environment switch is introduced.

Measured with [`scripts/bench_mixllm_memory.py`](../scripts/bench_mixllm_memory.py)
on an otherwise idle NVIDIA GeForce RTX 4090 (CUDA 13.2, torch 2.15.0+cu132,
GPU 3 pinned by `CUDA_VISIBLE_DEVICES=3` on a shared host).  Peak is
`torch.cuda.max_memory_allocated` around one call; forward scratch excludes the
returned output bytes, while quantization peak includes the returned packed and
replay planes.  Latency is the median of 12 synchronized rounds after two
warmups.  The shared host can add run-to-run noise.

| Workload | Peak before | Peak after | Peak change | Latency before | Latency after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quantize `4096 x 4096` | 576.4 MiB | **206.2 MiB** | -64.2% | 25.831 ms | 21.934 ms |
| Forward `4096 x 4096`, M=1 | 25.1 MiB | **13.1 MiB** | -47.8% | 1.394 ms | 1.102 ms |
| Forward `4096 x 4096`, M=4 | 25.2 MiB | **13.1 MiB** | -48.0% | 1.474 ms | 1.134 ms |
| Forward `4096 x 4096`, M=16 | 25.4 MiB | **13.4 MiB** | -47.2% | 1.442 ms | 1.137 ms |
| Forward `4096 x 4096`, M=512 | 37.1 MiB | **21.0 MiB** | -43.4% | 1.429 ms | 1.383 ms |
| Forward `4096 x 4096`, M=2048 | 73.1 MiB | **46.1 MiB** | -36.9% | 3.742 ms | 3.167 ms |
| Forward `4096 x 4096`, M=8192 | 256.0 MiB | **80.1 MiB** | -68.7% | 10.738 ms | 9.801 ms |

The regression suite is
[`tests/test_mixllm_memory.py`](../tests/test_mixllm_memory.py).  On the base
commit, all eight bounded-memory cases fail at the intended peak assertions
(27 full-size FP64 planes in quantization, 8 in `low_bit_delta`, 2/3 in the
collector, and one full FP32 activation plane in prefill forward).  On this
branch the 17 new tests pass alongside the existing MixLLM suite; CPU and CUDA
are covered for the quantizer, delta, collector, prefill memory bound and
oracle parity, and FP16/BF16/FP32 forward outputs are checked against the FP64
oracle.

```bash
# CUDA measurements against a baseline checkout:
CUDA_VISIBLE_DEVICES=3 /root/venv/bin/python \
  scripts/bench_mixllm_memory.py --rounds 12 \
  --baseline-root /root/gptqmodel-agents/r11/mixllm-base

# Affected tests:
CUDA_VISIBLE_DEVICES=3 /root/venv/bin/python -m pytest \
  tests/test_mixllm.py tests/test_mixllm_gpu.py \
  tests/test_mixllm_memory.py -q
```

Limitations for the quantization and forward measurements above: ROCm, MPS and
other GPU architectures were not run there.  Large prefill row chunks change
the GEMM `M`, so split-chunk outputs can differ from the single-chunk result by
a few output ULPs while staying inside the FP64 oracle tolerance.  Quantized
payloads, delta planes and salience scores remain bitwise identical.

### MixLLM salience calibration host memory

The collector previously precomputed one full FP64 delta per projection on the
host and copied row slices back to the device for every sequence. The standard
W4 callback is row-local, so the collector now recomputes each bounded row
slice from the unchanged source weight inside the existing scoring chunk loop.
Arbitrary callbacks still receive the full weight once.

Measured on the same four-projection, 4096 x 2048 workload with four
eight-token sequences, after a warmup run and with `low_bit_delta` as the
callback. Host peak RSS delta is the `VmHWM` change across the collector call;
GPU peak is `torch.cuda.max_memory_allocated` above the pre-call allocation;
wall time is the median of three synchronized runs.

| Metric | Before | After |
| --- | ---: | ---: |
| Host peak RSS delta | 256.4 MiB | **25.0 MiB** |
| CPU-to-device delta transfer | 1,073,741,824 B | **0 B** |
| GPU peak allocation | 224.8 MiB | **48.8 MiB** |
| Median wall time | 0.172 s | **0.044 s** |

The table reports the CUDA run. A ROCm run on the same workload measured
206.2 -> 10.2 MiB host peak, 1,073,741,824 -> 0 B transfer, 224.8 -> 80.8 MiB
GPU peak, and 0.132 -> 0.076 s median wall time. The standard path trades
per-sequence delta recomputation for bounded host and device scratch;
arbitrary callbacks retain the previous full-input behavior.

## FlatQuant codec and forward scratch

FlatQuant's packed codec and portable inference forward previously held
whole-projection planes beside the packed payload.  The pre-change forward
(`gptqmodel/nn_modules/qlinear/flatquant.py:478`) copied the activation to
FP32, scaled it into a second full plane, ran the Kronecker transform through
two more full planes, quantized activations through full normalized/code/output
planes, accumulated output tiles in a list, concatenated them into an FP32
plane, and then cast the concatenation.  The codec
(`gptqmodel/quantization/flatquant_codec.py:225`, `:288`, `:437`) widened
packed row chunks to INT64 and materialized several full INT64 planes per
chunk, and `dequantize_weight` (`flatquant.py:453`) concatenated decoded tiles
into a second full weight plane.

```mermaid
flowchart LR
    subgraph OLD["Before: full-plane transform, activation and output scratch"]
        X0["input rows"] --> W0["full FP32 work plane"]
        W0 --> S0["full scaled plane"]
        S0 --> K0["full Kronecker intermediate"]
        K0 --> A0["full normalized, code and result planes"]
        A0 --> T0["output tile list"]
        T0 --> C0["full FP32 concatenation and cast"]
        P0["packed code rows"] --> U0["full INT64 unpack planes"]
        U0 --> D0["full decoded weight plane"]
        E0["decoded tiles"] --> L0["full concatenated weight"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: owned activation and bounded row/output tiles"]
        X1["input rows"] --> W1["owned FP32 work plane"]
        W1 -->|"in-place channel scale"| S1["scaled work"]
        S1 --> K1["first Kronecker matmul"]
        K1 --> R1["release scaled work"]
        R1 --> K2["second matmul"]
        K2 --> A1["in-place activation row tiles"]
        A1 --> O1["preallocated output dtype"]
        P1["packed code rows"] --> U1["int32 row chunk"]
        U1 --> D1["bounded decoded weight tile"]
        D1 --> O1
        O1 --> Y1["returned output"]
    end
```

| Scratch | Before | After |
| --- | --- | --- |
| Transform input | Separate full FP32 copy plus full scaled copy | One owned FP32 work plane scaled in place and released before the second matmul |
| Activation quantization | Full normalized, rounded-code and result planes | One `2^20`-value row chunk in place in the FP32 transformed buffer |
| Forward output | Per-tile FP32 list, full FP32 concatenation and final dtype cast | One preallocated output in the input dtype; bias added per tile in FP32 |
| Codec pack/unpack | INT64 shifted, byte-buffer and unpacked planes per row chunk | INT32 row-chunk planes; decode consumes the INT32 chunk directly |
| `dequantize_weight` | Tile list plus full concatenated FP32 weight | One preallocated decoded output filled tile by tile |

The codec stream operations, activation quantization and output cast are
bitwise identical to the previous full-plane path; the Kronecker matmul shapes
and reduction order are unchanged.  No decoded weight, transformed activation
or expanded payload plane is retained beyond the returned result.  The forward
dtype contract and packed persistent storage are unchanged.

Measured with [`scripts/bench_flatquant_scratch.py`](../scripts/bench_flatquant_scratch.py)
on an NVIDIA GeForce RTX 4090 (48 GiB), torch 2.15.0+cu132, CUDA 13.2, Python
3.14.4, GPU 0 (`CUDA_VISIBLE_DEVICES=0`), six alternating A/B rounds of three
calls after warmup, on a shared host (load average about 14).  Peak is the live
storage probe in MiB; latency is the alternating median in milliseconds.  The
`bench_ab.py --self-check` noise floor was 3.0%; per-case noise is shown.

| Case | Peak before | Peak after | Latency before | Latency after | Noise | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `encode_4096` | 140.57 MiB | 114.55 MiB | 59.435 ms | 59.377 ms | 3.0% | within noise |
| `decode_4096` | 136.19 MiB | 90.17 MiB | 2.220 ms | 1.622 ms | 3.0% | 1.37x faster |
| `forward_m1` | 56.27 MiB | 20.10 MiB | 2.856 ms | 2.424 ms | 3.0% | 1.18x faster |
| `forward_m16` | 56.72 MiB | 20.45 MiB | 2.961 ms | 2.497 ms | 13.4% | 1.19x faster |
| `forward_m512` | 71.74 MiB | 32.08 MiB | 2.905 ms | 2.641 ms | 8.0% | 1.10x faster |
| `forward_m2048` | 128.08 MiB | 68.08 MiB | 4.963 ms | 4.464 ms | 3.0% | 1.11x faster |
| `dequantize_4096` | 128.00 MiB | 84.03 MiB | 3.034 ms | 2.550 ms | 3.0% | 1.19x faster |

CUDA `max_memory_allocated` deltas match the live peaks except for
`forward_m2048`, where they are `136.17 -> 72.17 MiB`.  The model shape is a
`4096 x 4096` projection with 4-bit codes, 4-bit activations, `group_size=128`,
FP16 activations and FP32 bias.

The regression suite is
[`tests/test_flatquant_scratch_memory.py`](../tests/test_flatquant_scratch_memory.py).
It pins CPU and CUDA peaks for codec and forward, compares forward outputs
bit-for-bit with the pre-change full-plane path and an FP64 oracle across FP32,
FP16 and BF16, forces multiple activation and decode tiles, checks decoded
dtype variants, and checks tiled `dequantize_weight` against concatenation.
On base `5c06f55a9` the four peak
nodes fail at the intended assertions (2048 codec encode 74.4 MiB against 60
MiB, forward `M=1` 56.1 MiB against 35 MiB; direct 4096 probes show decode at
136.2 MiB); all 26 nodes pass on the branch.  The six affected FlatQuant test
files report 191 passed with the same CPU/CUDA coverage and no hardware skips.

```bash
# Peak and A/B measurements (run in this tree with the base worktree available):
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD /root/venv/bin/python \
  scripts/bench_flatquant_scratch.py --baseline-root /path/to/base-worktree \
  --device cuda:0 --rounds 6 --iters 3

# Targeted tests:
PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=0 /root/venv/bin/python -m pytest -q \
  tests/test_flatquant_scratch_memory.py tests/test_flatquant_codec.py \
  tests/test_flatquant_kernel.py tests/test_flatquant_solver.py
```

Limitations: ROCm, MPS, CPU-only CI and other GPU architectures were not run.
The host was shared, so latency is not a single-tenant benchmark.  Forward
latency improved here, but the required outcome is the bounded peak; the
quantized GEMM shapes are unchanged.  The benchmark script requires a base
checkout path because it loads the pre-change modules in the same process.

## Tenstorrent block-float prefill and dense fallback scratch

`TTBlockfloatLinear` keeps packed `codes` and `exponents` as its persistent
state and expands a weight only for the duration of one forward call.  Three
transient allocations still grew with the layer or the batch:

* the CUDA cuBLAS prefill path allocated one FP32 result buffer for all `M`
  rows beside the expanded `N x K` weight (`M * N * 4` bytes, 128 MiB at
  `M = 8192, N = 4096`);
* the no-cuBLAS fused fallback allocated the whole expanded weight
  (`N * K * sizeof(T)`, 112 MiB for an `N = 14336, K = 4096` bf16 layer);
* the portable dense fallback decoded every output row to FP32 before
  `F.linear`, holding the full FP32 weight (64 MiB for 4096 x 4096) beside the
  FP32 output and then casting the whole result to the activation dtype.

The cuBLAS path now splits the batch into row tiles of at most 1024 rows
(128-row aligned) under a 64 MiB FP32-result budget while dequantising the
weight once per call.  When the fused fallback needs a dense weight workspace
(batches taller than one 128-row tile), it tiles output columns into at most
4096 columns (128-column aligned) under a 32 MiB weight-workspace budget;
smaller batches keep the shared-memory path without a workspace.  The dense
fallback decodes and multiplies output-row tiles under a 32 MiB weight budget
and writes the activation dtype directly.  Every tile is per-call scratch; no
decoded weight or tile survives the forward.

```mermaid
flowchart LR
    subgraph OLD_GPU["Before: whole-batch CUDA scratch"]
        X0["x: M x K"] --> L0["blockfloat_linear"]
        L0 --> W0["expanded weight: N x K"]
        L0 --> C0["FP32 result: M x N"]
        W0 --> G0["one cuBLAS GEMM"]
        C0 --> G0
        G0 --> E0["bias epilogue to output"]
        L0 --> F0["fused fallback: expanded weight N x K"]
        F0 --> K0["MMA over all output columns"]
    end
    subgraph OLD_CPU["Before: full dense fallback"]
        D0["_dense_linear"] --> WD0["decode full FP32 weight"]
        D0 --> O0["FP32 linear output"]
        WD0 --> O0
        O0 --> CD0["cast full output to activation dtype"]
    end
```

```mermaid
flowchart LR
    subgraph NEW_GPU["After: bounded CUDA tiles"]
        X1["x: M x K"] --> L1["blockfloat_linear"]
        L1 --> W1["expanded weight: N x K once"]
        L1 --> R1["row tiles at most 1024 rows, FP32 at most 64 MiB"]
        R1 --> G1["cuBLAS GEMM per row tile"]
        W1 --> G1
        G1 --> E1["bias epilogue writes out slice"]
        L1 --> C1["fallback column tiles at most 4096 columns, weight at most 32 MiB"]
        C1 --> K1["MMA per column tile"]
    end
    subgraph NEW_CPU["After: bounded dense fallback"]
        D1["_dense_linear"] --> T1["output-row tile at most 32 MiB"]
        T1 --> WD1["decode weight tile"]
        T1 --> O1["FP32 linear tile"]
        WD1 --> O1
        O1 --> CD1["cast and write output slice"]
    end
```

| Scratch | Before | After | Lifetime |
| --- | --- | --- | --- |
| CUDA cuBLAS FP32 result | `M * N * 4` bytes; 128 MiB at `M=8192, N=4096` | row tile at most 1024 rows and 64 MiB; 16 MiB at `N=4096` | per call |
| CUDA cuBLAS expanded weight | `N * K * sizeof(T)` once | unchanged: layer-sized, dequantised once per call | per call |
| CUDA fused-fallback weight | `N * K * sizeof(T)`; 112 MiB at `N=14336, K=4096` | column tile at most 4096 columns and 32 MiB | per call |
| CPU dense-fallback weight | full FP32 weight; 64 MiB at 4096 x 4096 | 32 MiB output-row tile | per call |
| CPU dense-fallback output | full FP32 output then cast | activation dtype written per tile | per call |

The row and column splits preserve per-element arithmetic: output rows and
columns are independent, the expanded weight is still dequantised once per
call, bias is still added in FP32 before the single output rounding, and the
forward dtype is unchanged.  The 64 MiB row cap and 32 MiB weight caps are
module constants, not environment switches.

### Measurement and tests

Measured on a shared host with `CUDA_VISIBLE_DEVICES=3` on an NVIDIA GeForce
RTX 4090, Torch `2.15.0+cu132`, Python 3.14.4, and
`scripts/bench_tt_blockfloat_scratch.py --baseline-root ../tt_blockfloat_base`.
GPU scratch is the private-pool reserved delta around the first call in a
fresh process (including pool rounding and runtime overhead); latency is the
median of synchronized CUDA-event batches.  CPU scratch is the profiler's
peak live allocation; CPU latency uses eight threads on the shared host.

| Case | Scratch before | Scratch after | Latency before | Latency after |
| --- | ---: | ---: | ---: | ---: |
| CUDA cuBLAS `M=1, N=K=4096` | 76.0 MiB | 76.0 MiB | 0.037 ms | 0.037 ms |
| CUDA cuBLAS `M=16, N=K=4096` | 76.0 MiB | 76.0 MiB | 0.040 ms | 0.040 ms |
| CUDA cuBLAS `M=2048, N=K=4096` | 76.0 MiB | 76.0 MiB | 0.430 ms | 0.325 ms |
| CUDA cuBLAS `M=4096, N=K=4096` | 108.0 MiB | **76.0 MiB** | 0.859 ms | 0.619 ms |
| CUDA cuBLAS `M=8192, N=K=4096` | 172.0 MiB | **76.0 MiB** | 1.663 ms | 1.233 ms |
| CUDA cuBLAS `M=2048, N=14336, K=4096` | 236.0 MiB | **204.0 MiB** | 1.598 ms | 1.576 ms |
| CUDA fallback `M=512, N=14336, K=4096` | 128.0 MiB | **32.0 MiB** | 0.470 ms | 0.402 ms |
| CPU dense `M=1, N=K=4096` | 84.0 MiB | **42.0 MiB** | 22.5 ms | 19.8 ms |
| CPU dense `M=16, N=K=4096` | 84.0 MiB | **42.1 MiB** | 23.0 ms | 21.7 ms |
| CPU dense `M=128, N=K=4096` | 84.0 MiB | **43.0 MiB** | 28.9 ms | 26.4 ms |

CPU latencies are medians of three runs; the shared host swings individual
CPU runs by several milliseconds, more than the tile overhead, and all three
rows stay within or better than the old median.  Decode GPU scratch is unchanged
(the pool floor hides the smaller FP32 buffer), while prefill and fallback
peaks fall by 32-96 MiB on these shapes.

The regression suite is
[tests/test_tt_blockfloat_cuda_scratch.py](../tests/test_tt_blockfloat_cuda_scratch.py)
and
[tests/test_tt_blockfloat_scratch_memory.py](../tests/test_tt_blockfloat_scratch_memory.py).
They pin the cuBLAS row tiles and fused-fallback column tiles bitwise against
independent slice calls, compare both against an independent FP32 oracle, and
assert the private-pool and profiler peaks.  On the pre-change tree the three
peak tests fail at 172.0 MiB (cuBLAS), 128.0 MiB (fallback) and 84.0 MiB (CPU);
all pass on the branch.  `test_tt_blockfloat_scratch_memory.py` also checks
every tiled output row against the full decode for `in`/`out` axes, 4/8-bit
storage and FP16/BF16/FP32 activations.

```bash
# GPU and CPU scratch/latency comparison:
CUDA_VISIBLE_DEVICES=3 /root/venv/bin/python \
  scripts/bench_tt_blockfloat_scratch.py \
  --baseline-root ../tt_blockfloat_base

# New regressions and affected suites:
CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD /root/venv/bin/python -m pytest \
  tests/test_tt_blockfloat_cuda_scratch.py \
  tests/test_tt_blockfloat_scratch_memory.py -q
```

Limitations: TTNN device uploads require Tenstorrent hardware and were not
executed; the `ttnn_blockfloat.py` host conversion still holds an FP32 decode
beside its BF16 copy and is left for a hardware-validated change.  HIP kernels
keep the weight in shared memory for each tile and have no dense scratch to
bound; they were audited structurally only because no ROCm GPU is present.
The cuBLAS expanded weight remains layer-sized by design.

## EoRA and LoRA adapter scratch

EoRA generation and LoRA runtime application keep their large planes call-local.
`eora_compute_lora` still solves the covariance in float64 (the eigensolve
workspace remains the dominant cost at large hidden sizes), but it no longer
stacks full float64 scaling matrices beside the eigensolve output, and it
releases the float64 covariance copy before building the float32 scaling
planes.  `EoraProcessor` reuses a consumed covariance segment as the merged
total, defers staging the CPU `wq` snapshot on the device until after the
eigensolve, releases `w_wq_delta` and the covariance before reconstructing the
weight, and adds the low-rank update into `B @ A` in place.  `Lora.apply`
accumulates the base output into the fresh adapter update in place and casts
once instead of allocating a second full-size `out + update` plane.

### EoRA generation

```mermaid
flowchart TD
    A["EoraProcessor._finalize_eigen_scaling_matrix: clone first segment"] --> B["EoraProcessor.process: wq.to(device) before eigensolve"]
    B --> C["eora_compute_lora: eigen.to(float64)"]
    C --> D["linalg_dispatch('eigh'): L, Q float64"]
    D --> E["Q * sqrtE float64 then .to(float32)"]
    D --> F["invSqrtE[:, None] * Q.T float64 then .to(float32)"]
    E --> G["scaling_diag_matrix[:, column_order] full float32 copy"]
    F --> H["scaling_matrix_inv[column_order, :] full float32 copy"]
    G --> I["delta_scale = w_wq_delta @ permuted"]
    H --> J["truc_v = V[:rank, :] @ permuted"]
    I --> K["_metal_svd"]
    K --> J
    J --> L["computed_wq = (wq_device + B @ A).to(...)"]
    L --> M["w_wq_delta and eigen_scaling_diag_matrix live through reconstruction"]
```

```mermaid
flowchart TD
    A["EoraProcessor._finalize_eigen_scaling_matrix: reuse popped segment total"] --> B["EoraProcessor.process: w_wq_delta"]
    B --> C["eora_compute_lora: eigen.to(float64)"]
    C --> D["linalg_dispatch('eigh'): L, Q float64"]
    D --> E["release raw float64 covariance"]
    E --> F["bounded column chunks: Q[:, columns] float64 product, cast to float32"]
    F --> G["scaling_diag_matrix, scaling_matrix_inv float32"]
    G --> H["release Q, eigenvalues and column order"]
    H --> I["delta_scale = w_wq_delta @ scaling_diag_matrix"]
    I --> J["release scaling_diag_matrix and w_wq_delta"]
    J --> K["_metal_svd -> truc_v = V[:rank, :] @ scaling_matrix_inv"]
    K --> L["release scaling_matrix_inv"]
    L --> M["wq.to(device) after eigensolve"]
    M --> N["computed_wq = B @ A; computed_wq.add_(wq_device)"]
    N -. nonfinite eigenvalues .-> X["FloatingPointError"]
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class X failure
```

| Site | Before | After |
| --- | --- | --- |
| `eora_compute_lora` scaling planes | Built two full float64 `H x H` matrices, cast each while the float64 copy was live, and copied the permuted diagonal matrix again | Fills the two float32 `H x H` planes from bounded column chunks; the float64 product and float32 cast are bitwise identical per element |
| `eora_compute_lora` eigensolve input | Float64 covariance stayed live through the scaling builds | Released immediately after `eigh`; `Q`, eigenvalues and `column_order` are released once the scaling planes exist |
| `EoraProcessor._finalize_eigen_scaling_matrix` | Cloned the first segment total into a new accumulator | Pops each segment and reuses the first consumed total as the accumulator |
| `EoraProcessor.process` | Staged `wq` on the device and cloned the covariance before the eigensolve; kept `w_wq_delta` and the covariance through reconstruction | Stages `wq` after the eigensolve, releases `w_wq_delta` and the covariance first, and accumulates `B @ A` in place |
| `Lora.apply` | Allocated a full `out + update` plane before the dtype cast and multiplied the scale out of place | Mutates the fresh `update` with `mul_` and `add_`, then casts once |

### LoRA runtime application

```mermaid
flowchart LR
    A["Lora.apply: projection @ wide_b"] --> B["update = update * lora_scale"]
    B --> C["result = out + update full plane"]
    C --> D["result.to(promote dtype)"]
```

```mermaid
flowchart LR
    A["Lora.apply: projection @ wide_b"] --> B["update.mul_(lora_scale)"]
    B --> C{"update.shape == out.shape?"}
    C -- yes --> D["update.add_(out)"]
    D --> F["update.to(promote dtype)"]
    C -- "no or x.is_meta" --> E["result = out + update"]
    E --> H["result.to(promote dtype) unless meta"]
    F --> G["view original_shape if reshaped"]
    H --> G
```

### Measurement and tests

Measured on a shared host with `CUDA_VISIBLE_DEVICES=1` on an NVIDIA GeForce
RTX 4090 (48 GiB reported), Torch `2.15.0+cu132`, Python 3.14.4, and
`scripts/bench_eora_adapter_memory.py`.  Peak is the live allocator delta
around one call excluding resident inputs; latency is the median of
synchronized rounds after warmup.  The host was shared (load average 24-36 on
320 cores) and GPU 1 was otherwise idle.

| CUDA case | Peak before | Peak after | Peak change | Latency before | Latency after |
| --- | ---: | ---: | ---: | ---: | ---: |
| EoRA `H=512`, `eora_compute_lora` | 18.2 MiB | **13.5 MiB** | -25.8% | 26.39 ms | 27.64 ms |
| EoRA `H=512`, `EoraProcessor.process` | 19.7 MiB | **13.5 MiB** | -31.5% | 27.88 ms | 28.01 ms |
| EoRA `H=1024`, `eora_compute_lora` | 49.3 MiB | 49.3 MiB | 0% | 72.50 ms | 72.34 ms |
| EoRA `H=1024`, `EoraProcessor.process` | 55.3 MiB | **49.3 MiB** | -10.8% | 72.06 ms | 73.20 ms |
| EoRA `H=4096`, `EoraProcessor.process` | 868.3 MiB | **772.3 MiB** | -11.1% | 2230.60 ms | 2233.76 ms |
| LoRA apply `M=2048`, `K=N=4096`, `r=16` | 80.4 MiB | **48.4 MiB** | -39.8% | 0.16 ms | 0.11 ms |
| LoRA apply `M=1`, `K=N=4096`, `r=16` | 8.4 MiB | 8.4 MiB | 0% | 0.05 ms | 0.04 ms |

At `H=4096` the float64 eigensolve workspace (772.3 MiB) remains the peak;
the change removes the extra 96 MiB that `EoraProcessor.process` used to stack
beside it (cloned covariance plus pre-eigensolve `wq` staging).  At `H=512`
the chunked scaling planes also lower the standalone `eora_compute_lora` peak.
On CPU at `H=64`, the live-storage probe drops `eora_compute_lora` from
167,760 bytes to 87,568 bytes (-47.8%) and `Lora.apply` at `M=32, K=8, N=64,
r=4` from 22,016 bytes to 13,824 bytes (-37.2%).

The EoRA adapter outputs remain bitwise identical to the base implementation:
the `eora_compute_lora` digest is `1371f144cb68` at `H=1024` and
`63d1b6856030` at `H=512` in both trees.  The LoRA apply digest is
`2eee46f2ed6b` at `M=2048` in both trees.  The chunked scaling build computes
the same float64 product and float32 cast per element as the previous
full-matrix path; the new regression also compares against an independent
full-matrix Torch reference bitwise.

The regression suite is
[tests/test_eora_adapter_memory.py](../tests/test_eora_adapter_memory.py).
It pins the `eora_compute_lora`, `EoraProcessor.process` and `Lora.apply` peak
budgets, bitwise parity with the independent full-matrix EoRA reference for
full-rank, rank-deficient and all-negative spectra, segment-storage reuse in
`_finalize_eigen_scaling_matrix`, and forward/gradient parity for the unfolded
scale path.  On base `d72124854`, 4 tests fail at the intended peak or storage
assertions and the 4 parity/control tests pass; all 8 pass on the branch.

```bash
# CUDA measurements (run the same command in base and branch trees):
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. /root/venv/bin/python \
  scripts/bench_eora_adapter_memory.py --device cuda:0 \
  --eora-height 1024 --rows 1,128,2048 --features 4096 --rank 16 --iters 20

# Regression suite:
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. /root/venv/bin/python -m pytest \
  tests/test_eora_adapter_memory.py tests/test_eora_merge.py -q -rs
```

Limitations: the CUDA latency rows are from a shared host and are noisy; only
the memory deltas are controlled.  The float64 eigensolve workspace is
unchanged, so at large hidden sizes `eora_compute_lora()`'s standalone peak is
still dominated by `torch.linalg.eigh`.  ROCm and MPS were not executed here.

## Compressed-cache merge and offload restore scratch

`update_dense_compressed_states` and `CompressedCacheMixin.update_compressed_states`
build a full cache-sized tensor on every update.  The dense path allocated a
padded `(capacity + candidates)` history, scattered candidates into it, then
allocated a second contiguous `capacity` result and copied the prefix.  The
page merge concatenated every page's values, allocated a padded `capacity +
total` buffer, scattered the sorted rows into it, and copied the first
`capacity` rows into the result.  Restoring offloaded leaves through
`_clone_into_parameter` and `_clone_into_buffer` also chained `.to(dtype)`,
`.to(device)` and `.clone()`, keeping two full copies live when both dtype and
device changed.

```mermaid
flowchart LR
    subgraph OLD["Old: padded scratch then copy"]
        A1["update_dense_compressed_states"] --> B1["history: capacity + candidates"]
        B1 --> C1["scatter candidates"]
        C1 --> D1["contiguous copy: capacity"]
        E1["update_compressed_states"] --> F1["cat page values"]
        F1 --> G1["sort keys and index_copy into padded buffer"]
        G1 --> H1["copy first capacity rows"]
        I1["offload restore"] --> J1["to dtype"]
        J1 --> K1["to device"]
        K1 --> L1["clone"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["New: one result allocation"]
        A2["update_dense_compressed_states"] --> B2["storage: rows * capacity + 1 sentinel row"]
        B2 --> C2["index_copy valid slots, sentinel otherwise"]
        C2 --> D2["contiguous prefix view: rows x capacity"]
        E2["update_compressed_states"] --> F2["cat page values"]
        F2 --> G2["sort keys, keep last writer per group"]
        G2 --> H2["index_copy live rows directly into merged result"]
        I2["offload restore"] --> J2["detach"]
        J2 --> K2["single to(device, dtype, copy=True)"]
    end
```

The dense sentinel row absorbs candidates whose group index is at or past
`capacity`; the returned prefix is still contiguous, so attention consumers
see the same layout.  The page merge keeps the stable sort order and last
writer rule, but writes only the winning rows into the result instead of
allocating a padded staging buffer and copying it back.  Offload restore
performs the dtype/device conversion and detach in one copy, so the
intermediate tensor never coexists with the final parameter or buffer.

| Mechanism | Before | After |
| --- | --- | --- |
| Dense compressed update, 16 MiB result | 32.0 MiB peak delta | 16.0 MiB peak delta |
| Page merge, 8 MiB result | 40.5 MiB peak delta | 24.6 MiB peak delta |
| Offload clone, CPU FP16 to CUDA FP32 64 MiB | 128.0 MiB peak delta | 64.0 MiB peak delta |
| Offload clone, same dtype 32 MiB | 64.0 MiB peak delta | 32.0 MiB peak delta |
| Dense compressed latency, 8192 groups x 512 bf16 | 0.0537 ms | 0.0540 ms (within noise) |
| Page merge latency, 512 pages x 16 x 512 bf16 | 0.864 ms | 0.896 ms (4% effect) |
| Offload clone latency, 32 MiB CPU to 64 MiB CUDA | 12.89 ms | 12.51 ms (within noise) |

Measured with `scripts/bench_kv_offload_scratch.py --device cuda:0 --rounds 8
--iters 20` on an idle RTX 4090 (CUDA index 3, torch 2.15.0+cu132).  Peak is
`torch.cuda.max_memory_allocated() - torch.cuda.memory_allocated()` around one
call; latency is the `scripts/bench_ab.py` interleaved median.  The CUDA
latency figures come from a shared host and only the memory deltas are
controlled; ROCm and MPS were not executed.

The regression is `tests/test_dispatch_compressed_cache.py` plus
`tests/test_offload_clone_scratch.py`.  The compressed parity tests compare the
dense update against the old padded scatter oracle and the page merge against
`_reference_update_compressed_states` with `torch.equal` on CPU and CUDA,
including ragged counts, zero candidates, group boundaries and pages crossing
capacity.  The memory tests assert the peak budgets above; on base
`d39c46b50`, the dense test fails at 32.0 MiB against a 20.0 MiB budget, the
page merge test fails at 40.5 MiB against a 28.0 MiB budget, and the offload
clone tests fail at 128.0 MiB against an 80.0 MiB budget for the dtype
conversion and at 64.0 MiB against a 40.0 MiB budget for the same dtype, while
all 62 parity and control nodes pass.  The branch passes all 68 nodes.

Audited without code changes:

- `gptqmodel/utils/kv_cache.py` only estimates config shapes and byte counts;
  it allocates no tensors and holds no cache state.
- `gptqmodel/utils/host_memory.py` only resolves glibc `malloc_trim` and
  returns freed arenas to the OS; it has no scratch buffer.
- `gptqmodel/utils/p2p.py` needs one full pinned host buffer for a direction
  whose peer copy is unusable.  Chunking that fallback would serialize every
  H2D leg; probe buffers are bounded by `P2PConfig.probe_mib` and the 4 MiB
  validation payload.
- `gptqmodel/utils/cuda_activation_buffer.py` still makes a contiguous copy
  for non-contiguous activations because a direct strided `copy_` to pinned
  host internally materializes the same contiguous device temporary (measured
  32.0 MiB peak for an 8192 x 2048 FP16 strided slice either way).

## Contracts

- RTN row streaming keeps at most one bounded FP32 tile on CPU/CUDA; no full
  FP32 clone or quantized plane survives beside the replay output, and the
  diagnostic mean-abs reduction reads one scalar per call.
- GPTQ fallback and embedding quantization keep one FP32 working plane;
  diagnostic differences, embedding permutations and column-error squares are
  bounded row chunks, and the embedding replay copy is the only extra full
  plane.
- The GPTQ Hessian solve reuses a column-major factor as the native inverse
  workspace, runs the Torch upper factorization in place, and normalizes the
  single on-device partial into the Hessian without a second `n²` matrix;
  column ordering releases the natural-order Hessian before allocating the
  2M-element bounded permutation scratch.
- A column-major lower Cholesky factor aliased with its inverse output moves
  its lower triangle into row-major storage in place before the existing
  workspace-reuse path; the result is bitwise equal to the separate-workspace
  result, while aliased upper factors and orders below 2048 keep the old path.
- ADMM-Q PairSwap builds its initial residual in `_WORK_CHUNK_BYTES` row
  chunks into the preallocated gradient; no full residual plane survives.
- A ResComp original-weight snapshot uses the module dtype for FP16/BF16
  modules and promotes exactly at the per-column use site; the FP32 module
  path still clones FP32.
- SliM-LLM solver scratch keeps one FP32 working plane reused for the quantized
  weight, one SBA candidate plane, row-bounded SQC tau candidates, streaming
  uint8 packing and chunked finiteness checks; inference prefill chunks FP32
  activation staging and reuses one decoded weight tile across row chunks.
- Scratch is never a weight cache.  It is released or reused, never used to
  answer a later forward without recomputation.
- ADMM-Q solve scratch is quantization-time only: the FP64 Hessian, eigen
  vectors, iterates, and PairSwap code plane are released before the layer
  returns, and the RTN projection is recomputed only on the fallback branch.
- QuantEase solver scratch is quantization-time only: the coordinate sweep
  reuses its output plane per bounded row chunk and keeps one bounded residual
  plane; decoded weights stay bitwise identical to the full-plane sweep.
- QuantEase objective and `desc_act` reorder scratch are bounded to row chunks
  (at most 2M objective elements and 4M permutation elements per plane); no
  full transient delta, product, or permutation copy survives the layer.
- TSGO finiteness and integrality checks stream 262k-element row chunks, the
  beta ladder reuses two `[rows, group]` planes, the damped Hessian is released
  before inversion, the solver skips its discarded reconstruction plane, scale
  refinement keeps only the residual during sweeps and rebuilds the
  reconstruction for return, and the objective is scored in 1M-element row
  chunks; exported codes, scales, zeros, replay and `avg_loss` stay bitwise
  identical.
- OSTQuant fake quantization tiles contiguous weights at 4M elements with a
  32 MiB default MSE candidate workspace; selected grids, quantized weights
  and straight-through gradients stay bitwise identical to the previous
  full-width path on large weights and explicit budgets.
- OSTQuant effective layer projections are widened, folded, rotated, cast and
  fake-quantized one at a time; outer embedding and head transforms tile rows
  at 4M elements, and fusion rotates rows in place. No effective weight copy
  survives the training or fusion step.
- OSTQuant training compacts the teacher top-k before the student forward and
  releases the full teacher logits; cached and uncached KL share the chunked
  loss and no full-vocabulary teacher plane survives a micro-batch.
- OSTQuant optimizer symmetrization, Stiefel projection, update, QR retraction
  and orthogonality checks reuse owned planes; no scratch survives a step.
- A QQQ reduce buffer is not part of `state_dict()`; it is non-persistent and
  allocated per call.
- A QQQ reduce buffer is sized to the live rows the kernel indexes: `M` rows
  for `M <= 64` and `64 * min(max_par, M // 64)` above.  It belongs to one
  call, so streams never alias it.
- A GGUF plan owns graph metadata only.  Its backend memory belongs to the
  device arena, and a generation mismatch is a hard rebuild, not a silent reuse.
- A GGUF CUDA scratch arena is owned by the device's live weights.  The last
  weight release frees it and bumps its generation; the generation never
  restarts, so a stale plan cannot be reused.  A device with a live weight
  keeps its arena.
- A GGUF CUDA layer has one device copy of its packed weight.  Once uploaded
  from a same-device `qweight`, the ggml buffer is `qweight`'s storage and is
  freed only when no kernel, plan, or Torch tensor references it.
- A GGUF Torch fused forward holds one decoded K chunk at a time; the chunk is
  released before the next decode and before the bias epilogue or output cast.
- Pure-NumPy GGUF decoders allocate one float32 output plus at most one compact
  code plane; no full-size intermediate product plane survives the call.
- The CPU GGUF Q8_0 validity scan reads bounded row chunks, releases the
  activation copy before the bias epilogue and output cast.
- The GGUF NumPy packer processes C-contiguous 2D inputs in 1M-element row
  chunks into one preallocated packed array; scale-repair peak and nonzero
  scans use the same element budget and never materialize full-matrix planes.
- GGUF sign-only NumPy and Torch decoders fill one owned output from bounded
  row chunks. The Torch path uses a read-only dtype-specific 256-entry sign LUT
  and multiplies each chunk's scales in place; no full index, gather or product
  plane survives the call.
- The CPU GGUF biased epilogue preallocates one public-dtype result and adds
  the bias in bounded 2 MiB row chunks without mutating the native FP32 output.
  Grad-enabled calls keep the out-of-place add.
- FP16-to-FP32 internal GGUF loading converts a native C-contiguous FP16 input
  directly into one owned FP32 tensor; non-contiguous, byte-swapped or other
  target dtypes keep the staged conversion.
- BitBLAS repacking retains only the packed qweight, qzeros, scales and bias
  buffers.  Full unpacked GPTQ/AWQ code tensors are transient and never cached
  on the module.
- BitBLAS AWQ `pack` rounds affine codes in 8 MiB FP32 output-row tiles into
  one INT8 plane, narrows integer zero points in one contiguous copy, and
  rounds floating zero points in bounded group-row tiles.
- BitBLAS `weight_transform` fallbacks decode AWQ weights in 8 MiB INT32 row
  chunks, unpack GPTQ codes in bounded row chunks with an in-place symmetric
  remap, release the transposed GPTQ copy before transforming, and materialize
  transposed scales in one contiguous cast.
- Planar 2-8-bit packing keeps at most one 8 MiB `int32` input tile and its
  plane intermediates live, writes directly into the single packed result, and
  never materializes a full `int64` or transposed intermediate. The packed bytes
  stay bitwise identical to the legacy layout.
- Humming conversion releases checkpoint source tensors before padding, drops
  converted operands before repacking, and unpacks/reorders/transposes AWQ
  weights in 256-row K tiles; only transformed operands, bias, and the
  per-layer Stream-K locks buffer remain retained.
- BitBLAS forward staging casts and bias additions are local to the call; the
  adapter path still receives `x` in the module dtype.
- SINQ's tiled inference forward casts and multiplies the activation in bounded
  row chunks, then writes each rounded chunk into the visible output; it does
  not retain a full compute-dtype activation, output or tile cache. The
  autograd path keeps the concatenated full-plane reduction. The tile decoder
  keeps only one bounded tile of zero-point and scale scratch.
- Paro's wide dense fallbacks (dense matmul, tiled matmul, batch fallback and
  Triton dense epilogue) bound the FP32 activation and product planes by row
  chunks above their row and byte gates; no chunk scratch survives the call.
- Paro's fused rotation backward bounds its angle-gradient partials to a
  16 MiB budget and at most 256 launch-plan-independent chunks; a chunked CTA
  folds its granules in ascending order and the reduce walks chunks ascending,
  so no full per-granule partial plane survives the call and every launch plan
  stays bit-identical.
- An EXL3 quantization stream is process-wide per device. The tile scratch is
  keyed by that stream, so one device never holds more than one scratch pair.
- A caller-stream tensor that EXL3 quantization reads on its own stream is
  recorded on that stream before it is released. Multi-GPU pinned staging
  buffers are owned by one thread.
- The integer-rate EXL3 tile scratch uses a compact `uint8` history and is
  cached under its own key, so it is never handed to the half-rate encoder,
  which still requires `int16` histories.
- FP8 checkpoint-load peak (item 3 of #4387) remains open outside Humming;
  Humming's post-init conversion peak is bounded in the section above.
- FP8 W8A8 activation quantization keeps at most one bounded FP32 row chunk in
  eager execution; no per-call scratch survives the forward.
- BitsAndBytes INT8 activation quantization and its FP32 epilogue keep at most
  one bounded row chunk of FP32 scratch; no per-call scratch or dense weight
  survives the forward.
- BitsAndBytes Triton 4-bit GEMM reads compressed block scales directly and
  passes activation, packed-weight, codebook, scale and bias strides to the
  kernel; no expanded FP32 scale vector or contiguous operand copy survives
  the call, and the portable fallback expands bounded 65,536-element chunks.
- BitsAndBytes CUDA 4-bit decode reads compressed block scales and uniformly
  strided packed bytes directly; no expanded FP32 scale vector or contiguous
  packed copy survives the call, and non-standard compressed state falls back
  to `_absmax_fp32`, whose portable path expands bounded 65,536-element chunks.
- FP4/NVFP4 activation encoding and wide fallbacks keep bounded row chunks or
  output-channel tiles; no temporary dense weight or packed activation scratch
  survives the call.
- NVFP4 block-scale search and QDQ evaluate bounded block slices; per-block
  selection and output casts stay bitwise identical to the unchunked path.
- SmoothMSE shrink search normalizes one owned saliency vector and evaluates
  bounded row chunks; per-row search and selected grids stay bitwise
  identical.
- `quantize_prepared` reuses one work plane for rounding, clamping and affine
  reconstruction; scalar and tensor grids and code bounds stay bitwise
  identical, while grad-requiring inputs keep the out-of-place path.
- FEED casts only selected router pair rows to FP32 and subtracts them in
  place; the full router weight is never materialized in FP32.
- Held-out NVFP4 producer measurement decodes and accumulates reference,
  delta, energy and amax in bounded FP32 row chunks; nonfinite decoded values
  still raise `ValueError`.
- The NVFP4/MXFP8 reference decoders fill their required FP32 output one bounded
  row chunk at a time; their code, scale and factor planes are chunk-sized and
  released before the call returns.
- W4A nibble decode writes one uint8 plane directly, and NVFP4 weight packing
  fills preallocated E2M1 planes in bounded output-column tiles; no full-layer
  FP32/INT64 scratch or redundant contiguous copy survives the call.
- The W4A NVFP4 portable decode and group-accumulation fallbacks process
  bounded row chunks (128-row-aligned for decode) into caller-owned outputs;
  their old full-output FP32 value, product and total planes do not survive,
  the only retained constant is a 64-byte host E2M1 format codebook, and
  results stay bitwise identical to the native kernels.
- Tetra and LLVQ portable forwards let the FP32 sign multiply promote
  FP16/BF16 activations, release the tile outputs after concatenation, and
  release the rotated activation before the final dtype cast; no activation or
  output-sized duplicate survives the epilogue.
- MACaQ Torch fallback weight decode and activation quantization run in bounded
  row tiles and release their dense temporaries after each forward; the packed
  weights, scales and transform buffers are the only retained state.
- VPTQ portable packing widens one column block at a time, index unpacking
  reuses one extraction buffer, and residual decoding adds bounded index-row
  chunks; see [portable packing and decode scratch](vptq.md#portable-packing-and-decode-scratch).
- VPTQ CUDA dense decode tiles FP32 weights for decode-sized batches in both
  the codebook-rounding and wide FP16-overflow paths, and the widened
  activation path rounds the codebook sum inside the kernel instead of staging
  a second full weight; prefill-sized batches and layers below 80 MiB keep one
  full-width GEMM; see [VPTQ CUDA dense decode scratch](#vptq-cuda-dense-decode-scratch).
- Marlin and AWQ-Marlin zero-point preparation folds the column permutation
  into bounded row chunks and releases each padding/permutation staging tensor
  before allocating the next; only the final packed weights, scales and zero
  points are retained.
- Marlin activation-order forward permutes only each GEMM launch's rows (at
  most 2048) into one bounded `a_tmp` reused on the same stream instead of
  staging the full `M x K` plane; see [Marlin activation-order permutation
  scratch](#marlin-activation-order-permutation-scratch).
- Marlin and AWQ-Marlin scale-fallback forwards keep the Ada `M <= 64` 32 MiB
  tile, add a 48 MiB GPTQ tile for Ada `M` 65..128 and Blackwell `M` 1..128,
  and add a 64 MiB AWQ Blackwell tile for `M` 1..32, all gated on a full FP32
  weight of at least 128 MiB; larger batches and other families keep the
  legacy full-weight path. No dense weight survives the call.
- A SealKV encode scratch pair is keyed by device, stream, head width and
  dtype and sized by persistent program count, capped at 16 programs per SM
  and a 16 MiB backtrace budget. Growing a plane drops the old allocation and
  bumps a generation that invalidates per-layer pointer caches without keeping
  scratch references. Grouped rotation reads strided storage, seal groups cap
  FP32 staging at 8 MiB, and dense materialization fills one destination.
- A SealKV arena growth resizes one field at a time and preserves the used
  prefix in the same tensor objects; the mapping identity changes while the
  pointer caches are cleared.
- SealKV beam reorder and batch repeat allocate the final packed fields once
  and write group slices through `index_select(..., out=...)`; no merged
  staging copy is retained, and a failure leaves the old cache intact.
- Large unequal-width SealKV prefill groups stage one FP32 rotated operand at
  a time and release it after encoding; only pair-eligible equal-width groups
  keep the combined rotation buffer.
- The Cholesky inverse merge product lives in the inverse upper triangle and is
  overwritten by the final Gram; no separate merge buffer is retained.
- The Jacobi SVD global workspace is bounded to one resident wave, reused by
  the persistent kernel, and released with the call.
- Machete and Swordfish forwards keep no extra output-sized FP32 tensor, activation copy, or reconstructed weight past its consumer. The native FP32 image is folded in place, the permuted activation is materialized once, and the Swordfish reconstructed weight is released before the bias add and output cast.
- A biased Swordfish forward with at least 2048 rows reconstructs packed-block column tiles (1024 columns) and chunks the FP32 product under a 64 MiB budget; smaller batches, grad-enabled calls, non-contiguous scale tables and non-tileable biases keep one full-width GEMM. Column tiling may select a different cuBLAS kernel, so parity is gated by the `2e-3` inference tolerance rather than bitwise equality.
- ExLlamaV2 GPTQ/AWQ biased forwards fold the bias into the call-local FP32 kernel output in place; only a wider-than-FP32 bias or a grad-enabled call keeps an out-of-place second output.
- Legacy native AWQ GEMM releases the reconstructed weight before the final output cast and adds the bias in place on the FP32 product; the wide-scale fallback chunks the FP32 activation copy, product and bias epilogue, and the backward tiles a reconstructed weight above 64 MiB. No dense weight or chunk scratch survives the call.
- Paro dense fallbacks dequantize bounded output-column tiles above 64 MiB, stream dtype-mismatch casts in 32 MiB tiles, and release the reconstructed weight before the output cast on large Triton batches; no dequantized weight is retained between forwards.
- Paro calibration STE forwards save only the input view and per-group qparams, and their backwards recompute full-size intermediates in bounded row chunks or reuse one partial buffer; the optimizer snapshots only parameters it can mutate, and no full-size saved intermediate or duplicate FP32 weight copy survives a stage.
- TT int4 packing and reference staging are bounded to chunks of uint8 codes or
  words, never a whole-layer int64 plane or lane stack.  The Triton block-float
  projection negates a negative-view activation in the kernel instead of
  materialising a contiguous copy.
- TorchLinear's non-contiguous 2/4/8-bit decode fills the visible weight from
  bounded input-row chunks; only one chunk's unpack and affine planes are live
  beside it. Canonical contiguous-group and multi-iteration decodes keep their
  existing layouts.
- GGUF Triton biased forwards fold bias into Q5_K, Q4_K BF16/FP32 and Q1_0
  BF16 prefill; Q6_K/Q1_0 FP32 add bias in place; the remaining cells retain
  the measured-faster two-stage path. No dense weight copy is retained.
- CPU int4pack biased epilogues add the bias in place on the wide product
  plane; only an FP64 bias promotes the sum, and the output is rounded once.
- CPU int4pack dense runtime decodes fill the call-local weight in bounded
  input-row tiles (8 MiB decode-dtype budget); no dense weight survives the
  call and no tile scratch is cached.
- The untransformed checkpoint-layout GPTQ decode used by grad/training
  fallbacks fills the call-local weight in bounded input-row tiles instead of
  materializing full code, gathered zero/scale and product planes; no dense
  weight survives the call.
- AVX512 GPTQ/AWQ transformed decodes unpack one even-aligned input-row window
  at a time (2 MiB packed-code budget) and release it before the next window,
  keeping only the bounded per-group affine tile beside the call-local output.
- The casting int4pack custom op releases its widened activation and metadata
  before casting the FP32 product to the output dtype.
- CDQuant candidate construction reuses one row-chunk residual buffer per
  group, and solver row chunks write directly into preallocated packed, grid
  and output buffers; no chunk list, identity-matrix plane or full FP64 energy
  plane survives the call.
- ReCast grid initialization reuses one work-buffer set per group and converts
  best codes once per group; GPTQ finalization owns one clone of its mutable
  weight and Hessian, releases the Hessian before the Cholesky factor, pads
  signed tails into one buffer and releases packing planes before decoding.
- QQQ quantization keeps one FP32 working plane: the quantized output overwrites
  consumed columns of that plane instead of allocating a second W-shaped FP32
  tensor, and the extra-quantizer fit reads the finished plane without a clone.
- The SqueezeLLM solver casts, selects outliers, fits, packs and decodes in
  bounded output-row chunks. Only the decoded FP32 result, codebook and packed
  payload remain full-size; residual values are computed only at outlier
  positions, and selection ties still resolve by the lowest flat position.
- SqueezeLLM Fisher calibration releases a single-call projection's captured
  input and output gradient when its hook fires. Multi-call projections and
  reentrant checkpoint graphs keep the sum-then-square path, and finiteness is
  validated on the final Fisher instead of every intermediate plane.
- SignRound linear calibration keeps only a per-column FP32 input-energy vector
  and a CPU reservoir in source precision; the solver's decode, error and
  autograd planes are chunk-bounded, no full FP32 weight copy is retained, and
  the final weights and INT32 codes are filled chunk-wise.
- SINQ quantization scratch is call-local and bounded: Sinkhorn reuses one
  normalized buffer, CUDA `torch.std` chunks independent axes only when every
  slice keeps the vectorized output-lane floor, codebook fitting streams into
  the uint8 destination code plane with a bounded reused INT64 index buffer and
  no full FP32 level gather, and A-SINQ releases its replay plane before the
  candidate projection.  No expanded quantization scratch survives the call.
- AQLM quantization reuses the first captured FP64 Hessian partial as its
  accumulator, symmetrizes an owned Hessian in bounded tiles, converts FP64
  weight and objective operands in row chunks, keeps one FP32 residual plane,
  and releases the greedy-search error plane before the group loop.  Packing
  signs one private int64 copy, and decoding writes bounded 1M-value row tiles
  into one preallocated output.  No decoded weight or solver scratch survives
  the call, and `AQLMLinear` retains only packed codebooks, codes and scales.
- OWQ codec and decode scratch is call-local and bounded by group and row
  tiles; only the returned code or decoded weight plane is full size, and no
  decoded weight survives `OWQLinear.forward`.  OWQ quantization retains no
  dense decoded weight, tiles grid fits, permutation gathers and final
  reconstruction, releases the trial and permuted Hessian planes before
  returning, and keeps only the packed payload buffers on `OWQLinear`.
- OWQ packed-code decode and quantized-weight reconstruction are bitwise
  identical to the previous full-plane path; the chunked FP64 loss reduction
  matches the full reduction within one FP64 ulp for multi-tile shapes.
- Rotation and Hadamard helpers retain no dense weight or activation cache.
  Their only persistent state is the read-only constant Hadamard factor cache
  (at most 172 x 172 FP32 values per factor).
- Portable Hadamard transforms and weight norm folds keep the operand's forward
  dtype; grad-requiring Hadamard operands take the differentiable reference
  path instead of the bounded inference path.
- Row-streamed portable butterflies and mixed-width online Hadamard transforms
  bound their widened work plane and transformed plane to 32 MiB, 8 MiB CPU or
  16 MiB CUDA row tiles once the operand plane exceeds the entry threshold;
  decode, grad and small operands keep the full-plane path, fallback FP64
  repair batches stay aligned, and every output remains bitwise identical.
- Folded and exact weight Hadamard transforms cast directly into their
  preallocated outputs and release each tile's block and result before the
  next tile allocates; no weight or activation cache is retained.
- Native fast Hadamard launchers allocate only the output plane; unaligned
  widths reuse the padded output buffer for valid columns and the kernel
  zero-fills the tail, while misaligned strided rows use element-wise
  accesses. No padded input staging survives the call.
- Qronos validation and first-column solves use bounded validation tiles and
  reuse output-sized buffers for full-width products; no full working-weight
  clone, Hessian cast, lower-triangle copy or full-size boolean mask is
  allocated, and CPU/CUDA results remain bitwise identical to the previous
  full-plane path.
- Norm-tuning distillation keeps the teacher target and token-KL transient
  FP32 planes in bounded row chunks (a 16 MiB two-plane budget); no full
  log-probability, probability or difference plane is saved for backward, and
  forward values, gradients and multi-step tuning results remain bitwise
  identical to the full-plane path.
- Vendored `hf_kernels` scratch is call-local and bounded by
  `_SEQ_IDX_CHUNK_ELEMENTS` (4M elements), `_SCAN_CHUNK_ELEMENTS` (4M
  elements), and `_OUTPUT_CHUNK_ELEMENTS` (256k elements); no window,
  scan-history or output-staging cache survives a call, and CPU/CUDA results
  stay bitwise identical to the full-plane paths.
- Gated-delta chunked prefill keeps one contiguous FP32 block per operand,
  passes the strict lower triangle without materializing an identity system,
  reuses fresh right-hand-side blocks in place in inference, and releases solve
  temporaries before concatenating the output.  Forward values, states and
  gradients are bitwise identical to the previous path.
- The differentiable unit-lower solve computes only the gradients requested by
  `ctx.needs_input_grad`; an empty right-hand side allocates one zero system
  gradient.  Its native kernels keep no global scratch.

- AAAC calibration accumulates squared activation columns in 2M-element FP64
  row chunks; scale encoding writes 2M-element row chunks into preallocated
  payload bytes; the solver collects only the histogram bins that hold its requested
  order statistics, keeps one table distance plane at a time, packs final codes
  straight into uint8 nibbles, and scores bounded decode/objective chunks.  The
  packed payload and decoded weight stay bitwise identical to the full-plane
  path, and no decoded weight or solver scratch survives the call.
- AAAC linear forward decodes bounded output-row tiles with INT32 code and
  table-selector planes, multiplies group scales in place, adds the FP32 bias
  once per tile and writes the activation-dtype output directly; no full FP32
  output or cast plane survives the call, and the forward dtype contract is
  unchanged.
- AffineQuant codec, forward and trainer scratch is bounded by row and
  output-column tiles: stream packing/unpacking uses `int32` row chunks,
  encode/decode fill preallocated outputs from group-reshaped tiles, forward
  casts the inverse in column tiles and fills one output in the input dtype,
  and fake quantization computes the grid once and checkpoints bounded row
  chunks.  The processor reuses trainer-prepared clean inputs/targets and
  clones replay kwargs once.  No decoded weight or FP32 inverse plane survives
  a call; codec and fake-quant outputs and gradients are bitwise identical to
  the full-plane path, while large-batch forward is gated by an FP64 oracle.
- MixLLM quantization, low-bit delta and salience scoring stream bounded FP64
  row chunks and fill packed, replay and score outputs directly; forward
  decodes FP32 tiles for small decode batches and bounded activation chunks for
  prefill, writing the activation-dtype output directly.  No dense weight or
  FP32 output cache survives the call.
- FlatQuant codec and forward scratch is bounded by row and output tiles:
  stream packing/unpacking uses `int32` row chunks, decode writes one
  preallocated plane, forward scales its owned FP32 activation in place and
  releases it before the second Kronecker matmul, quantizes activations in
  place in `2^20`-value row chunks, and writes output tiles directly into the
  preallocated input dtype.  No decoded weight or activation scratch is
  retained by the module; codec planes are returned outputs only, and forward
  and codec outputs remain bitwise identical to the previous full-plane path.
- The dense compressed-cache update writes candidates into one result
  allocation plus a single sentinel row; it does not allocate a padded history
  and a second contiguous copy, and its output is bitwise identical to the
  padded scatter path.
- The page-based compressed-cache merge gathers page values and writes only the
  winning rows into the merged result; no padded staging buffer survives the
  call, and the merge stays bitwise identical to the pagewise reference.
- Offloaded parameter and buffer restoration converts dtype and device in one
  copy after detaching; no intermediate full tensor remains live beside the
  result.
