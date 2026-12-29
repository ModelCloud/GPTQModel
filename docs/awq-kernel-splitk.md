# AWQ split-K kernel boundaries

Two native CUDA AWQ kernels partition the reduction (K) axis across blocks:

- `gemm_forward_cuda_prefill` dispatches `gemm_w4a16_T1` with `SPLITK = 2` and
  `CTA_K = 128` for `M <= 32` (short prefill and batch decode).
- `gemmv2_forward` dispatches `gemmv2_forward_4bit_cuda_m128n64k32` with
  `split_k_iters = 8` and 32-wide k-tiles for `M > 8`.

A split-K partition must cover every K tile exactly once and must never read a
tile whose start is past `K`. This page records that contract, the two places
that broke it (issue #4054 items 1-2), and the fix. Items 3-7 of the same issue
touch CPU dispatch, `torch.compile`, and `device_map`; they are out of scope
here.

Introduced by the fix for issue #4054 items 1-2.

## 1. Prefill split-K tile coverage

`gemm_w4a16_T1` chose a split offset with `blockIdx_z * (K / SPLITK)` and a
per-split tile count with `ceil(K / CTA_K) / SPLITK`. Integer division truncates:
for `K = 896`, `ceil(896 / 128) = 7` tiles and `7 / 2 = 3` iterations, so each
split computed 3 tiles and two K ranges were never touched.

```mermaid
flowchart LR
    subgraph old["Old partition, K = 896, SPLITK = 2"]
        O0["z=0 offset 0<br/>tiles 0..2<br/>columns 0..383"]
        GAP["never computed<br/>columns 384..447<br/>and 832..895"]
        O1["z=1 offset 448<br/>tiles at 448..831"]
        O0 --> GAP --> O1
    end
```

The fix partitions whole tiles and lets the last split take the remainder:

```mermaid
flowchart TD
    T["num_k_tiles = ceil(K / CTA_K)"] --> P["tiles_per_split = ceil(num_k_tiles / SPLITK)"]
    P --> B["k_tile_begin = min(blockIdx_z * tiles_per_split, num_k_tiles)"]
    B --> E["k_tile_end = min(k_tile_begin + tiles_per_split, num_k_tiles)"]
    E --> O["cta_offset_k = k_tile_begin * CTA_K<br/>gemm_iters = k_tile_end - k_tile_begin"]
    O --> R["SPLITK semaphore reduction<br/>last split rounds to output dtype"]
```

`cta_offset_k` is now always a multiple of `CTA_K`, so the scale group
`(cta_offset_k + iter * CTA_K) / G` stays aligned with the loaded tile. Splits
that receive no tile run zero iterations and contribute a zero partial, which
keeps the existing semaphore order intact.

| Mechanism | Before | After |
| --- | --- | --- |
| Split K offset | `blockIdx_z * (K / SPLITK)` (`gemm_cuda.cu:341`) | `k_tile_begin * CTA_K` (`gemm_cuda.cu:352`) |
| Per-split tiles | `ceil(K / CTA_K) / SPLITK` (`gemm_cuda.cu:351`) | `k_tile_end - k_tile_begin` (`gemm_cuda.cu:362`) |
| Odd `K / 128` | tail tiles dropped | every tile covered once |

### Measured effect (RTX 4090, fp64 dequantize-then-matmul oracle)

Relative output error, `N = 128`, `group_size = 128`, `SPLITK = 2`:

| K | M=1 before | M=7 before | M=32 before | M=33 before | after (all M) |
| --- | --- | --- | --- | --- | --- |
| 896 | 0.797 | 0.615 | 0.569 | 2.8e-4 | 2.8e-4 .. 3.3e-4 |
| 1024 | 2.6e-4 | 2.9e-4 | 2.8e-4 | 2.9e-4 | 2.6e-4 .. 2.9e-4 |
| 1152 | 0.611 | 0.609 | 0.606 | 2.9e-4 | 2.8e-4 .. 3.2e-4 |
| 1408 | 0.486 | 0.578 | 0.551 | 2.8e-4 | 2.8e-4 .. 2.9e-4 |
| 4864 | 3.0e-4 | 3.0e-4 | 2.9e-4 | 2.9e-4 | 2.9e-4 .. 3.0e-4 |

`K = 1024` and `K = 4864` divide evenly into tiles and were already correct;
`M = 33` and larger use a non-split branch, which is why they were correct even
before the fix.

## 2. Decode-batch k-tile bound

`gemmv2` trims the last split so its tile index stays in range. The old check
compared a 32-wide tile index against the column count:

```mermaid
flowchart TD
    A["k_bound = ceil((IC / 32) / split_k_iters)"] --> B["trim if (k_bound - 1) * 32 + blockIdx_z >= IC"]
    B --> C["compares tile index * 32 with column count IC"]
    C --> D["never trims for IC = 896, split_k_iters = 8"]
    D --> E["splits z=4..7 process tiles 28..31<br/>past the row end"]
```

The fix compares tile indices with the tile count `IC / 32`:

```mermaid
flowchart TD
    A["k_bound = ceil((IC / 32) / split_k_iters)"] --> B["trim if (k_bound - 1) * split_k_iters + blockIdx_z >= IC / 32"]
    B --> C["compares tile index with tile count IC / 32"]
    C --> D["IC = 896: splits z=4..7 stop at tile 27"]
    D --> F["no read at or past column IC"]
```

The host requires `num_in_channels % group_size == 0` with `group_size` 64 or
128, so `IC / 32` is an exact tile count. The same bound style already existed
in the sibling `m16n128k32`, `m16n64k32`, and MoE kernels; `gemmv2` was the
outlier.

| Mechanism | Before | After |
| --- | --- | --- |
| Last-split trim | `(k_bound - 1) * 32 + blockIdx_z >= IC` (`gemm_cuda_gen.cu:628`) | `(k_bound - 1) * split_k_iters + blockIdx_z >= IC / 32` (`gemm_cuda_gen.cu:632`) |
| `IC = 896`, `split = 8` | tiles 28..31 read past the row | tiles stop at 27 |

### Measured effect (RTX 4090)

NaN sentinel placed in the same storage immediately after the activation
matrix, `M = 9`, `N = 128`:

| K | non-finite outputs before | after |
| --- | --- | --- |
| 896 | 128 / 1152 | 0 / 1152 |
| 1152 | 128 / 1152 | 0 / 1152 |
| 1408 | 128 / 1152 | 0 / 1152 |
| 4864 | 0 / 1152 | 0 / 1152 |

`K = 4864` has `4864 / 32 = 152` tiles, which divides evenly by 8, so it was
never affected. When the memory after the last row is finite the over-read is
usually harmless because the padded scale row is zero, which is why the bug
appeared as an intermittent NaN row (`0 * NaN`) rather than a stable error.

## 3. Bounded split-K partial buffers

The split-K kernels write one FP32 partial per `(split, row, output column)`
before reducing across splits. Allocating the whole `[split_k, M, N]` tensor
in one call made transient VRAM grow with the batch size: `M = 512, N = 11008,
split_k = 8` needs 172 MiB for a single FP32 partial buffer, on top of the
activation and output.

Both the legacy GEMM and `gemmv2` now cap the transient partial buffer by
processing rows in chunks. The target is 64 MiB
(`kAwqSplitScratchBytes`), rounded down to a whole CTA row tile so the launched
row tiles do not grow with chunking: 16 rows for the legacy `m16n64/m16n128`
GEMM and 128 rows for `gemmv2`. If one row tile alone exceeds the target, the
chunk is still one row tile. Chunks are reduced into their slice of the output,
so the final reduction order per output element is unchanged and the result is
bitwise identical to the single-chunk path.

```mermaid
flowchart TD
    A["awq_chunk_rows(rows, cols, splits, elem_bytes, row_tile)"] --> B{"full partials within 64 MiB?"}
    B -- Yes --> C["Single chunk<br/>allocate full partials<br/>reduce once"]
    B -- No --> D["chunk_rows = floor(64 MiB / row_bytes)<br/>round down to row_tile<br/>at least one row_tile"]
    D --> E["Allocate [splits, chunk_rows, cols] partials"]
    E --> F["Launch split-K on row chunk"]
    F --> G["Reduce into output slice<br/>fused kernel or sum(0)"]
    G --> H{"rows left?"}
    H -- Yes --> E
    H -- No --> I["Return output"]
```

| Before | After |
| --- | --- |
| One `[split_k, M, N]` partial tensor per call; VRAM grows with `M` | At most one bounded row-chunk partial tensor per call |
| `gemmv2` allocated a full-size FP32 partial and then a full output | Chunked fused reduction writes each output slice directly |
| FP32 prefill allocated a separate FP32 `partials` buffer | FP32 output serves as the semaphore-ordered partial buffer |

The legacy GEMM keeps its original single-chunk path when the full partial
buffer fits under the cap. Otherwise `launch_awq_gemm_chunk` runs on each row
chunk and `reduce_splitk_fp32_into` writes the matching output slice. The
GEMMV2 path already fused its split-K reduction; the chunked path calls
`reduce_splitk_fp32_into` on the slice instead of allocating a full-size
intermediate reduction tensor.

The short-prefill FP32 path in `gemm_cuda.cu` (`num_in_feats <= 32`) also used
to allocate a separate FP32 `partials` tensor alongside the FP32 output. The
semaphore-ordered reduction already writes each element in place, so the FP32
output tensor now serves as its own partial buffer.

Measured on RTX 4090 (SM89), torch 2.15.0+cu132, `M = 512, K = 4096, N = 11008,
split_k = 8`:

| Kernel path | Peak before | Peak after | Min time before | Min time after |
| --- | ---: | ---: | ---: | ---: |
| Legacy AWQ GEMM, FP32 output | 193.50 MiB | 80.62 MiB | 0.6614 ms | 0.5376 ms |
| Legacy AWQ GEMM, FP16 output | 107.50 MiB | 91.04 MiB | 0.6175 ms | 0.5980 ms |
| GEMMV2, FP32 output | 215.00 MiB | 86.00 MiB | 0.7322 ms | 0.5908 ms |
| GEMMV2, FP16 output | 193.50 MiB | 64.50 MiB | 0.7250 ms | 0.5827 ms |

`GEMV_FAST` FP32 prefill (`M = 32, N = 8192`) also drops from 2.00 MiB to
1.00 MiB of transient partial storage. The chunked kernels remain capturable:
replaying a captured graph produced bitwise-identical output to eager
execution.

`tests/kernels/test_awq_splitk_scratch.py` pins the bounded peaks and compares
every path against an independent float64 dequantize-then-matmul oracle. The
same matrix of shapes, dtypes, and split counts was also checked against the
unmodified build and produced identical output hashes.

## Contracts

- A split-K launch covers every K tile exactly once.
- No split reads a tile whose first column is `>= K`.
- Split offsets are multiples of the tile width, so group-scale indexing is
  `(offset + iter * tile) / group_size`.
- A split with no tile runs zero iterations and still participates in the
  semaphore reduction.
- A split-K partial buffer is bounded to a 64 MiB target (at least one CTA row
  tile) and reduced per chunk without changing output bits.

## Failure paths

- Odd tile count with `SPLITK > 1`: dropped tail tiles produce silently wrong
  numerics for `M <= 32` prefill and batch-decode inputs.
- Tile index compared with a column count: out-of-bounds reads for the final
  activation row, turning a zero-padded scale into `0 * NaN`.

## Tests

`tests/kernels/test_awq_gemv_splitk.py` pins both contracts against an
independent float64 oracle:

- `test_gemv_fast_prefill_computes_every_k_tile`: `K` in 896/1024/1152/1408/4864
  and `M` in 1/7/8/16/32/33/100.
- `test_gemv_fast_prefill_ignores_nonfinite_memory_after_input`: NaN tail after
  the activation storage.
- `test_gemmv2_matches_fp64_oracle_across_k_tiles`: numeric match for `M > 8`.
- `test_gemmv2_never_reads_past_the_activation_row`: NaN tail plus several
  `split_k_iters` values, including ones that do not divide `IC / 32`.
- `test_real_qwen25_awq_gemv_greedy_decode_stays_finite`: real Qwen2.5-0.5B
  (hidden 896 / intermediate 4864) quantized to `FORMAT.GEMV`, then greedy
  decode with finite scores.

## Out of scope

Issue #4054 items 3-7 (CPU AUTO group size, `torch.compile` `addmm`, W4AFP8
compile, `device_map` CPU entries, `max_memory`) are owned by a separate change.
