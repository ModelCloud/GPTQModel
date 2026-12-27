<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Quantized embedding row decode

`TorchQuantEmbeddings` serves a quantized token embedding table. Only the
packed `qweight`/`qzeros`/`scales`/`g_idx` checkpoint tensors persist; the
activation-dtype table is never a runtime weight cache.

## The decision

The module has two decode paths. Whole-table decode unpacks every vocabulary
row and then gathers the tokens, so it writes an `vocab x hidden` dense table
per forward. Row decode reads only the packed words that back the requested
tokens and writes only those rows.

```mermaid
flowchart TD
    A["forward(input_ids)"] --> P["Promote range-safe decode dtype with output dtype"]
    P --> B["_embedding_row_decode_state()"]
    B -->|"None: g_idx length or bounds invalid"| F["F.embedding(input_ids, dequantize_weight())"]
    B -->|"metadata"| C{"row path eligible"}
    C -->|"training mode"| F
    C -->|"numel * EMBEDDING_ROW_DECODE_VOCAB_DIVISOR above in_features"| F
    C -->|"continuous layout and table below EMBEDDING_ROW_DECODE_MIN_TABLE_BYTES"| F
    C -->|"index dtype not int32/int64"| F
    C -->|"ids on a different device than qweight"| F
    C -->|"yes"| D["_dequantize_embedding_rows(input_ids)"]
    D --> D0{"query wider than the row-decode chunk?"}
    D0 -->|"no"| D1["_embedding_row_codes: qweight.index_select on packed words"]
    D0 -->|"yes"| D4["loop over bounded row chunks into the result"]
    D4 --> D1
    D1 --> D2["Derive CPU shifts or gather accelerator shifts, then select groups"]
    D2 --> D3["scales * (codes - zeros) for the requested rows only"]
    D3 --> E["Cast to output dtype and reshape"]
```

`_embedding_row_decode_state()` records the group per token and the decoded
zero-point table. Accelerator continuous layouts also keep packed word and
shift tables. CPU continuous layouts derive those offsets from each queried
token and the packing width. This removes two vocabulary-sized int32 arrays
from CPU state for continuous 2-, 4-, and 8-bit embeddings. Cache keys come
from `tensor_cache_key` on `qweight`, `qzeros`, and `g_idx`.
`clear_weight_cache()`, device or dtype moves, and state-dict loads drop the
metadata.

Supported packed layouts:

| Format | Bits | Row decode |
| --- | --- | --- |
| `gptq_v2` / `gptq` (continuous) | 2, 4, 8 | One storage word (`int8`/`int16`/`int32`) per `pack_factor` tokens per output column; word row and shift derived from `pack_dtype_bits` |
| `gptq_v2` / `gptq` (continuous) | 3 | Three words per 32 tokens in the 10-1-10-1-10 layout; straddling codes combine two words |
| `gptq_p` (split-plane) | 2–8 | `planar_decode_rows` reads one word per plane for the requested rows only |

## Why the gate has two thresholds

Both thresholds are measured; neither is a heuristic estimate.

**Table size.** A small table is cheaper to decode whole because the row path
pays a fixed gather cost regardless of how many rows it returns. FP16
single-token decode, independent NVIDIA and AMD ROCm hosts:

| Dense table | Whole-table decode | Row decode | Winner |
| --- | --- | --- | --- |
| 32 MiB | 27.5 us | 68.5 us | whole table (2.5x) |
| 64 MiB | 89.3 us | 70.4 us | row decode (1.3x) |
| 128 MiB | 187 us | 69 us | row decode (2.7x) |
| 256 MiB | 372 us | 84 us | row decode (4.4x) |
| 512 MiB | 739 us | 75 us | row decode (9.8x) |
| 1940 MiB (248320 x 4096) | 2791 us | 80 us | row decode (35x) |

`EMBEDDING_ROW_DECODE_MIN_TABLE_BYTES` is therefore 64 MiB
(`in_features * out_features * scales.element_size()`); below it the module
keeps whole-table decode, which is never slower there.

The table-size minimum applies to continuous layouts only; single-plane
`gptq_p` 2/4/8-bit words are bit-identical to continuous and keep the same
floor. A split-plane planar (`self.planar`: 3-bit `gptq_p`, 5/6/7-bit)
whole-table decode calls `planar_unpack_rows`, which materializes the full
int32 code table and then the dense table. On a 48 MiB table the whole-table
path peaks at 339 MiB of incremental allocation for a single token, while
`planar_decode_rows` reads only the requested words and stays at 0.03 MiB.
Row decode is therefore used at every split-plane table size, and the gate
skips the 64 MiB floor for those layouts. The fixed gather cost can make row
decode a few tens of microseconds slower than whole-table decode on very small
planar tables, but it bounds transient scratch at every size. Measured
single-token public forward on a 32768 x 768 FP16 table:

| Bits | Whole-table peak | Row peak | Whole-table latency (NVIDIA / ROCm) | Row latency (NVIDIA / ROCm) |
| --- | ---: | ---: | ---: | ---: |
| 5 | 339 MiB | 0.03 MiB | 1505 / 2692 us | 192 / 252 us |
| 6 | 339 MiB | 0.03 MiB | 1562 / 2739 us | 188 / 249 us |
| 7 | 339 MiB | 0.03 MiB | 1799 / 3556 us | 235 / 304 us |

**Query width.** Each extra token adds gather and scratch traffic proportional
to its rows, while whole-table decode is constant. The crossover is therefore
relative to the vocabulary, not an absolute token count. Measured on NVIDIA and
AMD ROCm hosts for 64 MiB to 1 GiB tables with hidden sizes 512-4096, row
decode wins while the query is at most about 1/8 to 1/16 of the vocabulary;
`EMBEDDING_ROW_DECODE_VOCAB_DIVISOR = 12` sits between the measured
crossovers.

The earlier absolute 1024-token cutoff came from a 1025-token comparison where
both timings took the post-dispatch whole-table path, so it did not measure row
decode at that size. On a 65536 x 1024 FP16 table, row decode uses 14.03 MiB
at 1025 tokens and 28.02 MiB at 2048 tokens, versus 132 and 136 MiB for
whole-table decode; it is also faster at both sizes (NVIDIA: 0.087 vs 0.226 ms
at 1025 and 0.071 vs 0.203 ms at 2048; ROCm: 0.118 vs 0.494 ms at 1025 and
0.162 vs 0.322 ms at 2048). At the vocabulary-relative crossover:

| Table | Tokens | Row decode | Whole-table decode |
| --- | --- | --- | --- |
| 65536 x 1024 (128 MiB) | 1025 | 14.03 MiB | 132 MiB |
| 65536 x 1024 (128 MiB) | 2048 | 28.02 MiB | 136 MiB |
| 151936 x 3584 (1039 MiB) | 8192 | 392 MiB, 1.26 ms | 1151 MiB, 1.66 ms |
| 151936 x 3584 (1039 MiB) | 16384 | 784 MiB, 2.52 ms | 1263 MiB, 1.80 ms |

Row decode and whole-table decode apply
`scales[g_idx] * (codes - zeros[g_idx])` with the same working dtype, then cast
to the embedding output dtype. When scales are FP16 and output is BF16, both
lookups form that product in FP32. This preserves the stored scale values and
rounds the reconstructed weight once to BF16.

## Bounded accelerator chunks

`EMBEDDING_GPU_ROW_DECODE_CHUNK = 8192` decodes accelerator row queries in
bounded chunks when the query exceeds the chunk. Queries at or below 8192 rows
stay in a single launch, so ordinary prefills pay no chunking overhead; larger
queries on very large vocabularies keep transient code and scale scratch
bounded by the chunk instead of growing with the query. CPU uses
`EMBEDDING_CPU_ROW_DECODE_CHUNK = 8192` with the deduplication path below.

## Repeated CPU prefill tokens

Eager CPU row decode considers deduplication for queries of at least 1,024
tokens, within the existing chunk bound. If the unique rows are at most
three quarters of the chunk, the decoder gathers those packed rows once and
uses the inverse indices to produce the dense output in the original order.
Short inputs and CPU compiled graphs keep the direct path.

| Workload | Previous mechanism | Current mechanism |
| --- | --- | --- |
| Large CPU prefill with repeated IDs | Decode every token position | Decode each unique row within its chunk and gather |
| Short CPU decode or mostly unique rows | Decode every position | Decode every position |

```mermaid
flowchart LR
    A["_dequantize_embedding_rows"] --> B{"Eager CPU query with at least 1,024 IDs?"}
    B -- no --> F["_dequantize_embedding_row_chunk"]
    B -- yes --> C["_dequantize_cpu_embedding_row_chunk"]
    C --> D{"Unique count at most 75%?"}
    D -- no --> F
    D -- yes --> E["Decode unique packed rows"]
    E --> G["Gather with inverse indices"]
```

## Failure and ambiguity contract

| Situation | Before | After |
| --- | --- | --- |
| `g_idx` length != `in_features` (multi-shard layout) | whole-table decode worked | `_embedding_row_decode_state()` returns `None`; whole-table decode |
| `g_idx` entry outside `[-num_groups, num_groups)` | `validate_g_idx_bounds` raises at `post_init` | same; row decode also declines rather than reading out of bounds |
| Negative `g_idx` | normalized inside dequant | normalized when metadata is built (same `+ num_groups` rule) |
| Token id outside `[0, in_features)` | `F.embedding` raises `IndexError` on CPU | `qweight.index_select` raises `IndexError` on CPU for the same inputs |
| Empty `input_ids` | `F.embedding` returned an empty tensor | explicit empty result with `scales.dtype` and shape `(*ids.shape, out_features)` |
| `training=True` | whole-table decode | unchanged (row decode is inference-only) |
| Unpacked vocabulary not divisible by the packing width | tail rows dropped by `_dequantize_from_codes` | same; row decode only reads valid rows, since the tail is zero-filled in the packed words |

## Storage contract

Row decode retains only indexing metadata. It never writes an unpacked weight
tensor, so `qweight` stays in its packed 2/3/4/5/6/7/8-bit representation
across forwards, and no dense table is cached between calls. The decoded
zero-point table and the retained index vectors are metadata that AGENTS.md
explicitly permits.

`tests/test_quantized_embeddings.py` pins this: it counts `dequantize_weight`
calls (zero for the row path), checks `qweight` identity and storage size after
repeated forwards, and confirms a `qweight.zero_()` mutation changes the output.

## Validation

- `tests/test_quantized_embeddings.py` — exact equality against
  `F.embedding(ids, dequantize_weight())` for every supported bits/format pair in
  FP16 and BF16, boundary/repeated/shuffled ids, at and above the query ratio,
  packed-storage retention, and mutation invalidation. The 2/4/8-bit continuous
  layout is covered for `int8`, `int16`, and `int32` storage words across
  `gptq`, `gptq_v2`, and `gptq_p`, with ids at every word boundary and the
  32-token boundary that a fixed 32-bit index gets wrong for narrower words.
  An accelerator test repeats the 2/4/8-bit x `int8`/`int16`/`int32` x FP16/BF16
  matrix when a device is available, and invalid 3-bit/planar storage-width
  combinations are asserted to fail closed.
- `tests/test_embedding_gpu_row_decode_10248.py` — the accelerator policy is
  vocabulary-relative (1025 and 2048 tokens use row decode; one token above
  `in_features / 12` uses whole-table), GPU peak allocation stays below half
  the 128 MiB table at 1025 and 2048 tokens, bounded chunks match whole-table
  decode, and a CPU-only meta-device gate test runs without a device.
- `tests/test_planar_embedding_row_decode_10291.py` — planar 3/5/6/7-bit
  layouts below the continuous 64 MiB floor use row decode for small queries,
  keep the query-width gate, and bound accelerator peak allocation below
  24 MiB on a 48 MiB table; continuous and single-plane `gptq_p` layouts keep
  the 64 MiB floor. Outputs are compared with an independent bit-level planar
  oracle.
- `tests/test_planar_bits_567.py` — `planar_decode_rows` equals
  `planar_unpack_rows(...).index_select(0, rows)` for all rows, shuffled and
  repeated subsets, and an empty selection.
- Measured on 22 bits/format/dtype combinations on an AMD ROCm host: every
  combination exact, 35x faster single-token at 151936 x 3584 in FP16
  (64.7 us vs 2260.7 us), 11.8x at 1024 tokens (194 us vs 2295 us).
- `scripts/gil0_api_probe.py --only "Tensor.index_select row gather"` PASSes
  with `PYTHON_GIL=0` (8 threads x 4 iterations) across three separate
  processes; `pytorch_gil_0_compat.md` records the result.

Introduced in PR #3797.
