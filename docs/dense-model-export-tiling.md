<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Dense model export and materialization tiling

Dense model export (`convert_*` in `gptqmodel/utils/model_dequant.py`) and
`dequantize_model` publish one target-dtype weight or embedding table. The
packed checkpoint stays the only persistent storage; the published tensor is
the result, and every dense intermediate between them is transient. Before
this change, the decoders also materialized full-plane INT32/FP32/FP64
intermediates beside that result. The decoders now decode one bounded tile at a
time and write it directly into the preallocated published tensor.

The shared dense-export budget is 8 MiB (`_DENSE_EXPORT_TILE_BYTES`) and is
applied per decoder below. A tile is aligned to the format's group, packed-word
or vector boundary so arithmetic matches the full-plane formula; a partial
edge block is sliced from the same scale grid instead of being expanded into a
full plane. Transposed Conv1D publication writes into the transposed output
slice directly, so it does not allocate a second full-plane copy. The tile and
its intermediates are released before the next tile starts, and no scratch is
attached to a module or cached across calls.

## Decoder contracts

| Entry point | Tile axis | Budget and alignment | Edge, transpose and fallback |
| --- | --- | --- | --- |
| `convert_awq_file` GEMM 2/4/8-bit | Output columns on packed-word boundaries; scale/zero rows broadcast per input group | `_DENSE_EXPORT_TILE_BYTES` 8 MiB | Partial column tails and transposed publication write into the preallocated target; zero points stay group-sized |
| `convert_awq_file` GEMM 3/5/6/7-bit | Input rows | 8 MiB | Continuous bit stream cannot align to packed output words; row tiles publish transposed slices directly |
| `convert_awq_file` GEMV | Output rows; group index broadcast over input columns | `_AWQ_GEMV_DECODE_TILE_BYTES` 8 MiB | Partial row tail and transposed publication; GEMV_FAST keeps its existing bounded decoder |
| `convert_fp8_shard` | Output rows | 8 MiB | Scale grid sliced per tile for elementwise or block grids; partial edge blocks accepted; multiplier, inverse and heuristic semantics plus reciprocal path preserved; non-2-D or non-tileable scale grid keeps the full-plane fallback |
| `convert_nvfp4_shard` | Output rows | 8 MiB | Requires row-aligned raw E4M3 scales; `scale_2` and FP64 range-preserving decode path preserved; finite-scale check unchanged |
| `convert_mx_shard` | Output rows | 8 MiB | E8M0 scale and `scale_2` applied per tile for FP8 and FP4; original leading dimensions and transposed fallback preserved when not tileable |
| `convert_qqq_file` | Input rows, 16-row packed alignment and group alignment | 8 MiB | Grouped and channelwise scales, rounding and clamping match the full decoder; non-aligned legacy group tail keeps the full path |
| `convert_nf12_file` | Output rows, 16-row alignment | 8 MiB | Calls `_decode_weight_rows` per tile; source and published values are bitwise equal |
| `convert_paro_file` | Input identity-basis rows and output columns inside the module forward | `_PARO_DENSE_IDENTITY_BYTES` 4 MiB basis; module column tiles capped by its dense budget | Identity basis selects its own input columns per chunk; rotation buffers and output semantics unchanged |
| `convert_vptq_file` | Output rows, vector-length aligned | 8 MiB | `module.dequantize(index_start, index_end)` trims padding on the final vector; transposed publication written directly |
| `TorchQuantEmbeddings.dequantize_weight_tiled` | Vocabulary rows | 8 MiB default chunk | Decodes rows directly into the target-dtype table instead of holding an FP32 decode table beside a narrowed copy; falls back to `dequantize_weight` when row state is unavailable |
| `TorchLinear` contiguous-group decode | Input rows, group aligned | `_DECODE_GATHER_SCRATCH_BYTES` 32 MiB cap, reduced to the old full-plane ceiling on small layers | Unpacks one group-aligned row tile, writes through `_decode_248_contiguous_weight(..., out=...)`; differentiable or non-contiguous layouts keep the existing paths |

## Flow

```mermaid
flowchart LR
    subgraph OLD["Before: full-plane intermediates"]
        P0["packed checkpoint"] --> U0["full unpack or decode plane"]
        S0["scale and zero metadata"] --> D0["full FP32/FP64 plane"]
        U0 --> D0
        D0 --> C0["full cast and optional transpose copy"]
        C0 --> W0["published target tensor"]
        E0["packed embedding"] --> T0["full FP32 table"]
        T0 --> N0["narrowed table copy"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: bounded row or column tiles"]
        P1["packed checkpoint"] --> T1["one aligned tile"]
        S1["scale and zero metadata"] --> B1["tile-local broadcast"]
        T1 --> B1
        B1 --> W1["write target-dtype slice into published tensor"]
        W1 --> R1{"more tiles?"}
        R1 -- "yes" --> T1
        R1 -- "no" --> OUT1["published tensor"]
        E1["packed embedding rows"] --> C1["decode row chunk directly to target dtype"]
        C1 --> N1["write into target table"]
    end
```

The dense-export helpers live in
`gptqmodel/utils/model_dequant.py`; the embedding helper is
`TorchQuantEmbeddings.dequantize_weight_tiled` in
`gptqmodel/nn_modules/qlinear/torch.py`, called by
`gptqmodel/nn_modules/qlinear/_dequantize_model.py`. The contiguous-group
decode change is in `_decode_248_weight` and `_decode_248_contiguous_weight` in
the same Torch module.

`_checkpoint_layout.py` was audited and left unchanged: it owns checkpoint
layout metadata and does not stage weight tensors.

## Validation and measurements

Parity tests compare every decoder against an independent Torch/FP64 oracle or
the untouched full-plane decoder across tile boundaries, partial edge blocks
and transposed publication in
[`tests/test_model_dequant_scratch_memory.py`](../tests/test_model_dequant_scratch_memory.py).
Contiguous-group decode parity and peak bounds are in
[`tests/kernels/test_torch_linear_contiguous_scratch_memory.py`](../tests/kernels/test_torch_linear_contiguous_scratch_memory.py).

Same-commit alternating A/B memory and latency measurements, the red-on-base
regression evidence and the complete contract table are recorded in
[dense model export and materialization scratch](kernel-scratch-lifecycle.md#dense-model-export-and-materialization-scratch).
The benchmark driver is
[`scripts/bench_model_dequant_memory.py`](../scripts/bench_model_dequant_memory.py).

These paths are offline checkpoint export and model materialization, not a
forward kernel: small-M decode and large-M prefill performance regimes do not
apply. The TorchLinear contiguous decode helper is measured directly for
allocation peak and call latency.
