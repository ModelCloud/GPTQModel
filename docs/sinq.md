# SINQ (Sinkhorn-normalized weight quantization)

> **Load only with `GPTQModel.load`.** This is GPT-QModel's native SINQ
> layout, not the official Transformers `W_q` / `meta` layout. Plain
> `AutoModelForCausalLM.from_pretrained` sees `quant_method:
> "gptqmodel_sinq"` as unknown, warns, and random-initializes every quantized
> linear layer. The checkpoint also writes
> `"gptqmodel": {"load_with": "GPTQModel.load", "hf_compatible": false}` to
> `config.json` and `quantize_config.json`.
>
> **2-bit is experimental.** It is not a recommended publication width; see
> [Precision expectations](#precision-expectations).

The default SINQ path is calibration-free weight-only quantization. It first reduces the
row/column standard-deviation imbalance of each weight tile with a
Sinkhorn-Knopp-style scaling walk, then fits either the ordinary uniform
affine integer grid or the non-uniform NF4/NF3 NormalFloat codebook on the
normalized tile. The input-side column scale is kept as a separate checkpoint
tensor that the inference kernels fold into the reduction.

`SINQConfig(awq=True)` enables **A-SINQ**, the calibrated variant. It captures
native linear inputs, reuses the project's AWQ activation-aware per-channel
scale search, folds the selected scale into the weight before the affine fit,
and stores the inverse in the existing `sinq_scale` tensor. The calibrated
scale supplies the input-column axis that Sinkhorn estimates for plain SINQ,
so A-SINQ skips the Sinkhorn walk. Inference, packing and the checkpoint
layout are unchanged.

This implementation is clean-room from the published algorithm. The reference
repository was read only to compare behavior; no reference code was copied.

## A-SINQ capture

Capture runs only the decoder when it owns every requested projection. A
selected head or other outer projection requires the full model forward.
Previously, any available decoder was selected even when a target was outside it.

Sequence-aligned dense projections now exclude padding on their own captured
inputs. Routed projections and shapes without an unambiguous tokenizer-row
mapping keep their observed rows. The token count describes real input tokens
when a matching two-dimensional attention mask is available.

```mermaid
flowchart TD
    T["compute_sinq_awq_scales"] --> B{"Decoder owns all targets?"}
    B -- yes --> D["Run the decoder"]
    B -- no --> M["Run the full model"]
    D --> C["capture_linear_inputs"]
    M --> C
    C --> A{"Dense rows align with padding mask?"}
    A -- yes --> F["Select real rows"]
    A -- no --> U["Retain observed rows"]
    F --> H["Snapshot input on CPU"]
    U --> H
    H --> S["Share snapshots and complete matching capture sequences"]
```

Device-to-host copies used to be repeated for every module and every batch.
Projections that receive the same version of a tensor and the same row policy
now share a CPU snapshot. Mutations or distinct views retain independent
snapshots. Concatenated CPU storage is shared only when the complete ordered
snapshot sequence is identical. Every projection still searches its own weight.
The `device` argument to `capture_linear_inputs` is the execution device that
receives each calibration batch; captured rows are always staged to host CPU
memory in the model compute dtype.

### Bounded capture memory

`compute_sinq_awq_scales` plans target chunks from the captured row upper bound
and the model compute dtype, then captures, searches, and releases one chunk at
a time. The default host budget is 1 GiB; a projection larger than the budget
still runs alone. Calibration batches are replayed for each chunk, so peak host
memory is bounded by the chunk instead of growing with model depth.

| Mechanism | Before | After |
| --- | --- | --- |
| Capture lifetime | Every target's rows stay resident until the search loop reaches it | One budgeted chunk is resident; rows are released after that chunk's search |
| Peak host memory | Grows with target count and `awq_samples` | Bounded by the capture budget plus one projection's rows |
| Calibration forward | One pass over the calibration batches | One pass per target chunk |

```mermaid
flowchart TD
    A["compute_sinq_awq_scales"] --> B["Bound batches to max_samples"]
    B --> C["Estimate rows and dtype bytes"]
    C --> D["_capture_target_chunks<br/>split targets by capture_budget_bytes"]
    D --> E["capture_linear_inputs for one chunk"]
    E --> F{"target has captured rows?"}
    F -- no --> S["Record target as skipped"]
    F -- yes --> G["compute_sinq_awq_scale for each target"]
    G --> P["Record scale, or plain SINQ when no candidate wins"]
    P --> H{"more chunks?"}
    S --> H
    H -- yes --> E
    H -- no --> R["Return scales, plain and skipped lists"]
```

## What ships

- `SINQConfig` and `METHOD.SINQ` / `FORMAT.SINQ`.
- `tiling_mode="1d"` (default) or `tiling_mode="2d"` for square tiles along
  both matrix axes.
- `gate_scope="group"` (default) for per-tile rescue inside gated layers, or
  `"module"` for one kurtosis decision per layer.
- `SINQConfig(codebook="uniform" | "nf4" | "nf3")`; NF4 requires 4 bits and
  NF3 requires 3 bits.
- A calibration-free quantizer at `gptqmodel/quantization/sinq.py`.
- An optional A-SINQ calibration pre-pass at
  `gptqmodel/quantization/sinq_awq.py` that reuses the AWQ scale objective.
- `SinqLinear`, a portable Torch kernel at
  `gptqmodel/nn_modules/qlinear/sinq.py`.
- A native checkpoint with GPTQ-shaped `qweight`, `qzeros`, `scales`, and
  `g_idx`, plus a `sinq_scale` tensor and, for the non-uniform codebooks, one
  `sinq_zero` tensor per group and output channel. `sinq_scale` holds one value
  per input channel in 1D mode and one row of values per output-row block in
  2D mode.
- Published `quant_method: "gptqmodel_sinq"` and a save-time warning because
  Transformers 5.23 owns the plain `sinq` name with a different layout.

## A-SINQ search uses the resolved weight grid

The activation pre-pass formerly prepared every candidate on the model-wide
grid. Weight-only packing could later apply a dynamic bit width or group size
to the same projection, so the candidate search measured a different grid from
the one it exported. The pre-pass now resolves the same effective configuration
as packing, using the projection's logical input width.

```mermaid
flowchart TD
    C["compute_sinq_awq_scales"] --> D["clone_weight_only_config_for_module"]
    D -- excluded --> E["Skip the target"]
    D -- included --> S["compute_sinq_awq_scale<br/>resolved formats and groups"]
    S --> F["FP32 score on plain SINQ plus candidate scales"]
    F --> P["WeightOnlyProcessor.quantize_module<br/>same resolved grid"]
    style E fill:#ffe9b3,stroke:#b38600
```

The candidate scorer disables ambient autocast for the reconstruction
matmuls. Its shared AWQ weight statistic normalizes each group, including a
short final group, by its own magnitude. Plain SINQ remains the baseline
candidate on the resolved grid.

For NF4/NF3, the scorer uses the fitted codebook indices and the FP16 row
scales that the checkpoint stores. Previously the score used the unrounded
working reconstruction, which could reverse the ordering of nearby
candidates. SINQ produces the candidate replay from the stored step
during the fit. `compute_sinq_awq_scale` folds the stored column multiplier
into that replay and measures the output error. For every codebook, a
candidate whose row scale cannot be stored as FP16 receives infinite loss.

## Precision expectations

4-bit is the recommended default. 3-bit remains behind calibrated GPTQ, and
the NF3 codebook narrows that gap: on Qwen2.5-0.5B at group 128 it reaches
28.578 PPL versus 32.115 for uniform SINQ in the same run (-11.0%), and stays
52.9% below asymmetric RTN. 2-bit is experimental: at `group_size=128` the
measured WikiText-2 perplexity is in the hundreds of thousands on the test
models, so it is not a usable publication width. `SINQConfig(bits=2)` emits
an explicit warning when the config is constructed. Validate any low-bit
result on the target model before publishing it.

## Algorithm

### 1. Tiling

`tiling_mode="1d"` (the default) uses one-dimensional tiling along the input
axis. A tile is one quantization group (`group_size` input channels). A
trailing partial group is fitted as its own tile.

`tiling_mode="2d"` fits square tiles of `group_size` rows by `group_size`
columns. Partial final row and column blocks are fitted as their own tiles, so
any matrix geometry is accepted. Each 2D tile has its own Sinkhorn row/column
scales; the row scale is folded into that tile's affine `scales`, and the
column scale is stored per output-row block in `sinq_scale`.

The Sinkhorn chunk size caps the number of weight elements passed to a fit,
with room for at least one tile. In 2D mode a batch of complete square tiles
can span multiple output-row blocks. Partial edges are batched separately
based on their actual tile dimensions. The fitted values are copied into
the output and the batch scratch is released before the next fit. Each tile
is fitted independently. NF3 and NF4 also cap the distance workspace
separately, accounting for every codebook level per weight. Quantization-time
Sinkhorn, codebook and A-SINQ transient scratch is bounded and released per
call; see
[QQQ and SINQ quantization scratch](kernel-scratch-lifecycle.md#qqq-and-sinq-quantization-scratch).

#### Tiling flow

Before 2D tiling, every linear used one full-width tile per input group:

```mermaid
flowchart TD
    A["SINQ.quantize"] --> B["one tile per input group<br/>out_features x group_size"]
    B --> C["Sinkhorn row and column scales"]
    C --> D["affine fit per row"]
    D --> E["scales: groups x out_features<br/>sinq_scale: in_features"]
```

The tiling mode now selects the tile geometry and the column-scale layout:

```mermaid
flowchart TD
    A["SINQ.quantize"] --> B{"tiling_mode"}
    B -->|"1d"| C["full-width input-group tiles<br/>out_features x group_size"]
    B -->|"2d"| D["square tiles<br/>group_size x group_size plus partial edges"]
    C --> E["Sinkhorn row and column scales"]
    D --> E
    E --> F["affine fit per row"]
    F --> G["scales: groups x out_features"]
    G --> H{"tiling_mode"}
    H -->|"1d"| I["sinq_scale: in_features"]
    H -->|"2d"| J["sinq_scale: row_tiles x in_features"]
```

| Stage | 1D (default) | 2D (opt-in) |
| --- | --- | --- |
| Tile geometry | `[out_features, group_size]` | `[group_size, group_size]` plus partial edges |
| Row scale | per output row per input group | per output row per 2D tile |
| Column scale | one per input channel | one per input channel per output-row block |
| `sinq_scale` | `[in_features]` | `[ceil(out_features / group_size), in_features]` |
| Quantization cost | baseline | 1.2x to 3.5x slower in the measured sweep |

### 2. Sinkhorn normalization

For each tile, the quantizer computes row and column standard deviations in
FP32 and walks multiplicative row/column scales toward a common target:

- the target is the smaller of the minimum row and column standard deviation,
  plus `1e-6`;
- the target and step calculation clamp standard deviations to `[1e-3, 1e3]`.
  The imbalance uses the unclamped standard deviations at every iteration,
  including the unscaled tile.
- each update is limited to `[0.7, 2.0]` and the log multipliers are clamped to
  `[-0.3, 10.0]`;
- the best imbalance seen during the walk is retained, and a tile whose
  imbalance rises is frozen so later updates cannot make it worse.

`_sinkhorn_scales` scores the unscaled tile and every proposed update within
`sinkhorn_iters`. The previous order scored before updating, leaving the last
proposal unused. A one-iteration fit now accepts its first proposal when its
imbalance improves and retains the unscaled tile when it regresses.

The stored output-row scale is folded into `scales`; the input-column scale is
stored separately as `sinq_scale`. The 1D uniform affine forward passes
`sinq_scale` into the shared GPTQ Torch fast paths instead of reconstructing a
dense weight. The fused GEMV keeps the folded weight in FP32. The small-M
GEMM and streaming tile decoder fold the scale in FP32 and then cast the
weight once to the activation dtype. 2D tiling and the NF4/NF3 codebook path
decode bounded output-column tiles and reduce each one in wide precision, so
no forward materializes the full-layer weight.

```text
W_effective = (qweight - qzeros) * scales * sinq_scale
```

With the default `codebook="uniform"`, the normalized tile is fitted with the
shared affine grid bounds and replayed in the source dtype.

### 3. Non-uniform NF4/NF3 codebooks

`codebook="nf4"` and `codebook="nf3"` replace the affine grid with the
published NormalFloat codebooks:

- NF4 uses the 16-level NormalFloat4 table from QLoRA.
- NF3 uses the 8-level asymmetric floating-point codebook from AFPQ.

For each row of a Sinkhorn-normalized tile, the quantizer applies the
reference codebook shift:

```text
center = row_mean
step   = max(abs(row - center))
zero   = -center / step
code   = argmin(abs((row - center) / step - codebook[code]))
weight = (codebook[code] - zero) * step * row_scale
```

The step is floored relative to the tile magnitude (`tile_amax * eps`) and the
checkpoint's FP16 scale storage (`2**-24`), not by an absolute constant. A
constant row still produces finite parameters, while a small-magnitude row
keeps its own resolution. The stored `scales` tensor holds
`step * row_scale`; `sinq_zero` holds the continuous `zero` shift; and
`qweight` holds the codebook index. The uniform path continues to store its
integer zero points in `qzeros`.

The quantizer sends the fitted indices to the packer as transient uint8
tensors. The replay reconstructs floating weights independently. A large row
mean can erase differences between two fitted levels in that reconstruction,
so recovering indices from replay can select a different code. Callers that
supply external affine operands without fitted indices still use the
reconstruction-based pack path.

| Path | Previous packing source | Current packing source |
| --- | --- | --- |
| Built-in NF4/NF3 quantizer | Reconstruct FP32 replay, recover its nearest indices, then pack | Pack the indices selected during the tile fit |
| External affine operands | Recover indices from the caller's replay | Recover indices from the caller's replay |

```mermaid
flowchart TD
    A["SINQ tile fit selects NF4 or NF3 indices"] --> B["Reconstruct the source-dtype replay"]
    A --> C["Send uint8 indices to CPU"]
    C --> D["SinqLinear.pack writes qweight"]
    E["External replay and affine operands"] --> F["Recover codebook indices"]
    F --> D
```

NF4 is only valid at 4 bits and NF3 only at 3 bits; any other combination is
rejected when the config is constructed.

#### Packing fitted codebook indices

The packer preserves fitted indices and the source bias without drawing random
numbers.  The earlier shared-packer route exposed the whole code matrix as an
FP32 source weight; the external-replay route widened the whole source weight
to FP32 and allocated a full int32 code matrix beside it.  The packer now
consumes one bounded input-column block of uint8 indices at a time.

```mermaid
flowchart LR
    subgraph OLD["Before: full codebook planes"]
        A0["Replay weight or explicit indices"] --> W0["full FP32 weight copy"]
        A0 --> C0["full int32 code matrix"]
        W0 --> P0["shared packer recovers codes"]
        C0 --> P0
        P0 --> Q0["qweight"]
    end
    style W0 fill:#ffccc7,stroke:#cf1322
    style C0 fill:#ffccc7,stroke:#cf1322
```

```mermaid
flowchart LR
    subgraph NEW["After: bounded streaming pack"]
        A1["Source weight or explicit uint8 codes"] --> B1["per input-column block"]
        B1 --> C1["bounded FP32 distance plane<br/>CODEBOOK_DISTANCE_VALUES"]
        C1 --> D1["uint8 code block"]
        D1 --> E1["_pack_codes_to_words or _pack_rows_3"]
        E1 --> F1["qweight rows"]
        G1["Fitted scales and sinq_zero"] --> H1["store SINQ affine buffers"]
    end
```

For external affine operands, `_codebook_codes` widens only one input-column
chunk to FP32 at a time and computes nearest-level distances in place under
`CODEBOOK_DISTANCE_VALUES` (with a minimum 24-column floor for wide layers).
For explicit indices, each packing block slices the caller's uint8 tensor and
moves only that block to host when the codes are device-resident.  Both paths
write packed words directly with the shared word helpers, so the packed bytes
and the affine buffers stay bit-identical to the previous implementation.  See
[SINQ codebook packing scratch](kernel-scratch-lifecycle.md#sinq-codebook-packing-scratch).

### 4. Kurtosis gate

The published algorithm falls back to plain affine RTN when the global
standard (non-Fisher) kurtosis is above `kurtosis_threshold`. The gate
computes the moments after dividing by the largest weight magnitude so uniform
rescaling leaves the decision unchanged. The default is `10.0`, selected from
the WikiText-2 sweep below. Set `kurtosis_threshold=None` to always run the
Sinkhorn walk.

`gate_scope` selects how the threshold is applied:

- `"group"` (default): the module-level decision runs first. A layer that
  passes the gate keeps all-tile Sinkhorn; a layer that fails is refined per
  input-channel tile, and tiles whose own kurtosis passes the threshold still
  use Sinkhorn. Gated tiles are bit-identical to RTN. The mixed path fits the
  gated and normalized tiles separately so a gated tile never passes through
  the FP32 Sinkhorn copy.
- `"module"`: one decision per linear layer, using the kurtosis of the whole
  weight. A gated layer is bit-identical to RTN.

```mermaid
flowchart LR
    A["Before: per-tile mask"] --> B["Read all and any decisions separately"]
    B --> C["For mixed tiles, read each partition's nonempty flag"]
    D["Now: per-tile mask"] --> E["Read the enabled tile count once"]
    E --> F["Route all, none, or two nonempty partitions"]
```

The 1D and 2D layouts share `_fit_tile_batch`. The helper reads the
selected tile count once when a chunk uses a tensor gate. `_fit_tiles` uses
that count for the all-on, all-off or mixed path, and the outer layout uses
the same value for telemetry. Previously the telemetry summed the CUDA
mask again after fitting each chunk.

```mermaid
flowchart LR
    A["1D or 2D tile batch"] --> B["_fit_tile_batch determines gate and count"]
    B --> C["_fit_tiles reuses count to choose fit"]
    B --> D["Layout aggregates selected tile totals"]
    C --> E["Replay and stored parameters"]
```

### 5. Inference dispatch

`SinqLinear.forward` routes the 1D uniform affine path through the shared
`TorchLinear._forward_dispatch` path. The SINQ `_input_channel_scale()` returns
`sinq_scale` for that path, so the fused GPTQ GEMV, the small-M GEMM, the
streaming tile decoder and the dense fallback each apply the column factor
exactly once. With `tiling_mode="2d"`, `sinq_scale` has one row per
output-row block, which the per-input-channel kernel argument cannot
represent, and the NF4/NF3 codebooks have no affine kernel at all. Both use
`_forward_tiled`: decode output columns `[start, stop)` in FP32, apply that
tile's block scale, reduce the tile in FP32 or FP64, add the stored bias once
to the completed reduction, and round once to the activation dtype.
`DECODE_TILE_VALUES` bounds the decoded tile (default `1 << 20` FP32 values,
about 4 MiB); a final tile may be narrower. On the inference path the
activation is also cast and multiplied in row chunks bounded by
`DECODE_ACT_CHUNK_BYTES` (8 MiB on CUDA, `DECODE_ACT_CHUNK_BYTES_CPU` 16 MiB on
CPU), and each chunk product is copied straight into the visible output. See
[Paro and SINQ wide row-chunked reductions](kernel-scratch-lifecycle.md#paro-and-sinq-wide-row-chunked-reductions).

```mermaid
flowchart TD
    A["SinqLinear.forward"] --> B{"sinq_scale present and width matches?"}
    B -- "no" --> E["ValueError"]
    B -- "yes" --> C{"codebook"}
    C -- "nf4/nf3" --> D["_forward_tiled: bounded output-column tiles"]
    C -- "2d" --> D
    D --> W["per tile: FP32 decode, block column scale, wide reduce; bias once, one round"]
    C -- "uniform 1D" --> F["TorchLinear._forward_dispatch"]
    F --> I{"Fused projection eligible and within workspace limit?"}
    I -- "GEMV" --> K["gptq_gemv folds sinq_scale into the FP32 weight"]
    I -- "GEMM" --> M["gptq_gemm folds sinq_scale into the FP32 weight"]
    I -- "declined" --> G{"Streaming available?"}
    G -- "yes" --> H["_forward_streaming: fold sinq_scale into each FP32 tile before the cast"]
    G -- "no" --> N{"scaled weight fits the activation dtype?"}
    N -- "yes" --> N1["FP32 dense decode and fold, then cast the folded weight"]
    N -- "no" --> N2["FP32 or FP64 dense decode and fold, linear_wide_bias"]
    K --> O["fused bias epilogue, one output round"]
    M --> O
    H --> P["tile addmm and bias, one output round"]
    N1 --> P
    N2 --> P
```

For the 1D affine path, all kernels fold the column scale into the decoded
weight. This keeps the activation in range even when multiplying it by the
column scale would overflow FP32. The fused GEMV uses the folded weight
directly in FP32. The fused GEMM and the streaming decoder cast the folded
weight to the activation dtype for their matrix product.

`SinqLinear._scaled_decode_fits` bounds the folded weight by
`max|scales| × maxq × max|sinq_scale| <= finfo(dtype).max` and
`min_nonzero|scales| × min|sinq_scale| >= finfo(dtype).tiny / 2`.
The lower bound is half the smallest normal. It limits the relative
rounding error to `finfo(dtype).eps` within the admitted subnormal range.
The round-to-zero boundary is half the smallest subnormal, which is
`2**-25` in FP16. The FP16 dispatch floor is `2**-15`.

When neither fused nor streaming dispatch applies, the dense path decodes
and folds in FP32, or FP64 if the affine or folded weight falls outside the
FP32 bounds. It casts the folded weight once when the activation dtype passes
the range check. Otherwise it completes the reduction and bias addition in
the wider dtype before rounding the output.

The gate answers are cached per activation signature (shape, dtype, device,
contiguity and gradient flags) and invalidated by `clear_weight_cache`; a
decode loop otherwise repeats the full gate list for every token. `post_init`
puts a freshly packed module in eval mode because the Triton gates and the
streaming decoder are eval-only paths.

| Decision | Before | After |
| --- | --- | --- |
| 1D uniform affine forward | Dense FP32 weight reconstruction per forward | Shared fused GEMV, small-M GEMM or streaming decoder |
| Column-scale application | Multiply the dense weight per forward | GEMV, GEMM and streaming fold the factor into the FP32 weight |
| Range guard | No fused gate and the dense path always reduced wide | GEMV checks the FP32 range. GEMM and streaming also check the activation dtype's range |
| Dense fallback | FP32 decode and fold, wide reduction | Decode and fold in FP32 or FP64, then cast only if the folded weight fits the activation dtype |
| Dispatch cost | Full gate list per token | Cached per activation signature; invalidated by `clear_weight_cache` |
| Codebook forward | Torch gather over the full-layer weight | Bounded output-column tiles: codebook gather, wide reduce, bias once |
| 2D tiling forward | Dense FP32 weight reconstruction per forward | Bounded output-column tiles with one column scale per output-row block, wide reduce |
| Fresh module mode | Constructor training mode until the loader calls `eval()` | `post_init` sets eval |

#### Tiled decode flow

Both non-1D-uniform paths share `SinqLinear._forward_tiled`
(`gptqmodel/nn_modules/qlinear/sinq.py`). Before this change, `_forward` called
`effective_weight()` once per forward and handed the full `[out, in]` FP32
weight to `linear_wide_bias`. The tiled path unpacks only the columns of the
current tile, so the transient weight is bounded by `DECODE_TILE_VALUES`
instead of `in_features * out_features`.

| Stage | Before | After |
| --- | --- | --- |
| Weight materialization | One full `[in, out]` FP32 decode per forward | One `[in, tile]` FP32 decode per tile, released after its reduction |
| Column scale | Folded into the full weight by `effective_weight` | Folded into each tile; a 2D tile crossing a row block applies each block's row |
| Reduction | `linear_wide_bias` over the full weight | `torch.mm` per tile; the inference path writes each tile into the visible output |
| Activation and product planes | Full compute-dtype activation cast and full `rows x tile` product per tile | Inference casts activation rows and writes row chunks bounded by `DECODE_ACT_CHUNK_BYTES` / `DECODE_ACT_CHUNK_BYTES_CPU`; autograd keeps the full plane |
| Bias and rounding | Bias added in FP32, one cast to the activation dtype | Bias and rounding stay in the compute dtype per tile on the inference path; autograd concatenates first and adds the bias once |

Old flow:

```mermaid
flowchart LR
    A["SinqLinear.forward, 2d or codebook"] --> B["effective_weight: full in by out FP32 decode"]
    B --> C["fold sinq_scale into every column"]
    C --> D["linear_wide_bias: full wide reduction"]
    D --> E["add stored bias in FP32"]
    E --> F["round once to the activation dtype"]
```

New flow:

```mermaid
flowchart LR
    A["SinqLinear.forward, 2d or codebook"] --> B["_decode_tile_cols: DECODE_TILE_VALUES / in_features"]
    B --> C{"more output columns?"}
    C -- "yes" --> D["_decode_weight_tile: unpack only start to stop"]
    D --> E["fold zeros, scales and codebook levels in place"]
    E --> F["_apply_column_scale: 1D or per row block"]
    F --> G{"autograd tracked?"}
    G -- "yes" --> I["torch.mm on the full activation; append the wide product"]
    G -- "no" --> RC["_decode_row_chunk_rows: DECODE_ACT_CHUNK_BYTES / row bytes"]
    RC --> RC1["for each row chunk: cast activation rows, torch.mm"]
    RC1 --> RC2["add bias slice; copy chunk into visible output"]
    RC2 --> RC3{"more row chunks?"}
    RC3 -- "yes" --> RC1
    RC3 -- "no" --> J["release the weight tile"]
    I --> C
    J --> C
    C -- "no" --> K["grad path: concat products, add bias once, round once"]
    K --> L["return the activation-dtype output"]
```

#### Apple Silicon MLX/Metal

`MlxSINQLinear` transfers the GPTQ-shaped `qweight`/`qzeros`/`scales` payload
to MLX affine words and wraps the stock `mlx.nn.QuantizedLinear` with the
`sinq_scale` applied to the activation before the matmul. The packed weight
is never expanded to a dense tensor. Only the uniform 1D tiling with
32-aligned input and output widths is transferable; 2D tiling and the NF4/NF3
codebooks keep the Torch path.

On an M5 Ultra with a synthetic `K=N=4096`, 4-bit, group-128 layer:

| Tokens | Torch CPU | Torch MPS | MLX Metal | MLX vs fastest Torch |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4.62 ms | 2.25 ms | **0.17 ms** | **13x** |
| 8 | 5.65 ms | 2.23 ms | **0.21 ms** | **11x** |
| 128 | 6.59 ms | 2.42 ms | **0.27 ms** | **9x** |

The MLX path stays within relative L2 `7.3e-4` of the Torch FP32 reference
across the three token counts. See
[MLX runtime](mlx-runtime.md#sinq-linear-dispatch).

### 6. A-SINQ calibration (optional)

`SINQConfig(awq=True, awq_samples=16, awq_grid=20, awq_search="two-stage", awq_topk=4)`
runs one calibration pre-pass before the weight-only looper mutates any layer:

1. Capture each target linear's native input rows from `CalibrationConfig.dataset`.
2. Compute the AWQ per-channel weight mean and the activation magnitude mean.
3. Rank the `awq_grid` `x_mean ** alpha / w_mean ** (1 - alpha)` candidates
   the AWQ search uses with a cheap activation-weighted affine-step proxy.
   In the default `awq_search="two-stage"` mode, score only the proxy's top
   `awq_topk` candidates through SINQ's own affine fit on the folded weight.
   `awq_search="full"` scores every candidate, as earlier releases did.
4. Select the candidate with the smallest dense-output reconstruction error,
   including the calibration-free plain-SINQ result as a baseline.
5. Fold that scale into the weight and store its inverse in `sinq_scale`.

`_candidate_step_error` reduces the squared activation-to-scale ratio within
each input group, then multiplies the group total by each output row's squared
step. Previously the proxy expanded each step back to every input column.
The grouped reduction keeps the original per-element normalization and uses
the actual width of a partial final group.

#### A-SINQ search scratch

The A-SINQ proxy and weight-mean helpers bound their weight planes.
`_candidate_step_error_tensor` folds bounded row tiles and retains only the
per-(row, group) maxima and minima, and `_awq_weight_mean` delegates bounded
row chunks to `weight_mean`. CPU and MPS half-precision weights use the same
row tiling, while CUDA FP16/BF16 keeps `weight_mean`'s FP64-accumulating tile
path. The score, group normalization and selected scale are unchanged;
measurements and diagrams are in [Residual quantizer encode and solver
scratch](kernel-scratch-lifecycle.md#residual-quantizer-encode-and-solver-scratch).

The scale is folded before the affine fit:

```text
W_folded = W * s
W_effective = Q(W_folded) / s
```

The Sinkhorn walk is skipped for A-SINQ. Its column estimate is proportional to
the column magnitude of the tile it normalizes, so running the walk on the
folded weight divides the calibration back out; its row estimate is absorbed by
the per-group affine scale (up to the storage floor). Measured on
Qwen2.5-0.5B-Instruct, keeping the walk raises the mean per-layer output error
from 0.80x to 0.95x of plain SINQ.

The final checkpoint stores `Q(W * s)`, the affine scales, and
`sinq_scale = 1 / s`. A module with no captured rows (an unexecuted MoE expert,
for example) keeps plain SINQ, and so does a module whose best candidate is the
calibration-free result. The pre-pass moves the dense model to the calibration
device for the capture, so A-SINQ requires the model to fit on that device; the
weight-only quantization itself still streams layer by layer.

#### Calibration failure handling

`compute_sinq_awq_scales` keeps plain SINQ for targets with no captured rows
or with an activation width that differs from the projection's input width.
Capture checks every batch before sharing or concatenating rows. A width
mismatch discards any earlier rows for that target. The single-projection
search also checks the width and raises `SinqAwqLayoutError` on a mismatch.
Numerical failures and invalid search configuration raise `ValueError` and
abort calibration. The search excludes candidates whose row scales cannot be
stored as positive finite FP16 values and raises if none can be stored.

| Failure | Before | After |
| --- | --- | --- |
| Captured activation width differs from projection input width | One width skips the target. Mixed widths can fail during concatenation. | Capture skips only that target. |
| Non-finite fit, invalid scale fold, or invalid search options | Target skipped. | `ValueError` propagates. |
| Non-finite loss for a storable fit, or no storable fit | Search can return a non-finite loss. | `ValueError` propagates. |

```mermaid
flowchart TD
    A["compute_sinq_awq_scales"] --> B["capture_linear_inputs"]
    B --> C{"Rows present and widths match?"}
    C -- no --> H["Record skipped target"]
    C -- yes --> D["compute_sinq_awq_scale"]
    D -- SinqAwqLayoutError --> H
    D -- "Fit, loss or configuration error" --> E["Propagate ValueError"]
    D -- "Scale or identity wins" --> F["Record scale or plain target"]
```

#### Calibration score range

Previously, the search squared projection residuals in their original FP32
units. Large finite calibration rows could make every candidate score
infinite before the winner was chosen.

```mermaid
flowchart LR
    A[Calibration rows and source weights] --> B[Choose a power-of-two unit for each operand]
    B --> C[Score dense and fitted projections in common units]
    C --> D[Select the lowest calibration error]
    D --> E[Restore the winning score to the original squared units]
```

Ordinary scores stay in their original units. When the range check needs
normalization, candidate construction still uses the original input-channel
statistics, and the two-stage proxy uses the same units as the dense reference.

#### Search strategy

The two-stage mode changes only which candidates reach the real affine fit; it
does not replace that fit with the proxy. The proxy folds each candidate
scale, measures the affine grid step of every weight group, unfolds the step
back into the weight domain, and weights it by the captured activation
magnitude. The default keeps the top four candidates. 2D tiling and the
NF4/NF3 codebooks use the full grid because their fit is not the 1D uniform
affine step the proxy models.

```mermaid
flowchart LR
    A["Before: fold the candidate scale into the weights"] --> B["Expand the measured steps into new buffers"]
    C["Now: fold the candidate scale into the weights"] --> D["Write each group's unfolded step into the folded buffer"]
    B --> E["Weight the squared steps by activation magnitude"]
    D --> E
```

Old flow:

```mermaid
flowchart TD
    A["grid candidate"] --> B["fold s into W"]
    B --> C["SINQ affine fit"]
    C --> D["effective weight"]
    D --> E["reconstruction error"]
    E --> F{"more candidates?"}
    F -- "yes" --> A
    F -- "no" --> G["best candidate or plain"]
```

New flow:

```mermaid
flowchart TD
    A["A-SINQ calibration"] --> B["rank awq_grid with step proxy"]
    B --> C{"awq_search"}
    C -- "full" --> D["score every candidate"]
    C -- "two-stage" --> E{"1D uniform?"}
    E -- "yes" --> F["score top awq_topk candidates"]
    E -- "no" --> D
    F --> G["best candidate or plain"]
    D --> G
```

| Area | Before | After |
| --- | --- | --- |
| Default search | Every `awq_grid` candidate through the SINQ affine fit | Proxy ranks all candidates; only the top `awq_topk` reach the affine fit |
| Full grid | Always | `awq_search="full"` |
| 2D tiling and NF4/NF3 | Full grid | Unchanged full grid |
| Fits per layer at `awq_grid=20` | 21 (plain plus every candidate) | 5 with `awq_topk=4` (plain plus four candidates) |
| Accuracy on the fixed 256x256 regression fixture | Full-grid best | Same selected scale and error; the two-stage error is within `1e-5` of the full grid |
## Checkpoint layout

| Tensor | Shape | Purpose |
| --- | --- | --- |
| `qweight` | GPTQ packed `[ceil(in_features * bits / 32), out_features]` | Integer codes |
| `qzeros` | `[num_groups, ceil(out_features * bits / 32)]` | Packed logical zero points |
| `scales` | `[num_groups, out_features]` | Affine step including the output-row scale |
| `g_idx` | `[in_features]` | Input-channel group index |
| `sinq_scale` | `[in_features]` for `tiling_mode="1d"`; `[ceil(out_features / group_size), in_features]` for `"2d"` | FP32 input-column scale |
| `sinq_zero` | `[num_groups, out_features]` | FP32 continuous codebook shift; required only for NF4/NF3 |

`sinq_scale` is required. Loading preserves its stored dtype, including FP16
and BF16 tensors from earlier checkpoints. The uniform affine
1D `SinqLinear.forward` passes `sinq_scale` into the shared GPTQ decode.
GEMV consumes the folded weight in FP32. GEMM and streaming fold in FP32
before casting the weight. The dense fallback folds in FP32 or FP64 and
uses the activation dtype for the weight only when the folded range fits. 2D tiling
and the NF4/NF3 codebook path use `_forward_tiled`: each bounded
output-column tile is decoded and scaled in FP32, reduced in FP32 or FP64,
and the stored bias is added once before the single output round. On the
inference path the activation is cast in bounded row chunks per output-column
tile instead of materializing the whole FP32 activation plane. Bias is
added in the wide reduction and the output is rounded to the input dtype.
`SinqLinear.effective_weight` returns the same reconstruction for in-memory
dequantization. `gptqmodel.utils.model_dequant.dequantize_model` also reconstructs
SINQ checkpoints from files, including when the column scale lives in another
shard.

`sinq_zero` is required when `codebook` is `nf4` or `nf3`. Its values are
finite and may be negative; the kernel subtracts it from the codebook level
before applying `scales` and `sinq_scale`. Uniform checkpoints do not carry
this tensor, so existing checkpoints keep their original layout.

### Dense checkpoint replay precision

Before this change, exporting to FP64 widened the result after the affine
decode and SINQ column scale product had already been computed in FP32.

```mermaid
flowchart LR
    A[Packed codes and scales] --> B[Unpack integer codes]
    B --> C[Decode affine weights in FP64 for FP64 export]
    C --> D[Fold the 1D or 2D column scale in FP64]
    D --> E[Write dense safetensors]
```

Other dense export dtypes use the FP32 decode. The codebook levels retain
their canonical FP32 values when widened for the FP64 calculation.

## Loading and Transformers interoperability

Transformers 5.23 registers `SinqHfQuantizer` for the plain `sinq` name. That
quantizer expects the official `W_q` / `meta` checkpoint layout and the
`sinq` package. GPT-QModel's native layout is GPTQ-shaped plus `sinq_scale`, so
it publishes the non-colliding alias:

```json
{
  "quant_method": "gptqmodel_sinq",
  "method": "sinq",
  "format": "sinq"
}
```

`GPTQModel.load` accepts both `gptqmodel_sinq` and `sinq` and normalizes both
to `METHOD.SINQ`. Plain Transformers sees `gptqmodel_sinq` as an unknown
quantization type, warns, and random-initializes the linear layers. The save
path emits that warning and names `GPTQModel.load` as the supported reader.
The official HF `W_q` / `meta` layout is not exported in this version.

## Flow

RTN and SINQ share the private FP32 source workspace. Flattening,
transposition, and padding run after a single owned conversion.

```mermaid
flowchart LR
    A["Before: narrow source"] --> B["Copy in the source dtype"]
    B --> C["Widen the copy"]
    D["Now: narrow source"] --> E["Convert directly into owned FP32 storage"]
```

### Before

```mermaid
flowchart LR
    A["dense weight"] --> B["RTN per-group affine"]
    B --> C["GPTQ-shaped checkpoint"]
    C --> D["shared GPTQ Torch decode"]
```

### After

```mermaid
flowchart TD
    A["SINQConfig"] --> B["WeightOnlyLooper"]
    B --> C["SINQ.quantize"]
    C --> D["FP32 weight copy"]
    D --> E{"gate_scope"}
    E -- "module" --> F{"module kurtosis <= threshold?"}
    E -- "group" --> G{"module kurtosis <= threshold?"}
    F -- "yes" --> H["Sinkhorn row/column normalization"]
    F -- "no" --> I["identity normalization"]
    G -- "yes" --> H
    G -- "no" --> T{"tile kurtosis <= threshold?"}
    T -- "yes (tile)" --> H
    T -- "no (tile)" --> I
    H --> U{"codebook"}
    I --> U
    U -- uniform --> J["affine RTN grid per tile"]
    U -- nf4/nf3 --> V["mean shift + nearest NormalFloat level"]
    J --> K["scales, zeros, g_idx, sinq_scale"]
    V --> L["scales, sinq_zero, g_idx, sinq_scale"]
    K --> M["SinqLinear.pack"]
    L --> M
    M --> N["qweight, qzeros, scales, g_idx, sinq_scale[, sinq_zero]"]
    N --> O["SinqLinear.forward"]
    O --> P{"codebook"}
    P -- "uniform 1D" --> Q["TorchLinear._forward: fused GEMV / small-M GEMM / streaming"]
    P -- "nf4/nf3 or 2d" --> S["_forward_tiled: bounded output-column tiles"]
    Q --> T["sinq_scale folded into the FP32 reduction; bias epilogue"]
    S --> U["FP32 or FP64 tile reduction and bias"]
    T --> R["Round output to input dtype"]
    U --> R
    N --> X["dequantize_model: SINQ format"]
    X --> Y{"All packed fields present?"}
    Y -- "yes" --> Z["(decoded level − zero) × group and column scales"]
    Y -- "no" --> F1["Reject incomplete checkpoint"]
    style F1 fill:#f8d7da,stroke:#b02a37
```

### A-SINQ

```mermaid
flowchart TD
    A["SINQConfig(awq=True)"] --> B["prepare calibration batches"]
    B --> C["move dense model to calibration device"]
    C --> D["capture native linear inputs"]
    D --> E["awq_grid candidates"]
    E --> F["rank with step proxy"]
    F --> G{"two-stage and 1D uniform?"}
    G -- "yes" --> H["score top awq_topk with the affine fit"]
    G -- "no" --> I["score every candidate with the affine fit"]
    H --> J["best candidate or plain"]
    I --> J
    J --> K["store per-linear scale"]
    K --> L["move model back"]
    L --> M["WeightOnlyLooper"]
    M --> N["SINQ.quantize with awq_scale"]
    N --> O["fold s before the affine fit"]
    O --> P["sinq_scale = 1 / s"]
    P --> Q["existing SinqLinear forward"]
    D -. missing rows .-> R["plain SINQ fallback"]
    style R fill:#fff3cd,stroke:#997404
```

### Before and after

| Area | Before | After |
| --- | --- | --- |
| Method selection | No SINQ config or kernel | `METHOD.SINQ`, `FORMAT.SINQ`, `SINQConfig` |
| Quantizer | RTN per-group affine only | Sinkhorn-normalized uniform affine or NF4/NF3 fit with exact RTN fallback |
| Gate granularity | One kurtosis decision per layer | `group` (default) or per-layer `module`; gated tiles stay exact RTN |
| Checkpoint | GPTQ tensors only | GPTQ tensors plus required `sinq_scale` and optional `sinq_zero` |
| HF name | No SINQ layout | `gptqmodel_sinq` alias; plain `sinq` remains owned by Transformers |
| Dequantization | Raw `dequantize_weight` | In-memory and file export include the column scale and codebook shift |
| Calibrated variant | Not available | `SINQConfig(awq=True)` captures activations, searches the AWQ scale grid, and folds the result into the same checkpoint layout |
| Calibration cost | None | One pre-pass over `awq_samples` calibration batches; measured below |

## Example

```python
from gptqmodel import Quantize, SINQConfig

quantize_config = SINQConfig(
    bits=3,
    group_size=64,
    codebook="nf3",
    sinkhorn_iters=16,
    kurtosis_threshold=10.0,
    gate_scope="group",  # or "module" for layer-level gating
)

Quantize(quantize_config, model="Qwen/Qwen3-0.6B").Run().save("Qwen3-0.6B-sinq")
```

Use `codebook="uniform"` (the default) for the affine grid, `codebook="nf4"`
at 4 bits, or `codebook="nf3"` at 3 bits.

A-SINQ uses the same config plus calibration rows:

```python
from gptqmodel import Quantize, SINQConfig

quantize_config = SINQConfig(
    bits=4,
    group_size=128,
    awq=True,
    awq_samples=16,
    awq_grid=20,
    awq_search="two-stage",  # or "full" to score every grid point
    awq_topk=4,
)

job = Quantize(quantize_config, model="Qwen/Qwen2.5-0.5B-Instruct", data=calibration_texts)
job.Run().save("Qwen2.5-0.5B-asinq")
```

## Support

| Property | Value |
| --- | --- |
| Bits | `2` (experimental), `3`, `4`, `8` |
| Codebooks | `uniform` (default), `nf4` (4-bit only), `nf3` (3-bit only) |
| Group sizes | `-1`, `8`, `16`, `32`, `64`, `128`, `256`, `512`, `1024` |
| Tiling | `"1d"` (default), `"2d"` |
| Dtypes | BF16, FP16 |
| Devices | CPU, NVIDIA CUDA, AMD ROCm |
| Backend | `BACKEND.GPTQ_TORCH` |
| Symmetric | No (`sym=False`) |
| Activation ordering | No (`desc_act=False`) |
| Calibrated variant | `SINQConfig(awq=True)`; requires `CalibrationConfig.dataset` |

Three-bit packing requires both matrix axes to be divisible by 32. The
2/4/8-bit packers handle a partial final input word through the original
packer when a shape is not 32-aligned.

## Measured impact

WikiText-2 perplexity, weight-only, `group_size=128`, default
`gate_scope="group"` and `kurtosis_threshold=10.0`. GPTQ sees 128 calibration
windows of 512 tokens. Each score uses the same 32,768 input tokens (16 windows
of 2,048), with 32,752 next-token targets. RTN uses the asymmetric affine grid
SINQ also uses, so the RTN/SINQ pair differs only in the Sinkhorn
normalization and the gate; GPTQ is the calibrated, symmetric reference. SINQ
scores use the quantizer's reconstructed weight; the packed checkpoint path is
cross-checked separately at the default threshold.

### Qwen2.5-0.5B-Instruct

| Bits | FP16 | RTN (asym) | GPTQ (sym, calibrated) | SINQ | SINQ vs RTN |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 13.918 | 16.623 | 15.176 | 16.100 | -3.1% |
| 3 | 13.918 | 60.677 | 23.292 | 32.033 | -47.2% |
| 2 | 13.918 | 629,552 | 6,403 | 141,355 | -77.6% |

### NF3 codebook A/B (3-bit, Qwen2.5-0.5B-Instruct)

Both rows use the same checkpoint/reload path, evaluation windows, and default
gate (`gate_scope="group"`, `kurtosis_threshold=10.0`):

| Config | PPL | Delta vs uniform |
| --- | ---: | ---: |
| SINQ uniform | 32.115 | — |
| SINQ NF3 | 28.578 | -11.0% |

### SmolLM2-135M

| Bits | FP16 | RTN (asym) | GPTQ (sym, calibrated) | SINQ | SINQ vs RTN |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 14.540 | 19.600 | 17.511 | 17.527 | -10.6% |
| 3 | 14.540 | 118.933 | 37.384 | 48.932 | -58.9% |
| 2 | 14.540 | 6,819,889 | 66,353 | 509,783 | -92.5% |

SINQ beats RTN at every width and the gap grows as the grid gets coarser:
-3.1% / -47.2% / -77.6% on Qwen2.5-0.5B-Instruct and -10.6% / -58.9% /
-92.5% on SmolLM2-135M for 4/3/2 bits. Calibrated GPTQ stays ahead at 4 and
3 bits, which is expected because SINQ never sees activations. At 3 bits the
NF3 codebook lowers Qwen2.5-0.5B PPL from 32.115 (uniform) to 28.578 in the
same run, an 11.0% relative improvement; calibrated GPTQ is still lower at
23.292. Two-bit at group 128 is not a usable configuration for any of the
three methods; the row is listed only to show the low-bit trend.

### Two-dimensional tiling A/B

WikiText-2 PPL with the same evaluation windows and gate settings. `1D` is
`tiling_mode="1d"`; `2D` is `tiling_mode="2d"`. Negative change means 2D is
better.

| Model | Bits | Group | 1D | 2D | 2D vs 1D |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct | 4 | 128 | 16.101 | 16.273 | +1.1% |
| Qwen2.5-0.5B-Instruct | 4 | 64 | 15.637 | 15.495 | -0.9% |
| Qwen2.5-0.5B-Instruct | 3 | 128 | 32.039 | 29.263 | -8.7% |
| Qwen2.5-0.5B-Instruct | 3 | 64 | 23.224 | 24.686 | +6.3% |
| Qwen2.5-0.5B-Instruct | 3 | 256 | 44.027 | 40.478 | -8.1% |
| Qwen2.5-0.5B-Instruct | 2 | 128 | 142,911 | 114,805 | -19.7% |
| Qwen2.5-1.5B-Instruct | 4 | 64 | 9.767 | 9.666 | -1.0% |
| Qwen2.5-1.5B-Instruct | 3 | 128 | 14.441 | 14.035 | -2.8% |

2D wins on the coarser grids and on both tested models at 3-bit
`group_size=128`; it loses at 4-bit `group_size=128` and 3-bit
`group_size=64`, so 1D remains the default. The quantization time in this
sweep was measured before complete-tile batching: 2D took 1.2x to 3.5x the 1D
time (for example 27.9 s versus 8.8 s for Qwen2.5-0.5B-Instruct at 4-bit group
128). Inference cost is unchanged because the checkpoint still stores packed
GPTQ codes and one extra scale row per output block. Complete square tiles are
now fitted in chunks that can span multiple output-row blocks, reducing
the number of fit calls.

### Kurtosis threshold sweep

Module-level gate. Each cell is WikiText-2 PPL / fraction of linear layers
whose kurtosis passed the threshold.

| Model | Bits | None | 10 (default) | 5 | 3 |
| --- | ---: | ---: | ---: | --: | --: |
| Qwen2.5-0.5B-Instruct | 4 | 16.021 / 100% | 16.098 / 91.7% | 15.996 / 46.4% | 16.623 / 0% |
| Qwen2.5-0.5B-Instruct | 3 | 32.797 / 100% | 32.375 / 91.7% | 45.438 / 46.4% | 60.667 / 0% |
| SmolLM2-135M | 4 | 17.549 / 100% | 17.537 / 97.1% | 18.154 / 75.2% | 19.600 / 0% |
| SmolLM2-135M | 3 | 46.751 / 100% | 49.140 / 97.1% | 69.191 / 75.2% | 118.991 / 0% |

Per-group gate (`gate_scope="group"`, default). Each cell is PPL / fraction of
input-channel tiles that used Sinkhorn.

| Model | Bits | None | 10 | 5 | 3 |
| --- | ---: | ---: | --: | --: | --: |
| Qwen2.5-0.5B-Instruct | 4 | 16.021 / 100% | 16.100 / 91.9% | 16.003 / 54.6% | 16.623 / 0% |
| Qwen2.5-0.5B-Instruct | 3 | 32.797 / 100% | 32.033 / 92.1% | 38.041 / 57.0% | 60.667 / 0% |
| SmolLM2-135M | 4 | 17.549 / 100% | 17.527 / 94.5% | 18.029 / 75.6% | 19.600 / 0% |
| SmolLM2-135M | 3 | 46.751 / 100% | 48.932 / 94.6% | 69.625 / 76.3% | 118.991 / 0% |

The sweep explains the default change. Threshold 5.0 gates out 53.6% of
Qwen layers and 24.8% of SmolLM2 layers; at 3 bits that is a large PPL
regression because RTN is much worse than Sinkhorn on those layers. Threshold
10.0 keeps Sinkhorn on 91.7% / 97.1% of layers and is the best single
module-level default across the four rows. `None` is competitive on SmolLM2
3-bit but disables the heavy-tail fallback entirely.

Per-group gating keeps the module-level decision for layers that pass and
refines only layers that fail: each input-channel tile is normalized when its
own kurtosis passes the threshold, and gated and normalized tiles are fitted
separately so gated tiles stay bit-identical to RTN. At the default threshold
10.0 this improves Qwen 3-bit from 32.375 to 32.033 (-1.1%), SmolLM2 4-bit
from 17.537 to 17.527, and SmolLM2 3-bit from 49.140 to 48.932, while Qwen
4-bit is unchanged within 0.002 PPL (16.100 vs 16.098). `gate_scope="module"`
keeps the previous layer-level behavior.

Quantization is calibration-free. Earlier runs recorded 7.7/9.1/8.7 s for
SINQ on Qwen2.5-0.5B-Instruct at 4/3/2 bits versus 18.9/23.5/23.2 s for GPTQ;
the script also records peak memory in `results.json`.

### A-SINQ (calibrated)

A-SINQ uses the same 4-bit checkpoint and inference path as SINQ. The
calibrated scale search adds one pre-pass; every measured run used 16
calibration windows of 512 tokens (8,192 tokens) and the 20-point AWQ grid.

| Model | Bits | FP16 | GPTQ | SINQ | A-SINQ | A-SINQ vs GPTQ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolLM2-135M | 4 | 14.540 | 17.496 | 17.530 | 17.133 | -2.1% |
| Qwen2.5-0.5B-Instruct | 4 | 13.918 | 15.103 | 16.100 | 15.425 | +2.1% |

Calibration cost, measured on one calibration device:

| Model | Calibrated layers | Capture | Search | Total | Peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| SmolLM2-135M | 207 | 1.5 s | 38.3 s | 39.9 s | 461 MiB |
| Qwen2.5-0.5B-Instruct | 162 | 1.6 s | 17.8 s | 19.4 s | 1,484 MiB |

Wall-clock varies with host load: these runs shared the host with other jobs.
Peak memory is the activation capture, which grows with `awq_samples`.
A re-run on the two-dimensional-tiling base reproduced the SmolLM2-135M row
exactly (17.133 versus GPTQ 17.496) with the same 8,192-token, 20-point
pre-pass; its search phase ranged from 38 s to 120 s across host-load
conditions.

The A-SINQ row is measured beside its own GPTQ/SINQ baselines in the same run,
so small differences from the table above are run-to-run noise. A-SINQ moves
SmolLM2-135M from 0.2% behind GPTQ to 2.1% ahead, and Qwen2.5-0.5B-Instruct
from 6.6% behind to 2.1% behind. The remaining gap is the second-order error
feedback GPTQ applies and A-SINQ does not. Raising `awq_samples` did not help
in our measurements: Qwen2.5-0.5B-Instruct scored 15.72 with 64 windows
(32,768 tokens) against 15.42 with 16.

Reproduce with:

```bash
python scripts/benchmark_sinq_ppl.py \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --configs dense,rtn,gptq,sinq,asinq \
    --bits 4 --group-size 128 \
    --kurtosis-threshold 10 --gate-scope group

python scripts/benchmark_sinq_ppl.py \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --configs dense,rtn,sinq,sinq_nf3 \
    --bits 3 --group-size 128 \
    --kurtosis-threshold 10 --gate-scope group
```

### Decode throughput

4-bit, `group_size=128`, FP16, 64 greedy tokens, median of 5 runs. The value
is SINQ decode wall time relative to RTN on the same backend, so lower is
better. Both models use the uniform affine checkpoint path.

| Model | Before | After |
| --- | ---: | ---: |
| Qwen2.5-0.5B | 1.848× | 0.837–0.877× |
| Qwen2.5-1.5B | — | 0.845–0.877× |

The before column was measured on the 0.5B model. The 1.5B row verifies that
the same direction holds at a larger width.

Reproduce with `python scripts/benchmark_sinq_decode.py`; the model, dtype,
bits, group size, token count and repeat count are all command-line options.

### Fused linear throughput

4-bit uniform 1D, `group_size=128`, FP16, one linear forward over seven
projection shapes (896x896 through 11008x4096), median of cold-cache
`do_bench` runs. The value is SINQ forward latency relative to the GPTQ Torch
fused forward with the same packed layout on the same device, so lower is
better. Only rows where both modules selected a fused kernel are listed.

| Device class | Batch | SINQ / GPTQ |
| --- | ---: | ---: |
| CUDA fused entry | 1 | 0.93x-1.09x (median 1.02x) |
| CUDA fused entry | 8 | 1.02x-1.10x (median 1.04x) |
| CUDA fused entry | 32 | 1.00x-1.11x (median 1.06x) |
| CUDA fused entry | 64 | 0.97x-1.21x (median 1.05x) |
| ROCm fused entry | 1 | 1.00x-1.04x (median 1.02x) |
| ROCm fused entry | 8 | 1.14x-1.41x (median 1.25x) |

The single-token results were measured with a GEMV that applied
`sinq_scale` to the FP32 activation. The current GEMV folds it into the FP32
weight. The small-M GEMM also folds the factor into each weight before the
cast. At batch 8, the measured ROCm fused entry took 1.25x-1.35x the GPTQ
kernel time. The measurements cover batches eligible for the fused kernels.

Reproduce with `python scripts/benchmark_sinq_fused.py --device cuda:0`
(`--dtype` and `--batches` are available). The table is FP16 because BF16
small-M GEMM stays on the dense path wherever the device's measured dtype gate
excludes it.

## Limitations

- Two-bit is experimental. Use 4-bit for published checkpoints unless the
  target model has been validated separately at 2 bits.
- Two-dimensional tiling is opt-in (`tiling_mode="2d"`); 1D remains the
  default because 2D is slower to quantize and does not win at every
  width/group combination.
- A-SINQ requires calibration rows and enough accelerator memory to hold the
  dense model for the capture pass.
- NF4/NF3 use the reference mean shift only; the minmax shift variant is not
  exposed as a config option.
- The native checkpoint is not the official Transformers SINQ `W_q` / `meta`
  format.
- No vLLM, SGLang, LoRA training, or adapter support is claimed.
- The 1D uniform affine path reuses the shared GPTQ fused GEMV, small-M GEMM
  and streaming tile decoder with `sinq_scale`; 2D tiling and NF4/NF3 keep the
  wide dense reduction and do not use those affine fast paths. Fused dispatch
  is limited to registered ROCm/CUDA fused architectures, eval mode, and
  checkpoints whose folded weight fits FP32 for GEMV or the activation dtype
  for GEMM.
- Per-group gating only refines layers that fail the module-level gate; the
  measured gain is model and bit-width dependent.

## Validation

The CPU suite covers the scalar Sinkhorn oracle, the affine oracle, degenerate
tiles, boundary values, the kurtosis fallback, all advertised bit widths,
group sizes, non-32-aligned 2/4/8-bit packing, checkpoint round trips, and the
HF alias warning. It also covers the per-tile kurtosis vector, mixed
gated/normalized tile fits, `gate_scope` validation and serialization, 2D tile
placement, partial 2D edges, chunking invariance, the 2D checkpoint layout,
and 2D/codebook composition. NF coverage adds the published codebook tables, a
separate FP64 nearest-level oracle, exact code recovery after packing,
save/reload parity, and dense file export. Device tests cover FP16 and BF16
quantization, packing, forward parity against the decoded weight plus column
scale, the dtype contract, the mixed per-group path, and kernel selection on
NVIDIA CUDA and AMD ROCm for both tiling modes. Fused-path tests assert that
1D decode selects `gptq_gemv`, that the small-M path selects `gptq_gemm` where
the dtype and architecture gates admit it, and that the streaming decoder
applies `sinq_scale`; each visible output equals one rounding of the wide FP32
result and repeated forwards retain no dense weight. A 2D test pins the dense
wide path and rejects the fused and streaming gates. Kernel tests compare
the scaled GEMV and GEMM with FP64 oracles. Boundary tests cover factors that
overflow or underflow before folding, finite outputs with folded weights
outside the FP32 range, and the FP16 dispatch floor. A-SINQ coverage
adds the fold order, the Sinkhorn skip, the plain-SINQ fallback, activation
capture, config round trips, and a tiny-model calibration run, plus device
quantize/pack/forward.
`scripts/benchmark_sinq_ppl.py` reproduces the PPL rows with
`--kurtosis-threshold`, `--gate-scope`, `--tiling-mode`, `--awq-samples`, and
`--awq-grid`, and scores dense/RTN/GPTQ/SINQ/NF4/NF3/A-SINQ on the same
calibration and evaluation windows; the applied ratios are collected from
`SINQ.sinkhorn_stats`.

## References

- [SINQ paper](https://arxiv.org/abs/2509.22944): Lorenz K. Muller, Philippe
  Bich, Jiawei Zhuang, Ahmet Celik, Luca Benfenati, and Lukas Cavigelli.
- [Reference implementation](https://github.com/huawei-csl/SINQ) (behavioral
  reference only; no code copied).
- [QLoRA](https://arxiv.org/abs/2305.14314): the NormalFloat4 codebook used
  by `codebook="nf4"`.
- [AFPQ](https://arxiv.org/abs/2311.01792): the 3-bit asymmetric
  floating-point codebook used by `codebook="nf3"`.
- [Transformers SINQ documentation](https://huggingface.co/docs/transformers/main/quantization/sinq).

### Folding replay scales with partial output tiles

The quantization error folds column scales into the replay in panels and
subtracts the resulting values from the owned source copy. A panel stays
within 256 output rows, and the final mean reads the whole error tensor.

```mermaid
flowchart LR
    A["Before: replay weights"] --> B["Fold a full effective projection"]
    C["Now: replay weights"] --> D["Fold and subtract one row panel at a time"]
    B --> E["Reduce mean absolute error"]
    D --> E
```

Before this change, a partial final output tile caused replay to repeat every
tile's FP32 column scale for each row, then multiply the whole projection and
round to its replay dtype.

```mermaid
flowchart LR
    A[2D scales and replay rows] --> B[View full row tiles and final short tile]
    B --> C[Broadcast scales over full tiles]
    B --> D[Broadcast final scale over short tile]
    C --> E[Write replay dtype result]
    D --> E
```

With gradients enabled, replay combines the two broadcast products before the
final cast so both inputs retain their gradient paths.
