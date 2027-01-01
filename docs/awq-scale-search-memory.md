<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# AWQ scale-search replay sizing and fallback thresholds

AWQ scores every candidate scale by replaying the captured calibration
activations through the module group. The replay is chunked by a memory budget
derived from `AWQProcessor.max_chunk_memory` (1 GiB by default). This page
documents the two contracts that decide how that replay is bounded and how a
`fallback=` dictionary resolves its threshold. It was introduced by the fix for
[issue #4087](https://github.com/ModelCloud/GPTQModel/issues/4087).

## 1. Replay row sizing

`AWQProcessor._search_best_scale` captures the module input `inp` and calls
`_scale_search_replay_batch_size(inp)`. The returned value is the number of
leading-dimension rows per replay forward:

* `None` or `0` means one forward over the whole capture.
* A positive value means `_iter_prepared_forward_outputs` splits `x` along
  `dim=0` into chunks of that many rows.

`_build_chunked_reference_outputs` materializes one FP reference chunk per
replay, and `_compute_best_scale` compares each candidate-scale replay against
those chunks. Equal-length calibration windows are concatenated by
`_can_concat_batch_tensors` into a 3-D `[batches, seq, hidden]` capture, so one
leading-dimension row is a full `seq * hidden` slice, not a single hidden
vector.

```mermaid
flowchart TD
    A["_search_best_scale: captured inp"] --> B["_scale_search_replay_batch_size"]
    B --> C{"x.dim == 0 or<br/>rows <= 1?"}
    C -- yes --> D["return None<br/>one forward"]
    C -- no --> E{"x.numel == 0?"}
    E -- yes --> D
    E -- no --> F["rows = x.shape[0]<br/>elements_per_row = x.numel // rows"]
    F --> G["bytes_per_row = elements_per_row<br/>* element_size * 3"]
    G --> H{"budget_rows = max_chunk_memory // bytes_per_row<br/>budget_rows >= rows?"}
    H -- yes --> I["return 0<br/>whole replay fits"]
    H -- no --> J["return max(quant_batch_size, budget_rows)<br/>chunked replay"]
    J --> K["_iter_prepared_forward_outputs<br/>torch.split(x, batch_size, dim=0)"]
```

The `* 3` covers the input chunk, the forward output chunk, and the CPU
reference copy that are resident together. `_build_chunked_reference_outputs`
keeps the reference chunks on the replay device, so the reference total is
bounded by the capture size, not by the chunk size.

### Before / after

| Mechanism | Before | After |
| --- | --- | --- |
| Per-row element count | `x.shape[-1]` (hidden only) | `x.numel() // x.shape[0]` |
| `[128, 2048, 4096]` fp16 | `0` (one 6.44 GiB chunk) | `21` (1.06 GiB chunk) |
| `[128, 2048, 14336]` fp16 | `0` (one 22.5 GiB chunk) | `6` (1.06 GiB chunk) |
| `[262144, 4096]` fp16 | `43690` | `43690` (unchanged) |
| `[4, 0, 8]` (empty) | `0` | `None` |
| 1-D `[N]` | `0` | `0` (one element per row) |

The old estimate undercounted a 3-D capture by its sequence length. For
Llama-3.1-8B (`hidden=4096`, `intermediate=14336`) the MLP replay then ran a
single forward over 262,144 tokens, which is a 2 GiB input and a 7 GiB
`LlamaMLP` output.

### Contract

* `rows = x.shape[0]`. A row is a leading-dimension slice.
* `elements_per_row = x.numel() // rows`; for a 1-D input this is one element.
* A zero-element capture (`x.numel() == 0`) returns `None` instead of dividing
  by an empty row.
* `rows <= 1` returns `None`: one row is the minimum possible chunk.
* The returned chunk is at least `_quant_batch_size`, the capture batch size.
  A single capture batch is never split below its own batch size.

## 2. Fallback threshold defaults

`Fallback.threshold` is the single source of truth for the low-sample fallback
threshold. Its dataclass default is `"0.5%"`. A `fallback=` dictionary that
omits `threshold` (for example `fallback={"strategy": "rtn"}` or
`fallback={"smooth": "mad"}`) must inherit that value, not a second hard-coded
default.

```mermaid
flowchart TD
    A["GPTQConfig / AWQConfig / EXL3Config<br/>__post_init__"] --> B["_normalize_fallback"]
    C["per-module override:<br/>utils.fallback.normalize_fallback"] --> B
    B --> D{"fallback type"}
    D -- "None" --> E["None"]
    D -- "Fallback" --> F["validate strategy + smooth"]
    D -- "str, int, float" --> G["Fallback(strategy=RTN, threshold=value)"]
    D -- "dict" --> H["threshold = fallback.get(<br/>'threshold', Fallback.threshold)"]
    H --> I["Fallback(strategy, threshold, smooth)"]
    I --> F
```

`utils/fallback.normalize_fallback` merges a per-module override onto the
config default and then delegates dict construction to `_normalize_fallback`,
so the two entry points cannot drift.

### Before / after

| Entry point | Before | After |
| --- | --- | --- |
| `GPTQConfig(...).fallback.threshold` (plain) | `0.5%` | `0.5%` |
| `GPTQConfig(..., fallback={"strategy": "rtn"})` | `1.0%` | `0.5%` |
| `GPTQConfig(..., fallback={"smooth": "mad"})` | `1.0%` | `0.5%` |
| `AWQConfig(..., fallback={"strategy": "rtn"})` | `1.0%` | `0.5%` |
| `EXL3Config(..., fallback={"strategy": "rtn"})` | `1.0%` | `0.5%` |
| Explicit `fallback={"threshold": "2.0%"}` | `2.0%` | `2.0%` |
| `normalize_fallback({"threshold": "3%"}, Fallback(smooth=SmoothMAD(k=2)))` | `smooth=None` | `SmoothMAD(k=2)` |
| `normalize_fallback({"smooth": "mad"}, Fallback(smooth=SmoothPercentile()))` | `smooth=None` | `SmoothMAD()` |
| `dynamic` per-module `fallback` in a real quantize | overwritten by the processor fallback | the override wins |

A doubled threshold is silent: the fallback decision in
`AWQProcessor._should_fallback_group` and `GPTQ` compares observed calibration
tokens against this percentage. Doubling it moves modules from GPTQ to RTN
without changing the checkpoint layout or reporting an error.

### Resolution order

Three layers feed one module's `Fallback`. The per-module override is the
narrowest and must win; the processor-level argument is the run's default and
sits under it; the config value is the base.

```mermaid
flowchart TD
    A["config fallback<br/>qcfg.fallback"] --> B["normalize_fallback(processor fallback, config)"]
    B --> C{"dynamic override for this module?"}
    C -- yes --> D["normalize_fallback(override, processor-under-config)"]
    C -- no --> E["processor-under-config"]
    D --> F["task fallback used by the quantizer"]
    E --> F
```

`GPTQProcessor` applies this in `clone_gptq_config_for_module`. Before #4121 it
applied the override and then overwrote it with
`normalize_fallback(fallback, qcfg_clone.fallback)`; because the looper always
passes `quantize_config.fallback`, every per-module override was discarded in a
real run. `MacaqProcessor`, `QQQProcessor` and `VPTQProcessor` had the same
line, and additionally never applied the override at all. All four now merge
the processor fallback *under* the override.

### Contract

* `Fallback.threshold` is the only default. No dict path may hard-code another
  value.
* An explicit `threshold` in the dict (or a standalone string/number) still
  wins.
* An invalid strategy raises from `_normalize_fallback` instead of being
  silently treated as RTN.
* Every field is merged, including `smooth`. A dict that omits `smooth`
  inherits the default's smoother; a dict that names one (directly or through a
  `smooth_*`/`clip_method` alias) replaces it.
* Precedence is `dynamic` override > processor fallback > config fallback, for
  GPTQ, MACaQ, QQQ and VPTQ.

## Partial clip tiles

`AWQProcessor._compute_best_clip` allocates its search workspace at the full
tile geometry. A partial final tile reinterprets contiguous prefixes at its
actual row count. The previous tail branch allocated a second workspace.
A row slice across multiple candidates would leave gaps between candidates
and break the quantizer's write-through reshape.

```mermaid
flowchart LR
    A["Allocate one full clip workspace"] --> B{"Full output tile?"}
    B -- "Yes" --> C["Use the workspace at full shape"]
    B -- "No" --> D["Reinterpret contiguous prefixes"]
    C --> E["Clamp, quantize, and score"]
    D --> E
```


## Validation

Regression tests:

* `tests/test_awq_scale_search_memory.py` —
  `test_scale_search_replay_batch_size_accounts_for_the_sequence_dimension`,
  `test_scale_search_replay_batch_size_keeps_the_2d_row_size`,
  `test_scale_search_replay_batch_size_handles_empty_and_1d_inputs`.
* `tests/test_fallback.py` — `test_dict_fallback_keeps_the_dataclass_threshold_default`.
* `tests/test_fallback.py` —
  `test_normalize_fallback_merges_every_field_including_smooth` and
  `test_dynamic_fallback_override_survives_a_real_quantize` (a real CPU
  quantize of a one-layer Llama).
* `tests/test_dynamic.py` — `test_dynamic_overrides_apply_per_module` now
  passes the processor-level `fallback` the looper always supplies.

Measured on an RTX 4090 (48 GiB) with 128 x 2048 C4 windows, AWQ 4-bit group
size 128, and the 3-D batch capture pinned through
`awq_input_feature_aggregation`:

| Model | Budget | Before | After |
| --- | --- | --- | --- |
| Llama-3.1-8B-Instruct | 32 GiB | OOM: tried to allocate 7.00 GiB; `inp=(128, 2048, 4096)`, `replay_batch_size=0`; peak 27.87 GiB | `replay_batch_size=21` for hidden 4096, `6` for hidden 14336; no OOM |
| Llama-3.2-1B-Instruct | 12 GiB | OOM: tried to allocate 4.00 GiB; `inp=(128, 2048, 2048)`, `replay_batch_size=0`; peak 10.82 GiB | `replay_batch_size=42` for hidden 2048, `10` for hidden 8192; peak 8.70 GiB; no OOM |

On current `main` the default AWQ token-row aggregation caps a dense capture at
one largest-batch equivalent, so the 3-D `[batches, seq, hidden]` path is
reached when a model selects `mode=batch`; the harness pins that mode to
exercise the sizing helper with the issue's capture shape.

Perplexity on the same 1B model (wikitext-2 test, 8 x 2048 chunks) keeps the
expected ordering after the fix: FP 12.575, RTN 15.891, GPTQ 14.036, AWQ
13.752. AWQ is 13.5% below RTN and 2.0% below GPTQ.

## Weight statistics

For a large group of FP16, BF16 or FP32 projections on the same CPU or CUDA
device, `weight_mean` processes contiguous slices of output rows. It
normalizes the same weight groups in FP32, sums their channel values in FP64,
and rounds only the completed mean to the source dtype. Row slicing works even
with one weight group spanning the whole input row. Mixed-device or
non-floating-point statistics continue through the ordinary reduction.

```mermaid
flowchart LR
    A["weight_mean"] --> B{"Large same-device CPU or CUDA group in FP16, BF16 or FP32?"}
    B -- "Yes" --> C["Normalize an output-row tile in FP32"]
    C --> D["Reduce into a channel vector in FP64"]
    D --> E["Release tile and continue"]
    E --> F["Divide and cast the completed mean"]
    B -- "No" --> G["Reduce each full weight in FP32"]
    G --> F
```

The old path reduced the full normalized matrix at once. A 16,384 × 4,096
FP32 projection copied and normalized 256 MiB of weights; the tiled path
limits the normal FP32 scratch to two million elements (8 MiB) at a time.

## 3. Scale-search scratch allocation

`activation_mean` takes magnitudes one chunk at a time. On CUDA it uses an L1
`torch.linalg.vector_norm`, which keeps a bounded reduction workspace instead
of materializing the full chunk-wide `abs()` plane. Its result is bitwise
equal to the previous `abs().sum(dim=0)` reduction on CUDA. CPU keeps the
previous reduction because its L1 norm uses a different summation order. A
finite BF16 or FP32 sum that overflows still retries with FP64 in one-million-
element row tiles.

`replay_mse` scores each replay chunk in one-million-element tiles rather than
widening the entire chunk to FP64. FP16 subtraction and squaring run in FP32;
BF16 and FP32 run in FP64. Each tile reduces to an FP64 scalar that accumulates
into the candidate score.

`_compute_best_scale` keeps one pristine master per projection. The
combined size of the masters determines whether they reside with the
projection or on the host. Each candidate uses those weights and the
final restore copies the masters directly back into their projections.

| Operation | Before | After |
| --- | --- | --- |
| Activation statistics | Built a chunk-wide `abs(x)` plane on CUDA | CUDA L1 vector norm; FP64 overflow retry in 1M-element tiles |
| Weight statistics | Copied the full FP32 matrix; CPU groups were not tiled | 2M-element row tiles with FP64 channel accumulation |
| Replay scoring | Widened the complete replay chunk to FP64 | 1M-element tiles accumulated into an FP64 scalar |
| Host master creation | Copied each weight on its device and then moved the copy to the host | Copies the master directly to the host |
| Host-backed candidate or final restore | Allocated a fresh device tensor for the uploaded weight | Copies directly into the existing projection |

```mermaid
flowchart TD
    A["_search_best_scale"] --> B["activation_mean: CUDA L1 norm or CPU chunk reduction"]
    B --> C["_compute_best_scale measures the master weight size"]
    C --> D{"Master size exceeds budget?"}
    D -- Yes --> E["Copy each master directly to the host"]
    D -- No --> F["Copy each master on the projection device"]
    E --> G["apply_scaled_weights copies into the projection and then multiplies"]
    F --> H["apply_scaled_weights multiplies the master into the projection"]
    G --> I["Quantize and score the candidate in 1M-element replay tiles"]
    H --> I
    I --> J["restore_weights copies each master into its projection"]
```

Measured on 2026-12-30 on a shared host with an idle RTX 4090 (SM89),
`torch 2.15.0+cu132`, load average 13-29, CPU thread count 8. The full table
and commands are in
[kernel scratch lifecycle](kernel-scratch-lifecycle.md#awq-search-replay-and-statistics-scratch).
The largest changes at columns=4096 were CUDA `activation_mean` FP32 from
608.03 to 96.03 MiB, CUDA `weight_mean` FP32 from 352.03 to 24.06 MiB, and
CUDA `replay_mse` BF16 from 1366.01 to 16.00 MiB; median latency also
decreased. CPU `weight_mean` fell from 64.50 to 8.07 MiB, and CPU BF16
`replay_mse` from 32.00 to 16.00 MiB.

The regressions are in
[tests/test_awq_search_scratch.py](../tests/test_awq_search_scratch.py), with
independent FP64 replay and weight-statistics oracles plus allocation probes.
The benchmark is
[scripts/bench_awq_search_memory.py](../scripts/bench_awq_search_memory.py).

## 4. Symmetric candidate staging and bound precheck

The default AWQ grid is symmetric (`sym=True`). While the replay scoring above
was tiled, the per-candidate staging in `_pseudo_quantize_tensor_into` still
materialized the whole `abs(weight)` magnitude plane and a full FP32/FP64
quotient plane for every one of the 20 ratios, and the bound precheck in
`_awq_symmetric_bound_flags` still materialized the whole `abs(master)` plane
once per scaling group.

Both now walk whole flattened group rows in `_AWQ_SYMMETRIC_TILE_ELEMENTS`
(4,194,304 elements; 16 MiB FP32) tiles. Each row's magnitude, scale, optional
overflow repair and rounded code are independent, so the staged weight is
bitwise identical to the previous full-plane path. When `src` and `dst` alias
the live weight, each tile computes its quotient before overwriting those rows.
The bound precheck accumulates per-column maxima with `torch.maximum`, which
preserves NaN propagation and the conservative skip/guard decision. Weights up
to the tile budget keep the single full-plane call.

```mermaid
flowchart LR
    subgraph OLD["Before: full-plane symmetric staging and precheck"]
        W0["weight [out, in]"] --> A0["abs(): full magnitude plane"]
        A0 --> M0["amax per group"]
        M0 --> Q0["_awq_round_quotient<br/>full FP32 or FP64 plane"]
        W0 --> Q0
        Q0 --> D0["copy into dst weight"]
        W0 --> B0["_awq_symmetric_bound_flags<br/>full abs(master) plane"]
        B0 --> F0["column max + candidate flags"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: bounded symmetric staging and precheck"]
        W1["weight [out, in]"] --> T1["row tile <= 4M elements"]
        T1 --> A1["abs tile + row amax"]
        A1 --> S1["tile scales; optional repair"]
        S1 --> Q1["_awq_round_quotient tile"]
        Q1 --> C1["copy into dst tile"]
        C1 --> G1["optional clamp; multiply scales"]
        G1 --> N1{"more rows?"}
        N1 -- yes --> T1
        N1 -- no --> OUT1["dst weight"]
        W1 --> BT1["master row tile <= 4M elements"]
        BT1 --> BA1["abs tile + column amax"]
        BA1 --> BM1["maximum accumulator"]
        BM1 --> BN1{"more rows?"}
        BN1 -- yes --> BT1
        BN1 -- no --> BF1["candidate bound flags"]
    end
```

| Operation | Before | After |
| --- | --- | --- |
| Symmetric staging 16384x4096 FP16/BF16 | Full 256 MiB FP32 quotient; peak 258.00 MiB | 4M-element row tiles; peak 16.00 MiB |
| Symmetric staging 16384x4096 FP32 | Full FP32 result plus FP64 tiles; peak 268.00 MiB | 4M-element row tiles; peak 24.01 MiB |
| Bound precheck 16384x4096 FP16/BF16 | Full 128 MiB `abs(master)`; peak 176.01 MiB | Row tiles with `torch.maximum`; peak 24.02 MiB |
| Bound precheck 16384x4096 FP32 | Full 256 MiB `abs(master)`; peak 352.02 MiB | Row tiles with `torch.maximum`; peak 48.05 MiB |
| Selected scales and checkpoint | Baseline | Bitwise identical |

Measured on 2026-12-31 on a shared host with an idle RTX 4090 and `torch
2.15.0+cu132`: the 16384x4096 FP16 staging median fell from 3013.7 us to
1376.1 us, FP32 from 5047.0 us to 3644.6 us, the FP16 bound precheck from
444.3 us to 358.3 us and the FP32 bound precheck from 880.2 us to 501.1 us.
On CPU (8 threads, 4096x4096) staging FP16 fell from 23729.2 us to 4441.2 us
and FP32 from 33124.4 us to 16408.1 us. Full details, commands and the full
before/after table are in
[kernel scratch lifecycle](kernel-scratch-lifecycle.md#awq-symmetric-search-staging-and-bound-precheck-scratch).

The regressions are in
[tests/test_awq_search_symmetric_scratch.py](../tests/test_awq_search_symmetric_scratch.py),
with bitwise parity over dtypes, bits, group sizes, guard branches, supplied
`abs_max` and in-place staging, plus an independent FP64 safe-grid oracle and
allocation bounds. The benchmark is
[scripts/bench_awq_search_symmetric_scratch.py](../scripts/bench_awq_search_symmetric_scratch.py).

## 5. Residual quantization scratch

The scale search and symmetric staging above are not the only AWQ processor
paths that materialized full weight planes. The remaining transient allocations
were bounded without changing the staged values, packed codes, or selected
scales:

- **Asymmetric staging** (`_awq_stage_affine_rows`) stages the affine grid one
  `_AWQ_AFFINE_TILE_ELEMENTS` (1M elements) row tile at a time. It previously
  built the full rounded code plane, the full FP32 pack plane, and the full
  FP32 replay plane beside the FP16 replay output. The staged weight and
  optional FP32 `pack_weight` are bitwise identical; `src == dst` aliasing is
  handled per tile.
- **Fallback intervals** (`_awq_strategy_bounds_typed`) compute MEAN, MEDIAN and
  STDCLIP intervals per row tile. The old `(values - center).abs()` plane was
  weight-sized, and the overflow retry widened the whole weight to FP32 before
  recomputing.
- **Clip range guard** (`_awq_abs_amax_tiled`) reduces the whole-weight
  `abs().amax()` comparison in row tiles before the clip workspace is
  allocated. Peak/input reductions used by the overflow guard
  (`_awq_abs_amax_last_dim`, `_awq_abs_amax_tokens`) are tiled as well.
- **EoRA weight delta** (`_awq_w_wq_diff`) writes the FP32 difference into one
  plane instead of casting both operands into two full planes beside the
  result. The FP16 branch is unchanged.
- **DRQ hand-off** (`_apply_drq_to_module`) passes the native source weight to
  `refine_drq`, checks finiteness in bounded tiles, computes the centered
  offset reconstruction in place on the owned FP32 plane, and checks the
  packer round trip in bounded row tiles.
- **GSQ hand-off** passes the source weight view to `refine_affine_scalar`,
  which converts its teacher chunks to FP32 internally, instead of pre-casting
  a full FP32 teacher plane.
- **Reservoir materialization and resize** gather only the surviving rows
  instead of concatenating the full candidate buffer, and copy carried rows
  directly into the new storage rather than cloning them first.

```mermaid
flowchart LR
    subgraph OLD["Before: full-plane residual scratch"]
        W0["weight [out, in]"] --> C0["full codes / clamp / bound plane"]
        C0 --> P0["full FP32 pack and replay planes"]
        W0 --> F0["(w - center).abs() full fallback plane"]
        W0 --> R0["full abs().amax() clip range plane"]
        W0 --> E0["two FP32 casts + result for EoRA diff"]
        W0 --> D0["full FP32 DRQ/GSQ teacher and round-trip planes"]
        R0 --> RES0["full concatenated reservoir rows + index_select"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: bounded residual scratch"]
        W1["weight [out, in]"] --> T1["row tile <= 1M elements"]
        T1 --> C1["tile codes; repair; replay and pack writes"]
        W1 --> F1["row tile <= 4M elements: interval only"]
        W1 --> R1["row tile <= 4M elements: abs amax"]
        W1 --> E1["one FP32 plane: cast source, sub_(wq)"]
        W1 --> D1["native dtype hand-off; tiled finite and round-trip checks"]
        R1 --> RES1["gather surviving rows per part"]
    end
```

| Mechanism | Before | After |
| --- | --- | --- |
| Asymmetric staging | Full code, FP32 pack and FP32 replay planes | 1M-element row tiles; staged output and `pack_weight` bitwise identical |
| Fallback interval | Full `(values - center).abs()` plane; full widened retry | 4M-element row tiles; bitwise identical intervals |
| Clip range guard | Full `abs().amax()` plane before clip workspace | 4M-element row tiles; same safe-range verdict |
| EoRA diff | Two FP32 casts plus the FP32 result | One FP32 plane, in-place subtraction; bitwise identical |
| DRQ hand-off | Full FP32 source cast, full finite mask and centered plane | Native dtype hand-off, tiled finite check, in-place centered plane |
| GSQ hand-off | Full FP32 teacher plane | Native source view; solver converts its own chunks |
| Reservoir | Full `torch.cat` of kept rows and candidates, cloned resize rows | Per-part row gather; direct copy into the resized buffer |

### Measurements

Measured on 2027-01-01 on a shared host with an RTX 4090
(`CUDA_VISIBLE_DEVICES=0`), `torch 2.15.0+cu132`, load average 24-31, and the
alternating A/B protocol in `scripts/bench_ab.py`. CUDA peaks are the
synchronized `torch.cuda.max_memory_allocated` delta above live inputs; CPU
peaks are live storage from the `TorchDispatchMode` probe. Shape is
4096x2048 FP16, 4-bit, group 128, GEMV_FAST; reservoir rows use hidden 2048,
capacity 1024, 512 used rows and two 1024-row candidate parts.

| Device | Operation | Peak before | Peak after | Latency before | Latency after |
| --- | --- | ---: | ---: | ---: | ---: |
| RTX 4090 | asymmetric stage | 80.62 MiB | **8.38 MiB** | 453.1 us | 671.1 us |
| RTX 4090 | asymmetric pseudo-quantize | 112.62 MiB | **72.38 MiB** | 514.3 us | 1041.1 us |
| RTX 4090 | clip range guard | 16.00 MiB | **8.00 MiB** | 24.3 us | 34.6 us |
| RTX 4090 | fallback bounds MEAN | 32.01 MiB | **16.01 MiB** | 81.5 us | 125.4 us |
| RTX 4090 | fallback bounds MEDIAN | 32.01 MiB | **16.01 MiB** | 246.8 us | 274.2 us |
| RTX 4090 | EoRA diff (BF16) | 96.00 MiB | **32.00 MiB** | 191.4 us | **44.4 us** |
| RTX 4090 | reservoir gather rows | 14.00 MiB | **5.62 MiB** | 16.4 us | 236.0 us |
| CPU | asymmetric stage | 80.62 MiB | **8.38 MiB** | 410.3 ms | 864.6 ms |
| CPU | asymmetric pseudo-quantize | 112.50 MiB | **72.38 MiB** | 377.5 ms | 1004.1 ms |
| CPU | clip range guard | 16.00 MiB | **8.00 MiB** | 11.2 ms | 23.4 ms |
| CPU | fallback bounds MEAN | 32.01 MiB | **16.01 MiB** | 32.2 ms | 59.5 ms |
| CPU | fallback bounds MEDIAN | 32.01 MiB | **16.01 MiB** | 29.1 ms | 45.9 ms |
| CPU | EoRA diff (BF16) | 96.00 MiB | **32.00 MiB** | 23.6 ms | **18.0 ms** |
| CPU | reservoir gather rows | 14.00 MiB | **5.60 MiB** | 22.4 ms | 33.6 ms |

The asymmetric staging and interval tiling trade 0.4-0.9x throughput for
3-10x lower transient memory on these shapes. The CPU measurements were taken
on a heavily loaded host (load average 24) and are reported as observed rather
than as speed claims. The reservoir materialization path is one-time per
module at replay; its per-part gather is slower than one `torch.cat`, but
avoids a full candidate copy on every layer.

Additional peak tests in
[tests/test_awq_processor_residual_scratch.py](../tests/test_awq_processor_residual_scratch.py)
cover the remaining paths: EoRA `apply_quant` 1024x1024 BF16 fell from
14.0 MiB to **8.0 MiB**; the DRQ hand-off at 512x512 FP16 fell from 12.9 MiB to
**9.0 MiB**; reservoir materialization at hidden 2048 fell from 14.1 MiB to
**~6.0 MiB**, and resizing 512 to 1024 rows fell from 6.0 MiB to **4.0 MiB**.
The GSQ hand-off keeps the BF16 source dtype instead of allocating a full FP32
teacher plane.

Limitations: only the RTX 4090 was measured; RTX 5090, ROCm, MPS and Tenstorrent
hardware were not run. The clip peak test passes `max_shrink=0.0` on CPU to
isolate the range guard, and the full clip search is covered by the existing
consistency suite plus a tiled-range oracle. The DRQ peak test substitutes a
deterministic fake `refine_drq` so it measures the processor hand-off, not the
DRQ solver. The EoRA and GSQ peaks are for the processor's staging paths.
