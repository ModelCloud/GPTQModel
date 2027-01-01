<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# VPTQ (Vector Post-Training Quantization)

VPTQ compresses each weight matrix with learned vector codebooks: weights are
split into sub-vectors, every sub-vector is replaced by the index of its
nearest codebook entry, and an optional residual codebook refines the result.
GPT-QModel implements the recipe from
[microsoft/VPTQ](https://github.com/microsoft/VPTQ)
([paper](https://arxiv.org/abs/2409.17066)) as a Torch quantization path with
Torch reference inference (`BACKEND.VPTQ_TORCH`) and hybrid CUDA inference
(`BACKEND.VPTQ_CUDA`). Both use the same
`METHOD.VPTQ` / `FORMAT.VPTQ` checkpoint layout.

The pipeline is:

1. Collect the per-module Hessian `H = E[x^T x]` from calibration data.
2. Optionally re-order input channels by descending Hessian diagonal
   (`enable_perm`) and normalize per-channel ranges (`enable_norm`).
3. Learn a per-group codebook with weighted k-means over weight sub-vectors.
4. Run a GPTQ-style sequential pass that compensates each column's vector
   quantization error with the inverse Hessian.
5. Optionally learn a residual codebook over the remaining error and repeat
   the pass with a two-stage (main + residual) lookup.

## Do I need to pre-generate Hessians?

No. GPT-QModel accumulates the Hessian online while it streams the calibration
dataset through the model, exactly like GPTQ. You only need to pass a
calibration dataset as `data=` of [`Quantize`](quantize-api.md); no offline Hessian files are
required. Quantization without calibration is not supported for VPTQ and
raises a `ValueError`.

## Calibration coverage and fallback

Modules that never receive calibration traffic (for example MoE experts that
are never routed to) cannot produce a Hessian. By default GPT-QModel prunes
those modules from VPTQ quantization and keeps them dense. If you configure
`fallback` (see `Fallback`/`FallbackStrategy`), low-coverage modules are kept
and quantized with the Hessian-free fallback instead: plain vector
quantization with uniform codebook weights and no Hessian error compensation.
This is the VPTQ analogue of the RTN fallback used by GPTQ, and it is also
applied automatically when a module's Hessian is unusable (all-zero or
non-finite), so a never-invoked module is never silently zeroed.

## Example: Llama 3.2 1B Instruct

```py
from datashoal.hf_compat import load_dataset
from gptqmodel import BACKEND, Quantize, VPTQConfig

model_id = "meta-llama/Llama-3.2-1B-Instruct"
quant_path = "Llama-3.2-1B-Instruct-VPTQ"

calibration_dataset = load_dataset(
    "allenai/c4",
    data_files="en/c4-train.00001-of-01024.json.gz",
    local_only=False,
    split="train",
).select(range(1024))["text"]

qcfg = VPTQConfig(
    vector_lens=[-1, 8],        # [-1, 8] = 8-weight vectors, no outlier codebook
    num_centroids=[-1, 4096],   # 4096 main codebook entries
    num_res_centroids=[-1, 16], # 16-entry residual codebook
)

job = Quantize(qcfg, model=model_id, data=calibration_dataset)
job.Run(backend=BACKEND.VPTQ_TORCH).save(quant_path)
```

The default configuration stores 12 main bits plus 4 residual bits per
8-weight vector, i.e. a nominal 2 bits-per-weight label. The derived label is
reported as `config.bits` and can be tuned by changing the codebook sizes
(`num_centroids`, `num_res_centroids`) and `vector_lens`.

## Configuration reference

| Field | Default | Meaning |
| --- | --- | --- |
| `vector_lens` | `[-1, 8]` | `[outlier_vector_len, vector_len]`; `-1` disables the outlier codebook. `vector_len` is the number of weights per sub-vector. |
| `num_centroids` | `[-1, 4096]` | `[outlier_num_centroids, num_centroids]`; each entry must be a power of two, `-1` disables. |
| `num_res_centroids` | `[-1, 16]` | `[outlier_res_centroids, num_res_centroids]`; residual codebook sizes, `-1` disables the residual stage. |
| `npercent` | `0.0` | Percentage of input channels assigned to the outlier codebook. Requires `vector_lens[0] > 0`. |
| `group_size` | `-1` | Number of input channels per codebook. `-1` lets `group_num` decide. |
| `group_num` | `-1` | Number of codebooks. `-1` lets `group_size` decide; cannot be combined with `group_size`. |
| `kmeans_mode` | `"hessian"` | Sample weighting for codebook learning: `"hessian"` (Hessian-diagonal weighted, the reference default) or `""` (uniform). |
| `kmeans_iters` | `100` | Maximum Lloyd iterations per codebook. |
| `kmeans_tol` | `1e-5` | Relative centroid-movement tolerance for early stop. |
| `kmeans_seed` | `0` | Seed for centroid initialization. Repeated runs on the same device are bitwise reproducible; the CUDA and ROCm `randperm` streams differ (see [Reproducibility](#reproducibility)). |
| `enable_norm` | `False` | Per-channel min/max normalization before vector quantization. |
| `norm_dim` | `0` | Normalization axis: `0` (columns) or `1` (rows). |
| `enable_perm` | `False` | Re-order input channels by descending Hessian diagonal before quantization. |
| `block_size` | `128` | GPTQ error-propagation block size. |
| `percdamp` | `0.01` | Hessian damping percentage, applied once to the mean-normalized Hessian by the error-propagation pass (`percdamp=0` adds no damping). |

`bits` is derived from the codebook configuration and is not a storage
parameter; passing an explicit `bits` only logs the derived value. Per-layer
`dynamic` overrides are not supported for VPTQ.

Configuration constraints:

- `num_centroids[1]` must be a power of two of at least `2`, and `npercent > 0`
  additionally requires `vector_lens[0] > 0` and `num_centroids[0]` of at least
  `2`. A one-entry codebook needs zero index bits and cannot be packed.
- `num_res_centroids[1]` must be `-1` (disabled) or a power of two of at least
  `2`. A one-entry residual codebook needs zero index bits and is rejected
  rather than silently disabling residual refinement.
- The main and residual index widths together may not exceed 32 bits, the width
  of one packed word.
- `num_res_centroids[0]` must stay `-1`: the runtime has no residual codebook
  for the outlier group.
- `group_num` may not exceed the input channels available for grouped
  quantization (after the outlier split when the outlier codebook is enabled);
  a larger value would leave a codebook group without any channel and is
  rejected before quantization starts.
- With `group_num`, channels left over by the division are added to the outlier
  set while the outlier codebook is enabled. Without an outlier codebook the
  remainder stays in the last group, and the last group's zero padding is
  dropped when the weight is reconstructed. The same holds for a trailing
  partial group when `group_size` is set explicitly. Because every group shares
  one `group_size`, a `group_num` whose ceiling division would start a group
  past the last channel is rejected before quantization instead of producing an
  empty trailing codebook. The error suggests an exact replacement
  `group_num`, or an explicit `group_size` with `group_num=-1`; either preserves
  the computed group width. Valid group counts do not form a contiguous range:
  for 64 input channels, 31 groups leave empty codebooks, while both 32 and 64
  groups are valid.

## Reproducibility

VPTQ quantization is reproducible for a fixed device, seed, calibration
dataset and configuration: repeated runs produce a bitwise-identical checkpoint
(codebooks, residual codebooks, indices and packed weights).

The codebook update is a weighted segment sum, and `index_add_` reduces with
floating-point atomics on CUDA and HIP. Atomic summation order is not fixed, so
each Lloyd iteration used to change the codebook in its last bits; the
sequential column pass then amplified a flipped near-tie into a different
checkpoint for the same seed and calibration (issue #4137). The quantizer runs
that reduction by sorting the vectors by assigned centroid and summing each
contiguous bucket with `torch.segment_reduce`, a per-segment kernel with no
floating-point atomics, so the summation order is fixed and repeated runs are
bitwise identical. A float `torch.cumsum` is not used because it is itself
nondeterministic on CUDA and HIP (issue #4224). The reduction is local to the
quantizer; it does not toggle the process-global
`torch.use_deterministic_algorithms` switch, which would also re-route a
concurrent quantization worker's kernels and can raise for an op that has no
deterministic implementation.

One Lloyd iteration reduces two quantities over the same assignment: the
weighted vector sums and the per-centroid weight totals. Both share a single
`_SegmentPlan` — the stable `argsort`, bucket lengths and non-empty mask — that
is built once per iteration and applied to each source array. Rebuilding that
plan for the second reduction only repeated the sort and `bincount`; sharing it
leaves the reduction order, the FP64 accumulation and the resulting codebook
bits unchanged.

Cross-device results are **not** bit-identical. `kmeans_seed` seeds the initial
`randperm`, and CUDA and ROCm draw that permutation from different device RNG
streams, so their initial centroids differ. Both streams are uniform, so
neither device is biased, but a CUDA run and a ROCm run of the same
configuration can land on different equal-loss solutions and therefore report
different held-out perplexity. A checkpoint produced on one device still runs
on the other. Compare runs on one device when checking a change; a
cross-platform comparison needs the same starting checkpoint, not the same
seed.

## Packed index writer

`pack_vptq_indices()` serializes each group's `(residual << index_bits) | index`
values into a little-endian 32-bit word stream. The writer accumulates word
fragments instead of expanding every index into one int64 lane per bit: an
element of `total_bits` bits touches at most two words, so two `scatter_add_`
passes per element replace the per-bit expansion. Element fields never overlap,
so the additions are equivalent to OR-ing, and the words stay bitwise identical
to the per-bit writer (pinned by the pure-Python oracle in `tests/test_vptq.py`).

The per-bit expansion allocated `2 * 8 * total_bits` bytes per index (about
256 B at the default 12+4 bits) in two full-size temporaries, and
`submodule_finalize()` runs the packers for gate/up/down concurrently on the CPU
worker pool. A Llama-3.1-8B `down_proj` index set therefore crossed 5 GiB host
`RssAnon`. The writer now processes bounded column blocks
(`_PACK_BLOCK_ELEMENTS`), so its peak host memory no longer grows with the
layer width: the same 7.34M-index set peaks at ~90 MiB instead of ~1.9 GiB and
packs about four times faster. `test_vptq_pack_streams_words_without_per_bit_expansion`
bounds the peak RSS so the expansion cannot return unnoticed (issue #5034).

### Portable packing and decode scratch

The portable helpers previously widened every input row to `int64` before
packing and kept a full-size `int64` extraction buffer during unpacking. The
portable dequantizer also added a full residual gather next to the main
`selected` tile. The following changes bound each temporary without changing
the packed words or decoded values.

```mermaid
flowchart LR
    subgraph OLD["Before: full-size widening and residual gather"]
        I0["pack_vptq_indices input"] --> W0["reshape and widen all rows to int64"]
        W0 --> A0["int64 word accumulator"]
        P0["unpack_vptq_indices packed words"] --> U0["promote all words to int64"]
        U0 --> M0["merged field tensor"]
        M0 --> F0["indices and residual int64 tensors"]
        D0["VPTQLinear.dequantize main gather"] --> R0["full residual tile gather"]
        R0 --> S0["add to main tile"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: bounded blocks and in-place field split"]
        I1["pack_vptq_indices input"] --> B1["_PACK_BLOCK_ELEMENTS column block"]
        B1 --> W1["widen only this block"]
        W1 --> A1["int64 word accumulator"]
        P1["unpack_vptq_indices packed words"] --> U1["int32 lane shift per block"]
        U1 --> M1["in-place mask and field split"]
        M1 --> F1["indices and residual int64 tensors"]
        D1["VPTQLinear.dequantize main gather"] --> R1["bounded residual row chunk"]
        R1 --> S1["in-place add to main tile"]
    end
```

`pack_vptq_indices()` converts only one column block at a time, so an
`int32`/`int16` source never keeps a second full-width `int64` copy beside the
accumulator. The block is narrower for `int64` inputs because they already
occupy eight bytes per element. `unpack_vptq_indices()` splits aligned 12+4
fields in `int32`, builds the two-word window in place, and reuses the merged
vector for the main field. `load_quant_result()` copies each group directly
into its retained buffer instead of stacking all groups on the source device
and converting the stack on the destination device.

`VPTQLinear.dequantize()` adds residual codebook rows in bounded index-row
chunks. The residual gather temporary is therefore at most 16 MiB per call
instead of a second full decoded tile; the arithmetic order, dtype casts,
padding trim, permutation and normalization are unchanged.

`load_quant_result()` validates the dense reconstruction in bounded row
chunks through `vptq_weight_is_finite()`, and the processor performs the same
check before dropping the dense payload reference. A full-weight
`isfinite().all()` boolean mask therefore no longer grows with the layer size.

Measured on an RTX 4090 (SM 89), torch 2.15.0+cu132, a synthetic 4096x4096
layer (`vector_len=8`, `4096` main and `16` residual centroids, one group),
20 repeats after warmup. Peak is the `torch.cuda.max_memory_allocated` delta
from `scripts/bench_vptq_portable_memory.py`; latency is median event time.

| Operation | Before peak | After peak | Before latency | After latency |
| --- | ---: | ---: | ---: | ---: |
| `pack_vptq_indices`, `int64` indices | 20.04 MiB | 20.04 MiB | 0.432 ms | 0.446 ms |
| `pack_vptq_indices`, `int32` indices | 52.04 MiB | 40.08 MiB | 0.437 ms | 0.304 ms |
| `unpack_vptq_indices` | 64.00 MiB | 40.00 MiB | 0.074 ms | 0.061 ms |
| `VPTQLinear.dequantize` FP16 | 160.13 MiB | 112.13 MiB | 0.564 ms | 0.481 ms |
| `VPTQLinear.forward`, 1 token FP16 | 96.06 MiB | 68.09 MiB | 0.506 ms | 0.497 ms |

On CPU the same shapes measured 64.00 -> 40.00 MiB for unpacking and
144.13 -> 96.13 MiB for `dequantize`. The `int64` pack timing difference is
within the shared-host noise floor; the `int32` path is faster because the
blocked conversion replaces two full-width casts. The regression
`tests/test_vptq_portable_scratch.py` pins the pack, unpack and dequantize
live peaks.

#### Windowed unpack staging

When the index bit width does not divide 32 (for example the 16+8-bit
high-quality recipe), `unpack_vptq_indices()` reads each field from a two-word
window. That path previously built a full-size `int64` merged window and a
full-size `int64` upper word beside the two `int64` output tensors. It now
extracts each field in `int32` from the low and next word, writes both `int64`
outputs in place, and bounds the row chunk at 2 Mi elements. Inputs that fit
in one chunk keep the original one-shot window; the 4096x4096 layout is
unchanged. The lifecycle and peak evidence are in
[VPTQ prefill product plane and windowed unpack scratch](kernel-scratch-lifecycle.md#vptq-prefill-product-plane-and-windowed-unpack-scratch).

```mermaid
flowchart LR
    subgraph OLD["Before: full int64 two-word window"]
        P0["packed int32 words"] --> M0["merged int64<br/>all rows x num_elements"]
        P0 --> U0["upper int64<br/>all rows x num_elements"]
        M0 --> R0["residual int64 + indices int64"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: chunked int32 window"]
        P1["packed int32 words"] --> C1{"elements <= 2 Mi?"}
        C1 -- yes --> W1["one-shot int64 window"]
        C1 -- no --> W2["row chunk of 2 Mi elements"]
        W2 --> L2["low int32 word + next int32 word"]
        L2 --> F2["mask total field in int32"]
        F2 --> O2["write int64 indices and residual in place"]
        W1 --> O2
    end
```

Measured with `scripts/bench_vptq_portable_memory.py` on an idle RTX 5090
(SM 12.0), torch 2.15.0+cu132, 16+8-bit layout:

| Case | Peak before | Peak after | Latency before | Latency after |
| --- | ---: | ---: | ---: | ---: |
| `unpack_vptq_indices`, 14336x4096 (7.34M indices) | 168.33 MiB | 128.46 MiB | 1.042 ms | 0.475 ms |
| `unpack_vptq_indices`, 4096x4096 (2.10M indices) | 48.09 MiB | 48.12 MiB | 0.162 ms | 0.168 ms |
| `VPTQLinear.dequantize`, 14336x4096 | 394.00 MiB | 394.00 MiB | 3.479 ms | 2.949 ms |

The CPU live-storage probe measured 96.1 -> 80.1 MiB for 1024 x 4096 indices.
The regression is `test_vptq_unpack_windowed_bounds_large_peak` in
`tests/test_vptq_portable_scratch.py`; it fails at 96.1 MiB on the base tree
and passes under the 88 MiB bound.

### Processor EoRA diff and pack payload staging

`VPTQProcessor` keeps the reconstructed dense weight on the live module for
layer replay and EoRA, but the pack payload only needs the codebooks, indices,
permutation and norm tensors. Previously the processor widened both weight
operands to FP32 for the EoRA difference, keeping three full FP32 planes live,
and `_result_to_cpu()` copied the full reconstructed weight into the payload
before moving it to host memory.

Now `_w_wq_diff()` allocates one FP32 plane, subtracts the reconstructed weight
in place, and returns a bitwise-identical diff. The processor checks finiteness
in bounded row chunks, clears `result.quantized_weight` after the live module
already owns that tensor, and moves only the small codebooks and indices to
host. A `4096x4096` FP16 layer's EoRA diff peak falls from 192 to 64 MiB, the
combined pack payload's host peak falls from 144 to 32 MiB, and the finite-check
transient falls from 80 to 40 MiB.

The flow diagrams, measured latency, and regression commands are in
[VPTQ processor staging and portable CUDA scratch](kernel-scratch-lifecycle.md#vptq-processor-staging-and-portable-cuda-scratch).

## Group layout resolution

`VPTQ.quantize_weight()` and `VPTQLinear.__init__()` share
`vptq_group_setting()`, so an invalid layout fails before codebook training or
packed-buffer allocation. The requested codebook count stays explicit; the
resolver never silently reduces it. This contract was introduced in
[PR #3851](https://github.com/ModelCloud/GPTQModel/pull/3851).

```mermaid
flowchart TD
    Q["VPTQ.quantize_weight()"] --> R["vptq_group_setting()"]
    L["VPTQLinear.__init__()"] --> R
    R --> V{"Valid dimensions and exclusive group_size/group_num?"}
    V -->|No| E["ValueError: invalid configuration"]
    V -->|Yes| P["Clamp initial_outlier_size from npercent when enabled;<br/>remaining_columns = in_features - initial_outlier_size"]
    P --> G{"Explicit group_num?"}
    G -->|Yes| C{"group_num exceeds remaining_columns?"}
    C -->|Yes| E
    C -->|No| O{"enable_outlier?"}
    O -->|Yes| A["Move remainder to outlier_size; use floor group width"]
    O -->|No| W["Use ceiling group width; count nonempty groups"]
    W --> N{"nonempty_group_num equals group_num?"}
    N -->|No| F["ValueError: empty codebook groups;<br/>suggest exact group_num or group_size with group_num=-1"]
    N -->|Yes| H
    A --> H
    G -->|No| S["Explicit group_size: ceiling group count;<br/>otherwise one group"]
    S --> H{"Positive resolved group count and width?"}
    H -->|No| E
    H -->|Yes| T["Return outlier_size, group_size, group_num"]
    T --> K["VPTQ: train codebooks and quantize"]
    T --> B["VPTQLinear: allocate packed indices and codebooks"]
    classDef failure fill:#ffe0e0,stroke:#b91c1c,color:#111;
    class E,F failure;
```

| Mechanism | Before | Current behavior |
| --- | --- | --- |
| No-outlier ceiling layout | [`vptq_group_setting()` at `e31004984:gptqmodel/utils/vptq.py:88`](https://github.com/ModelCloud/GPTQModel/blob/e310049849b109c9da64d2c542a7ea99594f55a0/gptqmodel/utils/vptq.py#L88) kept the requested count even when trailing groups owned no channels. | Reject before quantization or allocation when the nonempty count differs from the request. |
| Recovery advice | [`b5e811aa5:gptqmodel/utils/vptq.py:96`](https://github.com/ModelCloud/GPTQModel/blob/b5e811aa526872aaf50d33e15c5b817cc8177168/gptqmodel/utils/vptq.py#L96) suggested an upper bound, although smaller counts can still be invalid. | Suggest an exact count or an explicit width with `group_num=-1`. |
| Valid partial groups | [`e31004984:gptqmodel/utils/vptq.py:88`](https://github.com/ModelCloud/GPTQModel/blob/e310049849b109c9da64d2c542a7ea99594f55a0/gptqmodel/utils/vptq.py#L88) and [`:92`](https://github.com/ModelCloud/GPTQModel/blob/e310049849b109c9da64d2c542a7ea99594f55a0/gptqmodel/utils/vptq.py#L92) used ceiling division. | Preserve the layout and trim padding during reconstruction. |

For example, 64 input channels with `group_num=31` imply a width of 3, but
only 22 groups own channels. The error recommends `group_num=22`, or
`group_size=3` with `group_num=-1`. Both produce 22 nonempty groups and two
padding columns. A still smaller count can introduce empty groups again, so
the recommendation is an exact replacement rather than a maximum.

## Supported modules

VPTQ quantizes `nn.Linear` and `transformers.Conv1D` layers. Convolution
modules (`nn.Conv1d`, `nn.Conv2d`) are rejected: the runtime reconstructs a
dense linear weight and cannot preserve convolutional semantics. `transformers.Conv1D`
stores its weight as `(in_features, out_features)` and is transposed into the
same `F.linear` layout as a linear layer.

LoRA/EoRA adapters are supported: when a model is loaded with an adapter, the
kernel adds the adapter projection to the dequantized linear output.

## Quality and codebook size

Reconstruction quality is driven by the codebook sizes and the vector length.
The default (`4096` main + `16` residual centroids over 8-weight vectors,
2 bits per weight) is a compact configuration; quality degrades sharply if the
codebooks are shrunk much below it. The reference implementation's
higher-quality ~3-bit recipe is:

```py
qcfg = VPTQConfig(
    vector_lens=[-1, 8],
    num_centroids=[-1, 65536],
    num_res_centroids=[-1, 256],
    enable_perm=True,
    enable_norm=True,
    kmeans_mode="hessian",
)
```

`enable_perm` re-orders input channels by Hessian importance and `enable_norm`
normalizes per-channel ranges before vector quantization; both are optional
and trade extra quantization time for accuracy.

## Nearest-centroid assignment

Both the codebook fit (`_weighted_kmeans`) and the sequential column pass
(`_quantize_column`) ask the same question: which codebook entry is the squared
nearest to a weight sub-vector? `gptqmodel/quantization/vptq.py::_chunked_assign`
owns that answer, and it must return the entry with the smallest true
`||x - c||^2`, not the smallest value of an algebraically equal expression
computed in low precision.

### Old flow: expanded distance only

```mermaid
flowchart TD
    A["row block x"] --> B["addmm: ||c||^2 - 2 x.c in float32"]
    B --> C["min -> index"]
    C --> D["residual = score + ||x||^2"]
    D --> E["k-means inertia / GPTQ column error"]
```

The expanded form keeps a large codebook affordable, but `||c||^2` and `x.c` are
each of the order of the weight magnitude while their difference is the distance
between two candidates. When a row sits close to a codebook entry the FFMA
result rounds to the same value for the exact entry and for a neighbour one
stored ULP away, so `min` resolves the tie by index instead of by distance. The
same cancellation let the reported residual fall below zero, and the loss that
consumed it disagreed with the index that was stored.

### New flow: centred screen plus direct re-decision

```mermaid
flowchart TD
    A["_chunked_assign(data, centroids)"] --> B{"rows * centroids * dim <= work bound"}
    B -- yes --> C["_exact_assign: float64 (x - c)^2, tiled"]
    C --> R["return index, direct distance"]
    B -- no --> S{"Prepared operands for this fixed codebook?"}
    S -- no --> D["_screen_setup: shift by codebook mean"]
    S -- yes --> E
    D --> E["float32 screen + AM-GM rounding bound"]
    E --> F{"runner-up - best <= bound?"}
    F -- no --> G["keep screened index"]
    F -- yes --> H["_exact_assign on flagged rows only"]
    G --> I["_direct_residual at stored index"]
    H --> I
    I --> R
```

* The screen subtracts the codebook mean from both operands, so
  `||x' - c'||^2 - ||x'||^2 = ||c'||^2 - 2 x'.c'` is of the order of the
  codebook spread rather than the weight magnitude, and the argmin is unchanged.
* The screen accumulates in float32 (float64 for float64 callers) and computes a
  per-row rounding bound from the operand norms. A row whose winner does not
  clear the runner-up by that bound is re-decided from direct float64
  differences against the whole codebook. Far-outlier entries inflate the bound,
  so they route to the direct pass instead of hiding a close neighbour.
  Explicit score and column-feedback output datatypes keep these reductions
  in their working precision under ambient autocast.
* The residual always comes from a direct difference at the stored index, so it
  cannot be negative and it agrees with the codebook entry the checkpoint
  records.
* Both passes tile rows and candidate ranges by `chunk_bytes`; a tall input or a
  wide codebook cannot materialize `rows x centroids x vector_len` at once.
* Ties resolve to the lowest codebook index in both paths.

| Situation | Before | After |
| --- | --- | --- |
| Row equals codebook entry `c1`; `c0` differs by one FP16 ULP, `vector_len=16` | stores `0`, residual `0`, column SSE `9.5e-7` | stores `1`, residual `0`, column SSE `0` |
| Two vectors one ULP apart, two centres, `kmeans_iters=10` | both rows to centre `0`, inertia `4.77e-7` | one row per centre, inertia `0` |
| Exact tie at the midpoint of two entries | lowest index (unchanged) | lowest index (unchanged) |
| Far outliers plus a one-ULP neighbour | neighbour can win | exact entry wins |

The screen decides the common case without a host read. The work bound chooses
the direct pass for the small per-column assignments of the sequential pass,
where a single scalar read per chunk would drain the device pipeline; large
codebook fits stay on the screen and pay one read per chunk.

The sequential pass reuses the centered operands and bounds for the current
group's fixed primary and residual codebooks. It releases the operands when
the group changes or the pass ends. Codebook fitting prepares fresh operands
for each assignment because Lloyd updates can change the centers.

| Sequential pass | Before | After |
| --- | --- | --- |
| Large codebook lookup | Prepare centered operands on every column | Prepare once per fixed codebook and data dtype in the current group |
| Small assignment and ambiguous rows | Evaluate direct distances | Evaluate direct distances with the same precision and tie handling |

### Row-normalized hard assignment

With `enable_norm=True` and `norm_dim=1`, each component of a vector
represents a different output row. `VPTQ.quantize_weight` puts the target in
the coordinates of the stored row scales and offsets. `_quantize_column`
uses the row scales to measure main and residual assignments in the original
weight space, and `_weighted_kmeans` uses the same component scales for both
assignment and the centroid update while fitting the main and residual
codebooks. `_exact_assign` multiplies each component error by its row scale
before squaring and reducing. Padded output rows contribute zero to the
distance. Previously the assignment and codebook fit treated unequal rows as
equally scaled and could select a different packed index or learn a codebook
for the wrong objective.

```mermaid
flowchart LR
    A["VPTQ.quantize_weight resolves stored row affine"] --> B["_vptq_pass groups row scales by vector width"]
    B --> C["_quantize_column prepares main or residual vector"]
    C --> D["_exact_assign scores scaled component errors"]
    D --> E["Emit nearest stored code index"]
```

## Inference and checkpoint compatibility

Checkpoints saved by GPT-QModel contain `FORMAT.VPTQ`. `BACKEND.AUTO`, the
default for `GPTQModel.load`, HF/optimum loading, and the evaluation harnesses,
selects `BACKEND.VPTQ_CUDA` on an NVIDIA host where the extension builds;
`BACKEND.VPTQ_TORCH` is the reference implementation and the fallback.
For matching activation and codebook dtypes, CUDA chooses between packed GEMV
and dequantization followed by GEMM. The default cutoff is four rows. On Ada
(SM 8.9), these measured FP16 shapes without outliers have separate cutoffs:

| Input width | Output width | Code vector length | Maximum packed rows |
| --- | --- | --- | --- |
| 4096 | 1024 | 4 | 8 |
| 4096 | 1025 to 2304 | 4 | 6 |
| 4096 | 2305 to 4096 | 4 | 5 |
| 4096 | 1024 to 1280 | other than 4 | 2 |
| 4096 | 1281 to 4096 | other than 4 | 1 |

Consumer Blackwell (SM 12.0) retains its earlier measured cutoffs: eight rows
for vec4 with 1024 to 4096 outputs, three rows for vec8 at 4096 outputs, and
the four-row default otherwise. The vec4 CUDA kernel decodes one code for four
output components, while the generic CUDA kernel repeats that reconstruction
for each component. Other geometries use the four-row cutoff. Beyond the
selected cutoff, the native dequantizer uses bounded output-row tiles for
weight-bound decode batches (see [CUDA dense decode tiling](#cuda-dense-decode-tiling))
and keeps one full-weight GEMM for larger prefills and the wide FP32 path.

```mermaid
flowchart TD
    A["VPTQCudaLinear.forward"] --> B["_vptq_cuda_fused_max_rows"]
    B --> C{"Measured FP16 GPU and geometry?"}
    C -->|SM 8.9 vec4| D["Limit 5, 6, or 8 by output width"]
    C -->|SM 8.9 other vector| E["Limit 1 or 2 by output width"]
    C -->|SM 12.0 vec4| F["Limit 8"]
    C -->|SM 12.0 wide vec8| G["Limit 3"]
    C -->|Other| H["Limit 4"]
    D --> I{"Rows fit and dtype and bias gates pass?"}
    E --> I
    F --> I
    G --> I
    H --> I
    I -->|Yes| J["vptq_cuda_linear"]
    I -->|No| K["_dequantize_cuda then GEMM"]
```

Selection is by declared `CONSTRAINTS.formats` rank, then the kernel's
`validate_once` probe. `VPTQCudaLinear` declares `FORMAT.VPTQ: 110` against the
portable kernel's `100`, so AUTO orders the native kernel first. `validate_once`
then has the final say: it rejects ROCm (CUDA-only sources), a host without a
CUDA device, and a host where the VPTQ JIT extension cannot build. Any of those
leaves AUTO on `VPTQLinear`, and `BACKEND.VPTQ_TORCH` always stays explicitly
selectable.

| Mechanism | Before | After |
| --- | --- | --- |
| AUTO rank for `FORMAT.VPTQ` | [`vptq_cuda.py:33`](https://github.com/ModelCloud/GPTQModel/blob/50a5b9fe0/gptqmodel/nn_modules/qlinear/vptq_cuda.py#L33) and [`vptq_torch.py:49`](https://github.com/ModelCloud/GPTQModel/blob/50a5b9fe0/gptqmodel/nn_modules/qlinear/vptq_torch.py#L49) both declared `100`, so the selector's stable sort kept registry order and `VPTQ_TORCH` won. | `VPTQCudaLinear` declares `110`; the tie is gone and the native kernel is tried first. |
| Availability check | `validate_once` only rejected ROCm and a missing CUDA device, so a raised rank would have selected a kernel whose JIT extension never built | `validate_once` also probes `vptq_cuda_runtime_available()` and returns that build error, so AUTO falls back to `VPTQLinear`. |
| Benchmark script bias | `scripts/benchmark_vptq_cuda.py` passed the stored FP32 `module.bias` straight to the native op, which `RuntimeError`s on the dtype mismatch | The script and `VPTQCudaLinear.forward` pass canonical FP32 bias directly to the native kernel. |

The dense path chooses its rounding target with
`codebook_rounding_dtype(activation, codebook)`. A BF16 activation over an
FP16 codebook dequantizes the FP32 reconstruction directly to BF16. When an
FP16 target or activation cannot hold the codebook bound, dense GEMM uses an
FP32 weight tensor. Each coefficient follows codebook rounding, with finite
FP16 overflows kept in FP32 as in packed GEMV. The wide epilogue adds the
stored bias before rounding the result to the activation dtype.

The native dequantizer accepts an explicit `out_dtype` for direct rounding.
Omitting it returns the codebook dtype by default. With
`preserve_half_range=True` and no explicit target, it returns the FP32
representation used by the wide GEMM path.

```mermaid
flowchart TD
    A["VPTQCudaLinear.forward"] --> B{"Fused CUDA decode selected"}
    B -->|yes| C["Packed reduction; keep exceptional finite FP16 sums wide"]
    B -->|no| D["rounding_dtype = codebook_rounding_dtype(activation, codebook)"]
    D --> E{"FP16 target or activation, and codebook bound exceeds FP16 range?"}
    E -->|yes| F["Keep codebook rounding and finite FP16 overflows in an FP32 weight"]
    E -->|no| G["Dequantize directly to rounding_dtype then GEMM"]
    C --> H["Round only the completed output to the activation dtype"]
    F --> I["Wide GEMM and bias epilogue"]
    I --> H
    G --> H
```

The prefill range verdict follows the live checkpoint payload. Its FP32
reconstruction exists only for the duration of the operation.


```mermaid
flowchart TD
    A["GPTQModel.load(backend=BACKEND.AUTO or unset)"] --> B["select_quant_linear()<br/>METHOD.VPTQ / FORMAT.VPTQ"]
    B --> C["Rank AUTO candidates by CONSTRAINTS.formats<br/>VPTQCudaLinear 110, VPTQLinear 100"]
    C --> D["VPTQCudaLinear.cached_validate_once()"]
    D --> E{"IS_ROCM?"}
    E -->|Yes| T["VPTQLinear<br/>portable Torch kernel"]
    E -->|No| F{"torch.cuda.is_available()?"}
    F -->|No| T
    F -->|Yes| G{"vptq_cuda_runtime_available()<br/>JIT extension loaded?"}
    G -->|No| T
    G -->|Yes| H["VPTQCudaLinear<br/>fused native kernel"]
    T --> I["Forward on CPU / HIP / no toolchain"]
    H --> J["Fused GEMV up to 4 rows,<br/>native dequantize + GEMM above"]
    classDef fallback fill:#ffe0e0,stroke:#b91c1c,color:#111;
    class T fallback;
```

To compare `VPTQ_CUDA` directly with `VPTQ_TORCH` on a CUDA host, run
`python scripts/benchmark_vptq_cuda.py /path/to/checkpoint --dtype float16`.
Both forwards use the same module state and activation tensor. It compares
dispatch, direct fused GEMV, dequantization plus GEMM, and `VPTQ_TORCH`. The
benchmark reports synchronized GPU-event time and full wall-clock latency for
each route, with median, minimum, and p90 by layer and activation row count.
Use `--synthetic` to compare deterministic packed layers without loading a
checkpoint, for example:

```bash
python scripts/benchmark_vptq_cuda.py \
  --synthetic \
  --shapes 2048x2048,4096x4096 \
  --batch-sizes 1,8,32,128 \
  --dtype bfloat16 \
  --output ./vptq-backend-bf16.json
```

Synthetic codebooks are seeded and scaled to keep activation outputs near unit
variance. The Torch path calls the portable `VPTQLinear.forward` implementation,
including Torch index unpacking, codebook lookup, and `F.linear`; the CUDA path
calls the native module forward. Run both FP16 and BF16 when comparing the
target GPU.

### Portable Torch forward tiling

`VPTQLinear` accepts FP16, BF16, and FP32 activations and returns the same
dtype. Its input and output widths can be padded internally. The packed
checkpoint layout stays the same for main codes, residual codes, outliers,
permutation, normalization, and bias.

| Operation | Before | With output-row tiling |
| --- | --- | --- |
| Decode up to 16 tokens | Reconstruct the full weight before the reduction. | Use a single reduction when the layer fits one tile. Otherwise decode and reduce consecutive output-row tiles where the tiled path is enabled. |
| Prefill with more than 16 tokens | Reconstruct the full weight before one GEMM. | Use one decode and GEMM to preserve the large-matrix reduction geometry. |
| Dense export | Decode all rows on request. | Decode all rows by default. An explicit index range returns only that segment, including an empty result for an empty range. |

```mermaid
flowchart TD
    A["VPTQLinear.forward"] --> B{"Empty linear output?"}
    B -->|Yes| C["empty_linear_output"]
    B -->|No| D["_codebook_range_fits_dtype selects rounding or FP64"]
    D --> E{"Tiling eligible, at most 16 tokens and multiple tiles?"}
    E -->|No| F["dequantize and reduce one weight"]
    E -->|Yes| G["dequantize one packed index range"]
    G --> H["Reduce with the same output-row bias slice"]
    H --> I{"More ranges?"}
    I -->|Yes| G
    I -->|No| J["Concatenate output columns"]
    F --> K["Apply the adapter once, if present"]
    J --> K
```

Plain NVIDIA CUDA projections keep the group-major lookup and one GEMM.
This covers codebooks without residual addition, normalization, outliers, or
column permutation.

One main code index row describes `vector_len` output rows. Tile boundaries
follow that alignment. The final tile drops row padding and an outlier
codebook with a different vector width contributes only the matching rows.
The scheduler targets a 96 MiB decode tile budget using padded input width
and estimated scratch per element, with one vector row as the minimum tile.
The estimate covers tile selection. Backend GEMM workspace, compiler
temporaries, and output storage can make the measured forward peak larger.
Packed codebooks and indices remain the only weight representation retained
by the inference module.

### Portable Torch CUDA group-major and prefill scratch

The portable `VPTQLinear` path is selected explicitly with `BACKEND.VPTQ_TORCH`
or by AUTO when the native CUDA extension is unavailable. On an NVIDIA CUDA
host, two of its transients were bounded without changing dispatch or numerics:

- A plain-codebook group-major decode previously gathered codebook values and
  widened the whole weight to FP32 before casting to the requested dtype. It
  now casts each gathered value directly to the requested dtype; the result is
  bitwise identical for FP16, BF16, FP32 and FP64 targets.
- A prefill reduction over more than 16 tokens previously kept the full
  `rows x out_features x 4` FP32 product plane. It now decodes the weight once
  and splits only the reduction rows into 2048-row chunks when
  `out_features <= 8192`, or 1024-row chunks above that, whenever the full
  product plane exceeds 32 MiB. CPU, ROCm and FP32 activations keep one
  reduction; decode-sized batches keep the existing output-row tile budget.
- Both portable and native CUDA prefill slice transposed batches before
  flattening. Each input copy covers at most one row chunk. The final chunk
  of each leading batch dimension may be smaller to keep slices in row order.

```mermaid
flowchart TD
    A["VPTQLinear.forward"] --> B{"Group-major plain codebook on CUDA?"}
    B -- yes --> C["_dequantize_cuda_group_major"]
    C --> D["gather codebook values and cast once to requested dtype"]
    D --> E{"Prefill rows x out x 4 above 32 MiB?"}
    B -- no --> E
    E -- yes --> F["_vptq_chunked_fp32_reduce over 2048 or 1024 rows"]
    E -- no --> G["linear_fp32_reduce over all rows"]
    F --> H["activation-dtype output"]
    G --> H
```

| Field | Contract |
| --- | --- |
| Operation | Gather codebook rows for the requested dtype, multiply the activation, add the stored bias once and round to the activation dtype. |
| Regimes | CUDA FP16/BF16 decode `rows <= 16` and prefill `rows > 16`; prefill row chunks apply only when `rows * out_features * 4 > 32 MiB` and `rows > chunk_rows`. |
| Dispatch domain | `VPTQLinear.forward` on NVIDIA CUDA with `IS_ROCM` false; group-major requires no residual, norm, outlier or permutation. CPU, ROCm, FP32 activations and the wide FP64 codebook path are unchanged. |
| Layouts | Packed `indices` and codebook buffers stay in checkpoint layout; the decoded weight is `[out_features, in_features]` in the requested dtype and is released after the forward. No chunk buffer survives. |
| Numerics | Direct codebook cast is bitwise identical to the old FP32 intermediate for FP16/BF16/FP32/FP64 targets. Row chunks keep the same per-row FP32 reduction; chunked vs single GEMM differs only by GEMM reduction-order rounding and stays within the 2e-3 inference gate and the FP64 codebook oracle. |
| Determinism | Static chunk bounds, no atomics or split-K state; repeated calls are bitwise identical. |
| Resources | Group-major `4096x4096` FP16 decode peak falls from 176.0 to 80.0 MiB. A `14336x1024` residual prefill peak falls from 476.0 to 252.0 MiB at 4096 rows. |
| Arch coverage | Measured on RTX 4090 (SM 8.9) and RTX 5090 (SM 12.0); other CUDA architectures were not run. |
| Selectability | `BACKEND.VPTQ_TORCH` selects the portable kernel; `BACKEND.VPTQ_CUDA` selects the native kernel. The pre-change paths are the same-commit baseline in `scripts/bench_vptq_portable_cuda_scratch.py`; no environment switch selects them. |

Measured with `scripts/bench_vptq_portable_cuda_scratch.py` on an idle selected
GPU on a shared host, torch 2.15.0+cu132, FP16 activation and codebook,
`bench_ab --self-check` 3.0% A/A noise floor. All arms were bitwise equal.

| GPU | Case | Rows | Peak before | Peak after | Latency before | Latency after |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| RTX 4090 | Group-major forward | 1 | 176.00 MiB | 80.01 MiB | 488.4 us | 240.8 us |
| RTX 4090 | Group-major forward | 8 | 176.00 MiB | 80.01 MiB | 495.5 us | 244.5 us |
| RTX 4090 | Prefill forward | 2048 | 252.03 MiB | 196.03 MiB | 1327.2 us | 1259.0 us |
| RTX 4090 | Prefill forward | 4096 | 476.03 MiB | 252.03 MiB | 2084.4 us | 1962.6 us |
| RTX 5090 | Group-major forward | 1 | 176.00 MiB | 80.01 MiB | 488.1 us | 238.5 us |
| RTX 5090 | Group-major forward | 8 | 176.00 MiB | 80.01 MiB | 491.5 us | 239.6 us |
| RTX 5090 | Prefill forward | 2048 | 252.03 MiB | 196.03 MiB | 1312.4 us | 1249.1 us |
| RTX 5090 | Prefill forward | 4096 | 476.03 MiB | 252.03 MiB | 2074.8 us | 1956.7 us |

Every arm was bitwise equal, and every row exceeded the 3.0% noise floor on
both GPUs. The regressions are `tests/kernels/test_vptq_portable_cuda_scratch.py`
and the finite-check node in `tests/test_vptq_portable_scratch.py`; the
lifecycle evidence is in
[VPTQ processor staging and portable CUDA scratch](kernel-scratch-lifecycle.md#vptq-processor-staging-and-portable-cuda-scratch).

### Apple Silicon MLX/Metal

`MlxVPTQLinear` transfers the packed 32-bit index stream and every codebook
the checkpoint carries: the main centroids, the residual codebook, the
outlier codebook and its indices, the optional per-channel norm, and the
input permutation. Up to 48 tokens use a fused Metal GEMV: a SIMD group
shares an output row, each lane unpacks a strided slice of the 32-bit index
stream and reads only the codebook lane that row needs, and the group reduces
the partial sums. The dense weight is never materialized. Wider batches
rebuild it from the same buffers and use MLX's matrix multiply.

The decoded weight is bit-exact against `VPTQLinear.dequantize` for every
combination of residual, outlier, norm and permutation state. On an M5 Ultra
with a synthetic `K=N=4096` 2-bit layer (vector length 8, 4096 centroids,
group 128, median of 30):

| Tokens | Torch CPU | MLX Metal | Speedup | Relative L2 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 5.85 ms | **0.22 ms** | **26.6x** | 2.4e-07 |
| 8 | 6.52 ms | **0.25 ms** | **26.1x** | 1.2e-06 |
| 16 | 6.46 ms | **0.31 ms** | **20.7x** | 1.2e-06 |
| 48 | 6.65 ms | **0.60 ms** | **11.1x** | 1.2e-06 |
| 128 | 7.24 ms | **0.94 ms** | **7.7x** | 4.2e-04 |

Torch MPS is not usable as a baseline: the VPTQ range check in
`_refresh_codebook_range_fits` calls `double()`, which MPS does not support.
The fused path accumulates in FP32 rather than on the matrix units, so the
token error drops from `4.1e-4` to `1.2e-6` for every batch inside the window
(up to 48 tokens). With residual,
outlier, norm and permutation enabled, the same layer drops from 2.08 ms to
0.31 ms at one token and 2.20 ms to 0.35 ms at eight.

### Dense CUDA prefill validation and bias

The dense prefill path previously used a synchronous value check on every
native dequantization and then checked whether it could narrow the bias.
The prepared layer now applies the same stream-local value validation policy
as packed decode. Direct and unprepared inputs still use the existing
validation. The prefill reduction receives the stored bias at its original
precision without a representability probe.

```mermaid
flowchart TD
    A["VPTQCudaLinear.forward dense prefill"] --> B["_dequantize_cuda"]
    B --> C{"Prepared inputs match the native key?"}
    C -->|Yes| D["Run native value validation on stream"]
    C -->|No| E["Use existing direct-input validation"]
    D --> F["Reconstruct weight for this operation"]
    E --> F
    F --> G["Wide reduction and canonical bias"]
    G --> H["Round to activation dtype"]
```

### CUDA dense decode tiling

The native dense path tiles the output rows when a layer's full reconstructed
weight is large enough that materializing it would dominate the decode
transient. The packed indices, codebooks, outlier tables, permutation, norm
and bias stay in their checkpoint layout; only the reconstructed weight rows
are bounded, and each tile is reduced into its own output columns before the
tiles are concatenated. The wide FP32 path (`preserve_half_range`) and
batches larger than the decode limit keep one full-weight decode so a large
prefill does not pay repeated weight reconstructions; the FP32 reduction
product is bounded separately (see
[prefill product-plane chunking](#cuda-dense-prefill-product-plane-chunking)). A
layer below the 80 MiB weight threshold also keeps one GEMM because its full
weight is already smaller than the tile launch overhead.

Two earlier dense-path transients are now bounded as well. When the codebook
rounding dtype differed from the activation dtype (for example an FP32
activation over an FP16 codebook), `_dequantize_cuda(out_dtype=rounding_dtype)`
materialized a full codebook-dtype weight and `.to(x.dtype)` staged a second
full activation-dtype copy. The native op now accepts `preserve_half_range`
with an explicit `out_dtype`: it rounds each reconstructed sum to the codebook
storage dtype (keeping finite FP16 overflow values wide) and writes the
activation dtype directly. The wide FP16-overflow path likewise tiles its
FP32 weight for decode-sized batches instead of always materializing the full
layer.

The current flow at `gptqmodel/nn_modules/qlinear/vptq_cuda.py:233-358` and
`gptqmodel_ext/vptq/vptq_kernel.cu:795-835`:

```mermaid
flowchart TD
    A["VPTQCudaLinear.forward"] --> B{"Packed GEMV gate passes?"}
    B -->|yes| C["vptq_cuda_linear"]
    B -->|no| D["codebook_rounding_dtype and _cuda_half_range_fits"]
    D --> E{"needs_wide?"}
    E -->|yes| F{"rows <= 64 and weight bytes > 80 MiB?"}
    F -->|no| G["_dequantize_cuda full FP32 weight"]
    F -->|yes| H["For each range: _dequantize_cuda(index_start, index_end,<br/>preserve_half_range=True)"]
    G --> L["linear_wide_bias"]
    H --> I["linear_wide_bias with bias slice"]
    I --> K["torch.cat tiles"]
    E -->|no| M{"rows <= 64 and weight bytes > 80 MiB?"}
    M -->|no| N["_dequantize_cuda(out_dtype=x.dtype,<br/>preserve_half_range=rounding_dtype != x.dtype)"]
    M -->|yes| O["For each range: same single-pass decode"]
    N --> P["linear_fp32_reduce"]
    O --> Q["linear_fp32_reduce with bias slice"]
    Q --> K
    C --> Z["adapter.apply once"]
    K --> Z
    L --> Z
    P --> Z
    classDef fallback fill:#fff4e5,stroke:#c77700;
    class G,N,P fallback;
```

The untiled branches keep one full-weight decode. Decode-sized batches of large
layers tile and concatenate their output columns; prefill keeps the full weight
and bounds only the FP32 reduction rows.

| Field | Contract |
| --- | --- |
| Operation | Reconstruct `[valid_rows, in_features]` codebook rows and multiply the activation `x` by each tile; add the canonical bias once per output column. |
| Regimes | Dense path after the packed GEMV cutoff: `rows <= 64` decode/medium batches; `rows > 64` prefill keeps the single full-weight decode and chunks only the FP32 reduction rows when the product plane exceeds 32 MiB. |
| Dispatch domain | `VPTQCudaLinear.forward` when the packed GEMV gate fails; tiling requires `rows <= _VPTQ_CUDA_TILED_MAX_TOKENS` (64), `out_features * in_features * centroids.element_size() > _VPTQ_CUDA_TILED_MIN_BYTES` (80 MiB), and `_forward_tile_bounds()` returning multiple ranges. It applies to both `needs_wide` and the single-pass widened-activation path. Prefill chunking requires `x.dtype` in FP16/BF16, `rows * out_features * 4 > 32 MiB`, and `rows > chunk_rows` (2048 for `out_features <= 8192`, 1024 above). AUTO backend selection is unchanged. |
| Layouts | Packed `indices` stay 3D int32; `vptq_dequantize` accepts `index_start`/`index_end` over index rows and returns only the corresponding contiguous `[rows, in_features]` slice. `preserve_half_range=True` with `out_dtype` rounds each codebook sum to the codebook storage dtype before writing the requested dtype; finite FP16 overflows remain wide. Tile boundaries follow `vector_len`; the last tile trims output-row padding. Output is `[..., out_features]` in the activation dtype. |
| Numerics | Per-row codebook reconstruction, codebook rounding and the wide-bias epilogue are unchanged. The single-pass widened decode is bitwise identical to decoding to the codebook dtype and then casting. Tiled vs single-GEMM outputs can differ only by GEMM reduction-order rounding; all measured shapes stay within the 2e-3 relative/absolute inference gate. |
| Determinism | Each tile reconstructs rows independently and runs deterministic GEMM; no atomics or split-K state. Repeated calls are bitwise identical. A tiled GEMM may differ from an untiled single GEMM at the last FP bits because the GEMM width changes. |
| Arch coverage | Measured on RTX 4090 (SM 8.9). SM 12.0 (RTX 5090) validation is recorded in the PR; compiled-only architectures are listed there. |
| Resources | The tile budget is 96 MiB. FP32 native tiles reserve 8 bytes per element (twice the 4-byte output, including reduction staging); FP16/BF16 tiles keep the prior 6-10 byte estimate. At `in_features=14336, out_features=4096, M=8`, FP32 activation peak falls from 104.0 MiB to 55.9 MiB and wide FP16 peak from 232.7 MiB to 56.3 MiB; a 4096x4096 FP32-activation decode falls from 104.3 MiB to 72.3 MiB. Prefill above 64 rows keeps its full-weight decode and bounds the FP32 product plane to 32-64 MiB per chunk. |
| Runtime contract | The tile loop has static Python bounds, no host sync on a prepared layer, and is captured/replayed by `torch.cuda.CUDAGraph` for both the regular and wide tiled paths. `KERNEL_FEATURE.GRAPH_CAPTURE` remains true; compile level stays `EAGER`. |
| Selectability | `BACKEND.VPTQ_TORCH` forces the portable reference kernel. The pre-change full-weight path is the same-commit baseline for A/B measurements by disabling the tile bounds; no environment switch selects it. |

Measured on RTX 4090 (SM 8.9), FP16, `in_features=14336`,
`out_features=4096`, `vector_len=8`, `num_centroids=16`, `group_size=14336`:
`scripts/bench_vptq_cuda_scratch.py` reports the before/after peaks and
latencies below (RTX 4090, torch 2.15.0+cu132, GPU 3, idle; host shared with
concurrent jobs on other GPUs, 20 iterations).

| Case (rows) | Before peak | After peak | Before latency | After latency |
| --- | ---: | ---: | ---: | ---: |
| FP32 activation, no residual, M=8 | 104.04 MiB | 55.92 MiB | 0.846 ms | 0.583 ms |
| FP32 activation, no residual, M=64 | 104.79 MiB | 56.66 MiB | 0.934 ms | 0.658 ms |
| FP32 activation, no residual, M=512 | 352.12 MiB | 240.12 MiB | 2.153 ms | 1.800 ms |
| Wide FP16 overflow, residual, M=8 | 232.69 MiB | 56.32 MiB | 0.739 ms | 0.631 ms |
| Wide FP16 overflow, residual, M=64 | 236.62 MiB | 59.84 MiB | 0.750 ms | 0.708 ms |
| Wide FP16 overflow, residual, M=512 | 268.12 MiB | 268.12 MiB | 1.739 ms | 1.740 ms |

The M=512 rows are prefill controls: they keep the single full-width GEMM and
do not change. FP16 decode over an FP16 codebook is also unchanged (40.13 MiB
and 0.485 ms at M=8). The wide and widened-activation decode paths run the
same bounded-tile graph; a 4096x4096 FP32-activation decode is below the
tiling threshold and instead uses the single-pass decode, cutting peak from
104.25 MiB to 72.25 MiB and latency from 0.270 ms to 0.182 ms.

### CUDA dense prefill product-plane chunking

The dense CUDA prefill reconstructs one full weight and lets cuBLAS reuse it
across the token batch. Its FP32 reduction product plane (`rows * out_features
* 4` bytes) still grew with the token batch, so a long prompt transiently held
the full activation-dtype weight plus a full-size FP32 product. The reduction
now splits only the token rows when the product plane exceeds 32 MiB; the
weight is still decoded once. The lifecycle and peak evidence are in
[VPTQ prefill product plane and windowed unpack scratch](kernel-scratch-lifecycle.md#vptq-prefill-product-plane-and-windowed-unpack-scratch).

```mermaid
flowchart TD
    subgraph OLD["Before: one full FP32 product plane"]
        A0["VPTQCudaLinear.forward prefill"] --> B0["_dequantize_cuda full weight"]
        B0 --> C0["linear_fp32_reduce over all rows<br/>FP32 product M x N x 4 bytes"]
    end
```

```mermaid
flowchart TD
    subgraph NEW["After: bounded prefill reduction rows"]
        A1["VPTQCudaLinear.forward prefill"] --> B1["_dequantize_cuda full weight once"]
        B1 --> C1{"rows above chunk and product plane above 32 MiB?"}
        C1 -->|no| D1["linear_fp32_reduce over all rows"]
        C1 -->|yes| E1["_vptq_cuda_chunked_reduce<br/>2048-row chunks when N at most 8192<br/>1024-row chunks when N above 8192"]
        E1 --> F1["linear_fp32_reduce per chunk<br/>write into output row slice"]
        D1 --> G1["activation-dtype output"]
        F1 --> G1
    end
```

Decode (`rows <= 64`), small product planes (`<= 32 MiB`), and FP32
activations (whose FP32 output is the returned tensor) keep the previous
single reduction. The FP16-overflow wide prefill path is unchanged: row
chunking that path measured slower on the shared host, so its full FP32
activation copy remains.

| Field | Contract |
| --- | --- |
| Operation | Reconstruct `[out_features, in_features]` codebook rows once, multiply the activation rows by that weight in FP32 reduction, add the canonical bias once, and round to the activation dtype. |
| Regimes | Dense path after the packed GEMV cutoff. Decode `rows <= 64` uses the existing weight tiles or single GEMM; prefill `rows > 64` keeps one full-weight decode and chunks reduction rows only when `rows * out_features * 4 > 32 MiB`. |
| Dispatch domain | `VPTQCudaLinear.forward` when the packed GEMV gate and the `needs_wide` gate both fail; `x.dtype` must be FP16 or BF16; `rows > chunk_rows`, where `chunk_rows` is 2048 for `out_features <= 8192` and 1024 above that. FP32 activations and the wide FP16-overflow path keep the single reduction. AUTO backend selection is unchanged. |
| Layouts | Packed `indices`, codebooks and optional residual/outlier/norm/permutation buffers stay in their checkpoint layout. The decoded weight is `[out_features, in_features]` in the activation dtype and is released after the forward; the output is `[..., out_features]` in the activation dtype. No chunk buffer is retained after the call. |
| Numerics | Each output row's K-reduction is independent of the row chunk. Chunked and single-GEMM outputs can differ only in GEMM reduction-order rounding; measured shapes stay inside the 2e-3 relative/absolute inference gate and match an independent FP64 codebook oracle. |
| Determinism | The chunk loop has static bounds and no atomics or split-K state. Repeated calls are bitwise identical; a chunked GEMM can differ from the unchunked GEMM at the last FP bits because the GEMM M dimension changes. |
| Arch coverage | Measured on RTX 4090 (SM 8.9) and RTX 5090 (SM 12.0); other compiled architectures were not run. |
| Resources | Peak product plane is `chunk_rows * out_features * 4` bytes (32-64 MiB at the tested shapes). At `in_features=14336, out_features=4096`, the M=8192 peak falls from 304 MiB to 224 MiB; at `in_features=4096, out_features=14336`, it falls from 784 MiB to 420 MiB. |
| Runtime contract | Static Python loop, no host sync or data-dependent branch, captured/replayed by `torch.cuda.CUDAGraph`. `KERNEL_FEATURE.GRAPH_CAPTURE` stays true; compile level stays `EAGER`. |
| Selectability | `BACKEND.VPTQ_TORCH` forces the portable reference kernel. The pre-change single-GEMM path is the same-commit baseline in `scripts/bench_vptq_cuda_prefill_scratch.py`; no environment switch selects it. |

Measured with `scripts/bench_vptq_cuda_prefill_scratch.py` (both arms in one
process via `scripts/bench_ab.py`), idle selected GPU on a shared host, torch
2.15.0+cu132, `vector_len=8`, `num_centroids=16`, `num_res_centroids=4`,
FP16 activation and codebook. `bench_ab --self-check` measured a 3.0% A/A
noise floor.

| GPU | Layer (N x K) | M | Peak before | Peak after | Latency before | Latency after | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| RTX 4090 | 4096 x 14336 | 1 | 0.01 MiB | 0.01 MiB | 0.305 ms | 0.305 ms | unchanged decode |
| RTX 4090 | 4096 x 14336 | 64 | 27.67 MiB | 27.67 MiB | 0.545 ms | 0.531 ms | unchanged decode |
| RTX 4090 | 4096 x 14336 | 4096 | 208.00 MiB | 192.00 MiB | 3.336 ms | 3.294 ms | within noise, 1.01x |
| RTX 4090 | 4096 x 14336 | 8192 | 304.00 MiB | 224.00 MiB | 6.349 ms | 6.215 ms | within noise, 1.02x |
| RTX 4090 | 14336 x 4096 | 2048 | 280.00 MiB | 252.00 MiB | 2.110 ms | 1.987 ms | 1.06x faster |
| RTX 4090 | 14336 x 4096 | 4096 | 448.00 MiB | 308.00 MiB | 3.823 ms | 3.557 ms | 1.07x faster |
| RTX 4090 | 14336 x 4096 | 8192 | 784.00 MiB | 420.00 MiB | 7.953 ms | 6.739 ms | 1.18x faster |
| RTX 5090 | 4096 x 14336 | 8192 | 304.00 MiB | 224.00 MiB | 6.130 ms | 5.949 ms | 1.03x faster |
| RTX 5090 | 14336 x 4096 | 8192 | 784.00 MiB | 420.00 MiB | 7.742 ms | 6.660 ms | 1.16x faster |

BF16 activations measured the same peaks and 1.06-1.07x faster latency on
14336 x 4096. The regression
`tests/kernels/test_vptq_cuda_prefill_scratch.py` pins FP64 oracle parity, the
peak bound, the decode/FP32 control, and chunked graph replay; the peak node
fails at 386.0 MiB on the base tree and passes under the 300 MiB bound.

### Bias epilogue precision

Both backends store one bias per output feature. The buffer is FP32 so an FP32
checkpoint bias keeps its range; through `VPTQLinear.forward`,
`VPTQCudaLinear.forward`, and the shared `linear_fp32_reduce` helper, a bias
wider than the activation is added after a wide reduction and the result is
rounded once to the activation dtype. A narrower bias is widened losslessly
inside the epilogue. The fused CUDA kernel reads the stored FP32 bias or an
activation-typed bias and adds it after the packed reduction, before rounding
the output. Previously, the host checked whether all FP32 bias values would
survive narrowing, and capture and nonrepresentable values took the dense
path. The packed path now reads the same FP32 storage in eager execution and
graph replay. See
[low-precision bias epilogues](low-precision-bias-epilogue.md) for the full
flow, including FP4 and FP8.

```mermaid
flowchart TD
    A["VPTQCudaLinear.forward"] --> B{"Packed geometry and bias dtype eligible?"}
    B -->|Yes| C["vptq_cuda_linear"]
    C --> D["Packed reduction then add stored bias"]
    B -->|No| E["_dequantize_cuda"]
    E --> F["Dense wide reduction then add stored bias"]
    D --> G["Round to activation dtype"]
    F --> G
```

VPTQ checkpoints are not understood by Transformers, vLLM, or SGLang, and the
checkpoint/resume feature is not available for VPTQ quantizations.

## Short PR benchmark

For a compact method comparison, run `scripts/benchmark_vptq.py` with one model
and a fresh output directory. The default matrix is `dense`, VPTQ 2/4/8-bit,
and GPTQ 2/4/8-bit. It reports WikiText-2 perplexity using 128 calibration
rows of 512 tokens each and an 8192-token evaluation window; ARC and throughput are
optional because they materially increase the runtime.

```bash
python scripts/benchmark_vptq.py \
  --model Qwen/Qwen3-0.6B \
  --output-root ./benchmark-vptq
```

Repeat the command with `Qwen/Qwen3-8B` for the larger reference model.

Use `--with-arc` or `--with-speed` only when those additional measurements are
needed. To use multiple GPUs, launch one configuration per visible device with
`--configs vptq2`, `--configs vptq4`, and so on, then collect each
`results.json` into the PR table. Do not commit generated checkpoints or result
files.

## Portable inference when codebook sums exceed the rounding range

The portable Torch wrapper previously reconstructed every checkpoint in FP32
and then rounded the result to the codebook rounding dtype. If adding the main
and residual centroids overflowed that intermediate, normalization or small
activations could not recover the representable answer. A finite FP16 codebook
sum such as `32768 + 32768 = 65536` could also become `inf` after that rounding
even though an FP32 activation can represent it, and a finite FP32
reconstruction can overflow when it is downcast to BF16 before the dot product.

The wrapper caches one conservative magnitude bound derived from the packed
codebooks and affine normalization data. It accounts for FP32 rounding at
each decode stage, including the centroid sum before normalization. A forward
compares the bound with the overflow thresholds for the codebook rounding
dtype and the activation dtype. This preserves ordinary FP32 reconstruction
and historical codebook rounding when the bound fits.

When the bound reaches an overflow threshold, the portable path reconstructs
and multiplies in FP64 and adds bias before rounding to the input dtype.
Accelerators where FP64 is unavailable or optional use CPU for this fallback.
The packed operands move before reconstruction, and the result returns to the
activation device. The reconstructed weight is released after the forward.

```mermaid
flowchart LR
    A[Packed centroids and normalization] --> B{Fits FP32 arithmetic and rounding chain}
    B -->|Fits| C[Ordinary FP32 reconstruction]
    B -->|Exceeds range| D[FP64 reconstruction and linear reduction]
    C --> E[Result in input dtype]
    D --> E
```

## Packed index decoding

Main and residual indices occupy a single little-endian bitstream. The
default 12-bit main and 4-bit residual pair fits twice in each 32-bit word.
The unpacker now splits aligned words directly and trims unused tail lanes.
Widths that cross word boundaries still read a two-word window. Both paths
mask the same fields and keep the expanded indices local to the decode.

```mermaid
flowchart LR
    A[Packed index words] --> B{Index width divides 32}
    B -->|Yes| C[Split lanes from each word]
    B -->|No| D[Extract from two-word windows]
    C --> E[Mask main and residual fields]
    D --> E
```

### CUDA decode validation

VPTQ CUDA validates packed codebook bounds, optional outlier indices and
inverse permutations. Previously even prepared modules read the packed
validation flag and permutation bounds synchronously from the GPU on each
eager decode call.

```mermaid
flowchart TD
    A["vptq_cuda_linear"] --> B["Validate shape, layout, dtype and device"]
    B --> C{"Graph capture or prepared module operands"}
    C -->|yes| D["Check packed and optional vector bounds on the GPU stream"]
    C -->|no| E["Check values and report any bounds error before returning to the caller"]
    D --> F["Launch the packed reduction after validation"]
    E --> F
```

A prepared module records operand identity and version after post-load
validation. Replacements and version changes keep the synchronous path
until the module is prepared again. The ordinary raw operator keeps
synchronous validation by default. The stream-ordered checks report invalid
values before packed reduction and need no temporary status tensor.

### CUDA linear output bias

The default build keeps one kernel per layout with a runtime bias check.
The benchmark can build separate experimental kernels for projections with
and without bias. Run each command in its own process from the source root.
Use a fresh build directory for a cold build and the same directory for warm
comparisons. Include the CUDA toolkit's `cuobjdump` in `PATH` to record SASS
and register usage and check the compiled variants.

```bash
python -m scripts.benchmark_vptq_bias --build-directory /tmp/vptq-compare
python -m scripts.benchmark_vptq_bias --build-directory /tmp/vptq-compare --specialize-bias
```

The script compares each output against a dense FP64 reconstruction of
the same random codebook and indices. It reports median CUDA event times
over 31 graphs of ten calls each. The 128-row case forces the direct operator
to measure the reduction in isolation. The public module uses the existing
dense prefill path at that size.

In the split build, host dispatch selects the variant
after checking tensor metadata. The same Torch operator accepts an optional contiguous
activation-dtype or FP32 bias of length `out_features` on the activation
device. In the experimental build, scalar and four-component
bias-free specializations omit the output
bias load and addition at compile time. Codebook normalization still uses
`weight_bias` whenever enabled.

```mermaid
flowchart TD
    A["Validate inputs and bias metadata"] --> B{"Empty batch?"}
    B -->|Yes| C["Return empty output with logical shape"]
    B -->|No| H{"Benchmark split build?"}
    H -->|No| I["Runtime bias check in the shared kernel"]
    I --> G
    H -->|Yes| D{"Output bias present?"}
    D -->|Yes| E["Reduce and add bias once before rounding"]
    D -->|No| F["Reduce without output bias code"]
    E --> G["Round and store on the current stream"]
    F --> G
```

The vectorized path handles four-component vectors without outliers. All
other supported layouts use the scalar reduction. Both paths keep the
existing accumulator width, packed operands and activation output dtype.
The Python module's larger-batch dequantization and GEMM path is unchanged.

The split build remains benchmark-only. On GB10 the initial FP16 1024 × 1024
prototype increased the extension from 3.156 to 3.822 MB. Median bias-free
one-row latency held at 6.01 µs for vector length four and rose from 15.59
to 15.84 µs for length eight. Four-row times rose from 15.30 to 15.51 µs
and 54.30 to 55.92 µs respectively. These are direct operator measurements
using CUDA events over 31 graph samples of ten calls each.

#### Check the actual build

A discarded branch inside the non-template host lambda still caused
NVCC 13.1 to emit 16 linear kernels in the default extension. The compile
guard now excludes the extra launch from that translation unit. The
benchmark checks the emitted boolean template variants in `resources.txt`
and saves `sass.txt` for instruction inspection.

On GB10 (SM 12.0 target, CUDA 13.1 compiler, Torch 2.15.0+cu132) the two
fresh build directories produced these measurements. The builds ran
concurrently with sccache enabled, so times include machine contention and
can vary with cache state.

| Build | Linear kernels | Shared library bytes | Build and load |
| --- | ---: | ---: | ---: |
| Default | 8 | 3,156,344 | 55.0 s |
| Split | 16 | 3,821,840 | 57.9 s |

For FP16 the default and split bias-free cases both used 40 registers per
thread for the scalar reduction and 43 for the four-component reduction.
Neither reported local memory or stack usage. Counting static `LDG`
instructions in the disassembly gave 21 versus 19 for scalar and 64 versus
56 for four components. These counts include predicated loads. They do
not measure executed memory transactions. The smaller load count alone
does not justify switching the default.
