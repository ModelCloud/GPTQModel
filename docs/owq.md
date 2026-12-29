# OWQ

OWQ (Outlier-Aware Weight Quantization) keeps a small set of activation-sensitive
input columns at high precision and quantizes the remaining columns with a
per-output-row asymmetric affine grid. This implementation is a clean-room
port of the published method, using GPT-QModel's own `owq-v1` checkpoint layout.

## Quantization and load flow

| Stage | Existing quantizer paths | OWQ path |
| --- | --- | --- |
| Capture | GPTQ processors accumulate the calibration Hessian from the model input. | `OWQProcessor` inherits GPTQ capture, sink weighting, MoE row handling and replay. |
| Solve | GPTQ quantizes all columns in one feedback pass. | `OWQ` selects weak columns, fits ordinary-column grids, runs GPTQ feedback, and keeps the compensated weak tail. |
| Save and load | Packed modules declare checkpoint tensors and metadata. | `OWQLinear` declares the `owq-v1` payload and restores it through the method/format registry. |
| Inference | The selected kernel owns decode and the linear epilogue. | `OWQLinear` decodes output-row tiles, accumulates low-bit and weak contributions in FP32, adds bias once, and casts to the input dtype. |

```mermaid
flowchart TD
    A["GPTQModel.quantize"] --> B["OWQProcessor"]
    B --> C["OWQ.add_batch"]
    C --> D{"Fallback threshold reached?"}
    D -->|Yes| E["RTN grid fit; weight-energy weak columns"]
    D -->|No| F["Fit trial grid and score H[j,j] * column error"]
    F --> G["Select weak columns by stable score order"]
    G --> H["Move weak columns to tail; neutralize dead columns"]
    H --> I["Fit ordinary-column row grid"]
    I --> J["GPTQ feedback on ordinary columns"]
    J --> K["Keep compensated weak tail as high-precision payload"]
    K --> L["OWQLinear.pack"]
    E --> L
    L --> M["GPTQModel.save"]
    M --> N["GPTQModel.load"]
    N --> O["OWQLinear.forward"]
```

```mermaid
flowchart LR
    X["activation x"] --> A["Decode low-bit row tile in FP32"]
    X --> W["Gather weak input columns"]
    A --> R["FP32 low-bit matmul"]
    W --> C["FP32 weak-column matmul"]
    R --> S["Wide sum"]
    C --> S
    S --> B["Add canonical bias once"]
    B --> O["Cast to input dtype"]
```

## Method

Let `W` be the `[out_features, in_features]` weight, `X` calibration rows, and
`H = 2 X^T X` the captured Hessian. Each output row uses an asymmetric affine
grid `w ~= scale * (code - zero)` with `code` in `0 .. 2**bits - 1`, one scale
and zero point per row, and no grouping. Supported widths are 3 and 4 bits.

1. **Trial fit** - every column is fit on a truncated-range grid search using
   `selection_steps` candidate steps and storage-rounded scales.
2. **Weak selection** - column scores are `H[j,j] * sum_i (W[i,j] - V[i,j])**2`.
   Equal scores keep original column order. The selected indices are sorted
   before storage.
3. **Ordinary fit** - ordinary columns keep original order and precede the
   weak columns in the working matrix. Dead columns are neutralized with the
   same rule as GPTQ. A final row grid is fit on ordinary columns only using
   `search_steps`.
4. **Feedback** - GPTQ-style updates run over ordinary columns in blocks of
   128. Every update also reaches the weak tail, so weak columns retain the
   compensation accumulated from all ordinary columns.
5. **Payload** - weak slots are written as the row zero point so the low-bit
   matrix decodes them to zero. The compensated weak values are stored
   separately, cast to the model storage dtype.

The solver uses deterministic top-k selection for weak columns and a
strict-improvement tie rule in the grid search. Scale storage is part of every
grid candidate, so solver and reloaded values use the same rounded scale. An
all-zero row uses the canonical `scale=1`, `zero=0`, `code=0` grid. Candidate
scales are clamped to a positive finite value in the storage dtype before the
codes are computed.

## Checkpoint layout

The persisted layout is `owq-v1`, not compatible with the reference project's
pickle checkpoint:

* `owq_qweight`: `int32` words, shape `[out_features, ceil(in_features / 32) * bits]`.
  Each 32-column group occupies exactly `bits` words, little-endian and
  continuous within the group; unused tail bits are zero.
* `owq_scales`: model storage dtype (`float16`, `bfloat16`, or `float32`), shape
  `[out_features]`, strictly positive.
* `owq_zeros`: `uint8`, shape `[ceil(out_features / 2)]`; two four-bit zero
  points per byte, even rows in the low nibble and odd rows in the high nibble.
* `owq_weak_weight`: model storage dtype, shape `[out_features, weak_columns]`,
  in ascending original input-column order.
* `owq_weak_indices`: `int32`, shape `[weak_columns]`, strictly ascending.
* `bias`: optional canonical linear bias, preserved at its source dtype.

With `K = in_features`, `N = out_features`, `S = storage bytes` (2 or 4), and
`k` weak columns, one projection stores

```text
N * ceil(K / 32) * bits * 4
+ N * S
+ ceil(N / 2)
+ k * N * S
+ k * 4
+ bias_bytes
```

bytes. The payload BPW is `8 * payload_bytes / (K * N)`. For `K = N = 4096`,
`bits = 3`, `k = 4`, and `S = 2`, the payload is 6,334,480 bytes (3.020515 BPW)
without bias and 6,342,672 bytes (3.024422 BPW) with an FP16 bias. This is the
latency-favored layout that keeps the full low-bit matrix; the paper's
storage-favored budget removes weak slots instead. Target-budget selection uses
the paper's nominal formula `bits + (storage_bits - bits) * k / K` to choose
`k`; the actual stored payload is always reported separately.

The safetensors header records `quant_method=owq`, `checkpoint_format=owq`,
`layout_version=owq-v1`, `owq_bits`, and the configured weak-column setting.
Per-layer weak-column overrides are recorded in the quantization config.

## Kernel contract

| Field | Portable Torch backend |
| --- | --- |
| Operation | Decode row-tile `scale * (code - zero)` codes, multiply by the input, add the weak-column high-precision matmul, add canonical bias once, and cast to input dtype. |
| Regimes | All batch sizes use one row-tiled path; there is no specialized decode or prefill split. |
| Dispatch | `METHOD.OWQ`, `FORMAT.OWQ`, `BACKEND.OWQ_TORCH`; CPU, NVIDIA CUDA, and AMD ROCm. AUTO selects this kernel. |
| Layout | `owq-v1` tensors described above; arbitrary positive input and output widths. |
| Numerics | FP32 decoded low-bit weight, FP32 weak contribution, FP32 bias addition and one output cast. Wide epilogue disables ambient autocast. Torch reduction order may vary by shape. |
| Resources | Decoded tiles are bounded to at most 1,048,576 FP32 values, with at least one output row. Tiles are staged directly into the output; no dense decoded weight survives forward. |
| Runtime | Eager Torch only; graph capture and training are unsupported. Device movement and offload follow the weight-only module path. |

## Configuration

Use `OWQConfig` with `bits` in `{3, 4}`, `group_size=-1`, `sym=False`,
`desc_act=False`, and exactly one of `weak_columns` or `target_bpw`. When both
are omitted the default is `weak_columns=4`. `selection_steps` (default 40) and
`search_steps` (default 100) control the two grid searches. Per-layer `dynamic`
overrides may change `bits`, `weak_columns`, or `target_bpw` (not both weak
controls in one rule). `layout_version` is fixed at `owq-v1`.

If a layer falls back to RTN because calibration is unavailable or below the
fallback threshold, the requested weak-column count is still retained by
selecting the columns with the largest weight energy. This is a fallback
heuristic, not the Hessian-based OWQ selection.

This is a post-training weight-only method. Weight-only fine-tuning (WCT) is
not implemented. The checkpoint is not readable by plain Transformers, vLLM,
or SGLang; load it with `GPTQModel.load`. Dense export is not provided.

## Reference

OWQ: *Outlier-Aware Weight Quantization for Efficient Fine-Tuning and Inference
of Large Language Models*, [arXiv:2306.02272v4](https://arxiv.org/abs/2306.02272v4).
The implementation was written from the published method and independently
checked behavior; no reference source code or checkpoint layout was copied.
