# SqueezeLLM

SqueezeLLM is a calibrated weight-only quantizer that stores one non-uniform
scalar codebook per output row and keeps sparse residuals for sensitive and
magnitude outliers. It follows the published research clean-room; the
implementation is in `gptqmodel/quantization/squeezellm.py`,
`gptqmodel/quantization/squeezellm_codec.py`,
`gptqmodel/quantization/squeezellm_grad.py`,
`gptqmodel/looper/squeezellm_processor.py`, and
`gptqmodel/nn_modules/qlinear/squeezellm.py`.

## Quantization and load flow

| Stage | Existing quantizer paths | SqueezeLLM path |
| --- | --- | --- |
| Calibration | The run plan selects the processor for the configured method. | Before the module loop, per-sample squared weight gradients are collected in FP32 for every quantizable projection and averaged over samples. |
| Quantize | The solver consumes calibration statistics. | `SqueezeLLM` removes Fisher-sensitive positions and magnitude outliers, fits a Fisher-weighted k-means codebook per output row, and stores sparse FP32 residuals relative to the nearest-to-zero center. |
| Save and load | Each kernel declares its checkpoint tensors. | `SqueezeLLMLinear` validates and stores the `squeezellm-v1` payload. `GPTQModel.load` resolves it through the method/format registry. |
| Inference | The selected kernel owns decode and the linear epilogue. | `SqueezeLLMLinear` decodes bounded output-row tiles in FP32, applies sparse residuals, runs the reduction in FP32, adds the canonical bias once, and casts to the activation dtype. |

```mermaid
flowchart TD
    A["GPTQModel.quantize"] --> B["Collect per-sample squared gradients"]
    B --> C["SqueezeLLMProcessor"]
    C --> D["Select sensitive and magnitude outliers"]
    D --> E["Fisher-weighted k-means per output row"]
    E --> F["Pack 3/4-bit codes and CSR FP32 residuals"]
    F --> G["SqueezeLLMLinear.pack"]
    G --> H["GPTQModel.save"]
    H --> I["GPTQModel.load"]
    I --> J["SqueezeLLMLinear.forward"]
```

## Method

The objective is the diagonal-Fisher-weighted reconstruction error
`sum_{o,j} F[o,j] * (W[o,j] - Q(W[o,j]))^2`, where `Q` maps each weight to one
of `2**bits` scalar centers in its output row. Each calibration sample
contributes the squared per-weight gradient of a shifted causal-LM
cross-entropy loss; samples are averaged, not squared after averaging.
Natural zero weights participate when their Fisher value is positive.

Sensitive positions are the top `sensitivity_percent` fraction by Fisher
value. Magnitude outliers are selected from the remaining positions either by
exact count (`outlier_mode="percent"`, the default, using `outlier_percent`) or
by a symmetric IQR threshold (`outlier_mode="iqr"`, using
`outlier_iqr_range`). Removed positions are excluded from the dense fit and
stored as FP32 residuals relative to the row center nearest zero.

K-means uses deterministic equal-count quantile midpoints from the sorted
retained weights as initialization. Assignments break ties toward the smallest
code index; empty clusters keep their previous center; iteration stops when
labels no longer change or after `max_iters` rounds. If a row's retained Fisher
values are all zero, uniform weights over retained positions are used.

## Checkpoint layout

The persisted layout is `squeezellm-v1`:

* `squeezellm_qweight`: `int32`, shape `[packed_words, out_features]`, where
  `packed_words = bits * ceil(in_features / 32) / 32`. Codes are low-bit first
  across 32-code blocks; 3-bit codes may cross word boundaries. Inputs shorter
  than a multiple of 32 are padded with zero codes.
* `squeezellm_codebook`: `float32`, shape `[out_features, 2**bits]`, sorted by
  center value.
* `squeezellm_rows`: `int32`, shape `[out_features + 1]`, CSR row offsets.
* `squeezellm_cols`: `int32`, shape `[nnz]`, strictly increasing input columns
  within each row.
* `squeezellm_vals`: `float32`, shape `[nnz]`, sparse residuals.
* `bias`: `float32`, shape `[out_features]` when the source linear has a bias.

For `K = in_features`, `N = out_features`, and `b` bits, the physical payload
is `4 * N * (b * ceil(K / 32) / 32) + 4 * N * 2**b + 4 * (N + 1) + 8 * nnz`
bytes, plus `4 * N` bytes when bias is present. Stored BPW is
`8 * payload_bytes / (K * N)` and includes padded code positions and CSR
metadata. The [paper](https://arxiv.org/abs/2306.07629v4) stores FP16 codebook
and residual values; GPT-QModel stores both in FP32 by default and records its
own layout identifier. Published reference checkpoints require their own
loader.

The module retains only the packed payload, codebook, CSR arrays, and canonical
bias. During inference, bounded output-row tiles are decoded in FP32, the
reduction and bias addition happen in the wide accumulator, and the result is
cast to the input dtype. Input gradients recompute decoded tiles during
backward. Graph capture and training the quantized weights are unsupported.

## Configuration

Use `SqueezeLLMConfig` with `bits` in `{3, 4}`, `group_size=-1`, `desc_act=False`,
and `sym=False`. `sensitivity_percent` defaults to `0.05` and `outlier_percent`
to `0.4`; `outlier_mode="iqr"` uses `outlier_iqr_range` (default `1.5`)
instead. `max_iters` defaults to `50`. Per-layer `dynamic` overrides may only
change `bits`, and `layout_version` is fixed at `squeezellm-v1`.


The portable Torch kernel is the only backend in this release; there is no
fused CUDA or ROCm kernel. Calibration requires a causal LM with materialized
weights and at least two tokens per sequence; CPU-offload dispatch hooks are
unsupported. The checkpoint format is not compatible with Transformers or
vLLM runtime loaders; load it with `GPTQModel.load`. Dense export is not
provided.

## Evaluation snapshot

Measured with `scripts/benchmark_quantization_quality_gate.py` on
`Qwen/Qwen2.5-0.5B-Instruct` with 8,192 WikiText-2 train tokens for
calibration and 16,384 WikiText-2 test tokens evaluated with 512-token
windows, stride 256, 16 batches and 64 KLD positions. ARC-Easy uses 200
questions with the script's fixed prompt and normalization. Stored BPW covers
the 168 quantized projections, including codebooks, CSR metadata, residuals,
and projection biases; it excludes embeddings and norms.

| Configuration | Stored BPW | PPL | KLD | RMSE | Top-1 | Greedy matches | ARC-Easy acc / acc_norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | — | 17.045 | 0.000 | 0.000 | 1.000 | 3/3 | 56.5% / 53.0% |
| GPTQ 4-bit, group 128 | 4.16 | 19.016 | 0.156 | 0.760 | 0.802 | 2/3 | 57.5% / 53.5% |
| SqueezeLLM 4-bit, percent outliers | 4.75 | 19.014 | 0.124 | 0.683 | 0.805 | 3/3 | 59.0% / 55.0% |
| SqueezeLLM 4-bit, IQR outliers | 5.84 | 17.976 | 0.072 | 0.539 | 0.863 | 3/3 | 61.0% / 56.0% |
| SqueezeLLM 4-bit, no outliers | 4.46 | 31.171 | 0.559 | 1.377 | 0.614 | 2/3 | — |
| SqueezeLLM 3-bit, percent outliers | 3.53 | 25.552 | 0.420 | 1.364 | 0.669 | 1/3 | — |
| SqueezeLLM 3-bit, no outliers | 3.25 | 104.375 | 1.761 | 2.162 | 0.390 | 1/3 | — |

The default percent mode retains 0.45% of positions as sparse residuals;
the IQR mode retains 2.15% on this model and therefore uses more stored bits.
The no-outlier rows show that removing sparse residuals from the same codebook
fit degrades 4-bit and 3-bit quality sharply. This is a single-model snapshot
with a small calibration slice, not a general quality guarantee.

## Kernel contract

| Kernel contract | Portable Torch backend |
| --- | --- |
| Operation | Decode codebook codes, add sparse residuals, multiply, and add the canonical bias once. |
| Dispatch | `METHOD.SQUEEZELLM` and `FORMAT.SQUEEZELLM` select `BACKEND.SQUEEZELLM_TORCH` with AUTO or explicit backend selection. CPU, CUDA and ROCm are supported. |
| Shapes | Input and output widths are arbitrary; input width is padded to a 32-code boundary for storage only. |
| Layout | Low-bit-first int32 words, FP32 per-row codebooks, FP32 CSR residuals, optional FP32 bias. `pack` and load validate codes, shapes, offsets, ordering, and finiteness. |
| Numerics | FP32 decoded weights, reduction, and bias addition across FP16, BF16 and FP32 activations. The FP32 epilogue disables ambient autocast. The result uses the input dtype. |
| Resources | Decoded weight tiles target at most 1,048,576 FP32 values, with a minimum of one output row. Forward owns one FP32 activation buffer and one FP32 output buffer; the module retains no decoded weight. |
| Runtime | Eager Torch operations use the current stream. Input gradients recompute decoded tiles during backward. Device movement and offload follow the weight-only module path. |
