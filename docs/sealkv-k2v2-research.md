# SealKV encoder quality and configuration

Qubitium contributed **QK-Balanced Rate** and the **two-direction fit** (Value-Contrast Rate-2). The table reports median reductions in attention-output normalized mean squared error (NMSE) against **stock K2V2** on the same fixed activations. These measurements cover individual attention layers. End-to-end generation quality remains unmeasured.

| Checkpoint | Encoder and layer | KV context | Output error reduction vs stock K2V2 |
|---|---|---|---|
| Qwen3-0.6B | QK-Balanced Rate-2, layer 0 | 32K / 64K / 128K | 85.8% / 81.0% / 88.4%. All eight KV heads improved at each length. |
| Qwen3.6-35B-A3B | Two-direction fit, layers 3 and 7 | 768 / 32K / 64K / 128K | 13.1% / 14.3% / 18.1% / 14.3%. Output error fell in 31/40 short and 12/12 long comparisons. |
| Qwen4-35B-A3B | QK-Balanced Rate-2 probe, layers 3 and 7 | 768 | 8.9% at layer 3 and 6.4% at layer 7. At each layer, 7/12 document/head pairs improved. |
| Qwen4-35B-A3B | Two-direction fit, layers 3 and 7 | 768 | 22.8% at layer 3 and 20.7% at layer 7. At each layer, 10/12 document/head pairs improved. |
| Qwen4-35B-A3B | Two-direction fit, layers 3 and 7, documentation stream | 32K / 64K / 128K | Layer 3 improved 20.0% / 10.7% / 13.7%. Layer 7 improved 18.7% / 15.7% / 8.6%. |
| Qwen4-35B-A3B | Two-direction fit, layers 3 and 7, source-code stream | 32K | 18.5% at layer 3 and 9.7% at layer 7. |

The Qwen3 long-context results use nested prefixes of one stream per checkpoint. The two 768-token Qwen4 comparisons use the same six documents. Qwen4 balancing used a research transform for 256-wide heads. The longer Qwen4 sweeps use the MLX cache on captured activations from two continuous streams. All 36 head/layer/context comparisons improved with the fit.

[Qwen3 balancing data](../research/sealkv_rope_pairs_expanded.csv) · [Qwen3.6 two-direction fit data](../research/sealkv_value_contrast_metal_quality.csv) · [Qwen4 short-context pairs](../research/sealkv_policy_q4.csv)

## Validating module selection on checkpoints

- **Qwen3-0.6B** (checkpoint `c1899de`). A full 28-layer MLX forward used a 768-token prefix and 16 teacher-forced continuation positions on each of three documents. With the same cache encoder, the explicit layer-0 rule reproduced the reference layer-0 attention transform exactly across all 48 next-token logit vectors. Against dense-cache logits, median paired KL was 96.4% lower than stock K2V2 (47/48 positions improved). These positions come from just three prefixes. [Per-position results](../research/sealkv_policy_q3.csv)
- **Qwen3.6-35B-A3B**. The two-direction rule selected full-attention layers 3 and 7. On a stream of repository documentation, median output NMSE fell 15.3%, 16.9%, and 14.3% versus stock K2V2 at 32K, 64K, and 128K. Both KV heads in both layers improved at each length. [Long-context pairs](../research/sealkv_policy_q36.csv)
- **Qwen4-35B-A3B** (checkpoint `849378c`). The probe ran the first eight checkpoint layers on six 768-token documents and scored the last 32 queries in both KV heads of layers 3 and 7. It resolved feature rules against the captured attention module paths. Balancing used a research implementation of the Qwen4 weight transform. The two-direction fit used the MLX encoder. Median output NMSE reductions versus stock K2V2 were 8.9% and 6.4% for balancing, and 22.8% and 20.7% for the fit, respectively. The worst layer-7 fit pair regressed 22.7%. [All four encoders on the same inputs](../research/sealkv_policy_q4.csv)

## Qwen4 two-direction fit at long context

The BF16 Qwen4-35B-A3B checkpoint (`849378c`) processed continuous documentation and source-code streams through its first eight layers in 2,048-token chunks. Layers 3 and 7 are the two full-attention layers in that prefix. The forward retained recurrent state and indexed attention history. MLX handled the expert and attention matrix operations. Each stream's contexts are nested prefixes of that stream.

For each checkpoint prefix, the replay scored the final 32 queries in both KV heads of each layer. Stock K2V2, shared rate-2, and the two-direction fit used the same captured activations and indexed token-selection mask. The table reports the median paired reduction in attention-output NMSE versus stock K2V2.

| Stream | KV context | Layer 3 reduction | Layer 7 reduction | Head/layer pairs improved |
|---|---:|---:|---:|---:|
| Documentation | 4K | 11.9% | 16.3% | 4/4 |
| Documentation | 8K | 5.0% | 11.4% | 4/4 |
| Documentation | 16K | 18.1% | 10.7% | 4/4 |
| Documentation | 32K | 20.0% | 18.7% | 4/4 |
| Documentation | 64K | 10.7% | 15.7% | 4/4 |
| Documentation | 128K | 13.7% | 8.6% | 4/4 |
| Source code | 8K | 17.1% | 28.8% | 4/4 |
| Source code | 16K | 18.9% | 18.6% | 4/4 |
| Source code | 32K | 18.5% | 9.7% | 4/4 |

All 36 head/layer/context pairs improved across the two streams. These measurements cover two full-attention layers on fixed activations. Full-model generation quality remains unmeasured.

[Documentation stream CSV](../research/sealkv_qwen4_long_docs.csv) · [Source-code stream CSV](../research/sealkv_qwen4_long_code.csv)

## Checkpoint-only balancing of RoPE pairs

QK balancing uses the checkpoint's query and key normalization weights to identify rotary pairs where key quantization error has more influence on attention. It rescales each key pair and applies the reciprocal scale to the corresponding query pair. The two factors cancel in the unquantized dot product. Quantization then operates on the rescaled keys. This needs no calibration prompts.

The Qwen3 measurements used a layer-0 balance rule and one codebook throughout. On Qwen3-0.6B, layer 0 improved on both stock K2V2 and plain shared rate-2 in all 128 head/window comparisons across eight documents. At layer 27 only 31/128 improved on the better of those baselines. The table above reports K2V2 results. The K3V3 and K4V4 presets use the same balancing rule.

## Value-Contrast Rate-2

Choose `SealKVConfig.value_contrast_rate2()` for the **two-direction fit**. An error in a key can shift attention between tokens. That shift matters more when the tokens carry different values. The encoder uses the actual values in each 16-token block to decide which key errors to correct.

1. Encode keys and values with the shared rate-2 table.
2. Subtract the block's mean value and find the two leading eigenvectors of its 16-by-16 token Gram matrix. These directions describe the strongest patterns of value variation across the tokens.
3. Hold the key codes fixed and solve for the 16 key scales together. The fit gives extra weight to key reconstruction errors along those two directions and penalizes large scale adjustments. Clamp the scales to zero or above and store them in the existing BF16 fields.

The fit uses the current block at sealing time and requires no training or calibration corpus. The decoder reads the shared rate-2 layout. On the MLX Qwen3.5-MoE model class used for Qwen3.6-35B-A3B, dynamic rules select full-attention layers for fitting. Recurrent layers retain their original caches. The measured configuration enabled the fit at layers 3 and 7. A directly constructed MLX cache with this preset fits every block it seals. [Cache implementation](../gptqmodel/utils/sealkv_mlx_cache.py)

### Value-scale presets

```python
per_token = SealKVConfig.value_contrast_rate2(value_scales="per-token")
four_token = SealKVConfig.value_contrast_rate2(value_scales="four-token")
```

Both presets double the penalty on key error along the two selected directions from 4 to 8. `per-token` uses one-quarter of the default key damping and fits each value scale independently by least squares. `four-token` uses the default key damping and fits four value scales together, minimizing the sum of the individual reconstruction errors plus the squared error of the four-token value sum. This group size matches Qwen4's indexed attention. Both variants clamp the fitted scales to nonnegative values and store one BF16 scale per token.

```mermaid
flowchart LR
    A[Seal 16 tokens with shared rate-2 CPTC] --> B[Fit the 16 key scales]
    B --> C{Value-scale preset}
    C -->|Default| D[Use original value scales]
    C -->|Per token| E[Fit each value scale independently]
    C -->|Four tokens| F[Fit each group of four value scales jointly]
    D --> G[Write packed K2V2 record]
    E --> G
    F --> G
```

The following paired medians cover 60 head/layer/context comparisons on Qwen4-35B-A3B layers 3 and 7, with documentation and source-code streams through 128K and a prose stream through 32K. Each value-scale preset improved all 60 comparisons over the key-only fit. The replay uses fixed checkpoint activations and the native indexed mask. It exercises the MLX cache encoder directly. [Paired Qwen4 measurements](../research/sealkv_qwen4_value_scales.csv)

| K2V2 encoder | Lower output NMSE vs stock K2V2 | Lower output NMSE vs key-only fit |
|---|---:|---:|
| Key-only two-direction fit | 15.1% | — |
| Two-direction fit with per-token value scales | 23.3% | 9.0% |
| Two-direction fit with four-token value scales | 23.2% | 9.2% |

On an M5 Ultra, the synthetic MLX benchmark with Qwen4's head geometry measured 32K–128K cache builds within 0.5% of the key-only fit using paired medians. Across 128 subsequent dense attention steps with incremental seals, neither variant increased the paired median time at these lengths. [Timing script](../scripts/benchmark_sealkv_value_contrast.py)

### CUDA value scales

The CUDA cache accepts the same `per-token` preset through
`SealKVConfig.value_contrast_rate2(value_scales="per-token")`. Its Triton
encoder seals the block as usual, then replaces the variance-derived value
scale with the least-squares scale
`s = scale * (n . c) / (c . c)`, where `r = scale * n` is the centered value
residual and `c = book[code]` is the decoded codebook row. Keys keep the stock
rate-2 encode, so the key-side two-direction fit and the `four-token` variant
stay MLX-only.

On a GB10 at K2V2, sealing 512 sixteen-token value blocks with the fit lowered
the value reconstruction NMSE from 0.074670 to 0.073999 (-0.9%) and cost 6.5%
more wall time for that batch. The packed payload, packed means and steps are
bitwise identical to the default encoder; only the BF16 `v_scale` values
change. In a decode loop the extra kernel is one launch per 16-token seal,
about 1 microsecond per step.

## Shared tables in the runtime

Pass a `SealKVConfig` instance as `kv=`. Its six constructor fields are listed below. [Configuration source](../gptqmodel/utils/sealkv.py)

| Field | Default | Accepted values and effect |
|---|---|---|
| `bits` | `KVBitsConfig()` | Packed widths `key` and `value`, each independently 2, 3, or 4 (default 4). |
| `dynamic` | `None` | Ordered GPT-QModel module patterns overriding `balance` and/or `two_direction_fit`. A negative match disables both features for that module. |
| `seed` | `0` | Integer controlling the signed rotation. |
| `codebook` | `"cptc"` | One lookup table shared by keys and values. Choices are `"cptc"`, `"cptc-rate2"`, `"cptc-rate3"`, and `"1mad"`. |
| `balance` | `False` | Enables QK balancing on MLX Qwen3 with head dimension 128. Requires matching bit widths and the table for that rate. |
| `two_direction_fit` | `False` | `True` selects the key-only MLX fit. `"per-token"` and `"four-token"` select the corresponding value-scale preset. Requires K2V2 and `"cptc-rate2"` when enabled. |

| Configuration | Key / value bits | Codebook | Enabled option |
|---|---|---|---|
| `SealKVConfig()` | 4 / 4 | `cptc` | Neither |
| `SealKVConfig(bits=KVBitsConfig(2, 2))` (stock K2V2 baseline) | 2 / 2 | `cptc` | Neither |
| `SealKVConfig(bits=KVBitsConfig(2, 2), codebook="cptc-rate2")` | 2 / 2 | `cptc-rate2` | Neither |
| `SealKVConfig(bits=KVBitsConfig(3, 2), codebook="cptc-rate3")` | 3 / 2 | `cptc-rate3` | Neither |
| `SealKVConfig.qk_balanced_rate2()` | 2 / 2 | `cptc-rate2` | `balance` |
| `SealKVConfig.qk_balanced_rate3()` | 3 / 3 | `cptc-rate3` | `balance` |
| `SealKVConfig.qk_balanced_rate4()` | 4 / 4 | `cptc` | `balance` |
| `SealKVConfig.value_contrast_rate2()` | 2 / 2 | `cptc-rate2` | `two_direction_fit` |

The four named presets enable their feature across eligible attention modules. Use explicit dynamic rules to reproduce the layer-specific quality measurements.

```python
from gptqmodel import GPTQModel, KVBitsConfig, SealKVConfig

# Qwen3-0.6B: balance only the measured layer.
kv = SealKVConfig(bits=KVBitsConfig(key=2, value=2), codebook="cptc-rate2",
                  dynamic={r"+:model\.layers\.0\.self_attn$": {"balance": True}})
model = GPTQModel.load(model_id, backend="mlx", kv=kv)

# Qwen3.6 hybrid: fit only the measured full-attention modules.
kv = SealKVConfig(bits=KVBitsConfig(2, 2), codebook="cptc-rate2", dynamic={
    r"+:language_model\.model\.layers\.(3|7)\.self_attn$": {"two_direction_fit": True},
})

# To select a value-scale preset on specific modules, use its name in the same rule.
kv = SealKVConfig(bits=KVBitsConfig(2, 2), codebook="cptc-rate2", dynamic={
    r"+:model\.layers\.3\.self_attn$": {"two_direction_fit": "four-token"},
})
```

Credit Qubitium for SealKV QK-Balanced Rate and the two-direction fit, alongside the [original SealKV paper](https://arxiv.org/abs/2612.02036).

## Metal two-direction scale fit

Warm per-layer medians on an Apple M5 Ultra, batch size 1. Cache build measures prompt encoding. Decode measures 128 subsequent one-token cache updates and attention calls, including incremental seals.

| KV context | Cache build, native → fit (ms) | 128 decode steps, native → fit (ms) |
|---|---:|---:|
| 32K | 15.78 → 17.25 | 47.59 → 47.57 |
| 64K | 31.31 → 34.66 | 72.68 → 73.53 |
| 128K | 62.57 → 69.31 | 119.40 → 121.36 |

The fit added about 10–11% to cache construction. Decode totals ranged from roughly even to 1.6% higher in this single-layer benchmark. Run-to-run variation can be hard to distinguish from a difference that small. Longer continuations spread the one-time prompt encoding cost over more tokens. Further kernel fusion could reduce the work for prompt encoding and incremental seals. [Benchmark setup and results](https://github.com/ModelCloud/GPTQModel/pull/9416)
