# SealKV encoder quality and configuration

Qubitium contributed **QK-Balanced Rate** and the **two-direction fit** (Value-Contrast Rate-2). The table reports median reductions in attention-output normalized mean squared error (NMSE) against **stock K2V2** on the same fixed activations. These measurements cover individual attention layers. End-to-end generation quality remains unmeasured.

| Checkpoint | Encoder and layer | KV context | Output error reduction vs stock K2V2 |
|---|---|---|---|
| Qwen3-0.6B | QK-Balanced Rate-2, layer 0 | 32K / 64K / 128K | 85.8% / 81.0% / 88.4%. All eight KV heads improved at each length. |
| Qwen3.6-35B-A3B | Two-direction fit, layers 3 and 7 | 768 / 32K / 64K / 128K | 13.1% / 14.3% / 18.1% / 14.3%. Output error fell in 31/40 short and 12/12 long comparisons. |
| Qwen4-35B-A3B | QK-Balanced Rate-2 probe, layers 3 and 7 | 768 | 6.3% at layer 3 and 3.0% at layer 7. At each layer, 7/12 document/head pairs improved. |
| Qwen4-35B-A3B | Two-direction fit, layers 3 and 7 | 768 | 22.8% at layer 3 and 20.7% at layer 7. At each layer, 10/12 document/head pairs improved. |

The Qwen3 long-context results use nested prefixes of one stream per checkpoint. The Qwen4 probe used six documents and both KV heads. Its worst pair at layer 7 had 37.1% higher output error than stock. It tested checkpoint-derived balancing with a 256-wide head in a research harness. The shipped QK-balanced generation preset targets MLX Qwen3 with 128-wide heads. The Qwen4 two-direction fit used a directly constructed MLX cache on captured activations. Qwen4 long-context and generation quality remain unmeasured.

[Qwen3 balancing data](../research/sealkv_rope_pairs_expanded.csv) · [Qwen3.6 two-direction fit data](../research/sealkv_value_contrast_metal_quality.csv) · [Qwen4 balancing data](../research/sealkv_qwen4_balancing.csv)

## Validating module selection on checkpoints

- **Qwen3-0.6B** (checkpoint `c1899de`). A full 28-layer MLX forward used a 768-token prefix and 16 teacher-forced continuation positions on each of three documents. With the same cache encoder, the explicit layer-0 rule reproduced the reference layer-0 attention transform exactly across all 48 next-token logit vectors. Against dense-cache logits, median paired KL was 96.4% lower than stock K2V2 (47/48 positions improved). These positions come from just three prefixes. [Per-position results](../research/sealkv_policy_q3.csv)
- **Qwen3.6-35B-A3B**. The two-direction rule selected full-attention layers 3 and 7. On a stream of repository documentation, median output NMSE fell 15.3%, 16.9%, and 14.3% versus stock K2V2 at 32K, 64K, and 128K. Both KV heads in both layers improved at each length. [Long-context pairs](../research/sealkv_policy_q36.csv)
- **Qwen4-35B-A3B** (checkpoint `849378c`). The probe ran the first eight checkpoint layers on six 768-token documents and scored the last 32 queries in both KV heads of layers 3 and 7. It resolved feature rules against the captured attention module paths. Balancing used a research implementation of the Qwen4 weight transform. The two-direction fit used the MLX encoder. Median output NMSE reductions versus stock K2V2 were 8.9% and 6.4% for balancing, and 22.8% and 20.7% for the fit, respectively. The worst layer-7 fit pair regressed 22.7%. Two input documents changed since the balancing-only screen above. [All four encoders on the same inputs](../research/sealkv_policy_q4.csv)

## Checkpoint-only balancing of RoPE pairs

QK balancing uses the checkpoint's query and key normalization weights to identify rotary pairs where key quantization error has more influence on attention. It rescales each key pair and applies the reciprocal scale to the corresponding query pair. The two factors cancel in the unquantized dot product. Quantization then operates on the rescaled keys. This needs no calibration prompts.

The Qwen3 measurements used a layer-0 balance rule and one codebook throughout. On Qwen3-0.6B, layer 0 improved on both stock K2V2 and plain shared rate-2 in all 128 head/window comparisons across eight documents. At layer 27 only 31/128 improved on the better of those baselines. The table above reports K2V2 results. The K3V3 and K4V4 presets use the same balancing rule.

## Value-Contrast Rate-2

Choose `SealKVConfig.value_contrast_rate2()` for the **two-direction fit**. An error in a key can shift attention between tokens. That shift matters more when the tokens carry different values. The encoder uses the actual values in each 16-token block to decide which key errors to correct.

1. Encode keys and values with the shared rate-2 table.
2. Subtract the block's mean value and find the two leading eigenvectors of its 16-by-16 token Gram matrix. These directions describe the strongest patterns of value variation across the tokens.
3. Hold the key codes fixed and solve for the 16 key scales together. The fit gives extra weight to key reconstruction errors along those two directions and penalizes large scale adjustments. Clamp the scales to zero or above and store them in the existing BF16 fields.

The fit uses the current block at sealing time and requires no training or calibration corpus. The decoder reads the shared rate-2 layout. On the MLX Qwen3.5-MoE model class used for Qwen3.6-35B-A3B, dynamic rules select full-attention layers for fitting. Recurrent layers retain their original caches. The measured configuration enabled the fit at layers 3 and 7. A directly constructed MLX cache with this preset fits every block it seals. [Cache implementation](../gptqmodel/utils/sealkv_mlx_cache.py)

## Shared tables in the runtime

Pass a `SealKVConfig` instance as `kv=`. Its six constructor fields are listed below. [Configuration source](../gptqmodel/utils/sealkv.py)

| Field | Default | Accepted values and effect |
|---|---|---|
| `bits` | `KVBitsConfig()` | Packed widths `key` and `value`, each independently 2, 3, or 4 (default 4). |
| `dynamic` | `None` | Ordered GPT-QModel module patterns overriding `balance` and/or `two_direction_fit`. A negative match disables both features for that module. |
| `seed` | `0` | Integer controlling the signed rotation. |
| `codebook` | `"cptc"` | One lookup table shared by keys and values. Choices are `"cptc"`, `"cptc-rate2"`, `"cptc-rate3"`, and `"1mad"`. |
| `balance` | `False` | Enables QK balancing on MLX Qwen3 with head dimension 128. Requires matching bit widths and the table for that rate. |
| `two_direction_fit` | `False` | Enables the MLX two-direction fit. Requires K2V2 and `"cptc-rate2"`. |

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
```

Credit Qubitium for SealKV QK-Balanced Rate and the two-direction fit, alongside the [original SealKV paper](https://arxiv.org/abs/2612.02036).

## Metal two-direction scale fit

Warm per-layer medians on an Apple M5 Ultra, batch size 1. Cache build measures prompt encoding. Decode measures 128 subsequent one-token cache updates and attention calls, including incremental seals.

| KV context | Cache build, native → fit (ms) | 128 decode steps, native → fit (ms) |
|---|---:|---:|
| 32K | 15.78 → 17.25 | 47.59 → 47.57 |
| 64K | 31.31 → 34.66 | 72.68 → 73.53 |
| 128K | 62.57 → 69.31 | 119.40 → 121.36 |

The fit added about 10–11% to cache construction. Decode totals ranged from roughly even to 1.6% higher. These timings apply to the two-direction fit on one layer. [Benchmark setup and results](https://github.com/ModelCloud/GPTQModel/pull/9416)
