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

SINQ is a calibration-free weight-only method. It first reduces the
row/column standard-deviation imbalance of each weight tile with a
Sinkhorn-Knopp-style scaling walk, then fits the ordinary uniform affine
integer grid on the normalized tile. The input-side column scale is kept as a
separate checkpoint tensor that scales the decoded weight during inference.

This implementation is clean-room from the published algorithm. The reference
repository was read only to compare behavior; no reference code was copied.

## What ships

- `SINQConfig` and `METHOD.SINQ` / `FORMAT.SINQ`.
- A calibration-free quantizer at `gptqmodel/quantization/sinq.py`.
- `SinqLinear`, a portable Torch kernel at
  `gptqmodel/nn_modules/qlinear/sinq.py`.
- A native checkpoint with GPTQ-shaped `qweight`, `qzeros`, `scales`, and
  `g_idx`, plus one `sinq_scale` tensor per input channel.
- Published `quant_method: "gptqmodel_sinq"` and a save-time warning because
  Transformers 5.23 owns the plain `sinq` name with a different layout.

## Precision expectations

4-bit is the recommended default. 3-bit remains behind calibrated GPTQ, and
2-bit is experimental: at `group_size=128` the measured WikiText-2
perplexity is in the hundreds of thousands on the test models, so it is not a
usable publication width. `SINQConfig(bits=2)` emits an explicit warning when
the config is constructed. Validate any low-bit result on the target model
before publishing it.

## Algorithm

### 1. One-dimensional tiles

The first version uses one-dimensional tiling along the input axis. A tile is
one quantization group (`group_size` input channels). A trailing partial group
is fitted as its own tile. The Sinkhorn chunk size is an implementation detail;
it bounds temporary memory and does not change the per-tile result.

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

The stored output-row scale is folded into `scales`; the input-column scale is
stored separately as `sinq_scale`. Inference uses the reconstructed weight
in the linear reduction.

```text
W_effective = (qweight - qzeros) * scales * sinq_scale
```

The first version supports uniform affine grids only. The normalized tile is
fitted with the shared affine grid bounds and replayed in the source dtype.

### 3. Kurtosis gate

The published algorithm falls back to plain affine RTN when the global
standard (non-Fisher) kurtosis is above `kurtosis_threshold` (default `5.0`).
The gate computes the moments after dividing by the largest weight magnitude
so uniform rescaling leaves the decision unchanged. Set
`kurtosis_threshold=None` to always run the Sinkhorn walk.

## Checkpoint layout

| Tensor | Shape | Purpose |
| --- | --- | --- |
| `qweight` | GPTQ packed `[ceil(in_features * bits / 32), out_features]` | Integer codes |
| `qzeros` | `[num_groups, ceil(out_features * bits / 32)]` | Packed logical zero points |
| `scales` | `[num_groups, out_features]` | Affine step including the output-row scale |
| `g_idx` | `[in_features]` | Input-channel group index |
| `sinq_scale` | `[in_features]` | FP32 input-column scale |

`sinq_scale` is required. Loading preserves its stored dtype, including FP16
and BF16 tensors from earlier checkpoints. `SinqLinear.forward` uses the shared
GPTQ decode and folds the column scale into the temporary FP32 weight. It adds
bias in the wide reduction and rounds the output to the input dtype.
`SinqLinear.effective_weight` returns the same reconstruction for in-memory
dequantization. `gptqmodel.utils.model_dequant.dequantize_model` also reconstructs
SINQ checkpoints from files, including when the column scale lives in another
shard.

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
    D --> E{"kurtosis within threshold?"}
    E -- yes --> F["Sinkhorn row/column normalization"]
    E -- no --> G["identity normalization"]
    F --> H["affine RTN grid per tile"]
    G --> H
    H --> I["scales, zeros, g_idx, sinq_scale"]
    I --> J["SinqLinear.pack"]
    J --> K["qweight, qzeros, scales, g_idx, sinq_scale"]
    K --> L["SinqLinear.effective_weight"]
    L --> M["FP32 GPTQ decode × sinq_scale"]
    M --> N["Wide reduction and bias"]
    N --> O["Round output to input dtype"]
    K --> X["dequantize_model: SINQ format"]
    X --> Y{"All packed fields present?"}
    Y -- yes --> Z["(Codes − logical zeros) × affine and column scales"]
    Y -- no --> F1["Reject incomplete checkpoint"]
    style F1 fill:#f8d7da,stroke:#b02a37
```

### Before and after

| Area | Before | After |
| --- | --- | --- |
| Method selection | No SINQ config or kernel | `METHOD.SINQ`, `FORMAT.SINQ`, `SINQConfig` |
| Quantizer | RTN per-group affine only | Sinkhorn-normalized affine fit with exact RTN fallback |
| Checkpoint | GPTQ tensors only | GPTQ tensors plus required `sinq_scale` |
| Runtime | Raw GPTQ decode | FP32 decode with column scaling, wide GEMM and bias |
| HF name | No SINQ layout | `gptqmodel_sinq` alias; plain `sinq` remains owned by Transformers |
| Dequantization | Raw `dequantize_weight` | In-memory reconstruction and file export include the column scale |

## Example

```python
from gptqmodel import GPTQModel, SINQConfig

quantize_config = SINQConfig(
    bits=4,
    group_size=64,
    sinkhorn_iters=16,
    kurtosis_threshold=5.0,
)

model = GPTQModel.load("Qwen/Qwen3-0.6B", quantize_config)
model.quantize()
model.save_quantized("Qwen3-0.6B-sinq")
```

## Support

| Property | Value |
| --- | --- |
| Bits | `2` (experimental), `3`, `4`, `8` |
| Group sizes | `-1`, `8`, `16`, `32`, `64`, `128`, `256`, `512`, `1024` |
| Dtypes | BF16, FP16 |
| Devices | CPU, NVIDIA CUDA, AMD ROCm |
| Backend | `BACKEND.GPTQ_TORCH` |
| Symmetric | No (`sym=False`) |
| Activation ordering | No (`desc_act=False`) |

Three-bit packing requires both matrix axes to be divisible by 32. The
2/4/8-bit packers handle a partial final input word through the original
packer when a shape is not 32-aligned.

## Measured impact

WikiText-2 perplexity, weight-only, `group_size=128`. GPTQ sees 128
calibration windows of 512 tokens. Each score uses the same 32,768 input
tokens (16 windows of 2,048), with 32,752 next-token targets. Every quantized
checkpoint is reloaded before scoring. RTN uses the asymmetric affine grid SINQ also uses, so the RTN/SINQ
pair differs only in the Sinkhorn normalization; GPTQ is the calibrated,
symmetric reference.

### Qwen2.5-0.5B-Instruct

| Bits | FP16 | RTN (asym) | GPTQ (sym, calibrated) | SINQ | SINQ vs RTN |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 13.918 | 16.623 | 15.176 | 15.996 | -3.8% |
| 3 | 13.918 | 60.677 | 23.292 | 45.435 | -25.1% |
| 2 | 13.918 | 629,552 | 6,403 | 249,220 | -60.4% |

### SmolLM2-135M

| Bits | FP16 | RTN (asym) | GPTQ (sym, calibrated) | SINQ | SINQ vs RTN |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 14.540 | 19.600 | 17.511 | 18.154 | -7.4% |
| 3 | 14.540 | 118.933 | 37.384 | 69.180 | -41.8% |
| 2 | 14.540 | 6,819,889 | 66,353 | 1,088,203 | -84.0% |

SINQ beats RTN at every width and the gap grows as the grid gets coarser:
-3.8% / -25.1% / -60.4% on Qwen2.5-0.5B-Instruct and -7.4% / -41.8% /
-84.0% on SmolLM2-135M for 4/3/2 bits. Calibrated GPTQ stays ahead at 4 and
3 bits, which is expected because SINQ never sees activations. Two-bit SINQ
is experimental and not a usable publication configuration at group 128; the
row is listed only to show the low-bit trend.

Quantization is calibration-free. In the same runs, SINQ took 7.7/9.1/8.7 s
on Qwen2.5-0.5B-Instruct at 4/3/2 bits, versus 18.9/23.5/23.2 s for GPTQ;
the script also records peak memory in `results.json`.

Reproduce with:

```bash
python scripts/benchmark_sinq_ppl.py \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --configs dense,rtn,gptq,sinq \
    --bits 4 --group-size 128
```

## Limitations

- Two-bit is experimental. Use 4-bit for published checkpoints unless the
  target model has been validated separately at 2 bits.
- Only calibration-free SINQ is implemented. A-SINQ, NF4/NF3 codebooks, and
  two-dimensional tiling are deferred.
- The native checkpoint is not the official Transformers SINQ `W_q` / `meta`
  format.
- No vLLM, SGLang, LoRA training, or adapter support is claimed.
- The kernel uses the portable Torch GPTQ decode; it does not add a fused SINQ
  GEMM.

## Validation

The CPU suite covers the scalar Sinkhorn oracle, the affine oracle, degenerate
tiles, boundary values, the kurtosis fallback, all advertised bit widths,
group sizes, non-32-aligned 2/4/8-bit packing, checkpoint round trips, and the
HF alias warning. Device tests cover FP16 and BF16 quantization, packing,
forward parity against `effective_weight`, the dtype contract, and kernel
selection on NVIDIA CUDA and AMD ROCm. `scripts/benchmark_sinq_ppl.py`
reproduces the WikiText-2 table above: it quantizes, saves, reloads, and
scores dense/RTN/GPTQ/SINQ on the same calibration and evaluation windows.

## References

- [SINQ paper](https://arxiv.org/abs/2509.22944): Lorenz K. Muller, Philippe
  Bich, Jiawei Zhuang, Ahmet Celik, Luca Benfenati, and Lukas Cavigelli.
- [Reference implementation](https://github.com/huawei-csl/SINQ) (behavioral
  reference only; no code copied).
- [Transformers SINQ documentation](https://huggingface.co/docs/transformers/main/quantization/sinq).
