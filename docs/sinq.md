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
Sinkhorn-Knopp-style scaling walk, then fits either the ordinary uniform
affine integer grid or the non-uniform NF4/NF3 NormalFloat codebook on the
normalized tile. The input-side column scale is kept as a separate checkpoint
tensor that scales the decoded weight during inference.

This implementation is clean-room from the published algorithm. The reference
repository was read only to compare behavior; no reference code was copied.

## What ships

- `SINQConfig` and `METHOD.SINQ` / `FORMAT.SINQ`.
- `gate_scope="group"` (default) for per-tile rescue inside gated layers, or
  `"module"` for one kurtosis decision per layer.
- `SINQConfig(codebook="uniform" | "nf4" | "nf3")`; NF4 requires 4 bits and
  NF3 requires 3 bits.
- A calibration-free quantizer at `gptqmodel/quantization/sinq.py`.
- `SinqLinear`, a portable Torch kernel at
  `gptqmodel/nn_modules/qlinear/sinq.py`.
- A native checkpoint with GPTQ-shaped `qweight`, `qzeros`, `scales`, and
  `g_idx`, plus one `sinq_scale` tensor per input channel and, for the
  non-uniform codebooks, one `sinq_zero` tensor per group and output channel.
- Published `quant_method: "gptqmodel_sinq"` and a save-time warning because
  Transformers 5.23 owns the plain `sinq` name with a different layout.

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

The step is floored at `1e-4`, matching the reference implementation, so a
constant row still produces finite parameters. The stored `scales` tensor
holds `step * row_scale`; `sinq_zero` holds the continuous `zero` shift; and
`qweight` holds the codebook index. The uniform path continues to store its
integer zero points in `qzeros`.

NF4 is only valid at 4 bits and NF3 only at 3 bits; any other combination is
rejected when the config is constructed.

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

## Checkpoint layout

| Tensor | Shape | Purpose |
| --- | --- | --- |
| `qweight` | GPTQ packed `[ceil(in_features * bits / 32), out_features]` | Integer codes |
| `qzeros` | `[num_groups, ceil(out_features * bits / 32)]` | Packed logical zero points |
| `scales` | `[num_groups, out_features]` | Affine step including the output-row scale |
| `g_idx` | `[in_features]` | Input-channel group index |
| `sinq_scale` | `[in_features]` | FP32 input-column scale |
| `sinq_zero` | `[num_groups, out_features]` | FP32 continuous codebook shift; required only for NF4/NF3 |

`sinq_scale` is required. Loading preserves its stored dtype, including FP16
and BF16 tensors from earlier checkpoints. For the uniform affine codebook,
`SinqLinear.forward` decodes in the activation dtype when the scale-folded
weight fits it, and keeps a wide FP32/FP64 decode otherwise. NF4/NF3 always
keep the FP32 dense codebook decode because the affine span bound does not
cover codebook levels plus `sinq_zero`. A single-token forward that passes the existing
fused-GPTQ gate calls the fused GEMV kernel with `sinq_scale` as a
per-input-column multiplier inside its FP32 accumulation, so it never
materializes a dense weight. Other shapes fold the column scale into the
decoded weight, add bias in the wide reduction, and round the output to the
input dtype.
`SinqLinear.effective_weight` returns the same reconstruction for in-memory
dequantization. `gptqmodel.utils.model_dequant.dequantize_model` also reconstructs
SINQ checkpoints from files, including when the column scale lives in another
shard.

`sinq_zero` is required when `codebook` is `nf4` or `nf3`. Its values are
finite and may be negative; the kernel subtracts it from the codebook level
before applying `scales` and `sinq_scale`. Uniform checkpoints do not carry
this tensor, so existing checkpoints keep their original layout.

## Decode path

The checkpoint stores the input-column scale separately from the affine group
scale. The forward chooses the narrowest safe decode and reuses the existing
fused GPTQ GEMV for single-token decode:

```mermaid
flowchart TD
    A["SinqLinear.forward"] --> B{"uniform codebook, single token and fused GPTQ GEMV eligible?"}
    B -- yes --> C["gptq_gemv with column_scale=sinq_scale"]
    C --> D["FP32 accumulation, bias, one output rounding"]
    B -- no --> E{"uniform codebook?"}
    E -- no --> F["FP32 dense codebook decode, fold column scale"]
    E -- yes --> G{"scale-folded weight fits the activation dtype?"}
    G -- yes --> H["decode in activation dtype, fold column scale"]
    G -- no --> I["wide FP32/FP64 decode, fold column scale"]
    F --> J["wide reduction, bias, one output rounding"]
    H --> J
    I --> J
```

The fused branch is limited to the uniform affine codebook and uses the same
gate as `TorchLinear`'s fused GEMV: 2/4/8-bit packed weights, 32-aligned input
and output features, a contiguous single-token activation, a device with a
registered fused launch table, and a decoded weight that fits the activation
dtype. The kernel multiplies each activation row by `sinq_scale` in FP32
before the weight decode, so `x * sinq_scale` cannot overflow the activation
dtype and no dense reconstructed weight is written. NF4/NF3, prefill, 3-bit,
non-32-aligned, CPU, and non-fused device paths use the dense branch. The
codebook branch always decodes in FP32; the affine branch narrows to the
activation dtype only when the folded weight fits it.

| Area | Before | After |
| --- | --- | --- |
| Decode dtype | unconditional FP32 | activation dtype when the scale-folded affine weight fits; FP32/FP64 fallback; codebook decode stays FP32 |
| Single-token decode | full FP32 decode, column fold, FP32 GEMM | fused GEMV with the column scale in its FP32 accumulation |
| Prefill | full FP32 decode and fold | activation-dtype decode with the wide epilogue |
| Overflow | full FP32 fold | wide decode fallback; the fused branch multiplies in FP32 |
| Temporary weight | dense FP32 reconstruction | none on the fused decode path |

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
    O --> P{"uniform single-token fused GEMV eligible?"}
    P -- "yes" --> Q["gptq_gemv with column scale"]
    P -- "no" --> R{"uniform codebook and folded weight fits activation dtype?"}
    R -- "yes" --> S["activation-dtype affine decode × sinq_scale"]
    R -- "no" --> T["FP32/FP64 dense decode × sinq_scale"]
    S --> U["Wide reduction and bias"]
    T --> U
    Q --> U
    U --> W["Round output to input dtype"]
    N --> X["dequantize_model: SINQ format"]
    X --> Y{"All packed fields present?"}
    Y -- "yes" --> Z["(decoded level − zero) × group and column scales"]
    Y -- "no" --> F1["Reject incomplete checkpoint"]
    style F1 fill:#f8d7da,stroke:#b02a37
```

### Before and after

| Area | Before | After |
| --- | --- | --- |
| Method selection | No SINQ config or kernel | `METHOD.SINQ`, `FORMAT.SINQ`, `SINQConfig` |
| Quantizer | RTN per-group affine only | Sinkhorn-normalized uniform affine or NF4/NF3 fit with exact RTN fallback |
| Gate granularity | One kurtosis decision per layer | `group` (default) or per-layer `module`; gated tiles stay exact RTN |
| Checkpoint | GPTQ tensors only | GPTQ tensors plus required `sinq_scale` and optional `sinq_zero` |
| Runtime | Raw GPTQ decode | Activation-dtype affine/codebook decode, fused uniform single-token GEMV, wide epilogue |
| HF name | No SINQ layout | `gptqmodel_sinq` alias; plain `sinq` remains owned by Transformers |
| Dequantization | Raw `dequantize_weight` | In-memory and file export include the column scale and codebook shift |

## Example

```python
from gptqmodel import GPTQModel, SINQConfig

quantize_config = SINQConfig(
    bits=3,
    group_size=64,
    codebook="nf3",
    sinkhorn_iters=16,
    kurtosis_threshold=10.0,
    gate_scope="group",  # or "module" for layer-level gating
)

model = GPTQModel.load("Qwen/Qwen3-0.6B", quantize_config)
model.quantize()
model.save_quantized("Qwen3-0.6B-sinq")
```

Use `codebook="uniform"` (the default) for the affine grid, `codebook="nf4"`
at 4 bits, or `codebook="nf3"` at 3 bits.

## Support

| Property | Value |
| --- | --- |
| Bits | `2` (experimental), `3`, `4`, `8` |
| Codebooks | `uniform` (default), `nf4` (4-bit only), `nf3` (3-bit only) |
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

Reproduce with:

```bash
python scripts/benchmark_sinq_ppl.py \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --configs dense,rtn,gptq,sinq \
    --bits 4 --group-size 128 \
    --kurtosis-threshold 10 --gate-scope group

python scripts/benchmark_sinq_ppl.py \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --configs dense,rtn,sinq,sinq_nf3 \
    --bits 3 --group-size 128 \
    --kurtosis-threshold 10 --gate-scope group
```

### Decode latency

Single-token decode on the Qwen2.5-0.5B 4-bit checkpoint, same Torch backend
and checkpoint before and after the activation-dtype decode and fused GEMV
change (median of five interleaved runs per device):

| Device | Before | After | Change |
| --- | ---: | ---: | ---: |
| NVIDIA CUDA | 24.8 ms | 15.2 ms | -38.8% |
| AMD ROCm | 37.1 ms | 17.2 ms | -53.6% |

The fused single-token path is at parity with the same-backend (Torch) RTN
reference within run-to-run noise. Prefill (512 tokens) keeps the dense branch
but now decodes in the activation dtype; it was unchanged within noise on the
CUDA run and faster on the ROCm run. These are spot checks on one 0.5B
checkpoint, not a formal throughput benchmark. Reproduce with:

```bash
python scripts/benchmark_sinq_decode.py \
    --model /path/to/sinq-checkpoint
```

## Limitations

- Two-bit is experimental. Use 4-bit for published checkpoints unless the
  target model has been validated separately at 2 bits.
- Only calibration-free SINQ is implemented. A-SINQ and two-dimensional
  tiling are deferred.
- NF4/NF3 use the reference mean shift only; the minmax shift variant is not
  exposed as a config option.
- The native checkpoint is not the official Transformers SINQ `W_q` / `meta`
  format.
- No vLLM, SGLang, LoRA training, or adapter support is claimed.
- The single-token decode reuses the fused GPTQ GEMV with the SINQ column
  scale; prefill still uses the portable Torch decode. The codebook path
  decodes with a Torch gather and does not use the fused affine path. No
  SINQ-specific GEMM is added.
- Per-group gating only refines layers that fail the module-level gate; the
  measured gain is model and bit-width dependent.

## Validation

The CPU suite covers the scalar Sinkhorn oracle, the affine oracle, degenerate
tiles, boundary values, the kurtosis fallback, all advertised bit widths,
group sizes, non-32-aligned 2/4/8-bit packing, checkpoint round trips, and the
HF alias warning. It also covers the per-tile kurtosis vector, mixed
gated/normalized tile fits, and `gate_scope` validation and serialization. NF
coverage adds the published codebook tables, a separate FP64 nearest-level
oracle, exact code recovery after packing, save/reload parity, and dense file
export. Device tests cover FP16 and BF16 quantization, packing, forward parity
against `effective_weight`, the dtype contract, the mixed per-group path,
fused single-token decode parity and scale-overflow behavior, and kernel
selection on NVIDIA CUDA and AMD ROCm. `scripts/benchmark_sinq_decode.py`
measures single-token decode and prefill for a saved SINQ checkpoint.
`scripts/benchmark_sinq_ppl.py` reproduces the PPL rows with
`--kurtosis-threshold` and `--gate-scope`, and scores
dense/RTN/GPTQ/SINQ/NF4/NF3 on the same calibration and evaluation windows;
the applied ratios are collected from `SINQ.sinkhorn_stats`.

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
