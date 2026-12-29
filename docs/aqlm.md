<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# AQLM

AQLM (Additive Quantization of Language Models) is a calibrated weight-only
quantizer. Each output row is split into input groups; a group of weights is
the sum of one vector from each shared codebook, multiplied by a per-output-row
scale. GPT-QModel implements the method clean-room from
[AQLM: Extreme Compression of Large Language Models via Additive Quantization](https://arxiv.org/abs/2401.06118v4)
and reads the published Hugging Face AQLM container layout.

## Quantize and load

```python
from gptqmodel import AQLMConfig, BACKEND, Quantize

qcfg = AQLMConfig(
    num_codebooks=2,
    nbits_per_codebook=8,
    in_group_size=8,
)
artifact = Quantize(
    qcfg,
    model="Qwen/Qwen3-0.6B",
    data=texts,
    device="cuda:0",
).Run().save("Qwen3-0.6B-AQLM-2bit")

model = artifact.load(device="cuda:0", backend=BACKEND.AQLM_TORCH)
```

Calibration supplies the input activations used to form the layer Hessian.
The solver uses an identity Hessian when no usable Hessian is available or the
configured calibration fallback applies. Reported loss is the FP64 projection
objective of the stored, rounded parameters.

## Configuration and recipes

The first version implements the paper's base configuration:
`out_group_size=1`, `scale_nbits=0`, and `codebook_value_nbits=16`.
`codebook_value_nbits=16` and `scale_nbits=0` mean there is no secondary
quantization of codebook values or scales.

The default recipe matches the official Hugging Face AQLM defaults:
`num_codebooks=1`, `nbits_per_codebook=16`, and `in_group_size=8`.

Supported `(num_codebooks, nbits_per_codebook)` recipes are `(1, 8)`, `(2, 8)`,
`(1, 16)`, and `(2, 12)`. `in_group_size` is 8 or 16 when the nominal rate

```text
(num_codebooks * nbits_per_codebook) / in_group_size
```

is an integer in `{1, 2, 3}`. The supported combinations are:

| `num_codebooks` | `nbits_per_codebook` | `in_group_size` | Nominal bits | Index container |
| --- | --- | --- | --- | --- |
| 1 | 8 | 8 | 1 | `int8` |
| 2 | 8 | 8 | 2 | `int8` |
| 2 | 8 | 16 | 1 | `int8` |
| 1 | 16 | 8 | 2 | `int16` |
| 1 | 16 | 16 | 1 | `int16` |
| 2 | 12 | 8 | 3 | `int16` |

`bits` is derived from the recipe and recorded for selection and logging.
`group_size` accepts `-1` or `in_group_size` and is normalized to
`in_group_size`. `desc_act` must be false and `sym` must be true. Dynamic
per-layer overrides and attention-sink exclusion are not supported.

The solver supports these controls:

| Field | Default | Purpose |
| --- | --- | --- |
| `optimizer_profile` | `"paper"` | Selects the optimizer settings. |
| `beta1`, `beta2` | `0.90`, `0.95` | Adam betas for the default profile. |
| `amsgrad` | `False` | Enables AMSGrad when set directly. |
| `beam_size` | `1` | Beam width for deterministic code refinement. |
| `steps_per_epoch` | `100` | Adam steps per optimization epoch. |
| `epochs` | `1` | Outer optimization epochs. |
| `learning_rate` | `1e-4` | Adam learning rate. |
| `kmeans_iters` | `10` | Residual k-means initialization iterations. |
| `kmeans_seed` | `42` | Seed for deterministic k-means initialization. |
| `kmeans_sample_limit` | `4096` | Maximum sampled vectors for k-means initialization. |

The default `"paper"` optimizer profile uses betas `(0.90, 0.95)`, a fixed
output-row/group/codebook traversal order, fixed seeds, deterministic top-k
selection, and stable sorting so ties resolve by position on every device.
`optimizer_profile="reference"` selects betas `(0.0, 0.95)` with AMSGrad.

The solver initializes shared codebooks by residual k-means, updates codebooks
and row scales with Adam against the calibration objective, and refines the
discrete code assignments with deterministic beam search. The calibration
objective is `tr(E H E^T) / out_features`, where `E` is the decoded-weight
error and `H` is the mean input Hessian; without a usable Hessian it becomes
the unweighted squared error.

## Checkpoint layout and stored size

GPT-QModel native AQLM checkpoints are safetensors files loaded with
`GPTQModel.load`. The layer payload uses the published container shapes:

| Tensor | Shape | Storage |
| --- | --- | --- |
| `codebooks` | `[M, K, 1, g]` | Floating point; dtype follows the model/checkpoint dtype. |
| `codes` | `[O, J, M]` | Signed container holding unsigned indices; `int8` for 8-bit codebooks and `int16` for 12- and 16-bit codebooks. |
| `scales` | `[O, 1, 1, 1]` | Floating point; dtype follows the model/checkpoint dtype. |
| `bias` | `[O]` | Present only when the source linear has a bias. |

Here `M` is `num_codebooks`, `K = 2**nbits_per_codebook`, `g` is
`in_group_size`, `J = in_features / g`, and `O` is `out_features`. Unsigned
indices are stored in the signed container using two's-complement encoding.

Stored payload bits per weight are

```text
8 * bytes(codebooks, codes, scales) / (O * J * g)
```

excluding bias, file headers, and other model tensors. The nominal rate is not
the stored rate. In particular, the 2x12 recipe stores 12-bit indices in
`int16`, so each codebook costs 16 bits per group element. For a 4096x4096
projection with `in_group_size=8` and FP16 codebooks and scales, the payload is
8,527,872 bytes, or about **4.066 BPW**, rather than the nominal 3.0 BPW.
Codebook and scale dtypes follow the model/checkpoint dtype; the 4.066 figure
assumes FP16 storage for both.

## Runtime contract

The first version provides only the portable Torch decoder `AQLMLinear`
(`BACKEND.AQLM_TORCH`). There is no dedicated CUDA or ROCm lookup-sum kernel.

| Contract | `AQLMLinear` |
| --- | --- |
| Dispatch | `METHOD.AQLM` and `FORMAT.AQLM` select `BACKEND.AQLM_TORCH`; supported on CPU, CUDA, and ROCm. |
| Persistent state | Only `codebooks`, `codes`, `scales`, and optional `bias`. No persistent dense weight cache is retained. |
| Shapes | `in_features` must be divisible by `in_group_size`; no padding is applied. Output width and batch size are unrestricted. |
| Forward | Decodes bounded output-row tiles in wide precision, multiplies each tile, and releases the transient weight before the next tile. Tiles target at most 1,048,576 decoded values, with a minimum of one output row. |
| Reduction and bias | Accumulates the linear result in FP32 and adds the canonical bias once after the wide reduction, then casts to the input dtype. |
| Dtype | Supports FP16, BF16, and FP32. The [forward dtype contract](forward-dtype-lock.md) applies: the first forward fixes the activation dtype, outputs use the input dtype, and stored buffer dtypes are frozen after the first forward. |
| Runtime | Eager Torch only. Graph capture, `torch.compile`, and training are not supported. Empty batches bypass decoding. |

## Compatibility and limits

GPT-QModel can read official Hugging Face AQLM base-layout checkpoints whose
`quantization_config` uses `quant_method: "aqlm"` with `in_group_size`,
`out_group_size`, `num_codebooks`, and `nbits_per_codebook`. Supported recipes
must match the configuration table above. Load AQLM checkpoints with
`GPTQModel.load`; GPT-QModel-native AQLM checkpoints are not claimed to load
directly in plain Transformers. The official
`linear_weights_not_to_quantize` list is translated into GPT-QModel module
exclusions, including entries written as parameter names ending in `.weight`.

Dense export is not provided: `gptqmodel.utils.model_dequant` treats `aqlm` as
undecodable. See [dense dequantization](checkpoint-interop.md#7-dense-dequantization-with-dequantize_model).

Not included in this version:

- dedicated CUDA or ROCm lookup-sum kernels;
- scale secondary quantization or codebook-value secondary quantization;
- block fine-tuning;
- full-model KL distillation.

## See also

- [Quantization guide](quantization-guide.md)
- [Support matrix](support-matrix.md)
- [Attributions and citations](citations.md)
