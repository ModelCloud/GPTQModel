<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# AQLM

AQLM (Additive Quantization of Language Models) is a calibrated weight-only
quantizer. Each output row is split into input groups; a group of weights is
the sum of one vector from each shared codebook, multiplied by a per-output-row
scale. GPT-QModel implements the method clean-room from
[Extreme Compression of Large Language Models via Additive Quantization](https://arxiv.org/abs/2401.06118v4)
by Vage Egiazarian, Andrei Panferov, Denis Kuznedelev,
Elias Frantar, Artem Babenko, and Dan Alistarh. It reads the published
Hugging Face AQLM container layout.

[Reference implementation](https://github.com/Vahe1994/AQLM) · [Paper and BibTeX](citations.md) · [Credits](../CREDITS.md)

## Quantize and load

```python
from gptqmodel import PlacementConfig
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

model = artifact.load(placement=PlacementConfig(device="cuda:0"), backend=BACKEND.AQLM_TORCH)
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
| 2 | 12 | 8 | 3 | `int16` or paired `uint8` |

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
| `kmeans_sample_limit` | `4096` | Requested sample budget. The solver uses at least one vector per center when the layer has enough vectors. |
| `layout_version` | `"signed"` | Index container layout; `"paired12-v1"` selects the three-byte layout for the `(2, 12)` recipe. |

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
| `codes` | `[O, J, M]` or `[O, J, 3]` | Signed container holding unsigned indices by default (`int8` for 8-bit codebooks and `int16` for 12- and 16-bit codebooks). With `layout_version="paired12-v1"` for the `(2, 12)` recipe, `codes` is `uint8` with shape `[O, J, 3]`. |
| `scales` | `[O, 1, 1, 1]` | Floating point; dtype follows the model/checkpoint dtype. |
| `bias` | `[O]` | Present when the source linear has a bias. Load and re-save preserve its stored dtype and values. |

Here `M` is `num_codebooks`, `K = 2**nbits_per_codebook`, `g` is
`in_group_size`, `J = in_features / g`, and `O` is `out_features`. Unsigned
indices are stored in the signed container using two's-complement encoding.

The default `layout_version="signed"` is the published Hugging Face container
layout, and existing signed checkpoints remain readable. The optional
`layout_version="paired12-v1"` applies only to the `(2, 12)` recipe. It stores
each pair of 12-bit indices as a little-endian 24-bit group: codebook 0 occupies
bits 0..11, codebook 1 occupies bits 12..23, and the three bytes hold bits
0..7, 8..15, and 16..23 respectively. Quantization and decode convert the
indices to unsigned values before pairing or splitting, and decode unpacks only
the active output-row tile.

GPT-QModel writes the layout and recipe to the safetensors metadata and the
quantization config. Loading uses the config to construct `AQLMLinear` and
checks the stored shape and dtype against that layout. A missing
`layout_version` in a legacy config selects `signed`. Saving rejects config
fields that disagree with the packed layers.

Stored payload bits per weight are

```text
8 * bytes(codebooks, codes, scales) / (O * J * g)
```

excluding bias, file headers, and other model tensors. The nominal rate is not
the stored rate. With the default signed layout, the 2x12 recipe stores 12-bit
indices in `int16`, so each codebook costs 16 bits per group element. For a
4096x4096 projection with `in_group_size=8` and FP16 codebooks and scales, the
payload is 8,527,872 bytes, or about **4.066 BPW**, rather than the nominal 3.0
BPW. With `layout_version="paired12-v1"`, the index payload drops from
8,388,608 to 6,291,456 bytes and the total payload is 6,430,720 bytes, or about
**3.066 BPW**; codebook and scale dtypes still follow the model/checkpoint
dtype.

Because the codebooks are per projection, stored BPW also depends on the
projection dimensions. On a small model, codebook overhead can dominate the
index payload. The validation table below includes the measured stored payload
rate for each recipe.

## Small-model validation

The following end-to-end check uses `HuggingFaceTB/SmolLM2-135M`, WikiText-2
raw (`wikitext-2-raw-v1`), FP16 model and compute dtypes, and a portable Torch
AQLM runtime. Calibration rows are 512 tokens from the training split; the
evaluation set is 8x512 tokens from the test split, scored on the next-token
shift (4,088 tokens). Dense WikiText-2 perplexity is 20.85. The 20-step runs
use 8 calibration rows, `kmeans_iters=5`, and `kmeans_sample_limit=2048`
(`4096` for 1x16); the 100-step runs use 32 calibration rows,
`kmeans_iters=10`, and `kmeans_sample_limit=4096`. The effective sample
budget is the larger of that setting and the codebook size, capped by the
number of weight groups in each projection.

| Recipe | Nominal bpw | Stored payload bpw* | Budget | PPL | KL (dense to quant) | Top-1 agreement |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| 1x8 | 1 | 1.09 | 20 steps | 227,170.68 | 9.138 | 0.007 |
| 2x8 | 2 | 2.15 | 20 steps | 1,108.35 | 3.929 | 0.174 |
| 2x8 | 2 | 2.15 | 100 steps | 808.98 | 3.560 | 0.201 |
| 1x16 | 2 | 18.62 | 20 steps | 32.66 | 0.440 | 0.675 |
| 2x12 | 3 | 6.10 | 20 steps | 40.73 | 0.666 | 0.606 |
| 2x12 | 3 | 6.10 | 100 steps | 31.12 | 0.403 | 0.688 |

*Stored payload bpw counts the AQLM `codebooks`, `codes`, and `scales` tensors
over all quantized projections in this model, excluding embeddings, biases,
file headers, and sidecar files.

These numbers are a small-model sanity check, not a claim of parity with the
paper's larger-model results. On this 576-wide model, 1x8 and 2x8 do not
preserve usable quality, while 1x16 is competitive in quality only at a much
higher stored rate because its 65,536-entry codebooks are amortized over few
output rows. The 2x12 recipe improves with more calibration and optimizer
steps and is the practical recipe in this validation.

## Runtime contract

The first version provides only the portable Torch decoder `AQLMLinear`
(`BACKEND.AQLM_TORCH`). There is no dedicated CUDA or ROCm lookup-sum kernel.

| Contract | `AQLMLinear` |
| --- | --- |
| Dispatch | `METHOD.AQLM` and `FORMAT.AQLM` select `BACKEND.AQLM_TORCH`; supported on CPU, CUDA, and ROCm. |
| Persistent state | Only `codebooks`, `codes`, `scales`, and optional `bias`. No persistent dense weight cache is retained. |
| Shapes | `in_features` must be divisible by `in_group_size`; no padding is applied. Output width and batch size are unrestricted. |
| Forward | Decodes bounded output-row tiles in wide precision, multiplies each tile, and releases the transient weight before the next tile. Tiles target at most 1,048,576 decoded values, with a minimum of one output row. Small outputs concatenate once; larger outputs write each tile directly into its slice of one preallocated output. |
| Reduction and bias | Accumulates at FP32 or wider and adds the stored bias once after the reduction. If a LoRA adapter is present, its delta is added before casting to the input dtype. |
| Dtype | Supports FP16, BF16, and FP32. The [forward dtype contract](forward-dtype-lock.md) applies: the first forward fixes the activation dtype, outputs use the input dtype, and stored buffer dtypes are frozen after the first forward. |
| Runtime | Eager Torch only. Graph capture, `torch.compile`, and training are not supported. Empty batches bypass decoding. |

## Quantization and decode scratch

The solver reuses captured FP64 Hessian partials, symmetrizes an owned Hessian
in bounded tiles, converts FP64 weight, normalization and objective operands in
row chunks, and keeps one FP32 residual plane for k-means initialization.
Calibration activation batches widen in 8 MiB row chunks, keeping the original
single GEMM for FP64 input and small batches.  The FP32 search Hessian is built
after k-means initialization and released before the FP64 objective; its
finiteness check and the other solver checks run in bounded row chunks so
`torch.isinf`/`torch.isfinite` never allocate a full extra plane.  Greedy search
builds the error-Hessian plane in bounded row chunks, keeps candidate scores
in-place, and masks ties with a bounded int32 argmin plane.  Code packing signs
one private int64 copy, and `decode_aqlm_weight` unpacks and writes bounded
1M-value row tiles directly into a preallocated output using int32 indices; the
first gathered work-dtype codebook plane is reused as the accumulator.
Inference decode keeps the stored codebook dtype on accelerators when addition
into the work dtype is exact, converts scales once per call, and releases each
selected codebook plane before the next one; CPU keeps the FP32 codebook work
copy for speed.  `AQLMLinear` decodes bounded output-row tiles, writes larger
outputs directly into one preallocated plane, and retains only packed
codebooks, codes, scales and optional bias.

`AQLMProcessor` builds `w - wq` in one owned FP32 plane (cast the source weight
with an owned copy, then subtract the replay weight in place) and stages the
replay tensor's device storage for EoRA instead of materializing a second full
CPU copy beside the device weight.  EoRA consumes the device tensor and moves
its final copy to CPU before packing; when EoRA is not requested,
`submodule_finalize` pops the staged entry and moves the replay tensor to CPU
before packing.

Peak memory and latency measurements, the before/after lifecycle, and the
scratch contracts are documented in
[AQLM quantization scratch](kernel-scratch-lifecycle.md#aqlm-quantization-scratch)
and
[AQLM and GPTVQ inference scratch](kernel-scratch-lifecycle.md#aqlm-and-gptvq-inference-scratch).
The processor and greedy-search bounds added in round 19 are documented under
[AQLM processor and inference scratch](kernel-scratch-lifecycle.md#aqlm-processor-and-inference-scratch).

## Quantization and inference flow

```mermaid
flowchart TD
    A["AQLMConfig"] --> B["AQLMProcessor captures XᵀX"]
    B --> C["AQLM.quantize_weight fits codebooks and scales"]
    C --> P["pack_codebook_indices uses layout_version"]
    P --> D["AQLMProcessor installs AQLMLinear"]
    D --> V{"GPTQModel.save checks packed layout"}
    V -- "matches config" --> E["Safetensors checkpoint and quantization config"]
    V -- "mismatch" --> X["Reject save"]
    E --> F["GPTQModel.load checks tensors against the configured layout"]
    G["Compatible Hugging Face AQLM checkpoint"] --> F
    F -- "invalid tensor shape or dtype" --> Y["Reject load"]
    F -- "valid" --> H["AQLMLinear.forward decodes one output-row tile at a time"]
    H --> I["Wide reduction, stored bias, optional LoRA delta, output cast"]
    classDef failure fill:#ffe8e8,stroke:#b30000,color:#111;
    class X,Y failure;
```

| Stage | Signed layout before layout selection | Layout-aware flow |
| --- | --- | --- |
| Pack | `pack_codebook_indices` writes one signed container per index. | `layout_version` selects signed containers or three bytes per pair for the 2x12 recipe. |
| Save and load | The recipe implies the signed shape and dtype. | The config describes the layout, and the writer records it in the safetensors header. The loader checks tensors against the config. |
| Decode | `unpack_codebook_indices` masks the active signed tile. | The same helper can split three packed bytes into two unsigned indices per group in the active tile. |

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

## Nearest-center scratch lifetime

Both k-means and residual assignment call `_assign_centers`. Each chunk owns
the subtraction result, so squaring it in place preserves both inputs.

```mermaid
flowchart LR
    A["_assign_centers"] --> B["Subtract centers from vector chunk"]
    B --> C["Square in place and sum over vector components"]
    C --> D["Release differences"]
    D --> E["_argmin_rows selects first minimum"]
    E --> F["Store indices and release distances"]
```

| Stage | Previous lifetime | Current lifetime |
| --- | --- | --- |
| Reduction | Separate difference and square tiles | One tile |
| Tie handling | Difference tile still live | Only reduced distances needed |
| Next chunk | Previous distances still live | Previous distances released |

The empty input shortcut, chunk boundaries and error handling are unchanged.

## Gradient scratch lifetime

During Adam optimization, `AQLM._gradients` processes 256 output rows at a time
by default. The two gradient accumulators survive across chunks.

```mermaid
flowchart TD
    A["_adam_optimize calls _gradients"] --> B["Accumulate unscaled rows and release each gather"]
    B --> C["Compute error and release decoded rows"]
    C --> D{"Hessian supplied?"}
    D -->|Yes| E["Multiply error by Hessian"]
    D -->|No| F["Reuse error"]
    E --> G["Scale gradient and release error references"]
    F --> G
    G --> H["Accumulate codebook gradients and release contributions"]
    H --> I["Compute scale gradients and release remaining dense tiles"]
    I -->|More rows| B
    I -->|Done| J["Return gradients to Adam"]
```

| Stage | Previous lifetime | Current lifetime |
| --- | --- | --- |
| Grouped reduction | Gathers, decoded rows and errors still live | Released after their last read |
| Next chunk | Old gradient and contribution views retained their storage | Views and owners released before decoding |

Both Hessian paths keep the same arithmetic and propagate errors to the caller.

## Objective scratch lifetime

`AQLM._quantize_weight` scores rounded checkpoint parameters in FP64.
`_objective_loss` releases dense row blocks after their final read.

```mermaid
flowchart TD
    A["_objective_loss"] --> B["Accumulate rows and release each gather"]
    B --> C["Scale rows and release unscaled block"]
    C --> D["Subtract source rows and release decoded block"]
    D --> E{"Hessian supplied?"}
    E -->|Yes| F["Accumulate weighted squared error"]
    E -->|No| G["Accumulate squared error"]
    F --> H["Release error block"]
    G --> H
    H -->|More rows| B
    H -->|Done| I["_quantize_weight checks finite loss"]
    I -->|Nonfinite| J["Raise ValueError"]
    I -->|Finite| K["Prepare checkpoint tensors"]
```

| Stage | Previous lifetime | Current lifetime |
| --- | --- | --- |
| Error evaluation | Last gather and unscaled block still live | Both released |
| Loss reduction | Decoded rows retained | Released after subtraction |
| Next block | Previous error retained | Only scalar loss carried forward |

## Residual assignment storage

`AQLM._initialize_codes` allocates contiguous int64 codes with shape
`[output rows, input groups, codebooks]`. Flattening the first two dimensions
of a single codebook column gives a view with stride equal to the number of
codebooks. Each chunk writes its indices into that disjoint column.

```mermaid
flowchart TD
    A["_initialize_codes allocates codes"] --> B["_fit_kmeans uses independent assignments"]
    B --> C["_assign_centers writes into a column view"]
    C --> D{"Last codebook?"}
    D -->|No| E["Gather centers with the view and update residual"]
    E --> F["Release view and centers"]
    F --> B
    D -->|Yes| G["Return codebooks and codes"]
```

| Stage | Previous storage | Current storage |
| --- | --- | --- |
| K-means sample | Independent assignment vector | Unchanged |
| Full residual | Separate vector copied into codes | Direct writes into codes |
| Residual update | Read separate vector | Read the same indices through the view |

Assignment errors propagate before any partial result can be returned.
