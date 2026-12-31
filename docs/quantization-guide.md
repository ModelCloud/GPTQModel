<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Quantization guide and end-to-end recipes

This guide uses the 8.0 development API. [Upgrading from 7.15](upgrading-to-8.md) covers installation and checkpoint compatibility. Start with the
[installation instructions](../README.md#install-), then choose a recipe below.
The examples use a supported causal language model on one CUDA GPU. Model
downloads require network access; gated models also require Hugging Face access.
Use an unquantized model ID or local checkpoint as the source.

## Choose weight and activation precision

`W4A16` means 4-bit weights and 16-bit activations. `bits` controls weight
quantization. Use `dtypes=DtypeConfig(compute=torch.float16)` to select compute
precision. Set `weights=` inside `DtypeConfig` to control dense weight storage.
See [storage and compute](loader-quantized-redirect.md#weight-storage-and-compute).
Neither `desc_act` (activation ordering) nor AWQ's activation-aware calibration
means that activations are stored in INT4. Scales, zero points, codebooks, and
unquantized modules add storage beyond the nominal weight bit width.

| Method / recipe | Stored weights | Activation / compute path | Calibration |
| --- | --- | --- | --- |
| GPTQ | Integer 2, 3, 4, 5, 6, 7, or 8 bits | Normally FP16/BF16; kernel support varies by bit width | Required |
| [OSTQuant](ostquant.md) | Integer weights in the GPTQ layout; start with 4 bits | Normally FP16/BF16; uses the GPTQ kernels | Required; includes transform optimization |
| [OmniQuant](omniquant.md) | Integer weights in the GPTQ layout; 2–8 bits | Normally FP16/BF16; uses the GPTQ kernels | Required; includes block-wise clipping and equivalent-transformation training |
| [QuantEase](quantease.md) | GPTQ, 2–8 bits | GPTQ kernels for the selected layout | Required. Revisits columns with cyclic coordinate descent. |
| [SignRound](signround.md) | GPTQ, 2–8 bits | GPTQ kernels for the selected layout | Required. Learns rounding offsets and group clipping for each linear layer. |
| [VQRound](vqround.md) | Integer weights in the GPTQ layout; 2–8 bits | Normally FP16/BF16; uses the GPTQ kernels | Required; includes Hessian-aware residual initialization and vector-quantized rounding |
| [TSGO](tsgo.md) | Integer weights in the GPTQ layout; 2–8 bits | Normally FP16/BF16; uses the GPTQ kernels | Required; includes grid optimization and optional drift refinement |
| [TesseraQ](tesseraq.md) | Integer weights in the GPTQ layout; 2, 3, or 4 bits | Normally FP16/BF16; uses the GPTQ kernels | Required; block-level reconstruction with progressive adaptive rounding and scale tuning |
| AWQ | Integer weights; start with 4 bits | Normally FP16/BF16; optimized kernels commonly require 4-bit weights | Required |
| RTN | Rounded integer weights exported in GPTQ or AWQ layout | Normally FP16/BF16, according to the destination kernel | Not required |
| SINQ | Sinkhorn-normalized uniform affine or NF4/NF3 codebook weights | FP16/BF16 with column scaling in the FP32 reconstruction | Not required |
| [KronQ](kronq.md) | 2- or 4-bit asymmetric affine codes with folded bidirectional multipliers | FP16/BF16; portable Torch decode with online Hadamard and FP32 accumulation | Required; includes an output-gradient pass |
| [OWQ](owq.md) | 3- or 4-bit asymmetric row-grid codes plus high-precision weak columns | FP16/BF16/FP32; portable Torch decode with FP32 accumulation and one output cast | Required; selects weak columns from the calibration Hessian |
| [RPTQ](rptq.md) | 2, 3, 4, or 8-bit per-cluster asymmetric affine codes | FP16/BF16, or dynamic/static 3/4/8-bit per-cluster activation fake-quantization; portable Torch decode | Required for GPTQ clusters; RTN fallback without samples |
| [SqueezeLLM](squeezellm.md) | 3- or 4-bit per-row codebooks with sparse FP32 residuals | FP16/BF16; portable Torch decode with FP32 accumulation | Required; includes a per-sample squared-gradient Fisher pass |
| [SliM-LLM](slim-llm.md) | 2–4-bit base width; per-group `N-1`/`N`/`N+1` assignment with FP16 per-row scales and zeros | FP16/BF16; portable Torch decode with FP32 accumulation | Required; Hessian salience, SBA, SQC, and GPTQ-style feedback |
| Paro | INT4 with learned rotations | FP16/BF16 | Required; includes optimization |
| QQQ | Symmetric INT4, group size 128 or -1 | Dynamic INT8 activation quantization inside the linear operation; FP16/BF16 inputs and outputs | Required |
| GGUF | Format-specific blocks, e.g. Q4_0 or Q4_K_M | Native kernels consume floating-point activations | Not required |
| [FP8 input](#fp8-weights-load-only) | Existing E4M3 or E5M2 weights with scales | Torch uses floating-point activations by default | Loading only. Requantization follows the destination recipe. |
| BitsAndBytes 4-bit | NF4 or FP4 | Floating-point activations | Not required |
| BitsAndBytes 8-bit | INT8 | Native INT8 matmul quantizes activations dynamically; fallback arithmetic can differ | Not required |
| EXL3 | Variable-rate codebooks; `bits` is a target average bits per weight | Floating-point model activations | Required |
| VPTQ | Vector-codebook indices plus codebooks | Floating-point model activations; effective bits per weight depend on vector and codebook sizes | Required |
| [AQLM](aqlm.md) | Shared additive codebooks with 1, 2, or 3 nominal bits per weight; stored payload depends on the recipe and layer size | Floating-point activations; portable Torch decode | Required |
| GPTVQ | 2D vector indices plus per-group codebooks | Floating-point model activations; 2.140625 stored bits per weight for the default layout | Required |
| AAAC | Two shared 4-bit codebooks selected per activation-weighted group with per-group positive scales | FP16 or E4M3FN group scales, BF16 codebooks; about 4.5 stored bits per weight for 16-wide groups | Required |
| [SpQR](spqr.md) | 3-bit two-level affine codes plus FP16 sparse outliers | FP16/BF16; portable Torch decode with FP32 accumulation | Required |
| MACaQ | OCP MXFP4 (E2M1) with one E8M0 scale per 32 values | Native MXFP4 W4A4 (`tl.dot_scaled`) on CUDA; bf16 W4A16 on the portable Torch path | Required |
| Experimental GPTQ W4A | Packed GPTQ INT4 | Explicit FP8 or NVFP4 activation policy for selected Llama decoder operations | Required for fresh quantization |

This is a recipe map, not a promise that every method, bit width, dtype, and
device combination works. Check the [method/format/backend matrix](support-matrix.md#methods-formats-and-backends)
and [hardware table](support-matrix.md#hardware-and-operating-systems). `BACKEND.AUTO`
selects a compatible installed kernel; it cannot make an unsupported combination
valid. The portable Torch kernels are useful for establishing a working baseline.
You can decode a supported FP8 source for conversion to another format.
GPT-QModel cannot produce an FP8 weight checkpoint. FP8 activation options
for GPTQ affect computation while the stored weights remain INT4.

### Requantizing a native floatx checkpoint

The lazy loader resolves FP16 or BF16 before constructing the model. It uses
that dtype for dense weights and for the dense sources decoded from floatx
weights. An explicit `AutoModuleDecoderConfig.target_dtype` must match it.

```mermaid
flowchart LR
    A["Resolved model dtype"] --> B["Dense model weights and activations"]
    A --> C["configure_native_floatx_source_quantization"]
    C -- "supported and matching" --> D["AutoModuleDecoderConfig.target_dtype"]
    C -- "incompatible" --> E["Raise before model construction"]
    D --> F["Decode each source projection for quantization"]
    B --> G["Calibration and replay"]
    F --> G
    classDef failure fill:#f8d7da,stroke:#b42318,color:#111
    class E failure
```

| Stage | Before | After |
| --- | --- | --- |
| Requantizing an FP8 source in FP16 | The dense source defaulted to BF16 and replay received FP16 activations. | The loader decodes the FP8 source in FP16 and uses one activation dtype throughout replay. |
| Saving a normalized RoPE config | Merging source metadata could restore `rope_scaling` beside `rope_parameters`. | The export retains `rope_parameters` and preserves `rope_scaling` for configs that use the legacy field alone. |

## Quantize, save, reload, and generate

Copy this complete example into a Python file. It produces a GPTQ W4A16
checkpoint. To use another recipe, replace the `qcfg` and `backend` assignments
with one of the blocks in the next section; keep the rest of the workflow.

```python
from gptqmodel import PlacementConfig
import gc

import torch
from datashoal.hf_compat import load_dataset
from gptqmodel import BACKEND, DtypeConfig, GPTQConfig, Quantize

model_id = "Qwen/Qwen3-0.6B"
quant_path = "Qwen3-0.6B-GPTQ-W4A16"
load_dtype = torch.float16
qcfg = GPTQConfig(bits=4, group_size=128)
backend = BACKEND.TORCH

# Calibration-based recipes need representative text. Streaming avoids
# downloading the entire C4 shard. Weight-only recipes skip this step.
texts = None
if qcfg.requires_calibration_dataset():
    dataset = load_dataset(
        "allenai/c4",
        data_files="en/c4-train.00001-of-01024.json.gz",
        local_only=False,
        split="train",
        streaming=True,
    )
    texts = [row["text"] for row in dataset.take(256)]

job = Quantize(qcfg, model=model_id, data=texts, placement=PlacementConfig(device="cuda:0"),
               dtypes=DtypeConfig(compute=torch.float16))
artifact = job.Run(backend=backend).save(quant_path)

# Release the first model before loading the saved checkpoint.
gc.collect()
torch.cuda.empty_cache()

loaded = artifact.load(placement=PlacementConfig(device="cuda:0"), dtypes=DtypeConfig(compute=load_dtype), backend=backend)
tokens = loaded.generate(
    "The capital of France is", max_new_tokens=16, do_sample=False,
)[0]
print(loaded.tokenizer.decode(tokens, skip_special_tokens=True))
```

Give each recipe a different `quant_path`. After validating the saved model,
try `backend=BACKEND.AUTO` when reloading to select a faster installed kernel.

### Checkpoint publication

Import `SaveConfig` and `ShardConfig` from `gptqmodel`. Pass a single
`config=SaveConfig(...)` to `model.save(dst, ...)` or `run.save(dst, ...)`.
The same policy applies to native models. Omit it for default sharding.

| Option | Previous behavior | Current behavior |
| --- | --- | --- |
| `meta`, `shard` | Separate save keywords | Fields on `SaveConfig`. Replacement exports keep the source layout and reject explicit sharding. |
| `quantizer` | Ignored on dense models | Requires a writer supporting quantizer metadata and a `name:version` string. |
| `eora_dst` | Ignored on dense models | Exports generated EoRA weights to a directory. An inference adapter cannot supply these weights. |

Set `QuantizeConfig.adapter` to a `Lora` before training. By default the
writer exports generated weights to the training adapter's path. Set
`SaveConfig(eora_dst=...)` to choose a different destination for each export.
For inference, supply a typed adapter or `RemoteAdapter` to `GPTQModel.load`.

```mermaid
flowchart TD
    A["BaseQModel.save"] --> B{"SaveConfig.resolve"}
    B -- "Invalid options" --> X["Raise before writing"]
    B -- "Dense" --> D["Native checkpoint_io.save"]
    B -- "Quantized" --> Q{"Replacement only?"}
    Q -- "Yes" --> R["_save_module_replacements"]
    Q -- "No" --> E{"Adapter destination without generated weights?"}
    E -- "Yes" --> X
    E -- "No" --> W["_save_quantized"]
```

`model.save(..., config=SaveConfig(shard=ShardConfig(layout="per_layer")))` writes one sub-directory per decoder layer
(`model.layers.0/layer.safetensors`, ...) plus `model.safetensors.index.json`
and root files for non-layer leaf modules such as the embedding, final norm
and `lm_head`, with `max_shard_size` applied inside each layer directory.
GPT-QModel loads this layout. SGLang currently has a loading bug with it, so
load such a checkpoint with GPT-QModel or re-save it with `config=SaveConfig(shard=None)` for
SGLang deployments. The same directory layout is produced by `reshard()` with
a per-layer `ShardLayout`.

```mermaid
flowchart TD
    A["model.save(config=SaveConfig(...))"] --> B["ShardConfig.layout"]
    B -- "flat or single" --> C["streaming_state_dict_to_shards"]
    B -- "per-layer layouts" --> W["log.warning: SGLang cannot load this layout"]
    B -- "other" --> X["ValueError: unsupported layout"]
    W --> D["_stream_state_dict_to_layer_dirs"]
    D --> E["Stage layer files and root tensors using ShardConfig"]
    E --> F["Publish shards and model.safetensors.index.json"]
    F --> J["Retire superseded shards"]
    C --> G["model.safetensors"]
    F --> H["GPTQModel.load: nested shard index"]
    H --> I["log.info: per-layer layout, SGLang bypass"]
    classDef failure fill:#ffe8e8,stroke:#b30000,color:#111;
    class X failure;
```

The explicit Torch backend above favors portability over throughput.

The 256 samples are a starting point, not a quality guarantee. Replace C4 with
data representative of the target language, domain, and prompt distribution.
Calibration accepts text strings or tokenized input dictionaries; multimodal
models need their model-specific processor and inputs. Increase calibration
coverage before increasing `batch_size`; batch size controls memory and speed,
not the number of examples. Too-short samples may be filtered out. Keep a
separate evaluation set, and record the dataset revision, sample selection,
model revision, dtype, and configuration for reproducibility.

## Reshard a checkpoint

`gptqmodel.reshard()` rewrites an existing safetensors checkpoint into a new
shard layout without loading or dequantizing any weights. The default
`ShardLayout.PER_LAYER_WITH_SINGLE_GLOBAL` writes one directory per transformer
layer and exactly one root `global.safetensors` for embeddings, lm-head, norms,
and every other non-layer module. Every layer stack found in the checkpoint is
sharded separately, including vision transformer blocks; numerically indexed
non-layer modules such as `mlp1.0` stay in the global shard.

```python
from gptqmodel import ShardConfig, ShardLayout, reshard

reshard(
    src="Qwen3-0.6B-GPTQ-W4A16",
    dst="Qwen3-0.6B-GPTQ-W4A16-per-layer",
    shard=ShardConfig(layout=ShardLayout.PER_LAYER_WITH_SINGLE_GLOBAL),
)
```

The output uses `model.layers.0/layer.safetensors`, `model.layers.1/layer.safetensors`,
and so on, plus a root `global.safetensors` and `model.safetensors.index.json`.
The global shard is not named `model.safetensors` because
`transformers.from_pretrained` prefers that single-file name over the index and
would load only the global shard. `max_shard_size` splits oversized layer
directories but never the single global shard. Set
`ShardConfig(layer_prefixes=["model.layers"])` when the checkpoint has no
`config.json` or uses a custom architecture. Pass `overwrite=True` to replace an
existing non-empty destination.

Pass a specific `.safetensors.index.json` path to choose its shards, or a
standalone `.safetensors` path to choose only that file. A path to an indexed
shard selects the complete checkpoint. See
[reshard source selection](reshard-source-selection.md) for the rules.

Resharding reads only safetensors headers, copies payloads byte-for-byte through
an 8 MiB buffer, and keeps at most one source shard open at a time. It does not
mmap source weights, so peak host RAM stays bounded even for multi-hundred-GB
checkpoints. Config, tokenizer, processor, and nested auxiliary files are copied
to the destination; the destination must be outside the source checkpoint.

## Recipe substitutions

Each block below replaces the configuration and backend in the complete example.
Weight-only configurations automatically take the `calibration=None` branch.
These are starting configurations, not identical quality or speed targets.

### GPTQ W8A16 or another integer weight width

```python
from gptqmodel import BACKEND
from gptqmodel.quantization import GPTQConfig

qcfg = GPTQConfig(bits=8, group_size=128)
backend = BACKEND.TORCH
```

The Torch path also supports `bits=2`, `3`, `4`, `5`, `6`, and `7`. Optimized
backends support narrower subsets. Lower bit widths usually need more careful
quality evaluation. Smaller groups increase scale storage. `sym=False` selects
asymmetric weights where the chosen kernel supports them. `desc_act=True`
enables GPTQ activation ordering and disables the default group-aware ordering;
do not explicitly enable both `desc_act` and `act_group_aware`.

Disabling the group-aware ordering also disables its per-group scale
protection, so on models whose tokenizer emits a BOS token `desc_act=True`
makes attention-sink damage much worse: the few sink rows own the largest
Hessian diagonal, get ordered first with a tiny `Hinv[i, i]`, and their
quantization error is amplified into every column correlated with the sink.
On Llama-3.1-8B that saturated `layers.1.mlp.down_proj` and produced garbage
perplexity (up to ~12000) on wikitext windows whose first token after BOS is a
delimiter (issue #4742). To bound that, `desc_act=True` now caps each
calibration row's norm at `min(p99.9, N x median)` before forming `X^T X`,
where `N` is `HessianConfig.sink_row_cap_median_multiple` (default `4.0`).
The cap keeps the sink direction but stops it from dominating the Hessian:

```python
from gptqmodel.quantization.config import GPTQConfig, HessianConfig

qcfg = GPTQConfig(
    bits=4,
    group_size=128,
    desc_act=True,
    hessian=HessianConfig(sink_row_cap_median_multiple=4.0),  # default; 0 or None disables
)
```

The cap is a no-op whenever `act_group_aware` is active, so the default GPTQ
path is bit-for-bit unchanged. It is a mitigation, not a guarantee: still
validate the checkpoint per model, and consider dropping the sink rows
outright with `CalibrationConfig(attention_sink=[SinkTokenPolicy(exclude=True)])` below.

Tokenizers that prepend a BOS token make it an attention sink: its activation
norm can exceed the text tokens by hundreds of times, so a few rows dominate the
input Hessian and the quantizer stops optimizing for text tokens (issue #4393).
`CalibrationConfig(attention_sink=[SinkTokenPolicy(exclude=True)])` drops every attended BOS token (the
leading one and each document-boundary BOS of concatenated calibration) from
every calibration method's statistics (GPTQ, GPTAQ, FOEM, QQQ, MACaQ, EXL3, AWQ) while still running it through the forward:

```python
data = CalibrationConfig(dataset=texts, attention_sink=[SinkTokenPolicy(exclude=True)])
run = Quantize("gptq:int4", model="Qwen/Qwen3-0.6B", data=data).Run()
```

The default policy (`SinkTokenPolicy()`) is per model: Llama 3 checkpoints quantized with GPTQ
or QQQ exclude the sinks automatically (Llama-3.2-1B wikitext2 PPL 53.9 -> 15.0,
issue #6498); every other model keeps them unless you pass `True`. See
[attention-sink exclusion](calibration-attention-sinks.md#default-per-model-off-unless-measured-6498).

The default is `False`, which keeps the historical statistics bit for bit. A
tokenizer without a BOS token (Qwen2.5/Qwen3) has no sink to drop, so the option
changes nothing for it (issue #4459). VPTQ, Paro and staged GSQ reject the
option. The effect is model-dependent, so validate it per model. See
[calibration attention-sink exclusion](calibration-attention-sinks.md) for the
exact token rule, the flow, and measurements.

### AWQ W4A16

```python
from gptqmodel import BACKEND
from gptqmodel.quantization import AWQConfig

qcfg = AWQConfig(bits=4, group_size=128, sym=False)
backend = BACKEND.AWQ_TORCH
```

This writes the default AWQ GEMM format. Calibration is still required.
Other AWQ layouts have different runtime and dtype restrictions; changing only
the file's format label does not convert the packed tensors.

`FORMAT.GEMV` checkpoints are packed with the native CUDA GEMV kernel on CUDA,
with `AWQ_GEMV_TRITON` on ROCm, and with the portable Torch reader
(`BACKEND.AWQ_TORCH`) on a CPU-only host. The CPU reader is also what
`quantize()` re-homes the in-session model to after the packing loop leaves the
layers on CPU, so `quantize()` -> `save()` completes on every host and still
writes the requested GEMV checkpoint (issue #4554).

`FORMAT.GEMV_FAST` and `FORMAT.LLM_AWQ` follow the same rule: the native
CUDA GEMV_FAST kernel packs on CUDA, and the portable Torch readers
(`AwqGEMVFastTorchLinear`, `LLMAwqTorchLinear`, `BACKEND.AWQ_TORCH`) pack on
every host without that extension - a CPU-only host (#4736) and ROCm, where
hipcc cannot build it (#5109) - and serve as the in-session kernel, so
`quantize()` -> `save()` keeps the calibration and writes the requested
interleaved checkpoint. On CUDA an AUTO load still selects the native kernel;
on CPU and ROCm the same AUTO load resolves the portable reader, because these
two layouts have no Triton kernel.

### Refine GPTQ or AWQ codes with DRQ

To compare refinement with a 4-bit baseline, run the same calibration twice
from the dense checkpoint. For the second run, set `drq=True` on
`GPTQConfig(bits=4, group_size=128, desc_act=False)` or
`AWQConfig(bits=4, group_size=128, sym=False)`. Keep the same examples,
order and evaluation settings. Save each run in a separate directory.

DRQ changes integer codes on the fitted grid. It keeps the format and
inference kernels, so measure held-out quality and extra calibration time.
A module can retain its original codes. Check [compatible formats and
settings](drq.md#supported-scope) before adding other options. DRQ requires
calibration and cannot be combined with GSQ or activation ordering.

### Preprocess outliers with OSAQ

OSAQ is an opt-in preprocessing stage for calibrated GPTQ or AWQ. It adds a
low-curvature correction to a working copy of each linear weight before the
selected solver chooses codes, then keeps the existing checkpoint format and
kernels. Enable it with
`GPTQConfig(bits=4, group_size=128, desc_act=False, act_group_aware=False, osaq=True)`
or `AWQConfig(bits=4, group_size=128, osaq=True)`. The GPTQ path also accepts
`OSAQConfig(solver="rtn")` for a Hessian-free grid fit after the correction.

OSAQ requires calibration activations and cannot be combined with other solver
refinements, GSQ, MoEQuant calibration, mock quantization, W4A activation
streams, or activation ordering. See [OSAQ](osaq.md) for the objective,
compatibility rules and stored-byte behavior.

### RTN W4A16 without calibration

```python
from gptqmodel import BACKEND
from gptqmodel.quantization import RTNConfig

qcfg = RTNConfig(bits=4, group_size=128)
backend = BACKEND.TORCH
```

RTN skips Hessian collection and error compensation. Its default export is a
GPTQ-layout checkpoint, but its quality need not match calibrated GPTQ.

Plain RTN on NVIDIA CUDA and CPU can fit up to eight equal-width input groups
with a single batched call. The fitter treats each output row and input group
independently and restores the same order for packing. CUDA limits the gathered
FP32 group input to 16 MiB. CPU uses a 2 MiB cap so wide groups and tall layers
stay inside the CPU cache. A partial last group uses its actual width. See
[RTN group batching](rtn-group-batching.md) for the dispatch and tile rules.

| Weight fit | Previous group handling | Current group handling |
| --- | --- | --- |
| Plain NVIDIA CUDA RTN | One group at a time | Bounded batches of complete groups, then the partial group |
| Plain CPU RTN | One group at a time | Bounded batches of complete groups under a 2 MiB tile, then the partial group |
| ROCm, smoothing, MSE shrink, or GSQ | Existing path | Existing path |
| Eligible MLX fit | MLX | MLX |

```mermaid
flowchart TD
    A["RTN weight fit"] --> B{"MLX eligible?"}
    B -- "Yes" --> C["MLX fit"]
    B -- "No" --> D{"Smooth, MSE, or GSQ?"}
    D -- "Yes" --> E["Fit one group at a time"]
    D -- "No" --> F{"CPU or CUDA with multiple groups?"}
    F -- "No" --> E
    F -- "CPU" --> G["Use 512 Ki element tile"]
    F -- "CUDA" --> H["Use 4 Mi element tile"]
    G --> I["Fit complete groups in batches"]
    H --> I
    I --> J["Fit partial group if present"]
    C --> K["Prepare replay and pack"]
    E --> K
    J --> K
```

### SINQ W4A16 without calibration

```python
from gptqmodel import BACKEND
from gptqmodel.quantization import SINQConfig

qcfg = SINQConfig(bits=3, group_size=64, codebook="nf3")
backend = BACKEND.TORCH
```

SINQ normalizes each tile with a Sinkhorn-style row/column standard-deviation
walk before the uniform affine or NF4/NF3 codebook fit. A 1D tile is one input
group; a 2D tile is a `group_size` square block (`tiling_mode="2d"` is opt-in).
It stores the GPTQ-shaped checkpoint plus `sinq_scale` (and `sinq_zero` for
the non-uniform codebooks), publishes `quant_method: "gptqmodel_sinq"`, and
loads through `GPTQModel.load`. NF4 requires 4 bits and NF3 requires 3 bits.
See [SINQ](sinq.md).

> **Load only with `GPTQModel.load`.** Plain Transformers treats
> `gptqmodel_sinq` as unknown and random-initializes the quantized linear
> layers. **2-bit is experimental**; prefer 4-bit for published checkpoints.

### QQQ W4A8

```python
from gptqmodel import BACKEND
from gptqmodel.quantization import QQQConfig

qcfg = QQQConfig(bits=4, group_size=128, sym=True, desc_act=False, mse=2.4)
backend = BACKEND.QQQ
```

Use a compatible NVIDIA GPU and CUDA build for `BACKEND.QQQ`;
`BACKEND.QQQ_TORCH` provides the native Torch alternative. QQQ also supports
`group_size=-1`. Activation ordering is unsupported. INT8 activation operands
inside QQQ do not change the model's public FP16/BF16 input/output dtype.

### FP8 weights (load-only)

FP8 is a production checkpoint format, not a GPT-QModel quantization recipe.
GPT-QModel no longer quantizes or exports FP8 weights: `FP8Config` exists to
describe a checkpoint you load, and `GPTQModel.quantize()` refuses it with a
`ValueError`. Load production FP8 checkpoints with `GPTQModel.load` (or
`transformers` directly):

- `transformers` `FineGrainedFP8` and DeepSeek/Qwen block scales, which store
  `amax / 448` under `weight_scale_inv` and multiply it;
- NVIDIA ModelOpt per-tensor scales;
- MXFP8 and NVFP8 on hardware that supports them.

A loaded checkpoint may use `float8_e4m3fn` or `float8_e5m2`. Legacy
GPT-QModel checkpoints that store an inverse scale still load when they
declare `weight_scale_semantics="inverse"`; that spelling is accepted on load
and never written. The legacy `quant_method: "gptqmodel_fp8"` name is also
accepted on load and normalized to `fp8`; it is never written again.

`TorchFP8Linear` is **weight-only (W8A16)**: the packed FP8 weight tile is
dequantized for the current matmul and activations keep their FP16/BF16 input
dtype. The GPU `torch._scaled_mm` path is not used by default. It is reachable
only through the explicit
`TorchFP8Linear.set_activation_quant_method("per_token")` opt-in, which makes
the layer **W8A8** with one activation scale per token. There is no per-tensor
activation mode, because it would make a row's output depend on its batch
neighbours. See [FP8 weight-only dispatch](fp8-weight-only-dispatch.md).

### GGUF block quantization

```python
from gptqmodel import BACKEND
from gptqmodel.quantization import GGUFConfig

qcfg = GGUFConfig(bits=4, format="q_k_m")
backend = BACKEND.GGUF_TORCH
```

For Q4_0, use `GGUFConfig(bits=4, format="q_0")`. GGUF formats define their own
block layout; do not carry GPTQ's `group_size` into this config. The example
uses GPT-QModel's native save/load workflow. Consult the
[GGUF compatibility notes](prism-bonsai-gguf.md) for tensor types and interoperability.

### BitsAndBytes NF4, FP4, or INT8

```python
import torch
from gptqmodel import BACKEND
from gptqmodel.quantization import BitsAndBytesConfig

qcfg = BitsAndBytesConfig(bits=4, format="nf4", compress_statistics=False)
backend = BACKEND.BITSANDBYTES
load_dtype = torch.float32
```

Install `bitsandbytes` in the same Python environment. For FP4 use
`BitsAndBytesConfig(bits=4, format="fp4", compress_statistics=False)`; for INT8 use
`BitsAndBytesConfig(bits=8)`. NF4 and FP4 are different weight codebooks from
GPTQ INT4 and from the experimental NVFP4 activation policy.

Keep the `load_dtype` override when inserting this block. The current native
loader can cast BitsAndBytes scale tensors to FP16, although BitsAndBytes
requires FP32 scales. Compressed 4-bit statistics can also cause a
`weight_quant_state` size mismatch on reload. This example avoids those paths
by leaving statistics uncompressed and reloading in FP32. Its reloaded model
therefore uses FP32 activations, rather than the W4A16 workflow above.

### Paro W4A16

```python
from gptqmodel import BACKEND
from gptqmodel.quantization import ParoConfig

qcfg = ParoConfig(bits=4, group_size=128)
backend = BACKEND.PARO_CUDA
```

Paro learns rotations during calibration. Budget for optimization time
and activation memory; see [optimization scopes and checkpointing](paro.md).
The CUDA recipe requires a compatible GPU and build toolchain.

### EXL3 variable bitrate

```python
from gptqmodel import BACKEND
from gptqmodel.quantization import EXL3Config

qcfg = EXL3Config(bits=4.0, codebook="mcg")
backend = BACKEND.EXL3_EXLLAMA_V3
```

Set `codebook="q4nx"` with `bits=2.5`, `3.0`, or `3.5` to use EXL3's Q4NX
codebook on NVIDIA CUDA. [Q4NX checkpoint layout and per-projection recipe](exl3-native-decode.md#q4nx)

Damping, seed and the scale-search range can be set for the model or for matching
modules, or chosen per module: see [EXL3 solver settings](exl3-solver-settings.md).

`bits` is a target average bitrate, not a uniform integer field width.
Quantization requires CUDA/HIP and the ExLlama V3 integration and its build
dependencies, including the Python package `pydantic`. After saving,
`BACKEND.EXL3_TORCH` is an alternative for inference;
it is not an EXL3 quantization backend.

### VPTQ vector codebooks

```python
from gptqmodel import BACKEND
from gptqmodel.quantization import VPTQConfig

qcfg = VPTQConfig(
    vector_lens=[-1, 8],
    num_centroids=[-1, 4096],
    num_res_centroids=[-1, 16],
)
backend = BACKEND.VPTQ_TORCH
```

This assigns 12 main index bits plus 4 residual index bits per 8-weight vector,
or nominally 2 bits per weight before codebook overhead. Read the
[VPTQ guide](vptq.md) for calibration coverage, codebook sizing, and runtime choices.

### AQLM additive codebooks

```python
from gptqmodel import BACKEND
from gptqmodel.quantization import AQLMConfig

qcfg = AQLMConfig(
    num_codebooks=2,
    nbits_per_codebook=8,
    in_group_size=8,
)
backend = BACKEND.AQLM_TORCH
```

This selects the 2-bit nominal 2x8 recipe. Supported
`(num_codebooks, nbits_per_codebook)` recipes are 1x8, 2x8, 1x16, and 2x12,
with `in_group_size` 8 or 16 when `(num_codebooks * nbits_per_codebook) /
in_group_size` is an integer in `{1, 2, 3}`. `bits` is derived from those
fields. The first version fixes `out_group_size=1`, `scale_nbits=0`, and
`codebook_value_nbits=16`.

The default solver profile uses paper Adam betas `(0.90, 0.95)`, a fixed
traversal order, fixed seeds, and deterministic top-k and stable sorting.
`optimizer_profile="reference"` selects betas `(0.0, 0.95)` with AMSGrad. The
2x12 recipe stores indices in `int16`, so its stored payload is about 4.066 BPW
on a 4096x4096 projection with FP16 codebooks and scales, not the nominal
3.0 BPW. Codebook and scale dtypes follow the model or checkpoint dtype.

Inference uses the portable `AQLMLinear` (`BACKEND.AQLM_TORCH`) on CPU, CUDA,
and ROCm, without a dedicated CUDA/ROCm lookup-sum kernel. Forward decodes
bounded output-row tiles without a persistent dense cache, and adds the bias
once after the wide accumulation. Load AQLM checkpoints with `GPTQModel.load`;
official Hugging Face AQLM base-layout checkpoints are readable, but GPT-QModel
native AQLM checkpoints are not claimed to load directly in plain Transformers.
No dense export is provided: `model_dequant` treats AQLM as undecodable. See
the [AQLM guide](aqlm.md) for the full layout, solver, and compatibility
contract.

### SpQR two-level affine

```python
from gptqmodel import BACKEND
from gptqmodel.quantization import SpQRConfig

qcfg = SpQRConfig(
    bits=3,
    group_size=16,
    row_group_size=16,
    outlier_relative_threshold=0.2,
    simplified_outliers=False,
)
backend = BACKEND.SPQR_TORCH
```

SpQR stores 3-bit first-level affine codes in fixed 16×16 tiles, quantizes the
tile scale and zero grids with a second 3-bit level plus FP16 parameters, and
keeps sparse outliers as absolute FP16 weights. `outlier_relative_threshold`
must be non-negative or `inf` (which disables sparse outliers). `desc_act` and
`sym` must be false, and dynamic overrides may only set `bits=3`. Load
`spqr-v1` checkpoints with
`GPTQModel.load`; Transformers, vLLM and SGLang do not read the layout. See
[SpQR](spqr.md).

### MACaQ MXFP4 W4A4

```python
from gptqmodel import BACKEND
from gptqmodel.quantization import MacaqConfig

qcfg = MacaqConfig(
    n_flip_iters=256,
    had_block=32,
    pre_alpha=0.5,
    activation_precision="w4a4",
)
backend = BACKEND.MACAQ_TRITON
```

MACaQ stores nibble-packed E2M1 weights with one E8M0 scale per 32 values and
applies the same D1 balance plus block-Hadamard transform to activations at
runtime. Use `BACKEND.MACAQ_TRITON` on CUDA for the native block-scaled GEMM;
`BACKEND.MACAQ_TORCH` is the portable path (CPU, ROCm, XPU, MPS). Set
`activation_precision="w4a16"` to keep bf16 activations. Use
`rounding="rne"` for OCP MXFP4 round-to-nearest-even at E2M1 midpoints; the
default preserves the upstream MACaQ reference tie behavior. See the
[MACaQ guide](macaq.md) for the recipe, kernel scope, and validation numbers.

### Experimental GPTQ INT4 with FP8 or NVFP4 activations

These require a separate workflow: explicit `activation` policy, supported Llama
decoder structure, packed INT4 layout, and compatible hardware. FP8 W4A requires
NVIDIA SM89+; NVFP4 requires GB10 / SM121. See the
[W4A workflow and activation policy reference](gptq-w4a-gb10.md)
and [accuracy measurements](gptq-w4a-accuracy-notes.md). Do not substitute
`bits=8` or `FP8Config` to enable activation quantization. These policies do not
imply that attention arithmetic or the KV cache is also entirely FP8/FP4.

## Validate quality and deploy

A successful `generate()` checks the save/load path; it does not establish
accuracy. Evaluate the original unquantized model and each quantized checkpoint
on the same held-out tasks, rendered prompts, token IDs, generation settings,
and dtype. Use the [evaluation example](https://github.com/ModelCloud/GPTQModel/wiki/Evaluation#evalution-the-current-benchmark-path)
to run task benchmarks. Compare memory use and latency separately from quality.
Evalution is an optional runtime dependency; use a release that matches the
installed `tokenicer`, for example `evalution>=0.0.22` with `tokenicer>=0.1.12`.
An older Evalution imports a `tokenicer` symbol that release removed.

Before deploying to vLLM, SGLang, or Transformers, check that runtime's supported
method, format, dtype, and hardware. Native GPT-QModel support does not imply
external-engine support. Use the [integration matrix](support-matrix.md#runtime-integrations)
and keep an engine's pinned dependencies in a separate environment.

## Explore the remaining features

| Goal | Configuration / guide |
| --- | --- |
| Use several GPUs or control calibration memory | [Multi-GPU quantization](multi_gpu_quantization.md) |
| Resume an interrupted job | [Quantization checkpoints](../checkpoint.md) |
| Mix weight precisions or exclude modules | [Recipe mixes](quantize-api.md#different-settings-for-different-parts) and [fused-module constraints](support-matrix.md#mixed-precision-and-fused-modules) |
| Describe quantization as staged rules | [Quantization protocol](quantization_protocol.md) |
| Requantize FP8/FP4 source modules or smooth weights | [Preprocessors](https://github.com/ModelCloud/GPTQModel/wiki/Rotation-Smoothing-and-Norm-Tuning#preprocessor-pipeline) |
| Improve GPTQ error compensation | [GPTAQ](https://github.com/ModelCloud/GPTQModel/wiki/Rotation-Smoothing-and-Norm-Tuning#foem-and-gptaq-correction), [FOEM](https://github.com/ModelCloud/GPTQModel/wiki/Rotation-Smoothing-and-Norm-Tuning#foem-and-gptaq-correction), [ResComp](rescomp.md), [JointQ](jointq.md), [Qronos](qronos.md), [MagR](magr.md) and [Astro](astro.md) for changes to the solve or its input weights |
| Recover quality with adapters or train LoRA | [EoRA](eora/README.md) and [PEFT](peft.md) |
| Handle sparse MoE calibration coverage | [MoE routing and fallback controls](https://github.com/ModelCloud/GPTQModel/wiki/Multimodal-and-MoE-Models#moe-configuration-and-examples) |
| Tune normalization after quantization | [Norm tuning](https://github.com/ModelCloud/GPTQModel/wiki/Rotation-Smoothing-and-Norm-Tuning#post-quantization-norm-tuning) |
| Quantize on Apple silicon | [Native MLX workflow](mlx-runtime.md) |
| Select, pack, or repack individual layer kernels | [HF packing API](hf_packing_api.md) |
| Change the on-disk shard layout | [Reshard a checkpoint](#reshard-a-checkpoint) |

If quantization runs out of memory, start with `batch_size=1`, shorter calibration
sequences, and the memory controls in the multi-GPU guide. If no kernel accepts a
checkpoint, inspect its method, format, bits, group size, symmetry, dtype, and
device together. Start with the matching Torch backend where available; merely
renaming the backend or editing checkpoint metadata cannot convert weights.

## Standalone PyTorch linear quantization and inference

For a dense PyTorch projection, `gptqmodel_torch` can convert FP16, BF16 or
FP32 weights to the asymmetric AWQ GEMM layout using groupwise round-to-nearest.
This path requires PyTorch. The save and reload example also uses safetensors.
It uses the production AWQ processor's affine grid, including finite endpoint
repair. Activation-aware calibration and whole-model loading use the model API.

```mermaid
flowchart LR
    A["Linear.weight"] --> Q["quantize_awq_weight"]
    Q --> P["pack_awq"]
    P --> S["safetensors"]
    S --> D["awq_linear"]
    D --> T["dequantize_gemm"]
    T --> L["functional.linear"]
    Q -->|invalid shape or nonfinite grid| E["ValueError"]
```

```python
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from gptqmodel_torch.awq import awq_linear
from gptqmodel_torch.awq_quantize import quantize_awq_weight

layer = torch.nn.Linear(128, 32)
layout = {"bits": 4, "group_size": 32}
packed = quantize_awq_weight(layer.weight, **layout)
save_file({**packed, "bias": layer.bias.detach()}, "projection.safetensors",
          metadata={name: str(value) for name, value in layout.items()})

with safe_open("projection.safetensors", framework="pt") as checkpoint:
    layout = {name: int(checkpoint.metadata()[name]) for name in ("bits", "group_size")}
    packed = {name: checkpoint.get_tensor(name) for name in checkpoint.keys()}
output = awq_linear(torch.randn(2, 128), **packed, **layout)
```

The group size must divide the input width, or be `-1` for one group per
output channel. Supported widths are 2 through 8 bits. The interleaved INT4
layout requires the output width to be a multiple of eight. `awq_linear`
decodes the projection for each call. Activations and optional bias use the
scale dtype.
