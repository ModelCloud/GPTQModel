# Checkpoint metadata and runtime decision contracts

This page records the contracts that decide whether a checkpoint is portable,
whether a tied `lm_head` may be quantized, when a failed `torch.compile` call
may fall back to eager, how a quantized module's buffer dtypes survive loading, and
which stream owns a cached quantization scratch tensor.

These are the hardening items from the 7.11 review. The CPU int4pack dispatch
contracts are documented separately in
[CPU and offload kernel dispatch](kernel-dispatch-cpu.md).

## 1. Checkpoint metadata

The layout planner resolves `ShardConfig` into a byte limit for each group of
tensors. The streaming writer takes `dst`, `meta`, and that `limit` and derives
filenames from a single `stem` (default `model`). For example, a group with
`stem="layer"` produces `layer.safetensors` or numbered files such as
`layer-00001-of-00002.safetensors`. The index records the resulting filenames.

| Mechanism | Before | After |
| --- | --- | --- |
| `offload_to_disk_path` in `meta` | published the quantizer's local `/tmp/gptqmodel_*` directory (`config.py:5396` before the change) | omitted; a loader chooses its own scratch directory |
| index `metadata.total_size` | summed on-disk safetensors file sizes, including headers and padding | sums `TensorSource.num_bytes` (`utils/model.py:4077`) |
| `ShardConfig.max_shard_size` units | every `KB`/`MB`/`GB` suffix meant 1024^n | `KB`/`MB`/`GB` are decimal, `KiB`/`MiB`/`GiB` are binary, bare `K`/`M`/`G` keep the historical binary meaning (`models/writer.py:226`) |

```mermaid
flowchart TD
    A["_save_quantized(state_dict)"] --> B["streaming_state_dict_to_shards"]
    B --> C["_plan_shards uses TensorSource.num_bytes"]
    B --> D["write or reuse each shard"]
    D --> E["index total_size = sum of entry.num_bytes"]
    A --> F["QuantizeConfig.to_dict"]
    F --> G["meta without offload_to_disk_path"]
    G --> H["portable quantize_config.json"]
    style E fill:#d1e7dd,stroke:#146c43,stroke-width:2px
    style H fill:#d1e7dd,stroke:#146c43,stroke-width:2px
```

`ShardConfig(max_shard_size="4GB")` therefore means `4_000_000_000` bytes, matching
Transformers, while `"4GiB"` means `4 * 1024^3`. A legacy checkpoint that
still contains `meta.offload_to_disk_path` keeps loading; the field is only
dropped on the next save.

## 2. Tied `lm_head`

A checkpoint may redundantly store `lm_head.weight` even though the model ties
the head to the input embedding (Qwen3 does this). The stored tensor is not
evidence of an independent head: the loader ties the parameters after
materialization.

```mermaid
flowchart TD
    A["QuantizeConfig.lm_head = True"] --> B["find_tied_parameters(model)"]
    B -- "shared parameter" --> R["NotImplementedError<br/>tied weights"]
    B -- "no shared parameter" --> C{"config or text_config<br/>tie_word_embeddings?"}
    C -- "no" --> Q["quantize the head"]
    C -- "yes" --> D{"_tied_weights_keys declares<br/>lm_head.weight?"}
    D -- "yes" --> R
    D -- "no" --> E{"lm_head weight is meta?"}
    E -- "no" --> Q
    E -- "yes" --> F{"checkpoint has<br/>lm_head.weight?"}
    F -- "no" --> R
    F -- "yes" --> Q
    style R fill:#f8d7da,stroke:#b02a37,stroke-width:2px
    style Q fill:#d1e7dd,stroke:#146c43,stroke-width:2px
```

The config check walks `text_config` / `get_text_config()` so a composite model
whose root config leaves `tie_word_embeddings` unset is still detected. The
checkpoint-tensor fallback remains for configs that do not declare tying.

### Pattern-based tensor ties

The runtime previously treated every unexpanded tie declaration as a literal
prefix. It now recognizes regular expressions, while simple paths still
match literal prefixes. This lets DiffusionGemma share corresponding
encoder and decoder layers from its single stored copy of each tensor.

```mermaid
flowchart LR
    D["Tie declarations"] --> M["Match literal paths or anchored patterns against tensor names"]
    M --> S["Sort and resolve source and target names"]
    S --> T["Bind the existing tensors to both model paths"]
```

## 3. `torch.compile` eager fallback

A deferred compiler failure may retry eagerly, but only when the failure is
demonstrably compiler-owned. A compiler-package frame is not enough: user code
can raise from a module whose file lives under `torch/_dynamo`.

```mermaid
flowchart TD
    A["compiled call raises exc"] --> B{"KeyboardInterrupt<br/>or SystemExit?"}
    B -- "yes" --> P["propagate"]
    B -- "no" --> C{"BackendCompilerFailed<br/>or TorchRuntimeError?"}
    C -- "yes" --> F["eager fallback"]
    C -- "no" --> D{"fullgraph?"}
    D -- "yes" --> P
    D -- "no" --> E{"TorchDynamoException<br/>in the cause chain?"}
    E -- "yes" --> F
    E -- "no" --> G{"innermost frame under<br/>_dynamo/_inductor/_functorch?"}
    G -- "no" --> P
    G -- "yes" --> H{"RuntimeError, or dynamo's<br/>Guard failed message?"}
    H -- "no" --> P
    H -- "yes" --> F
    style P fill:#f8d7da,stroke:#b02a37,stroke-width:2px
    style F fill:#d1e7dd,stroke:#146c43,stroke-width:2px
```

This keeps the #4094 guard-assertion fallback and inductor's closed-pool
`RuntimeError` while letting a `ValueError` or an unrelated `AssertionError`
raised from a compiler frame reach the caller.

## 4. Checkpoint buffer dtype

`weight_loader.load_checkpoint_in_model(dtype=...)` casts every floating buffer to
the model dtype. A quantized module's buffers are quantization state, not
activation operands: rounding QQQ's FP16 `s_group` / FP32 `s_channel` to BF16
changes the effective int8 weights, and rounding any scale changes the
dequantized weight. `load_checkpoint_in_model_then_tie_weights`
(`gptqmodel/utils/model.py`) therefore restores, from the checkpoint, every
persistent floating buffer a quantized module owns, except the ones the module
declares as activation-side operands. Introduced for #4458; the re-save shell
path also covers #4379 and #4452.

### Declaration

A module opts in by declaring `MODEL_DTYPE_BUFFERS`. `BaseQuantLinear` declares
`("bias",)`, so every kernel participates by default and new quantization
buffers load exactly without further code.

| Module | `MODEL_DTYPE_BUFFERS` | Why |
| --- | --- | --- |
| `BaseQuantLinear` (default) | `("bias",)` | the bias is added at the activation dtype |
| `AwqTorchLinear` | `()` | the bias is added after an FP32 reduction |
| `ParoLinear` | `("bias",)` | restores the default its `AwqTorchLinear` base drops; forward adds an activation-dtype runtime bias |
| `MacaqLinear` | `("BH", "pre_scale")` | Hadamard block and pre-scale are built in `compute_dtype` and multiply activations; the bias is added after the FP32 reduction |
| `TetraLinear` | `()` | the FP32 decode/rotation state and the bias are consumed after an FP32 reduction |
| `ExllamaV3Linear`, `ExllamaV3TorchLinear` | `()` | `suh`/`svh` must stay FP16 for the Hadamard kernels |
| `XLALinear` | `()` | a bias outside the BF16 grid is kept in FP32 and added after the wide reduction |

Format-specific overrides stay where they were: the loader still forces FP8,
GGUF, VPTQ and AllSpark biases plus the FP8 `weight_scale_inv` to FP32
(`fp32_bf16_buffer_names`), checks packed FP8 weights byte-exactly
(`packed_fp8_buffer_dtypes`), and restores the BitsAndBytes 4-bit state.
Names already chosen by those paths are not re-decided.

### Flow

```mermaid
flowchart TD
    A["weight_loader.load_checkpoint_in_model<br/>casts floating tensors to dtype"] --> B["_checkpoint_tensor_headers<br/>stored dtypes, read once"]
    B --> C["for each model.named_modules()"]
    C --> D{"module declares<br/>MODEL_DTYPE_BUFFERS?"}
    D -- "no, and not re-save shell" --> S["skip module"]
    D -- "yes, or re-save shell" --> E["for each persistent floating buffer<br/>in module._buffers"]
    E --> F{"name present in<br/>checkpoint headers?"}
    F -- "no: e.g. LoRA buffers" --> S2["skip buffer"]
    F -- "yes" --> G{"re-save shell?<br/>restore_checkpoint_buffer_dtypes"}
    G -- "yes" --> H{"loaded dtype !=<br/>checkpoint dtype?"}
    G -- "no" --> I{"buffer in MODEL_DTYPE_BUFFERS?"}
    I -- "yes" --> S2
    I -- "no" --> J{"_load_narrowed:<br/>cast can round?"}
    H -- "yes" --> R["_restore_checkpoint_buffers<br/>value at checkpoint dtype"]
    J -- "yes" --> R
    H -- "no" --> S2
    J -- "no: same dtype or exact widening" --> S2
    style R fill:#d1e7dd,stroke:#146c43,stroke-width:2px
```

`_load_narrowed` treats a cast as lossless only when
`torch.promote_types(checkpoint, loaded) == loaded` (for example a BF16 tensor
placed in an FP32 `keep_in_fp32_modules` slot). Float8 types do not promote, so
any float8 cast is treated as lossy and restored.

Iterating the model's own buffers, rather than the checkpoint's keys, is what
makes checkpoint tensors without a module harmless. Legacy Llama-2 GPTQ
checkpoints carry a per-layer `self_attn.rotary_emb.inv_freq` that current
Transformers no longer owns; the earlier key-driven loop called
`model.get_submodule()` on it and crashed `save()` (#4452).

### Before and after

| Mechanism (before, at `4bc0413`) | After |
| --- | --- |
| restore `scales` of any `BaseQuantLinear` unconditionally (`utils/model.py:3269-3276`) | every non-declared persistent floating quant buffer the load narrowed |
| restore Torch AWQ `scales`/`bias` by `QUANT_TYPE == "awq_torch"` (`utils/model.py:3277-3280`) | `AwqTorchLinear.MODEL_DTYPE_BUFFERS = ()` |
| restore every differing buffer for EXL3 loads only (`models/loader.py:3365`) | `ExllamaV3*Linear.MODEL_DTYPE_BUFFERS = ()`; loader flag removed |
| re-save shell: loop over checkpoint keys, `model.get_submodule(key)` (`utils/model.py:3305-3326`) | loop over model buffers; orphan keys are skipped |

### Coverage

Persistent floating buffers per format and what a BF16 load did with them when
the checkpoint stores them at another dtype.
`tests/test_checkpoint_quant_buffer_dtypes_4458.py` saves each module, loads it
at BF16 and checks every buffer against the safetensors bytes.

| Format / module | Floating buffers | Before | After |
| --- | --- | --- | --- |
| GPTQ `TorchLinear` | `scales` | restored | restored |
| AWQ `AwqTorchLinear` | `scales`, `bias` | restored | restored |
| QQQ `QQQTorchLinear` | `s_group` FP16, `s_channel` FP32 | **rounded to BF16** | restored |
| FP8 `TorchFP8Linear` | `weight` float8, `weight_scale_inv` FP32 | restored by loader lists | unchanged |
| GGUF `GGUFTorchLinear` | none besides `bias` | n/a | n/a |
| EXL3 `ExllamaV3TorchLinear` | `suh`, `svh`, `bias` | restored (EXL3 flag) | restored (declaration) |
| Paro `ParoLinear` | `scales`, `theta`, `channel_scales` | `theta`/`channel_scales` **rounded** | restored |
| MACaQ `MacaqLinear` | `BH`, `pre_scale`, `bias` | `bias` **rounded to BF16**; `BH`/`pre_scale` model dtype | `bias` restored; `BH`/`pre_scale` model dtype (declared) |
| VPTQ `VPTQLinear` | `weight_scale`, `weight_bias` | **rounded** | restored |
| BitsAndBytes 8-bit | `weight_scb` FP32 | **rounded to BF16** | restored |
| BitsAndBytes 4-bit | absmax / quant maps | restored | restored |

Parameters are outside this contract. Machete and Swordfish keep their scales
as parameters and the forward converts them to the activation dtype. Marlin
does too; its `bias` is a buffer and declares
`MODEL_DTYPE_BUFFERS = ()` because the kernel adds it to its FP32 accumulator.
VPTQ codebooks are `nn.Embedding` parameters allocated in the model dtype.

### Measured

Llama-3.2-1B-Instruct, 4-bit g128, BF16, wikitext-2 PPL over 80 windows of
BOS + 511 tokens, RTX 4090. The same checkpoint is reloaded before and after
the change.

| Checkpoint (kernel) | In-session PPL | Reload before | Reload after |
| --- | --- | --- | --- |
| QQQ (`QQQTorchLinear`) | 35.0052 | 35.5230 (224/224 scale tensors differ from the file) | 35.0052 |
| GPTQ (`TorchLinear`) | 34.6350 | 34.6350 | 34.6350, logits bit-identical |
| AWQ (`AwqTorchLinear`) | 21.6461 | 21.6461 | 21.6461, logits bit-identical |
| GPTQ / AWQ (Marlin, AUTO) | n/a | 34.3546 / 21.6463 | identical, logits bit-identical |

Re-saving `TheBloke/Llama-2-7B-GPTQ` raised
`AttributeError: LlamaAttention has no attribute rotary_emb` before; it now
writes 963 tensors, and the re-saved checkpoint's logits are bit-identical to
the original's.

## 5. Stream-scoped quantization scratch

`_uniform_column_group` caches a zero group index. `torch.zeros` queues its
fill on the creating stream, so a tensor created by one worker must not be
reused by a worker on another stream.

```mermaid
flowchart TD
    A["_uniform_column_group(count, device)"] --> B{"device.type is cuda?"}
    B -- "no" --> C["cache key stream = None"]
    B -- "yes" --> D["torch.cuda.current_stream(device)"]
    D --> E["cache key stream object"]
    C --> F["torch.zeros(count, int32)"]
    E --> F
    style F fill:#d1e7dd,stroke:#146c43,stroke-width:2px
```

The stream object is part of the cache key, which also keeps it alive while an
entry exists. Steady-state callers on one stream still hit the cache.

## 6. VPTQ per-channel normalization

With `enable_norm=True, norm_dim=0`, VPTQ divides each input channel by its own
scale: `W' = (W - b) / s`. The reconstruction error in the original space is
`e = D e'` with `D = diag(s)`, so error feedback must minimize
`e'^T (D H D) e'`.

```mermaid
flowchart LR
    A["W, H"] --> B["normalize per column<br/>W' = (W - b) / s"]
    B --> C["error feedback with<br/>D H D, D = diag(s)"]
    C --> D["de-normalize<br/>W_hat = W_hat' * s + b"]
    D --> E["report loss with the<br/>original H"]
    style C fill:#d1e7dd,stroke:#146c43,stroke-width:2px
```

Measured on a 16x32 Gaussian weight and a well-conditioned Hessian (seed 0,
`vector_lens=[-1, 4]`, 16 centroids, block size 8):

| Error-feedback Hessian | True Hessian-weighted loss |
| --- | --- |
| raw `H` (before) | 0.2602 |
| `D^-1 H D^-1` (wrong direction) | 0.3535 |
| `D H D` (this change) | 0.2200 |

The independent oracle in `tests/test_vptq.py` performs its own arithmetic and
matches the quantizer's codes exactly for the `norm` and `all` variants.

## 7. Derived wf shift tables after checkpoint assignment

`PackableQuantLinear` derives `wf_unsqueeze_zero` / `wf_unsqueeze_neg_one`
from `bits` and `pack_dtype`; they are non-persistent runtime metadata and
never appear in a checkpoint. `post_init` used to trust any existing slot, so
a slot materialized with `empty_like` (or rebuilt on a meta placeholder by an
older `_apply`) stayed garbage and the CPU repack/decode read wrong shifts.
#5788 stopped `_apply` from rebuilding the tables on meta; #5843 makes
`post_init` rebuild them from the assigned operands and keeps the meta guard
so a disk-offloaded module never gets tables on meta.

Before:

```mermaid
flowchart TD
    A["Transformers assigns checkpoint tensors"] --> B["post_init"]
    B --> C{"both wf slots present?"}
    C -- "yes" --> D["keep existing bytes<br/>uninitialized or meta"]
    C -- "no" --> E["_init_wf_unsqueeze_buffers"]
    D --> F["CPU repack and decode read wrong shifts"]
    classDef error fill:#f9d5d5,stroke:#af3b3b,color:#222
    class F error
```

After:

```mermaid
flowchart TD
    A["Transformers assigns checkpoint tensors"] --> B["post_init"]
    B --> C["_init_wf_unsqueeze_buffers(force=True)"]
    C --> D{"packed operands on meta?"}
    D -- "yes" --> E["keep live tables<br/>disk offload, #5788"]
    D -- "no" --> F["rebuild from bits and pack_dtype"]
    F --> G["CPU repack and decode read canonical shifts"]
    E --> G
    classDef good fill:#d1e7dd,stroke:#0f5132,color:#0f5132
    class G good
```

- `post_init` always regenerates the tables for materialized operands; the
  meta guard only skips the rebuild while `qweight`/`g_idx` are offload
  placeholders.
- `_init_wf_unsqueeze_buffers()` without `force` keeps the historical lazy
  behavior for callers that build the tables on demand.
- `tests/test_hf_post_init_unpack_shift_5843.py` covers the 2/4/8-bit and
  continuous 3-bit tables, packed-forward parity, and the meta transition.

## 8. One checkpoint header read per load

`load_checkpoint_in_model_then_tie_weights` reads the safetensors headers once
with `_checkpoint_tensor_headers` (`{key: (shape, dtype name)}`; file,
directory or index, malformed shards skipped) and shares them with the legacy
`qzeros` sizing, the variable-buffer sizing and the section 4 dtype restore; a
key-converted temporary copy is read once more. Kernels name data-dependent
buffers in `VARIABLE_SHAPE_BUFFERS` (`NF12Linear`: `nf12_escapes`,
`nf12_exp_base`; `BitsAndBytesLinear`: `weight_quant_state`), replacing the
suffix list keyed by `QUANT_TYPE` (#6458).

```mermaid
flowchart TD
    A["_checkpoint_tensor_headers(checkpoint)"] --> Q["_prepare_legacy_qzeros_buffers"]
    A --> C{"converted copy?"}
    C -- "yes" --> H["_checkpoint_tensor_headers(converted)"] --> L["load_headers"]
    C -- "no" --> L
    L --> V["_prepare_variable_quant_buffers"]
    L --> D["checkpoint_dtypes for the dtype restore"]
    V --> K{"name in the owning module's<br/>VARIABLE_SHAPE_BUFFERS?"}
    K -- "yes" --> R["register_buffer at the stored shape"]
    K -- "no" --> S["unchanged: the loader checks the shape"]
    classDef error fill:#f9d5d5,stroke:#af3b3b,color:#222
    class S error
```

## Not in scope

Auto-detected module trees still require calibration data that exercises every
discovered branch. A text-only calibration of a multimodal model must pass an
explicit text-only `module_tree`; silently leaving a vision tower unquantized
would publish a partially quantized checkpoint.
