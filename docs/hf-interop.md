# Hugging Face interoperability

GPT-QModel checkpoints are consumed by three different loaders: its own
`GPTQModel.load`, Hugging Face Transformers (directly or through Optimum), and
vLLM/SGLang. The three disagree about module structure, key spelling, and which
modules are quantized. This page describes the contracts that keep them
consistent.

## 1. Loader contract

GPT-QModel never patches, monkeypatches or registers into Transformers, the
HF ecosystem (Optimum, OpenVINO, safetensors, `huggingface_hub`) or other
libraries (Accelerate, torch, Triton), not even temporarily or
scoped.
`tests/test_transformers_unpatched.py` snapshots the quantizer registries, the
GPTQ/AWQ quantizers, Transformers' GGUF modules,
`PreTrainedModel`, `torch.nn.init` and `safetensors.torch` (plus Optimum and
OpenVINO when installed) before and after import, native load, port build and
`GPTQModel.load`, and fails on any difference.

Transformers, Optimum and PEFT call GPT-QModel for GPTQ and AWQ support.
PEFT also identifies packed layers through `BaseQuantLinear`. Applications
do not register these integrations with GPT-QModel.

| Entry point | Module | Called by |
| --- | --- | --- |
| `hf_select_quant_linear`, `hf_select_quant_linear_v2` | `gptqmodel/utils/importer.py` | Transformers/Optimum layer replacement |
| `hf_gptqmodel_post_init` | `gptqmodel/utils/model.py` | Post-weight-load kernel init |
| `hf_convert_gptq_v1_to_v2_format`, `hf_convert_gptq_v2_to_v1_format` | `gptqmodel/utils/model.py` | GPTQ v1/v2 zero-point conversion |
| `hf_pack_layer`, `hf_repack_layer`, `hf_post_init`, `hf_check_packing_feasibility`, `hf_check_best_packing_format` | `gptqmodel/utils/packing.py` | Packing APIs |

A plain GPTQ or AWQ checkpoint in Transformers' own module layout, without
GPT-QModel-only features, therefore still loads through
`AutoModelForCausalLM.from_pretrained` exactly as upstream implements it.
Third-party Hub exports are usually in that layout.

GPT-QModel's own exports are not. They store canonical run-time module names
where those differ from Transformers' (Llama's `self_attn.q_proj` is saved as
`self_attn.q`, `mlp.gate_proj` as `mlp.gate`, `embed_tokens` as
`token_embedding`; see [MODELING_VOCABULARY.md](../MODELING_VOCABULARY.md)).
Transformers' modeling does not declare those names, so it reports the saved
tensors as unexpected and randomly initializes the modules they belong to. An
EoRA adapter exported with the checkpoint uses the same run-time names, in its
tensor keys and in `target_modules`; `dynamic` rules that select adapter
modules must name them the same way (`.*\.mlp\.gate$`, not `.*\.gate_proj.*`,
which matches nothing). Attach the adapter with
`GPTQModel.load(..., adapter=...)` or with PEFT on the loaded model
([PEFT](peft.md#gpt-qmodel-checkpoints-and-eora-adapters)).

Upstream loaders also replace `nn.Linear` modules only, from the *global*
quantization config, so they cannot read:

- per-module `dynamic` `bits`/`group_size` overrides;
- per-expert MoE tensors (`experts.<n>.*.qweight`), which Transformers 5 reports
  as UNEXPECTED while the fused 3-D experts stay randomly initialized;
- structural rewrites (fused or defused blocks);
- GPT-QModel-only `quant_method` names (section 5).

Load GPT-QModel exports and such checkpoints with `GPTQModel.load`.

```mermaid
flowchart TD
    A["GPTQ/AWQ checkpoint"] --> B{"loader"}
    B -->|"GPTQModel.load"| C["package-owned port, manifest-driven module build"]
    C --> D["run-time names, dynamic, per-expert, rewrites and GPT-QModel-only formats honoured"]
    B -->|"AutoModelForCausalLM.from_pretrained"| E{"Transformers module names, standard gptq/awq, no GPT-QModel-only features?"}
    E -->|"yes"| F["upstream GPTQ/AWQ path calls hf_select_quant_linear* / hf_gptqmodel_post_init"]
    E -->|"no"| G["unsupported: global config, dropped tensors or random init"]
    style D fill:#d9f2d9,stroke:#2e7d32
    style G fill:#f8d7da,stroke:#b02a37
```

The writer reports these hazards at save time through `hf_compat_warnings`
(`gptqmodel/models/writer.py`): per-expert quantized modules, `dynamic` AWQ,
`lm_head=True`, 8-bit AWQ, packed GGUF and every GPT-QModel-only
`quant_method`. Each warning names `GPTQModel.load` (or vLLM where it applies)
as the loader.

## 2. Legacy checkpoint key layouts

Transformers 4.x checkpoints of Qwen2-VL, Qwen2.5-VL, LLaVA, and similar
multimodal families store language weights under `model.layers.*` and vision
weights under `visual.*`. Transformers 5 exposes them as
`model.language_model.layers.*` and `model.visual.*`.

The CheckpointSource quantization path already applied the model's checkpoint
conversion map. The quantized load path did not, so `GPTQModel.load` rejected
the checkpoint as missing every `qweight`.

```mermaid
flowchart LR
    A["checkpoint key: model.layers.0.mlp.down_proj.qweight"] --> B["HF checkpoint conversion map"]
    B --> C["runtime key: model.language_model.layers.0.mlp.down_proj.qweight"]
    D["checkpoint key: visual.blocks.0.attn.qkv.weight"] --> B
    B --> E["runtime key: model.visual.blocks.0.attn.qkv.weight"]
    F["already-runtime key"] --> B
    B --> G["unchanged"]
    style G fill:#d1e7dd,stroke:#146c43
```

Model definitions use `CHECKPOINT_MAP` for runtime-to-checkpoint rules.
Set `checkpoint_map_type` to reuse the rules of another model type.
`CheckpointSource.load(..., checkpoint_map=rules)` accepts the resolved rules.
`CheckpointTranslator.convert_checkpoint_key(key, rules, to_runtime=True)`
applies the inverse rename when loading published keys.

`_checkpoint_key_converter` in `gptqmodel/models/loader.py` resolves the map
from the live model (`resolve_checkpoint_map`) unless a definition
declares `checkpoint_key_for_load` / `checkpoint_key_for_save` explicitly. The
converter is used in three places:

| Call site | Direction | Purpose |
| --- | --- | --- |
| `validate_checkpoint_qweights` | runtime to checkpoint | Accept the legacy spelling of a serialized module |
| v1 `load_weights` | checkpoint to runtime | Remap legacy keys before the checkpoint loader assigns tensors |
| non-v1 `load_weights` | checkpoint to runtime | Same, for AWQ/GPTQ_V2 and other formats |

The map is idempotent: a checkpoint already written with runtime keys does not
match the checkpoint-side patterns and passes through unchanged.

## 3. AWQ group-size divisibility

AWQ reshapes the input axis into fixed-size groups during the weight mean, clip
search, pseudo-quantization, and packing. A module whose `in_features` is not a
multiple of `group_size` cannot be quantized as-is. The failure used to surface
only after the whole calibration pass.

```mermaid
flowchart TD
    A["AWQProcessor.__init__"] --> B["_ensure_group_size_divisibility"]
    B --> C{"in_features divisible by configured group_size"}
    C -->|"yes"| D["keep the configured value"]
    C -->|"no"| E["_largest_supported_group_divisor"]
    E --> F["pick largest supported divisor, else -1 per-channel"]
    F --> G["prepend exact dynamic override"]
    G --> H["calibration, staging, packing, save, reload all resolve the same value"]
    style G fill:#cfe2ff,stroke:#084298
```

Phi-tiny-MoE has `intermediate_size=448`. With `group_size=128` the processor
now resolves 64 (448 is 7 x 64) before calibration and records it in
`dynamic`, so the checkpoint reloads with the same layout. The warning names
each retuned module.

## 4. Saved config `auto_map`

`resolve_trust_remote_code` (`gptqmodel/utils/loading.py`) turns remote code off for
model types owned by a package definition or the package's native config
registry. For those types the writer does not copy `configuration_*.py` /
`modeling_*.py` and removes the source `auto_map`, except that a package-owned
multimodal/processor port keeps its released `auto_map` and copied Python files
so external `AutoConfig` can resolve it. An `auto_map` left on an export whose
Python files were not copied makes
`AutoConfig.from_pretrained(out, trust_remote_code=True)` point at missing
files.

```mermaid
flowchart TD
    A["source config.json with auto_map"] --> B{"package-owned port?"}
    B -->|"text/config port"| D["drop auto_map; do not copy .py files"]
    B -->|"multimodal/processor port"| C["keep auto_map and copy .py files"]
    B -->|"no"| T{"trust_remote_code?"}
    T -->|"yes"| C
    T -->|"no"| D
    style D fill:#d1e7dd,stroke:#146c43
    style C fill:#d1e7dd,stroke:#146c43
```

Both save paths apply the rule: `_save_model_configs_without_weights` (normal
quantized save) and `_save_module_replacements` (module-replacement save).

## 5. GPT-QModel-only `quant_method`

Transformers resolves a checkpoint's `quantization_config.quant_method`
through `AUTO_QUANTIZATION_CONFIG_MAPPING` / `AUTO_QUANTIZER_MAPPING`. For an
unknown name, `supports_quant_method` only warns
`Unknown quantization type, got <name> ... skip the quantization` and
`from_pretrained` then random-initializes every linear layer. GPT-QModel
publishes several layouts Transformers does not implement (`bitsandbytes`,
`exl3`, `qqq`, `paro`, `macaq`, `nf12`, `tt-blockfloat`) plus the
deliberate `gptqmodel_gguf` and `gptqmodel_sinq` aliases. The plain `sinq`
name is owned by Transformers 5.23's `SinqHfQuantizer`, which expects the
official `W_q` / `meta` layout, so GPT-QModel publishes the non-colliding
`gptqmodel_sinq` alias instead. FP8 has no alias: a loaded production FP8
checkpoint keeps its own `quant_method: "fp8"`, which Transformers implements.
SINQ checkpoints also write
`"gptqmodel": {"load_with": "GPTQModel.load", "hf_compatible": false}` to
`config.json` and `quantize_config.json` so a reader can detect the required
loader without guessing from `quant_method` alone.

GPT-QModel registers no refusing quantizer for these names: plain Transformers
keeps its own warn-and-random-init behaviour. The names live in the single
table `REFUSED_HF_QUANT_METHODS` (`gptqmodel/_quant_methods.py`), and the
writer emits an `hf_compat_warnings` entry for each one at save time, naming
`GPTQModel.load` (`refused_hf_load_remedy`) as the loader.

```mermaid
flowchart TD
    S["save: _serialize_export_quant_method"] --> W["hf_compat_warnings names GPTQModel.load"]
    S --> G["AutoModelForCausalLM.from_pretrained"]
    G --> H["AutoHfQuantizer.from_config"]
    H --> I{"quant_method known to Transformers?"}
    I -- no --> J["warn and skip quantization<br/>random Linear weights"]
    I -- yes --> K["Transformers' own quantizer"]
    S --> L["GPTQModel.load"]
    L --> M["GPT-QModel kernel for the layout"]
    style J fill:#f8d7da,stroke:#b02a37
    style M fill:#d9f2d9,stroke:#2e7d32
```

GPT-QModel no longer writes FP8 checkpoints: FP8 is load-only, and the
checkpoints it loads are production FP8 (`FineGrainedFP8`, DeepSeek/Qwen block
scales, NVIDIA ModelOpt, MXFP8, NVFP8) that publish the standard `fp8` name.
`_serialize_export_quant_method` therefore has to special-case GGUF and SINQ.
Transformers 5 registers `bitsandbytes_4bit` and `bitsandbytes_8bit`, not the
plain `bitsandbytes` that GPT-QModel writes, so that name is in the table like
the other GPT-QModel-only layouts. The per-format table also appears in
[the MACaQ page](macaq.md#transformers-interop).

| Situation | Behaviour |
| --- | --- |
| Checkpoint with `quant_method: exl3` in plain Transformers | warning + random Linear weights (Transformers' own behaviour) |
| Checkpoint with `quant_method: gptqmodel_sinq` in plain Transformers | warning + random Linear weights; `SinqHfQuantizer` is not selected |
| Checkpoint with `quant_method: sinq` in plain Transformers | `SinqHfQuantizer`, which expects the official `W_q` / `meta` layout |
| Same checkpoint through `GPTQModel.load` | loads |
| `quant_method` Transformers already implements | its own quantizer |
| save of a GPT-QModel-only layout | `hf_compat_warnings` entry naming `GPTQModel.load` |

## 6. Keyword `device_map` and `max_memory`

Transformers calls the quantizer's layer replacement *before* it resolves
`device_map="auto"` from `max_memory`, and it never forwards `max_memory` to
the quantizer. `hf_select_quant_linear{,_v2}` therefore receive an unresolved
Accelerate-style keyword, not a placement.

Previously `hf_normalize_device_device_map` expanded the keyword to every
visible GPU and validated the result, so on a host whose GPUs span
compute-capability groups the load was refused before `max_memory` was
considered, even when the budget named one card. `GPTQModel.load` resolves the
budget itself (#4632/#4747).

`hf_normalize_device_device_map` now normalizes an Accelerate-style keyword to the
accelerator *family* (`defer_keyword_placement`) instead of a concrete ordinal
(#5084). A family selector makes kernel selection validate the candidate
against every visible device, so whichever card the budget names is served; a
homogeneous host keeps the concrete expansion, so kernel choice there is
unchanged. An explicit mixed-capability map is still refused up front.

```mermaid
flowchart TD
    A["from_pretrained device_map=auto max_memory N card"] --> B["hf_select_quant_linear* device_map=auto"]
    B --> C{"host spans capability groups?"}
    C -->|"no"| D["expand to every visible GPU"]
    C -->|"yes"| E["keep accelerator family"]
    D --> F["kernel valid on every expanded GPU"]
    E --> G["kernel valid on every visible GPU"]
    F --> H["Transformers resolves max_memory and dispatches"]
    G --> H
```

| Situation | Behaviour |
| --- | --- |
| `device_map="auto", max_memory={1: ...}` on a mixed host | Kernel selection is not refused before the budget applies |
| Homogeneous host, any keyword | One kernel for all visible GPUs |
| Explicit `device_map={"": "cuda:0", "model.layers.1": "cuda:1"}` on a mixed host | `ValueError`, refused up front |

GPT-QModel no longer hooks the Transformers load after dispatch, so a
*resolved* mixed-capability `hf_device_map` is not refused on that path.

### Post-dispatch reselection for CPU/disk offload

Transformers dispatches before it calls `hf_gptqmodel_post_init`, so AUTO can
still hold `MarlinLinear` / `AwqMarlinLinear` on layers that Accelerate then
offloads to CPU or disk. The bridge recognizes Accelerate's offload hooks and
weights maps as well as `gptqmodel.weight_loader`'s (`_hook_types`), because a
plain-Transformers `device_map` load is dispatched by Accelerate while
`GPTQModel.load` uses its own placement (see
[WeightLoader: Accelerate scope](weight-loader.md#accelerate-scope)). Marlin's `post_init` needs resident CUDA tensors and
a writable in-memory snapshot, so the bridge reinterprets only the layers that
cannot initialize; all-GPU layers and the writable CPU snapshot path (#5022)
stay on Marlin (#6152).

```mermaid
flowchart TD
    A["hf_gptqmodel_post_init after dispatch"] --> B{"kernel declares<br/>OFFLOAD_REPLACEMENT?"}
    B -->|"no"| C["shared gptqmodel_post_init"]
    B -->|"yes"| D{"resolved placement cpu or disk?"}
    D -->|"no"| C
    D -->|"yes"| E{"payload is meta?"}
    E -->|"no"| F["swap to CPU Torch kernel"]
    E -->|"yes"| G{"writable in-memory snapshot?"}
    G -->|"yes"| H["keep Marlin and repack snapshot"]
    G -->|"no"| I["convert v1 qzeros and swap to Triton/Torch"]
    F --> C
    H --> C
    I --> C
    style C fill:#d9f2d9,stroke:#2e7d32
    style H fill:#d9f2d9,stroke:#2e7d32
    style I fill:#d9f2d9,stroke:#2e7d32
```

| Situation | Behaviour |
| --- | --- |
| All-GPU resolved map | Marlin kept |
| CPU-mapped layer with a writable in-memory snapshot | Marlin kept; #5022 repacks the snapshot |
| Disk-backed layer | v1 qzeros converted into the map; layer swapped to `TritonV2Linear` / `AwqGEMMTritonLinear` |
| All-CPU resident map, no dispatch hook | Layer swapped to `TorchLinear` / `AwqTorchLinear` |
| Explicit `BACKEND.MARLIN` on a GPU-resident map | Marlin kept |

The v1-to-v2 zero-point conversion runs in Optimum before this bridge, but an
offloaded layer is meta then and the in-place `qzeros` copy is a no-op. The
bridge converts the materialized tensor and publishes it back into the offload
map, moving a disk-backed `qzeros` entry into the loader's writable in-memory
state. The disk file itself is never rewritten.

## 7. Per-layer shape and kernel validation

Both public selectors only normalize their own arguments and then share one
body, `_hf_select` (`gptqmodel/utils/importer.py`). Each keeps its argument
errors and their order; everything after normalization is the same code.

```mermaid
flowchart TD
    V1["hf_select_quant_linear"] --> N1["GPTQ only, FORMAT(checkpoint_format.lower())<br/>pack_dtype int32, no dtype, meta pack_dtype ignored"]
    V2["hf_select_quant_linear_v2"] --> N2["method and format enums, dtype, meta pack_dtype<br/>GEMV_FAST and llm-awq int16, zero_point sets sym"]
    N1 --> S["_hf_select"]
    N2 --> S
    S --> D["no dtype: _hf_default_activation_dtype"]
    D --> P["_hf_pack_backend"]
    P --> Q["select_quant_linear"]
    Q --> W["_shape_safe_gptq_selection<br/>GPTQ legacy qzeros wrapper"]
    N1 -.->|"bad format"| E["ValueError"]
    N2 -.->|"bad method, format or dtype"| E
    style E fill:#f8d7da,stroke:#b02a37
```

`hf_select_quant_linear{,_v2}` return one kernel class for every replaced
layer, so a kernel whose constructor rejects some widths can only be chosen
safely when the caller passes the width it is about to build. The bridge
accepts `in_features` (and `out_features`) and forwards them to
`BaseQuantLinear.validate`, which is the same check `GPTQModel.load` applies per
module.

`PackedGroupedQuantLinear.validate` checks `in_features % group_size == 0`
unless the kernel pads a partial group, but it can only run that check when a
width is supplied. A shape-blind bridge call therefore cannot prove that the
class it returns can build every layer it replaces. `MarlinLinear` has the
highest AUTO rank, so the old path returned it even for SmolLM2 (hidden 576,
`group_size=128`), and its constructor raised during layer replacement
(#6149). The bridge now refuses that selection instead of guessing.

Upstream quantizers already know the shape at replacement time: Optimum's
`_replace_by_quant_layers` reads `layer.in_features` to build the layer, then
constructs the class it selected earlier. They do not pass it yet, so that
remains an upstream gap; `GPTQModel.load` is unaffected because it validates
each module shape directly.

Before (#6149):

```mermaid
flowchart TD
    A["hf_select_quant_linear* without in_features"] --> B["shape-blind AUTO rank"]
    B --> C["MarlinLinear returned"]
    C --> D["MarlinLinear.__init__ rejects in_features=576, group_size=128"]
    style D fill:#f8d7da,stroke:#b02a37
```

After:

```mermaid
flowchart TD
    A["hf_select_quant_linear*"] --> B{"in_features supplied?"}
    B -->|"yes"| C["validate_quant_linear(in_features=...)"]
    C --> D{"in_features % group_size == 0?"}
    D -->|"yes"| E["MarlinLinear eligible"]
    D -->|"no"| F["skip Marlin; TritonV2Linear / TorchLinear"]
    B -->|"no"| G{"selected kernel is grouped, non-auto-padding, group_size != -1?"}
    G -->|"yes"| H["ValueError naming in_features / out_features and the upstream caller"]
    G -->|"no"| I["return the shape-safe kernel (auto-padding, or group_size=-1)"]
    style H fill:#f8d7da,stroke:#b02a37
    style I fill:#d9f2d9,stroke:#2e7d32
```

| Situation | Before | After |
| --- | --- | --- |
| No `in_features`, AUTO selects `MarlinLinear` (`group_size != -1`) | Marlin returned; constructor raises for a partial group | `ValueError` names the missing `in_features`/`out_features`, `MarlinLinear`, the group size and the upstream caller |
| No `in_features`, AUTO selects an auto-padding kernel (e.g. `TritonV2Linear`) | Kernel returned | Unchanged; the kernel pads a partial group |
| No `in_features`, `group_size=-1` | Marlin returned | Unchanged; per-channel encoding has no partial-group contract |
| Divisible `in_features` | Marlin (or the highest-ranked eligible kernel) | Unchanged |
| Partial-group `in_features` | Marlin skipped; `TritonV2Linear` / `TorchLinear` returned | Unchanged |

The refusal is scoped to the bridge: internal `select_quant_linear` callers
that pass per-module shapes (the `GPTQModel.load` path) keep their existing
validation. `hf_check_packing_feasibility` remains a non-raising probe and
keeps its shape-blind `bool(candidates)` contract when no width is supplied.

## Failure contract

| Condition | Behaviour |
| --- | --- |
| Native MoE / `dynamic` / GPT-QModel-only checkpoint loaded by plain Transformers | Unsupported; save-time `hf_compat_warnings` names `GPTQModel.load` |
| GPT-QModel export with run-time module names loaded by plain Transformers | Unsupported: renamed tensors are unexpected and their modules randomly initialized; use `GPTQModel.load` |
| Legacy-layout quantized VL checkpoint | Keys remapped; checkpoint loads and runs |
| AWQ module with non-divisible `in_features` | Retuned group size before calibration |
| AWQ `qzeros` or `scales` shape differs from the built module | `GPTQModel.load` rejects the mismatch for grouped and per-channel checkpoints |
| Native save of a source with `auto_map` | `auto_map` removed; config loads natively |
| Keyword `max_memory` budget on a mixed-capability host | Kernel selection is not refused before the budget applies |
| Bridge called without `in_features` and the selected kernel needs a width to prove `in_features % group_size == 0` | `ValueError` naming `in_features`/`out_features`; the caller must pass the layer shape or use `GPTQModel.load` |

## Tests

| Test | Invariant |
| --- | --- |
| `tests/test_transformers_unpatched.py` | Import, native load, port build, disk offload and `GPTQModel.load` leave Transformers, the HF ecosystem, Accelerate, torch.nn, Triton and every loaded model class unpatched |
| `tests/test_checkpoint_compat.py::test_hf_compat_warning_for_defused_moe_checkpoint` | Per-expert saves warn |
| `tests/test_checkpoint_compat.py::test_hf_compat_warning_for_dynamic_awq` | `dynamic` AWQ saves warn |
| `tests/test_checkpoint_compat.py::test_hf_compat_warning_for_every_gptqmodel_only_method` | Save-time warnings name every table entry |
| `tests/test_checkpoint_compat.py::test_saved_config_drops_auto_map_when_remote_code_is_not_copied` | `auto_map` is dropped only when `.py` files are not copied |
| `tests/test_legacy_vl_checkpoint_load.py` | Legacy keys convert both directions and a real legacy VL checkpoint loads |
| `tests/test_awq_dynamic_group_size.py::test_awq_retunes_group_size_before_calibration_for_non_divisible_in_features` | 448-wide AWQ module retunes to 64 before the weight-mean step |
| `tests/test_awq_native_shape_guard_5345.py` | Valid grouped and per-channel buffers load, and a shape mismatch in either buffer raises |
| `tests/test_hf_bridge_mixed_capability_5084.py` | A keyword map is not validated before `max_memory`; an explicit mixed map is |
| `tests/test_hf_packing_api.py::test_hf_bridge_forwards_in_features_to_kernel_validation` | `in_features` reaches kernel validation; Marlin is skipped for a partial group and kept for a divisible width |
| `tests/test_hf_bridge_missing_shape_6149.py` | Without `in_features`, an unvalidatable Marlin selection raises an actionable `ValueError`; a supplied width and `group_size=-1` keep their previous selection |
| `tests/test_hf_bridge_cpu_offload_5022.py::test_hf_post_init_all_cpu_reselects_marlin` | An all-CPU map swaps Marlin for the CPU Torch kernel for GPTQ and AWQ |
| `tests/test_hf_bridge_cpu_offload_5022.py::test_hf_post_init_disk_offloaded_marlin_reselects` | A disk-backed map swaps Marlin, materializes from the real map and restores meta |
| `tests/test_hf_bridge_cpu_offload_5022.py::test_hf_post_init_disk_offload_converts_v1_qzeros` | A v1 checkpoint's disk-backed `qzeros` reach the map as v2 words |
| `tests/test_hf_bridge_cpu_offload_5022.py::test_hf_post_init_cpu_snapshot_converts_v1_qzeros_before_repack` | The kept-Marlin CPU snapshot is repacked from converted v2 words |
| `tests/test_hf_bridge_cpu_offload_5022.py::test_hf_reselect_keeps_all_gpu_marlin` | An all-GPU map keeps Marlin |
| `tests/test_hf_bridge_cpu_offload_5022.py::test_hf_reselect_keeps_writable_cpu_offload_snapshot` | The #5022 in-memory snapshot path keeps Marlin |
