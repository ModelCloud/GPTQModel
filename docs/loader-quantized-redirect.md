<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Loading and saving checkpoints

Use `src` to read a checkpoint and `dst` to write one. The same calls work
for dense and packed models. Pass `quantization=` to prepare a model for
quantization. Packed checkpoints supply their own settings.
Options after `src` and `dst` are keyword-only. For a gated repository, pass
`auth=os.environ["HF_TOKEN"]` to supply a credential string. Omit `auth`
to use the Hub client’s default credential handling.
Use [`dtypes=`](#weight-storage-and-compute) for mixed precision. Saves default to flat output. Import
`SaveConfig` and `ShardConfig` from `gptqmodel` to select a layout and size limit, for example
`model.save(dst="./output", config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="4GB")))`.
Use `layout="single"` for a single file or `layout="per_layer"` for layer directories.
An explicit `ShardConfig()` groups non-layer tensors in one `global.safetensors`.
Pass `config=SaveConfig(meta={"author": "ModelCloud"})` to add custom safetensors header fields.


For a dense text model, save the tokenizer alongside the weights so the
export can be loaded on its own. For a multimodal model, save its processor
as well. The packed checkpoint writer already saves the attached assets.

```python
from gptqmodel import GPTQModel, Tokenizer

model = GPTQModel.load(src="./checkpoint")
model.save(dst="./export")
Tokenizer.load(src="./checkpoint").save(dst="./export")
reloaded = GPTQModel.load(src="./export")
```

| Operation | Keyword migration |
| --- | --- |
| Model, config, tokenizer, processor and adapter loading | Replace `model_id_or_path=`, `path=`, `directory=` or `model_local_path=` with `src=` |
| Quantization config loading | Replace `save_dir=` with `src=` |
| Saving checkpoints and assets | Replace `save_dir=`, `save_directory=`, `path=` or `directory=` with `dst=` |
| MLX quantization | Use `GPTQModel.quantize_mlx(src=..., dst=...)` |
| Adapter generation | Use `src=` for the reference model and `packed=` for the checkpoint to compare |

The old keywords have been removed. Positional load and save calls keep
their argument order. A loader that requires local files still needs a
local directory. The checkpoint format is unchanged.

```mermaid
flowchart TD
    A["GPTQModel.load"] --> B[Resolve selection and inspect configuration]
    B --> C{Packed checkpoint?}
    C -- Yes --> D{Source options supplied?}
    D -- Yes --> E[Reject conflicting options]
    D -- No --> F[Build shell and load packed tensors]
    C -- No --> G[Load source with requested policy]
    G --> H[Model wrapper]
    F --> H
    H --> I["model.save"]
    I --> J{Model state}
    J -- Dense --> K[Write network checkpoint]
    J -- Packed --> L[Write packed projections]
    J -- Replaced endpoints --> M[Preserve packed endpoints and remaining tensors]
```

The selected revision and subfolder travel with the model. A native FP8 or
NVFP4 source can be decoded for a new quantization request. Native GGUF
inspection can select the packed strategy inside the model definition.
An already packed checkpoint rejects a new quantization config or a
non-default source profile. Remote adapter options require a packed load.

For configuration-only access, call `QuantizeConfig.load(src=directory)` and
`config.save(dst=directory)`. Models use `LocalModelLoader.build(config)` for
an unpopulated shell and `LocalModelLoader.load(src=path)` for a populated model.
Downstream Transformers callers continue to own their own integration APIs.

Load individual assets from a local directory without constructing the network.
Use a checkpoint with processor metadata for the processor example.
For private tokenizers, call `Tokenizer.load(src=repo_id, auth=credential)`. Definition loaders also accept `loader.load_tokenizer(src=repo_id, auth=credential)`. Pass a non-empty credential string or omit `auth`.

For a private configuration, call `ModelConfig.load(src=repo_id, auth=credential)`. Native configuration classes use the same arguments. The loader consumes the credential during file resolution and excludes it from the saved configuration and unused options.

For private repositories, pass a non-empty credential string with `Processor.load(src=repo_id, auth=credential)`. The processor forwards it to nested tokenizer and media downloads. Native image processors, video processors, and audio feature extractors also accept `load(src=repo_id, auth=credential)` directly.

```python
from gptqmodel import ModelConfig, Processor, Tokenizer

directory = "./checkpoint"
output = "./export"
config = ModelConfig.load(src=directory)
tokenizer = Tokenizer.load(src=directory)
processor = Processor.load(src=directory, config=config, tokenizer=tokenizer)
config.save(dst=output)
processor.save(dst=output)
```

### Checkpoint selection, permissions and offload

Previously, `GPTQModel.load` forwarded individual Hub and trust keywords.
It now rejects them before reading the checkpoint, even for `None`.
Import `HubConfig` and `RemoteCodeConfig` from `gptqmodel`, and `Placement`
from `gptqmodel.weight_loader`. Keep `src`, `auth`, `dtypes`, `placement`, `backend`
and `quantization` on the load call.

| Former load keyword | Current spelling |
| --- | --- |
| `revision`, `subfolder`, `cache_dir` | `hub=HubConfig(revision="v1", subfolder="packed", cache_dir="/models")` |
| `local_files_only`, `force_download` | `HubConfig(offline=True)` or `HubConfig(force=True)` |
| Snapshot controls such as `max_workers` | `HubConfig(max_workers=4)` |
| `trust_remote_code`, `tokenizer_trust_remote_code` | `remote=RemoteCodeConfig(model=False, tokenizer=False)` |
| `code_revision` | `RemoteCodeConfig(revision="code-ref")` for model code |
| `offload_dir` | `placement=PlacementConfig(plan=Placement({"": "cpu", "model.layers.0": "disk>cpu"}, offload_dir="/tmp/offload"))` |

Omit `remote` to deny both permissions. Enabling one never enables the other.
Checkpoint Python also requires the [existing safety bypass](trust-remote-code-isolation.md).
A model code revision is separate from the weights revision. Package-owned
implementations continue to ignore checkpoint Python.

Use `HubConfig(revision=...)` for a commit pin. Remove `_commit_hash`,
`resume_download`, `proxies`, `_fast_init`, `low_cpu_mem_usage`, `weights_only`
and `use_safetensors`. The loader controls initialization and safe weight loading.

```mermaid
flowchart LR
    A[Load arguments] --> B{Legacy keyword?}
    B -->|Yes| C[TypeError before I/O]
    B -->|No| D[Validate typed controls]
    D --> E[Select one checkpoint]
    E --> F[Resolve model and tokenizer permissions separately]
    F --> G[Load dense or packed weights]
    G --> H[Bind placement with its offload directory]
```

### Weight storage and compute

Previously, a single `dtype=` controlled both model construction and floating
weight conversion. It remains available during migration and emits a
`DeprecationWarning`. Pass either that keyword or `dtypes=`. Omitting both
preserves existing automatic selection.

```python
import torch
from gptqmodel import PlacementConfig, DtypeConfig, GPTQModel, RuntimeConfig

model = GPTQModel.load(
    "./checkpoint",
    placement=PlacementConfig(device="cpu"),
    dtypes=DtypeConfig(
        compute=torch.bfloat16,
        weights=torch.float16,
        dynamic={"model.layers.*.input_layernorm": torch.float32},
    ),
    runtime=RuntimeConfig(cpu_workers=2, cpu_bf16x3_matmul=False),
)
```

- `compute` selects the model's execution dtype. Individual kernels retain
  their accumulation rules.
- On native dense loads, `weights` casts eligible linear and embedding weights.
  Omit it to keep the stored dtype for matching checkpoint keys. Use
  `DtypeConfig(compute=t, weights=t)` for a dense conversion to `t`.
- `dynamic` matches canonical module paths with shell globs. The first match
  wins. Unmatched patterns and conflicting tied-weight requests raise errors.
  Normalization parameters can be selected explicitly. Protected FP32 and
  checkpoint-owned parameters stay under model control.
- Supported requests are FP16, BF16 and FP32. A linear layer whose weight
  differs from its input casts the weight for that operation. This can cost
  additional time and temporary memory. Placement budgets describe resident storage.
- For quantization, packed checkpoints and specialized loaders such as DeepSeek
  V4.1 Flash, request only `compute`. Their format controls storage. On Torch
  models, inspect `model.dtypes.compute` and `model.dtypes.for_tensor(name)`
  after loading. Reapply the policy when reloading.

```mermaid
flowchart TD
    A[DtypeConfig] --> B[Resolve compute for device and backend]
    B --> C{Native dense source?}
    C -->|Yes| D[Resolve eligible module storage before reading weights]
    C -->|No| E[Keep format-owned storage]
    D --> F[Materialize tensors and bind placement]
    E --> G[Specialized loader]
    F --> H[Inspect resolved dtypes]
    G --> H
```

#### Planning native converter inputs

When native converters run without a base prefix or rename rules, the dtype
planner uses the original checkpoint names. It can inspect the source mapping
before the loader reads individual tensors. Custom converters keep the replay
path because they can change how names are resolved.

```mermaid
flowchart LR
    A[Native converters only] -->|Before| B[Resolve and buffer inputs]
    B --> C[Plan and replay]
    A -->|Now| D[Plan from original mapping]
    D --> E[Resolve inputs during collection]
```

#### Direct tensor assignment

Ordinary tensors can use direct copies when there is no converter, quantizer or
disk offload. Dense dtype planning detects collisions by comparing the number of
destinations with the source count.

Without a dtype plan, the loader resolves prefixes and explicit renames in
natural source order. It queues the first copy directly. A second source for
the same destination moves both jobs into a group so the first source still
wins. Other destinations stay independent. Sharded entries use conversion.

```mermaid
flowchart LR
    A[Prefix collision] -->|Before| B[Group every destination]
    A -->|Now| C[Group repeated destination]
    A -->|Now| D[Keep other copies independent]
    C --> E[Assign first result]
    D --> F[Assign direct result]
```

#### Scheduling tensor reads

The loader passes the copy or shard operation and its arguments directly to the
executor. Synchronous loads bind those arguments with `functools.partial` and
read the tensor when the converter consumes the job.

```mermaid
flowchart LR
    A[Tensor input] -->|Before| B[Allocate wrapper closure]
    B --> C[Schedule wrapper]
    A -->|Now| D[Select copy or shard]
    D --> E[Submit operation or bind arguments]
```

#### Collecting materialized shards

The loader retrieves each future or deferred copy once, keeping results in input
order and dropping only `None` from shards assigned to other ranks.

```mermaid
flowchart LR
    A[Completed future] -->|Before| B[Read to check ownership]
    B -->|Owned| C[Read again to collect]
    A -->|Now| D[Read once]
    D -->|Owned| E[Collect saved result]
```

#### Single-device materialization

The loader resolves a root-only input map once per load, including CPU staging for
disk targets. It still reads the full slice so lazy tensors materialize and ordinary
tensors retain view semantics. A plain CPU tensor already in the requested dtype
can skip the conversion call for a `"cpu"` destination.

```mermaid
flowchart LR
    A[Root device] -->|Before| B[Resolve per input]
    A -->|Now| C[Resolve once]
    B --> D[Read full slice]
    C --> D
    D -->|Matching CPU tensor| E[Return view]
    D -->|Conversion required| F[Apply device and dtype]
```

#### Placement after conversion

When no target uses disk, ordinary outputs already have their destination device.
Only CPU-staged conversions still need output device lookup. Disk loads enumerate
model buffers only when those buffers must remain in memory.

```mermaid
flowchart LR
    A[Converted output] -->|Before| B[Resolve output device]
    A -->|Now| C{Disk map or CPU staging?}
    C -->|Yes| B
    C -->|No| D[Assign parameter]
    B --> E[Apply placement policy]
```

#### Shard indices during collection

The loader fetches each destination once during collection. Only a sharded
converter needs the number of prior inputs for a source pattern. An unsharded
converter requesting CPU materialization can also skip the input device lookup.
Output placement still follows the device map.

```mermaid
flowchart LR
    A[Converter input] -->|Before| B[Count prior inputs]
    B --> C[Check sharding]
    A -->|Now| D{Sharded?}
    D -->|Yes| E[Count prior inputs and shard]
    D -->|No| F[Materialize directly]
```

#### Unmatched lazy checkpoint keys

Without dense dtype planning, the loader checks the resolved destination before
reading a tensor. Missing destinations still go through the usual reporting path,
including converter target expansion and pipeline stage checks. Dense dtype
planning retains access to every source value.

```mermaid
flowchart LR
    A[Unmatched destination] -->|Before| B[Read lazy tensor]
    B --> C[Report key]
    A -->|Now| C
```

#### Releasing buffered entries during replay

Dense dtype planning can require every transformed entry up front. Replay drains
the buffer in order so it stops holding discarded tensors as collection advances.
The checkpoint or a pending conversion can still own a tensor.

```mermaid
flowchart LR
    A[Plan dtypes] -->|Before| B[Keep full list through replay]
    A -->|Now| C[Remove next entry from queue]
    C --> D[Collect or discard]
    D -->|More entries| C
```

#### Dense dtype planning with a declared base prefix

If all names match, the planner uses the original checkpoint mapping. When a prefix
changes any name, the loader reads each value once and keeps it in source order.
The planner sees the last value for a repeated destination, while assignment
still uses the first source in natural order.

```mermaid
flowchart LR
    A[Resolved prefix names] -->|Before| B[Buffer full entries and scan again]
    A -->|Now| C[Queue values alongside existing names]
    B --> D[Plan dtypes]
    C --> D
    D --> E[Replay in source order]
```

#### Checkpoint rules and base model prefixes

The loader visits source names in natural order, runs any rename rules and
applies the first matching converter. It prepares the dotted base prefix once
and checks for a stripped destination before trying a prefixed one.
If the transformed destination is missing but the original key exists in the
model, the loader retries prefix resolution on that key without a converter.
Prefix-only loads use direct key ordering and leave unknown names unchanged.

```mermaid
flowchart LR
    A[Checkpoint key] -->|Before| B[Call both rule lists even if empty]
    A -->|Now| C[Run configured rules only]
    B --> D[Resolve prefix]
    C --> D
    D -->|Missing target and original exists| E[Resolve original prefix]
```

#### Renaming repeated key segments

Each rename rule uses the named branch and span returned by the matcher.
For example, applying `weight$` → `bias` to `weight.layer.weight` changes only the suffix.

```mermaid
flowchart LR
    A[Matched suffix] -->|Before| B[Search again for first equal text]
    B --> C[bias.layer.weight]
    A -->|Now| D[Replace matched span]
    D --> E[weight.layer.bias]
```

#### Literal checkpoint keys

Once a destination is known, the loader collects tensors under their literal names.
This keeps names such as `weight[` valid. Explicit rename rules still use pattern matching.

```mermaid
flowchart LR
    A[Resolved keys] -->|Before| B[Parse target and compile source]
    B --> C[Collect tensors]
    A -->|Now| C
    C --> D[Convert and load]
```

#### Combining checkpoint tensors

Each destination gets one converter copy and collects its inputs in order.
Native copies share the compiled source pattern because the original rule
handles matching. Each copy owns its operations, pattern lists and collection
tables. Plain strings can be shared across independent lists. Custom string
subclasses retain recursive copying so their metadata remains independent.
Empty tables with built-in list or set factories are copied directly.

```mermaid
flowchart LR
    A[Native pattern list] -->|Before| B[Recursively copy elements]
    A -->|Now| C{Only plain strings?}
    C -->|Yes| D[Copy list directly]
    C -->|No| B
```

#### Converter output names

The first output key found in the destination name sets the prefix and suffix
for all sibling outputs. If that key is already the full destination name,
the loader copies the output dictionary without rebuilding the names. The
tensor values stay shared. If no key matches, the names stay unchanged.

```mermaid
flowchart LR
    A[First matching key] -->|Before| B[Split destination and rebuild names]
    A -->|Now| C{Exact match?}
    C -->|Yes| D[Copy output dictionary]
    C -->|No| B
```

#### Resolving checkpoint destinations

The loader follows the current child modules on each assignment, so replacing
a layer redirects subsequent writes. Models with a custom `get_submodule`
retain their own routing. Invalid paths use PyTorch’s diagnostics.

```mermaid
flowchart LR
    A[Nested assignment] -->|Before| B[Check then read each child]
    A -->|Now| C{Custom resolver?}
    C -->|Yes| D[Use model resolver]
    C -->|No| E[Read each live child once]
```

#### Distributed checkpoint assignments

Each assignment checks the destination once. Plain PyTorch tensors and
parameters skip the optional distributed import. Tensor subclasses still
use the DTensor check to select the local shape and restore sharding.

```mermaid
flowchart LR
    A[Destination] -->|Before| B[Repeat distribution checks]
    A -->|Now| C[Classify once]
    C --> D[Wrap parameter and check shape]
    D --> E[Restore sharding if distributed]
```

#### Checkpoint device placement

The loader checks the exact parameter name and then its parent modules,
nearest first. A mapping for `layers.1` does not affect `layers.10`.
Unmatched names use the empty-string entry or CPU. Disk placements stage
tensors on CPU before offloading.

```mermaid
flowchart LR
    A[Parameter] -->|Before| B[Sort map and match a pattern]
    A -->|Now| C[Check exact name]
    C -->|Missing| D[Walk dotted parents]
    D -->|Missing| E[Root placement or CPU]
```

#### Checkpoint names

Direct loads and transformed loads with at least 64 keys compare adjacent natural
keys before reading values. Ordered inputs need no full sort. After at least 64
ordered names, the loader handles up to 32 remaining names locally. It inserts
one to three names directly. For larger groups it finds where the smallest
remaining key belongs and sorts the affected suffix if it spans at most 32
prefix names. For more distant moves, the loader sorts and inserts the group
as a block if all its keys fit in the same gap. A key equal to the next prefix
key must follow it, so ties at that boundary require individual insertions.
For scattered insertions, the loader sorts the tail once and starts each
search after the previous insertion. Both paths reuse up to 32 natural keys.
Longer tails within the final eighth use a suffix sort. Other inversions
trigger a full sort.

When order breaks, the loader uses tuples for comparison keys so a full sort
retains less memory. Equal numeric parts such as `02` and `2` keep their input
order. The public `dot_natural_key` helper continues to return a list.

Transforms snapshot the ordered names before applying stateful rules. Smaller
transformed loads use a single stable sort. Without transforms or a base prefix,
the loader uses source names directly and plans dense dtypes from the original
mapping. Dense plans with renames or custom converters replay resolved entries once.

```mermaid
flowchart LR
    A[Scattered tail] -->|Before| B[Parse again and search the entire list]
    A -->|Now| C[Stable sort using cached keys]
    C --> D[Insert first name at known position]
    D --> E[Search after the previous insertion]
```

The loader adds or removes a nonempty base model prefix only when the
resulting name exists in the model. The separator is a literal dot.
For example, `model.weight` can map to `weight`, while `modelXweight`
keeps its name. An empty prefix disables this step.

```mermaid
flowchart LR
    A[Base model prefix] -->|Before| B[Pattern with wildcard separator]
    A -->|Now| C[Match literal dotted path]
    C --> D[Check candidate against model keys]
```

The loader resolves direct renames before planning dense storage. For
example, a checkpoint’s `q_proj` weight and bias keep their individual
dtypes when loaded as `q`. Use the model path ending in `q` for dynamic
overrides. Converter inputs retain their original keys.

The loader sorts checkpoint names in natural order before fetching values.
During the sort, up to 4,096 distinct path components share parsed keys.
The loader releases the cache before loading tensors. New entries stop
accumulating at capacity.

Decimal indices such as `02` and `٢` compare numerically. Other components
use text order with a numeric suffix for trailing ASCII digits, so
`expert2` precedes `expert10`. A superscript such as `²` stays literal.

```mermaid
flowchart LR
    A[Superscript digit in a name] -->|Before| B[Integer conversion fails]
    A -->|Now| C[Keep as text]
    D[Decimal index] --> E[Convert to integer]
```

If no direct rename changes a lookup key, the dtype planner reads the
original checkpoint mapping. It still records the load order so stateful
renames run once.

```mermaid
flowchart LR
    A[Checkpoint] -->|Before| B[Sort name and tensor pairs]
    A -->|Now| C[Sort names only]
    C --> F[Reuse parsed path components during sorting]
    F --> D[Fetch each value in order]
    D --> E[Reuse mapping for canonical keys]
```

```mermaid
flowchart LR
    A[Checkpoint names] -->|Before| B[Plan storage before renaming]
    A -->|Now| C[Resolve direct renames once]
    C --> D[Plan storage from tensor metadata]
    D --> E[Load tensors]
```

Ordered converters preserve source order when names are unchanged or when
every input replaces, adds or removes the same complete prefix. For example,
replacing `model.` with `decoder.core.` preserves expert row order if the suffixes
match. The loader records the prefix change and any exceptions, reconstructing
names for a stable sort only when needed.

Once row order is fixed, the loader removes each entry as it hands it to the
consumer. Equal names retain their input order. The checkpoint or a pending
conversion may still hold the tensor.

```mermaid
flowchart LR
    A[Ordered inputs] -->|Before| B[Keep all entries until iteration ends]
    A -->|Now| C[Reverse the ordered list once]
    C --> D[Pop next entry in source or sorted order]
    D -->|More entries| D
```

#### Reusing dtype rules

`DtypeConfig` takes a read-only snapshot of `dynamic`. Rule order affects
both matching and config equality. Put specific patterns before broad ones.
To change a policy, use `dataclasses.replace(config, dynamic=new_rules)`.

```mermaid
flowchart LR
    A[Validated rules] -->|Before| B[Mutable mapping with order-insensitive equality]
    A -->|Now| C[Read-only ordered snapshot]
    C --> D[Compare and hash in matching order]
```

#### Inspecting resolved storage

`model.dtypes` records storage at load time. Its parameter and buffer maps
are read-only and compare by name and dtype regardless of insertion order.
After manually casting a model, use `DtypePlan.from_model(model, compute)`
to take a fresh snapshot with the intended compute dtype.

```mermaid
flowchart LR
    A[Caller edits original mapping] -->|Before| B[Plan reports changed storage]
    A -->|Now| C[Plan retains its snapshot]
```

#### Shared layers and parameters

- A dynamic rule can select a shared layer through any registered path.
  The first match wins per path. Conflicting requests for one layer or
  tied parameter raise an error.
- The loader groups declared ties and parameters that already share the
  same object, including chains and cycles. If a checkpoint saves only one
  copy, every name in the group inherits its storage dtype. For example,
  a tied output head can use the embedding’s saved dtype.
- After loading, `model.dtypes` reports storage under every registered
  name for shared parameters and buffers.

```mermaid
flowchart LR
    A[One saved copy across tied names] -->|Before| B[Check direct ties only]
    A -->|Now| C[Group declared and object identity ties]
    C --> D[Infer storage from any saved name]
    D --> E[Reject conflicting storage dtypes]
```

#### Linear and LayerNorm

Standard Linear and LayerNorm layers infer weight and bias storage independently,
even from different paths. An explicit module conversion applies to both
eligible parameters. The loader adapts layers in place, preserving shared
references and existing hook handles.

A forward call casts parameters to the input dtype as needed, so standard
LayerNorm can retain FP16 or BF16 storage with FP32 input. Custom LayerNorm
subclasses keep their forward methods and require the compute dtype or FP32
for parameter storage.

### Selecting attention

Previously, `GPTQModel.load(src, attn_implementation="sdpa")` passed a string
directly to the loader. That keyword now raises `TypeError`, even when set to
`None`. Select a backend with an `AttnConfig` subclass for dense or packed
checkpoints. `SDPAttn()` selects scaled dot product attention (`sdpa`).
See [attention selection](attention-support.md) for eager, FlexAttention and FlashAttention 2, 3 and 4 presets.

```python
from gptqmodel import GPTQModel, SDPAttn

model = GPTQModel.load(src="./checkpoint", attn=SDPAttn())
```

Omit `attn` to keep the loader's default selection. Checkpoint files need no changes.

```mermaid
flowchart LR
    A[GPTQModel.load] --> B{Attention option}
    B -->|attn_implementation| C[TypeError before checkpoint access]
    B -->|AttnConfig| D[Forward implementation name]
    B -->|Omitted or None| E[Use loader defaults]
    D --> F[Dense or packed loader]
    E --> F
```

### Processor options

Use `Processor.load(src=directory, backend="pil")` or `backend="torchvision"`
to select the preferred image processor. By default the loader prefers torchvision
when installed. If the model provides only one implementation, the loader uses it.
This choice leaves the tokenizer and video processor unchanged.

Pass processor controls directly to the processor. For example,
`processor(text=prompt, images=image, return_mm_token_type_ids=True, text_kwargs={"padding": True})`
requests multimodal token types and enables tokenizer padding.

| Scope | Options |
| --- | --- |
| Shared processor controls | `return_mm_token_type_ids`, `return_text_replacement_offsets` |
| Qwen Omni | `load_audio_from_video`, `seconds_per_chunk`, `position_id_per_seconds` |
| Qwen3 Omni | `n_window` controls audio encoding and token counting |
| GOT-OCR2 | `format`, `box`, `color`, `num_image_tokens`, `multi_page` |
| LFM2-VL | `use_image_special_tokens` |
| MiniCPM-V 4.6 | `use_image_id` |

Use `text_kwargs`, `images_kwargs`, `audio_kwargs` and `videos_kwargs` for
options specific to each component. Native processor implementations use
`ProcessingKwargs` for shared fields and extend it for model-specific controls.

### Constructing a model from a configuration

Use `ModelConfig.build(model_type, **settings)` to create a configuration
without reading a checkpoint. Inside a port, choose the native model class
for the task. Constructing a model initializes weights and does not download them.

```python
from gptqmodel import ModelConfig
from gptqmodel.models.ports.native.auto import NativeForCausalLM

config = ModelConfig.build(
    "llama", vocab_size=128, hidden_size=32, intermediate_size=64,
    num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
)
model = NativeForCausalLM.build(config)
```

```mermaid
flowchart LR
    A[ModelConfig.build] --> B[Native config registry]
    B --> C[Typed config]
    C --> D[Native task factory]
    D --> E[Resolve model and select task config]
    E --> F[Construct model]
```

The native loader owns tokenizer selection for checkpoints with incorrect
metadata. Regenerating a port updates the available classes while leaving
these selection rules under package control.

## Saving native assets

Call `asset.save(dst=directory)` on a native config, tokenizer, feature extractor,
or processor. These saves write data files without copying Python modules.
An existing config’s `auto_map` remains checkpoint metadata. It does not
instruct the asset writer to export code. To distribute a custom class,
ship its implementation separately.

```mermaid
flowchart LR
    A[Native asset save] --> B[Config and asset files]
    C[Model writer] --> D{Trusted remote model?}
    D -->|Yes| E[Export model source]
    D -->|No| F[Skip source export]
```

## Reuse a native model cache

For native decoders that support caching, request `use_cache=True` on
the first call. Read the returned state as `output.cache` or
`output["cache"]`. The forward and generation keyword is `cache`.
For original Qwen, reuse the returned `QWenCache` so the rotary scaling
factors stay with their corresponding keys and values.

Pass `cache=output.cache` and only the new tokens on the next forward call.
If you supply an attention mask, cover both the cached prefix and the new
tokens. Count expanded image tokens when sizing a multimodal mask.

Nemotron Labs Diffusion reads the prefix during denoising. Use
`cache=output.cache` with `use_cache=True` on the pass that commits
the completed block. Raon1 Mini returns a hybrid cache that also holds
convolution and recurrent state. Reuse it across chunks of the same request.

## Generation and KV controls

Keep request options on `model.generate`. For quantized KV caches,
`_prepare_kv_quant_cache` resolves explicit arguments first, then the supplied
`generation_config`, then model defaults. `use_cache=False` bypasses cache
creation. Only dynamic caches are supported with KV quantization. A supplied
`cache` must match the configured cache type. Compiled generation and static
caches are incompatible with this path. Keep `kv=` on `GPTQModel.load` for
the quantization policy. Moving `cache_implementation` into that policy would
change per-request overrides and affect users who generate without KV quantization.

## Generation settings during checkpoint loading

The checkpoint loader passes a single `download_kwargs` mapping to
`configure_generation`. This keeps the revision, subfolder, authentication
and local file policy consistent across the checkpoint and generation files.
The loader leaves custom generation code disabled.

```mermaid
flowchart TD
    A[Checkpoint loader] --> B{Explicit generation config?}
    B -->|Yes| C[Copy supplied settings]
    B -->|No| D[Read generation_config.json]
    D -->|Missing| E[Apply model-specific fallback]
```

The standard loader and Clover read generation settings from `config.json`
when the generation file is absent. DiffusionGemma keeps its defaults.

## Model classes

Use `from gptqmodel import ModelBase` for type checks and custom model
implementations. A model's training history and weight format do not determine
its base class. Use `GPTQModel.load(src=path)` for both dense and packed checkpoints.
The loader selects the weight reader from checkpoint metadata.

Port authors use `TypedModelBase` for constructor config normalization and
`NativeModelBase` for generated ports with native checkpoint mapping. Family
bases use the `ModelBase` suffix. For example, `LlamaModelBase` is shared by
the decoder and its task heads. Concrete task names stay the same.

```mermaid
flowchart TD
    A[ModelBase] --> B[TypedModelBase]
    B --> C[NativeModelBase]
    C --> D[LlamaModelBase]
    D --> E[LlamaModel]
    D --> F[LlamaForCausalLM]
```

## Configuration classes

Import `ConfigBase` from `gptqmodel` for type checks and custom configuration
classes. Use `ModelConfig.load` to resolve a checkpoint’s model family or
`ModelConfig.build` to construct a family config. Pass a dictionary to the
family’s `from_dict` method when working with external metadata.

```python
from gptqmodel import ConfigBase, ModelConfig

config = ModelConfig.load(src="./checkpoint")
assert isinstance(config, ConfigBase)
config.save(dst="./export")
```

```mermaid
flowchart LR
    A[ModelConfig.load] --> B[Read checkpoint metadata]
    B --> C[Resolve family]
    C --> D[Build typed ConfigBase subclass]
    D --> E[Model constructor]
```

## Tokenizer classes

Use `Tokenizer.load` to select a tokenizer from checkpoint metadata. Type
annotations and runtime checks can use `TokenizerBase` across both backends.

```python
from gptqmodel import Tokenizer, TokenizerBase

tokenizer = Tokenizer.load(src="./checkpoint")
assert isinstance(tokenizer, TokenizerBase)
tokenizer.save(dst="./export")
```

The standalone and integrated runtimes share the same classes. Import
`PythonBackend` or `TokenizersBackend` from `gptqmodel_torch.runtime.tokenization` when
implementing a tokenizer. External class names in checkpoint metadata
remain data for the registry. The Python aliases have been removed.

```mermaid
classDiagram
    TokenizerBase <|-- PythonBackend
    TokenizerBase <|-- TokenizersBackend
```
