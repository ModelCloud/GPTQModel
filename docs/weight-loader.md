# WeightLoader and the placement language

GPT-QModel does not depend on Accelerate. Weight loading, device placement,
execution hooks and offload are handled by `gptqmodel.weight_loader`. DataShoal
validates and indexes SafeTensors shards, maps tensor ranges, streams copies and writes checkpoints.
GPT-QModel supplies the model-specific grouping, device placement and dtype policies. The guiding rule is that placement is
**explicit**: every tensor resolves to exactly one rule, or the load fails.

## Breaking changes

- **Pickle checkpoints are refused by default.** Opt in to [legacy ZIP
  conversion](#convert-legacy-bin-weights) for supported `.bin` state
  dictionaries. `WeightLoader` receives the resulting safetensors. The
  legacy Tenstorrent `blockfloat.pt` payload is refused.
- **`device_map` and `max_memory` are removed from GPT-QModel APIs.**
  `GPTQModel.load` raises `TypeError` for
  `device_map=`, `max_memory=`, `offload_folder=`, `offload_state_dict=` and
  `offload_buffers=`. Use `placement=PlacementConfig(plan=...)` (a `Placement`, a target string such as
  `"accel"` / `"accel:0"` / `"cpu>accel:0"`, a rules dict, or
  `Placement.budget({...})`) with `offload_dir=` on the placement for `disk>` targets.
- **External callers** own Accelerate dispatch when they load a checkpoint
  through Transformers or Optimum. See [Accelerate scope](#accelerate-scope).

## Convert legacy bin weights

```python
from gptqmodel import GPTQModel

model = GPTQModel.load(src="./checkpoint", convert_bin=True)
```

`convert_bin` defaults to `False`. Set it on a source load for
inference or before quantization, or when loading an older packed checkpoint.
It recognizes `pytorch_model.bin` and `pytorch_model.bin.index.json` in the
selected directory or Hub snapshot. The directory must be writable and have
room for the additional weights. Existing safetensors take precedence.

DataShoal reads the tensor names, dtypes and shapes from a bounded metadata
grammar without unpickling objects or executing checkpoint code. Supported
archives contain a flat state dictionary of contiguous, little-endian tensors
in a PyTorch ZIP file. The converter rejects unsupported layouts, custom
objects, non-ZIP pickle and invalid shards. See the [DataShoal conversion
guide](https://github.com/ModelCloud/DataShoal/wiki/SafeTensors#convert-a-legacy-pytorch-zip-shard)
for supported dtypes and resource limits.

Successful conversion leaves `model.safetensors` or an index and its
safetensors shards beside the original weights. Later loads use that copy
even when the flag is omitted. If a local source changes, use a fresh
directory or remove the generated safetensors entry point and its converted
shards before converting again.

| Checkpoint | Previous behavior | Current behavior |
| --- | --- | --- |
| Safetensors present | Load existing weights. | Load existing weights. |
| Supported ZIP weights only | Refuse the load. | Convert when explicitly enabled. |
| Invalid or unsupported legacy weights | Refuse the load. | Refuse the load without publishing converted weights. |

```mermaid
flowchart TD
    A["GPTQModel.load resolves the selected directory"] --> B{"Safetensors present?"}
    B -->|Yes| V["Validate and load through the safetensors path"]
    B -->|No| C{"Legacy ZIP conversion enabled?"}
    C -->|No| E["Report unsupported checkpoint"]
    C -->|Yes| D["DataShoal validates and streams each shard"]
    D -->|Complete| P["Publish the safetensors file or shard index"]
    D -->|Invalid| E
    P --> V
```

## Remote adapters

For a quantized checkpoint, pass a local adapter directly as `adapter=`.
To authorize a Hub adapter, wrap it in `RemoteAdapter` from `gptqmodel`.
For example, use `adapter=RemoteAdapter(lora, revision=commit, sha256=digest)`.
Use a verified 40-character hexadecimal Hub commit and the 64-character SHA-256
digest of `adapter_model.safetensors`. Both are required. Checkpoint metadata
cannot authorize downloads.

## Placement

A `Placement` is a set of rules mapping a module path to a target:

```python
from gptqmodel.weight_loader import Placement

placement = Placement({
    "":                     "accel:0",      # everything not named below
    "model.layers.[0:16]":  "accel:0",      # layers 0..15
    "model.layers.[16:32]": "accel:1",      # layers 16..31
    "model.norm":           "accel:1",
    "lm_head":              "accel:1",
    "model.vision_tower":   "cpu>accel:0",  # stored on CPU, runs on accel:0
    "model.audio_tower":    "disk>accel:1", # stored in the offload dir, runs on accel:1
})
```

### Paths

- Dotted module paths; `""` is the root.
- A segment `[a:b]` matches the integer child names `a <= i < b`; `[a:]` is
  open ended. A layer stack is written once instead of once per layer. An
  empty range (`[3:1]`) is rejected.

### Targets

| Target | Meaning |
| --- | --- |
| `"accel:N"` | Device `N` of this host's accelerator backend (CUDA, ROCm, XPU, NPU, MPS, ...). **Recommended**: the same config works on every backend. |
| `"accel"` / `"accel:auto"` | The `accel:auto` policy (below). |
| `"cuda:1"`, `"xpu:0"`, `"mps"`, `"cpu"`, `torch.device` | A concrete torch device: weights live and execute there. |
| `"cpu>accel:N"` | Weights stay on CPU; the module executes on `accel:N`. |
| `"disk>accel:N"` | Weights live in the offload directory; the module executes on `accel:N`. |

The following are rejected: bare `int` ordinals (write `accel:N`),
Accelerate's `"auto"` / `"balanced"` / `"balanced_low_0"` / `"sequential"`
keywords inside a `Placement`, `"disk"` or `"meta"` as an execution device,
offload storage other than `cpu>` / `disk>`, `cpu>accel` (an offload needs a
concrete execution device), and `accel:N` beyond the visible device count.

### Resolution

- A tensor uses the most specific matching rule (the one with the most path
  segments).
- Two equally specific matches with different targets are an error.
- A tensor that matches no rule is an error; add a rule or a `""` root rule.
- `Placement.check(model)` also fails when a rule matches no module or tensor,
  so typos fail loudly.
- `accel:auto` and budget placements are unbound until `Placement.bind(model)`
  resolves them. `WeightLoader` binds once per load, so loading and dispatch
  agree on the devices. Binding also keeps every tied-weight group on one
  target, even when explicit rules split it: the group follows its first
  member that runs resident on an accelerator, else its first registered
  member (#4866). A quantized load binds on a meta shell that is tied only
  after the checkpoint load, so it passes the declared pairs as
  `bind(model, tied_groups=...)`; a rule that splits a tied head from its
  embedding is re-targeted before any tensor is read (#6513).
- `cpu` / `cpu:0` and `mps` / `mps:0` name the same device and compare equal.
- Bare integer ordinals and Accelerate's keywords (`auto`, `balanced`,
  `balanced_low_0`, `sequential`) are rejected.

### Builders

- `Placement.single(target)` places the whole model on one target.
- `Placement.split(stack, count, devices, rest=..., overrides=...)` splits
  `stack.[0:count]` into contiguous, near-equal runs (layer `i` goes to
  `devices[i * len(devices) // count]`). Everything else goes to `rest`
  (default: the first device), and `overrides` adds more rules.
- `Placement.budget({"accel:0": "20GiB", "accel:1": "20GiB", "cpu": "64GiB"})`
  is a lazily bound policy (whole model): it binds to `plan_budget` below. A
  `"cpu"` budget is CPU offload executing on the first accelerator budget.

## Placement policies

`gptqmodel.weight_loader.planner` builds a `Placement` for a concrete model.
A unit is a decoder block (a class in `model.no_split_modules`, or a child of
the largest `ModuleList` when the model declares none) or the smallest subtree
that holds no block. Every policy keeps each tied-weight group on one device:
the device of the member registered first, so a tied LM head follows the input
embedding.

| Policy | Behaviour |
| --- | --- |
| `plan_layers(model, devices)` | Blocks are split into contiguous, near-equal runs over `devices`. Units before the first block go to the first device, units after the last block go to the last device. No memory is read. |
| `plan_budget(model, budgets)` | Units are packed in module order onto `{device: bytes or "10GiB"}` in the given order. A unit is never split and a budget is never exceeded. A `"cpu"` budget becomes `cpu><first accelerator>` and `"disk"` becomes `disk><first accelerator>`. Raises if the model does not fit. No memory is read. |
| `accel:auto` (`plan_auto`) | **Balanced, then best fit** over every visible accelerator. Units get contiguous runs sized in proportion to each device's free memory (times a 0.9 headroom), which is an even split on identical devices. If a run does not fit its device, the units are re-packed first-fit in device order. Raises instead of spilling to CPU or disk. Rules more specific than the auto rule keep their explicit targets. With no visible accelerator the policy binds to CPU (#6165). |

Explicit budget placement groups units connected by tied parameters before
reserving capacity. The group occupies the position of its first registered
unit and charges shared parameters once, including ties declared on an
untied meta shell. Integral buffers use their stored widths and floating
tensors use the requested load width when one is available.

```mermaid
flowchart TD
    A["Placement.bind"] --> B["plan_budget enumerates placement_units"]
    B --> C["_budget_unit_groups links tied owners and counts shared weights once"]
    C --> D{"Next group fits a remaining device?"}
    D -- Yes --> E["Reserve its bytes and assign its units"]
    D -- No --> F["Raise PlacementError"]
    classDef failure fill:#ffe8e8,stroke:#b30000,color:#111
    class F failure
```

Quantized reload first reserves the input embedding, decoder blocks and
output head. The final targets also account for resident auxiliary tensors.
An auxiliary owner keeps its preferred device when it fits. Otherwise it uses
the first configured device with sufficient remaining capacity.

```mermaid
flowchart TD
    A["_build_layerwise_assignment reserves core modules"] --> B["_fit_layerwise_auxiliaries totals each assigned owner"]
    B --> C{"Can the remaining budget hold the auxiliary owner?"}
    C -- Yes --> D["Use the preferred or next eligible target"]
    C -- No --> E["Raise a placement budget error"]
    classDef failure fill:#ffe8e8,stroke:#b30000,color:#111
    class E failure
```

## Public API: `placement=`

Use `GPTQModel.load(src, placement=PlacementConfig(device=..., plan=..., p2p=...))`. Each argument below belongs to `PlacementConfig`.

| Argument | Meaning |
| --- | --- |
| `plan=Placement(...)` | used as is (bound to the model when it is a policy) |
| `plan="accel"` / `"accel:auto"` | `accel:auto` |
| `plan="accel:1"`, `"cuda:1"`, `"cpu"`, `"cpu>accel:0"`, `torch.device` | the whole model on that target |
| `plan={"": "accel:0", "model.layers.[16:]": "accel:1"}` | those rules (the Placement language) |
| `plan=Placement.budget({...})` | budget packing (quantized loads use GPT-QModel's deterministic layer-wise builder under the budget) |
| `device="accel:1"` / `"cuda:1"` / `("accel:0", "accel:1")` | one device (whole model) or a device pool (layer-wise split) |
| `plan=Placement(rules, offload_dir=...)` | directory for `disk>` targets, retained when binding a policy |

Passing `device_map=`, `max_memory=`, `offload_folder=`, `offload_state_dict=`
or `offload_buffers=` raises `TypeError` naming the replacement: there is no
translation of Accelerate maps.

A dense load never hands a placement to Transformers (Transformers needs
Accelerate for any `device_map`). It loads on CPU and `WeightLoader.place()`
applies the placement. With no `device` and no `placement` a dense load binds
`accel:auto`; a device pool is split with `plan_layers`. Quantized loads
(`_load_quantized`) build GPT-QModel's own layer-wise assignment (or bind the
explicit placement to the meta model) and execute it through the same loader
and hooks.

### ERNIE 5.5 Flash placement and prefill

The ERNIE checkpoint index assigns each decoder block, draft block, and
top-level component to a resident device. Decoder and draft blocks receive
hidden states and positions on the device of their input norm. Each layer
keeps its attention cache on that device across calls. The final norm and
output head receive activations on their own devices, and the model returns
logits on the embedding device.

The loader translates released tensor names at ingress. Exports use the
registered tensor names and stream layout-compatible source bytes. The writer
uses the loaded tensor for transposed weights and merged hyper-connection scales.

| Path | Before the review fix | With the fix |
| --- | --- | --- |
| Split placement | Weights were placed by block and activations stayed on the embedding device. | Each block receives its input on the device that owns its weights. |
| `logits_to_keep > 0` | The output buffer covered the full prompt. | `forward_backbone` allocates the output buffer for the requested suffix. |
| HCA rollback after local KV eviction | Decode could resume with an incomplete local window. | Rollback fails and restores the previous cache if the next query would need evicted local KV. |

```mermaid
flowchart TD
    Load["load_checkpoint resolves resident devices"] --> Prefill["forward_backbone reads the prompt on the embedding device"]
    Prefill --> Layer["ErnieDecoderLayer moves hidden states and positions to its device"]
    Layer --> Cache["Attention updates the layer-local cache"]
    Cache --> More{"More decoder blocks?"}
    More -->|Yes| Layer
    More -->|No| Output["Project retained positions on the output head device"]
    Output --> Return["Return logits on the embedding device"]
    Cache --> Rollback["ErnieCache.rollback checks retained HCA history"]
    Rollback -->|Complete window| Resume["Resume from the requested prefix"]
    Rollback -->|Evicted history| Error["Restore the existing cache and raise"]
```

### Accelerate scope

The HF bridge (`hf_select_quant_linear*`, `hf_gptqmodel_post_init`) is what
Transformers, Optimum and PEFT call when a user loads a GPT-QModel checkpoint
through plain Transformers. That path is upstream's: Accelerate places the model
for a `device_map`, and the bridge recognizes both Accelerate's hooks and
`gptqmodel.weight_loader`'s when it reselects or repacks offloaded layers.

GPT-QModel never replaces Accelerate functions or changes their availability.
The [inbound integration diagram](transformers5-model-ports.md#inbound-gptq-and-awq-integrations)
shows how external calls reach the public ABI.

## WeightLoader

An omitted `modules` selection loads the full checkpoint for the model.
An explicit empty sequence selects no tensors. A nonempty sequence limits
reports and assignments to those modules and their descendants.


```python
import torch
from gptqmodel.weight_loader import Placement, WeightLoader

loader = WeightLoader(
    Placement({"": "accel"}),
    dtype=torch.bfloat16,
    keep_in_fp32=["router.bias"],   # applied to fp16 loads unless keep_in_fp32_only_for_fp16=False
    offload_dir="/tmp/offload",     # required when any rule is disk>...
    key_converter=None,             # source name -> runtime name, or None to skip a tensor
    strict=False,                   # True raises on missing or unexpected keys
)
report = loader.load(model, src="/path/to/checkpoint")  # model built on meta
loader.dispatch(model)
```

- `CheckpointSession(src=path)` accepts a directory, a Safetensors file, or a
  shard index. Directory discovery prefers a single file. An explicit index
  selects its own shards even when a single file is present. Relative shard
  paths resolve under the directory containing the selected index.
- `checkpoint_files(src)` lists the selected shards. `read_checkpoint(src)` and
  `loader.read(src)` honor the tensor names in an explicit index. To read every
  tensor in one physical shard, use `load_state_dict(src=shard_path)`.
- `load(model, src)` validates every shard (below) before the model is
  touched. It opens each safetensors shard once per storage device, so
  accelerator tensors are read straight onto their device. It then casts
  floating tensors to `dtype` (except `keep_in_fp32` matches), writes `disk>`
  tensors to `offload_dir` and leaves `meta` behind, and re-ties tied
  weights. It returns a `LoadReport(loaded, missing, unexpected, offloaded)`.
  `stage_cpu_on_disk=True` stages CPU-bound tensors through a temporary
  directory to bound host memory.
- `place(model)` places an already-materialized model: each tensor moves to
  its storage target, tied weights stay tied, then `dispatch` runs.
- `dispatch(model)` attaches the execution hooks. A model on one resident
  device gets none. A subtree whose tensors share one resident target gets a
  single hook, and offloaded subtrees get per-module offload hooks. The root
  hook returns outputs on the input device. `model.hf_device_map` publishes
  storage tiers (`"cpu"`, `"disk"` or the device), the form transformers reads.
- `load_into_existing(model, src)` copies each tensor onto the device
  and dtype its model slot already has (no placement to apply).


### In-place checkpoint reads

`load_into_existing` resolves the checkpoint inventory into a write plan
before reading any tensor payload. Skipped owners are absent from both the
plan and the missing report. Unowned keys still appear in the unexpected
report, and their payloads are left unread.

| Source owner | Previous behavior | Current behavior |
| --- | --- | --- |
| Skipped model tensor | Read the payload and report it missing | Skip both the payload and the missing report |
| Unowned checkpoint tensor | Read the payload and report it unexpected | Report it unexpected from the inventory |
| Selected tensor | Assign its payload | Assign its payload through the targeted reader |

```mermaid
flowchart TD
    S["load_into_existing inspects indexed tensor refs"] --> O{"Requested runtime owner?"}
    O -->|Skipped| E["Omit from plan and missing report"]
    O -->|Unowned| U["Report unexpected key"]
    O -->|Selected| L["Read targeted payload range"]
    L --> W["Assign tensor and report it loaded"]
```


Non-persistent buffers are derived during module construction and have no
checkpoint entry. The eager runtime, recursive lazy, and direct lazy loaders
share one resolver that preserves aliases and fails with the owner path and
buffer name when a buffer cannot be reconstructed. See
[non-persistent buffer resolution](lazy-checkpoint-materialization.md#non-persistent-buffer-resolution).

### Hooks and offload store

`AlignDevicesHook`, `CpuOffload`, `SequentialHook`, `add_hook_to_module`,
`remove_hook_from_module`, `cpu_offload_with_hook`, `disk_offload` and
`align_module_device` live in `gptqmodel.weight_loader.hooks`.

- No hook ever empties a device cache.
- An execution device is always given explicitly.
- In mixed-device quantized dispatch, `simple_dispatch_model` moves
  shell-created nonpersistent buffers named by resident tensor rules, including
  when the placement omits a root rule. A resident root rule covers other
  buffers outside explicit subtrees and declared CPU-only modules. Buffers
  shared by several owners retain one copy per target device.

```mermaid
flowchart TD
    A["simple_dispatch_model with mixed placement"] --> B["Place explicitly named resident buffers"]
    B --> C{"Resident root rule?"}
    C -- Yes --> D["Place other buffers covered by the root rule"]
    D --> E["Install execution hooks for module rules"]
    C -- No --> E
```

- On a quantized load (`simple_dispatch_model`), every entry returns its
  outputs on the input device: resident entries through
  `AlignDevicesHook(io_same_device=True)`, `cpu>` entries through
  `CpuOffload(io_same_device=True)`, and `disk>` entries through a boundary
  hook on the entry module. A `cpu>accel:1` or `disk>accel:1` run between
  `accel:0` layers therefore hands its activations back to `accel:0` (#6558).
- `CpuOffload` and `AlignDevicesHook` drive packed modules that own only
  buffers.
- A `cpu>` entry that spans decoder blocks (for example the whole-model
  `placement=PlacementConfig(plan="cpu>accel:0")`) is split into its placement units, so the
  `CpuOffload` chain holds one unit on the accelerator at a time, and the
  entry module sends the chain's last unit back to CPU when its forward
  returns. Before, a whole-model rule was a chain of one and stayed resident
  after the first forward (#6592).
- Native placement hooks live on `module._placement_hook`. The wrapper calls
  `module._placement_forward`, which can be rebound during a kernel switch.
  Removing the hook restores that bound method. Use `module_hook(module)`
  to inspect the active hook.

#### Offloaded subtree alignment

`WeightLoader.dispatch` attaches an offload hook to each tensor-owning module
in an offloaded subtree. `align_module_device(parent, device)` materializes
the offloaded descendants, including hooks inside a `SequentialHook`.
The outer alignment scope for each hook owns the onload and offload. Forwards
and nested scopes keep those weights materialized. An explicit device also
temporarily moves resident buffers of the offloaded modules and retargets the
input hooks of their tensorless parents. A buffer with no backing entry stays
resident so dispatch can preserve its value. Direct parameters of a resident
parent are aligned separately.

```mermaid
flowchart TD
    A["align_module_device(parent, device)"] --> B["Walk the subtree and flatten hook chains"]
    B --> C{"Offload hook already aligned?"}
    C -- No --> D["Register cleanup and onload weights"]
    C -- Yes --> E["Reuse the materialized weights"]
    D -- "Store read fails" --> I["Unwind registered cleanup in reverse order"]
    D --> F["Apply temporary device moves"]
    E --> F
    F -- "Device move fails" --> I
    F --> G["Yield with weights materialized"]
    G -- "Normal exit or exception" --> I
    I --> J["Restore devices and release weights owned by this scope"]
    classDef cleanup fill:#fff1dc,stroke:#b45309,color:#78350f
    class I,J cleanup
```

| Situation | Before subtree alignment | Current behavior |
| --- | --- | --- |
| Parent with offloaded descendants | The parent's direct hook handled its own weights | Every descendant offload hook materializes its weights, including chained hooks |
| Forward or nested alignment | Each hook invocation could drop weights back to `meta` | The outer scope keeps the weights live until exit |
| Failed entry or scope exit | A failed cleanup could prevent other hooks from restoring | Registered cleanup restores device overrides and offloads the weights owned by the exiting scope |

The offload store (`gptqmodel.weight_loader.store`) keeps the existing on-disk
layout. `index.json` maps a name to `{"dtype", "shape"}` and `<name>.dat`
holds the raw bytes: `bfloat16` is stored as `int16` words and `float8_*` as
`int8` words. An entry may instead reference a tensor inside a safetensors file
(`safetensors_file`, `weight_name`). No NumPy is used.


### Indexed tensor ownership

When the caller selects a safetensors index, the read plan takes its tensor
names and file ownership from that index. A shared shard can physically store
other payloads. Direct safetensors requests still read the selected file's
physical inventory. The loader validates each declared tensor against its
owning shard before changing target weights.

| Input | Previous behavior | Current behavior |
| --- | --- | --- |
| Index naming a subset of a shard | Treat every physical tensor as selected | Read the declared tensor owners |
| Direct safetensors file | Read its physical inventory | Read its physical inventory |

```mermaid
flowchart TD
    S["read_checkpoint, WeightLoader.load, or load_into_existing"] --> I["_checkpoint_selection"]
    I -->|Index| V["_selected_checkpoint_index verifies declared shard owners"]
    I -->|File| F["CheckpointIndex reads the physical tensor inventory"]
    V -->|Missing declared tensor| E["Report the index and shard error"]
    V -->|Valid owners| L["Read selected tensor ranges"]
    F --> L
```

### Validate the assignment plan before placement

Each checkpoint tensor that is selected must resolve to one runtime owner, and
each target must have a unique source and a compatible shape. Strict mode also
checks missing and unexpected names against the plan before loading payloads.

For projections replaced by `create_quant_module`, the source constructor
determines whether each projection owns a bias. Both loading paths check
converted keys after applying scope, skip and tied-weight rules. In permissive
mode, a forbidden projection bias still raises. Loading a projection’s
`qweight` also requires its declared bias unless explicitly skipped. A partial
load of unrelated tensors can leave that projection untouched.

| Invalid checkpoint | Previous behavior | Current behavior |
| --- | --- | --- |
| Two physical spellings target the same slot | Later payload overwrites the first | Reject the ambiguous plan |
| Projection bias mismatch | Permissive load reports mismatch and continues | Reject before copying |
| Strict missing owner | Apply available tensors and then reject | Reject before assigning |
| Incompatible shape | May copy earlier tensors before rejecting | Reject before assigning |

```mermaid
flowchart TD
    S["Read selected checkpoint headers"] --> R["Resolve runtime owners"]
    R --> V["Validate uniqueness, shapes, projection bias and strict census"]
    V -->|Valid| P["Map and place planned tensor ranges"]
    V -->|Invalid| E["Report the validation error"]
```

## Checkpoint safety

`WeightLoader` reads a file only when every byte is accounted for
(`gptqmodel.weight_loader.safety`). A violation raises `UnsafeCheckpointError`.

- **Pickle is refused by `WeightLoader`.** For supported `.bin` state
  dictionaries, [opt in to ZIP conversion](#convert-legacy-bin-weights) in
  `GPTQModel.load` before the weight loader opens the checkpoint.
- **safetensors** rules:
  - Header: a valid header length (at most 100 MB), a UTF-8 header holding one
    JSON object with no duplicate keys and only trailing space padding.
  - Metadata: an optional `__metadata__` that maps strings to strings.
  - Entries: every other entry has exactly `dtype` / `shape` / `data_offsets`,
    a known dtype, a non-negative integer shape, and a byte span equal to
    `numel * itemsize`.
  - Layout: sorted by offset, the tensors start at 0, each begins where the
    previous one ends (no gaps, no overlaps), and the last one ends at
    end-of-file (no trailing bytes).
- **GGUF** rules (also checked before transformers or GPT-QModel reads a GGUF
  source):
  - Tensors start at the data section, sit on `general.alignment` boundaries
    and never overlap.
  - Only the alignment padding needed to reach the next boundary may appear:
    after the header, between tensors and at end-of-file. Every padding byte
    must be zero.
  - Any other unused byte is rejected.

Validation results are cached per path, size and modification time.

## Checkpoint-backed shell materialization

Quantization with `offload_to_disk=True` materializes a meta shell layer by layer
through `gptqmodel.weight_loader.source.CheckpointSource` (it replaced
`LazyTurtle`): a `CheckpointSession` (shard map, validation, targeted reads), a
`CheckpointTranslator` (runtime name -> checkpoint source, HF v5 conversion
maps, aliases, fused experts) and `TensorPlan` / `plan.execute` (the tensor ops).
See [checkpoint-backed materialization](lazy-checkpoint-materialization.md).

### Mistral Large 4 block FP8 and GPTQ exports

The publisher checkpoint stores E4M3 projections and sibling
`qscale_weight` block multipliers in the consolidated safetensors index.
The loader recognizes that basename at the selected checkpoint location.
`MistralLarge4Config.load` validates local FP8 headers and supplies
missing metadata in memory. Explicit quantization declarations and sidecar
files retain their precedence.

| Stage | Previous behavior | Current behavior |
| --- | --- | --- |
| Select a consolidated checkpoint | Link the checkpoint into a temporary sibling directory | Resolve the consolidated index at the selected location |
| Infer missing block FP8 metadata | Rewrite the shadow copy of `config.json` | Pass metadata from the typed config to the quantized loader |
| Admit a saved AWQ checkpoint | Check a quantization argument that the normal reload does not supply | Reject the method read from the checkpoint |
| Write GPTQ tensors | Write publisher paths for packed projections | Write canonical paths and retain auxiliary `mtp_dspark` tensors |

```mermaid
flowchart TD
    A["GPTQModel.load"] --> B["MistralLarge4Config.load"]
    B --> C{"FP8 headers match the declared layout?"}
    C -->|Invalid FP8 inventory| X["Raise checkpoint error"]
    C -->|Valid or ordinary safetensors| D{"Requantization requested?"}
    D -->|Yes| E["CheckpointSource resolves and reads each source projection"]
    D -->|No| F["MistralLarge4QModel._load_quantized_checkpoint_config"]
    F -->|AWQ| Y["Raise NotImplementedError"]
    F -->|FP8 or GPTQ| G["get_checkpoints selects the original safetensors index"]
    G --> H["WeightLoader places the packed projections and scales"]
    classDef failure fill:#fee2e2,stroke:#b91c1c
    class X,Y failure
```

`MistralLarge4ForConditionalGeneration.save` writes canonical paths.
Use `save_original_format=True` when a dense export needs the publisher's
weight names. Both formats load through the native checkpoint adapter.

### Mistral Large 4 attention and replay

`MistralLarge4Attention` limits the indexer's score workspace by evaluating
query tiles. It converts the resulting key indices to a mask shared across
heads. SDPA uses that mask for prefill and decode. The eager backend also
returns attention weights on request. Padded queries produce zero attention
output. KV owners publish replay state only when a later layer reads it, and
each decoder layer receives its own state dictionaries during recomputation.

| Stage | Previous behavior | Current behavior |
| --- | --- | --- |
| Indexer scores | Materialize correlations for all queries at once | Tile queries while keeping stable selection order |
| Attention values | Gather one value vector for every query, selected key and head | Pass the original key and value tensors and a selection mask to attention |
| Layer replay | Mutate the KV and selection dictionaries passed to the layer | Copy the dictionaries before publishing layer output |
| Cache crop | Keep the count from the discarded suffix | Crop cumulative counts alongside KV state so replay starts at the retained count |
| Dense experts | Poll every expert for active tokens | Group the selected routes in expert order and run the occupied experts |

```mermaid
flowchart TD
    A["MistralLarge4DecoderLayer.forward"] --> B["Copy KV and indexer states"]
    B --> C{"Full indexer?"}
    C -->|Yes| D["MistralLarge4Attention._select_indexer_keys tiles queries"]
    C -->|Shared| E["Read the previous indexer selection"]
    D --> F["build_selection_mask"]
    E --> F
    F --> G{"Attention weights requested?"}
    G -->|Yes| H["eager_gqa_forward"]
    G -->|No| I["ALL_ATTN_FUNCTIONS resolves the selected backend"]
    H --> J["Zero padded attention rows and apply the output projection"]
    I --> J
```

Native checkpoint-backed shells consume model geometry and execution options
from the resolved config. Hub selection options such as `local_files_only`,
`revision`, and `subfolder` stay on the checkpoint and processor lookup path.

## Canonical names after native checkpoint conversion

Native model loads match the instantiated parameter tree after the framework's
checkpoint conversions. Structural prefix renames can expose names such as
`model.norm_f.weight` from a checkpoint's `backbone.norm_f.weight`. Expert
converters can emit names such as `feed_forward.experts.gate_up_proj` from
separate weights. GPT-QModel resolves these destinations against the
instantiated model. A direct parameter bank remains a single parameter
through this name translation.

The shared loader discovers split expert banks in the renamed key space.
Previously, raw keys also determined the row order during collection, so
mixing root prefixes could permute experts within a bank. The loader now
applies renamings in raw key order, then collects inputs to the discovered
expert converters in renamed key order before assigning shard slices and
stacking rows.

| Mapping stage | Previous behavior | Current behavior |
| --- | --- | --- |
| Prefix and container renames | Match input names directly against the runtime tree before conversion | Match structural rename results against the runtime tree |
| Expert bank fusion | Use the framework's target spelling | Reuse the original pack operation with a canonical target when the runtime owns it |
| Existing canonical slot | Load the matching name | Load the matching name |
| No matching destination | The load report identifies missing and unexpected keys | The load report identifies missing and unexpected keys |

The loader calls `model._load_checkpoint_weights(state_dict, checkpoint_files, load_config)`
on the constructed instance. A port can adapt the mapping before delegating to
the runtime. The hook returns a loading report. The conversion engine manages
disk offload separately.

```mermaid
flowchart TD
    L["NativeModelBase._load_checkpoint_weights"] --> C["canonical_checkpoint_load_config"]
    C --> S["Apply structural renamings to the checkpoint inventory"]
    C --> T["_canonical_converter_targets resolves expert bank destinations"]
    S --> M["native_checkpoint_key_mapping checks the runtime tree"]
    T --> M
    M --> E["_split_expert_weight_converters discovers complete split banks"]
    E --> A["_checkpoint_load_entries orders discovered expert rows"]
    A --> V["Conversion engine executes tensor assignments and conversions"]
    V -->|No matching destination| R["Load report"]
    V -->|Match| W["Canonical parameters"]
```

A scoped attention converter can name a split output by leaf alone, such as
`q_proj.weight`. The native loader checks the converter's module scope for
the old spelling and its canonical attention owner. The converter still
performs the same split and uses the same scope. A live legacy destination
keeps its original spelling.

```mermaid
flowchart TD
    T["_canonical_converter_targets"] --> S["_scoped_attention_target"]
    S --> O{"Scoped runtime owns the released leaf?"}
    O -->|Yes| K["Keep the converter target"]
    O -->|No| C{"Canonical attention owner exists in the scope?"}
    C -->|Yes| R["Use the canonical projection suffix"]
    C -->|No| K
```

## Configuration ownership for text-only task selection

When a composite checkpoint selects a text-only model, the task owns a copy of
the text config. Parent quantization metadata is copied into that selected
config. This preserves the supplied composite config and lets later
selections reflect the caller's current parent or child policy.

| Operation | Previous ownership | Current ownership |
| --- | --- | --- |
| Select a text-only task | Reuse the caller's nested text config | Copy the nested text config |
| Apply parent quantization policy | Attach the caller's dictionary to the shared child | Copy the dictionary into the selected model's config |
| Construct a second text task | Can inherit stale parent metadata | Resolve the current parent and child policies |

```mermaid
flowchart TD
    T["_NativeModel._task_config"] --> S{"Task takes the text subconfig?"}
    S -->|No| C["Use the composite config"]
    S -->|Yes| B["Copy the selected text config"]
    B --> P["Copy an available parent quantization policy"]
    P --> M["Construct or load the selected text task"]
```

### HYV4 split expert checkpoint reload

A defused HY4 checkpoint stores routed experts as canonical per-expert
`gate`, `up`, and `down` linears. The HY4 text and multimodal loaders first add
their checkpoint renames, then call the shared package loader bridge so
`_split_expert_weight_converters()` can assemble index-ordered fused banks.
The selected `subfolder` supplies the checkpoint files consumed by that
conversion.

| HY4 checkpoint state | Previous behavior | Current behavior |
| --- | --- | --- |
| Complete defused expert tensors | Report every split tensor unexpected and both fused banks missing | Pack complete `gate_up_proj` and `down_proj` banks and load without missing or unexpected keys |
| One expert tensor group incomplete | Assemble a partial bank or silently initialize the fused target | Report both fused banks as missing so the load cannot be accepted as complete |
| Already fused expert banks | Direct fused load | Direct fused load remains unchanged |

```mermaid
flowchart TD
    H["HYV4ForCausalLM or HYV4VLForConditionalGeneration"] --> R["checkpoint_mapping"]
    R --> L["runtime load_checkpoint_weights"]
    L --> C["_split_expert_weight_converters"]
    C --> Q{"Every expert has gate, up, and down?"}
    Q -->|No| M["Report gate_up_proj and down_proj missing"]
    Q -->|Yes| W["WeightConverter MergeModulelist and Concatenate"]
    W --> F["Load fused expert banks"]
    classDef failure fill:#ffe8e8,stroke:#b30000,color:#111;
    class M failure;
```

### Beam split expert checkpoint ingress

Beam's released per-expert `gate_proj`, `up_proj`, and `down_proj`
tensors are matched directly by the `WeightConverter` operations, so the
reverse save path restores the released names. The runtime owns canonical
expert projections and keeps the named router weight in FP32 during
half-precision loads.

| Checkpoint layout | Previous behavior | Current behavior |
| --- | --- | --- |
| Released split expert weights | Report split weights unused and packed banks missing | Assemble the released weights in expert index order |
| Canonical or already fused weights | Existing direct or assembly path | Existing direct or assembly path |

```mermaid
flowchart TD
    L["BeamModelBase._load_checkpoint_weights"] --> C["WeightConverter matches released projection leaves"]
    C --> O["Canonical packed expert banks"]
    O --> Q["Native forward or per-expert AWQ planning"]
```

### Fused expert projection parking

A packed MoE checkpoint reload or export shell parks the registered dense
expert banks on meta before splitting them into expert linears. The loader
uses the same known projection names as defusion, including native `down`
and released `down_proj` spellings.

| OLMoE expert state | Previous behavior | Current behavior |
| --- | --- | --- |
| Fused gate and up weights | Stay on meta until packed load | Stay on meta until packed load |
| Canonical fused down weights | Split into temporary CPU weights | Split on meta before packed load |

```mermaid
flowchart TD
    C["Build packed reload or export shell"] --> F["Find registered fused projections"]
    F --> M["Park gate, up, down and their biases on meta"]
    M --> D["Split expert shells"]
    D --> Q["Replace placeholders with packed projection owners"]
```
