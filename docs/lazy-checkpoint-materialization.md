# Checkpoint-backed (lazy) materialization

A quantization run with `offload_to_disk=True` builds the model as a meta
shell and fills each module from the checkpoint only when the looper reaches
it. `gptqmodel.weight_loader.source.CheckpointSource` owns that job
(`BaseQModel.checkpoint_source`). It replaces `LazyTurtle` (#6471, PR #6473).

## Components

| Piece | Module | Owns |
| --- | --- | --- |
| `CheckpointSession` | `weight_loader/session.py` | the selected checkpoint: shard map, shard-path containment, header validation, targeted reads |
| `CheckpointTranslator` | `weight_loader/translate.py` | runtime name -> checkpoint source: HF v5 reverse conversion maps, scoped renamings, module_tree MoE aliases, definition aliases, fused experts, Chunk/Interleave, ERNIE, concat/MergeModulelist, zero-pad rows, tie-partner fallback |
| `TensorPlan` / `execute` | `weight_loader/plan.py` | the ordered ops that build one runtime tensor (select, split, interleave, chunk, transpose, assemble, zero-pad, MiMo decode, shape check) |
| `CheckpointSource` | `weight_loader/source.py` | materialize a submodule / direct meta tensors / the whole shell, raw tensors for the floatx/MX decoder, tie snapshot, native-fp32 slots, init-only buffers, no-placement params |

Open a local directory with `CheckpointSource.load(src=directory, config=config, dtype=dtype)`.
The optional `dtype` sets the precision used to identify native FP32 slots.
When omitted or set to `"auto"`, the source infers it from the target model.

## New flow

```mermaid
flowchart TD
    L["loader: offload_to_disk meta shell"] --> F["CheckpointSource.load"]
    F --> S["CheckpointSession: validate + parse shard headers once"]
    F --> T["CheckpointTranslator: conversion maps, aliases"]
    F --> TS["tie snapshot (lock first, #4799/#4973)"]
    Q["looper reaches a layer"] --> M["shell_module_materialize -> CheckpointSource.materialize_submodule"]
    M --> P["translator.plan_tensor / resolve: TensorPlan per tensor"]
    P --> X["plan.execute: targeted mmap read -> decode -> transform/assemble -> shape check"]
    X --> PUB["publish-before-swap (#5088), dtype follows the shell slot"]
    PUB --> R["window unmapped when the source tensor is freed"]
    S -. "pickle-only / unsafe shard / bad header" .-> E1["UnsafeCheckpointError / CheckpointPathError"]
    X -. "missing shard / shape mismatch" .-> E2["RuntimeError: CheckpointSource: phase kind name ..."]
    classDef failure fill:#ffe8e8,stroke:#b30000,color:#111;
    class E1,E2 failure;
```

## Old vs new

| Concern | Before (`LazyTurtle`, `utils/structure.py`) | After |
| --- | --- | --- |
| Shard reads | `safe_open` handle per module and shard, whole-shard mapping | `CheckpointSession` targeted reads; a window maps only one tensor's bytes and is released with it |
| Memory release between layers | staging copies of shards per layer scope + prune bookkeeping | nothing to release: mappings die with the tensors |
| Pickle sources | converted to safetensors in a refcounted cache | refused (convert to safetensors first) |
| Shard layout | warned when shards were not layer-wise | irrelevant (targeted reads); warning removed |
| Name resolution | private `LazyTurtle._resolve_*` methods | `CheckpointTranslator` (moved unchanged: same rules, same precedence) |
| Tensor transforms | inline in the read loops | `TensorPlan` + `plan.execute` |
| Owner attribute | `BaseQModel.turtle_model` | `BaseQModel.checkpoint_source` |
| Writer / module-replacement source | private `_weight_map`, `model_local_path`, `_index_filename` | `weight_map`, `root`, `index_filename`, `resolve_tensor_source`, `resolve_module_path` |
| Error prefix | `LazyTurtle:` | `CheckpointSource:` |

## Fused MXFP4 expert source ranges

When calibration requests one defused expert, the reader selects its
leading-axis blocks and scales from the fused checkpoint tensors. It then
applies the same gate/up split to the bounded slice.

```mermaid
flowchart TD
    A["CheckpointSource._load_fused_mx_weight_tensors"] --> B{"Has an expert index?"}
    B -- Yes --> C["Read only that expert's block and scale ranges"]
    B -- No --> D["Read the selected packed tensors"]
    C --> E["slice_fused_mx_checkpoint_tensor"]
    D --> E
```

## Non-persistent buffer resolution

Non-persistent buffers are derived during module construction and have no
checkpoint entry. Eager loading (`_materialize_non_persistent_buffers`),
recursive lazy materialization (`_copy_checkpoint_tensors_into_submodule`),
and direct-meta materialization (`materialize_direct_meta_tensors`) all call
`gptqmodel.utils.structure.resolve_non_persistent_buffers`. The resolver groups
requests by storage, rebuilds each alias group once, validates every shape, and
publishes nothing when any group fails.

| Situation | Before | After |
| --- | --- | --- |
| Missing constructor template | Eager registered `empty_like` with uninitialized values; lazy left the buffer meta | `NonPersistentBufferError` naming the owner path and buffer |
| Shared aliases | Buffers resolved independently, so aliases could lose shared storage | One base per group. The resolver can use a later alias as the source and copies values into the shell's view layout when needed. |
| Already materialized sentinel | Lazy preserved it; eager only skipped non-meta buffers | Preserved on the requested device |
| Checkpoint-owned persistent sibling | A checkpoint copy could overwrite an already materialized derived buffer | The loader replaces the persistent slot when the buffers share storage. It ignores checkpoint entries for derived slots. |
| Explicit owner | No extension point | `rebuild_non_persistent_buffers()`, `NON_PERSISTENT_BUFFER_OWNERS`, or `non_persistent_buffer_owner(name)` |
| Template config for a nested owner | A module without a config used the root model config or loader fallback | Use the nearest config along the loader's registered owner path before the root or loader fallback |
| Shape mismatch | Eager fell back to `empty_like`; lazy skipped the slot | Atomic failure before any alias group is published |
| RNG stream | Eager restored it; lazy template construction consumed it | Resolver restores the caller's RNG state on every path |

```mermaid
flowchart TD
    A["Eager, recursive lazy, or direct lazy loader"] --> B["Collect non-persistent buffers in scope"]
    B --> C["resolve_non_persistent_buffers groups by storage"]
    C --> D{"Group already materialized?"}
    D -- Yes --> E["Preserve value; move complete storage if requested"]
    D -- No --> F{"Declared owner or scratch?"}
    F -- Yes --> G["Run initializer on the shared CPU view"]
    F -- No --> H{"rebuild_non_persistent_buffers()?"}
    H -- Yes --> I["Use owner factory mapping"]
    H -- No --> J["Build constructor template using the owner or nearest ancestor config"]
    I --> K["Validate shape, dtype, and device"]
    J --> K
    G --> K
    E --> L
    K --> T["Copy values into shell views and move the shared storage"]
    T --> L["Publish all resolved buffers as persistent=False"]
    K -. "missing or mismatched value" .-> X["NonPersistentBufferError with owner path and buffer name"]
    classDef failure fill:#ffe8e8,stroke:#b30000,color:#111;
    class X failure;
```

`resolve_non_persistent_buffers` also handles aliases whose first registered
buffer is a sliced view. Owner hooks and constructor templates build values
on CPU. If a source matches the shell layout and covers the group, the
resolver copies its backing storage. Otherwise, it copies the rebuilt values
into views with the shell's shape, stride, and offset. The resolver moves
the completed storage once, then recreates the views on the requested
device.

For constructors that accept `config`, `_build_module_init_template` uses the
owner's own config first. Otherwise it checks the ancestors on the supplied
module path, which identifies the relevant branch even when a module also
appears elsewhere in the tree. If that path does not resolve to the owner or
there is no ancestor config on the path, it uses the root config and then the
loader fallback. Rotary restoration and block-float shell loading pass the
paths collected during their module traversals.

## Direct-meta materialization

`GPTQModel.shell_direct_meta_materialize()` asks `CheckpointSource` to fill a module's
direct meta tensors from its checkpoint. Constructor-owned nonpersistent
buffers, such as rotary frequencies, have no checkpoint entry and are restored
by the shared resolver. An explicit `device` controls their destination. When
the caller leaves `device=None`, a materialized direct parameter establishes
the module's device; an existing direct buffer is the next choice, followed by
CPU.

```mermaid
flowchart TD
    A["GPTQModel.shell_direct_meta_materialize"] --> B["CheckpointSource.materialize_direct_meta_tensors"]
    B --> C{"Target device is meta?"}
    C -- Yes --> X["ValueError: meta target is unsupported"]
    C -- No --> D["_materialize_direct_meta_tensors loads checkpoint entries"]
    D --> E{"Explicit device?"}
    E -- Yes --> F["Use explicit device"]
    E -- No --> G{"Materialized direct parameter?"}
    G -- Yes --> H["Use parameter device"]
    G -- No --> I{"Materialized direct buffer?"}
    I -- Yes --> J["Use buffer device"]
    I -- No --> K["Use CPU"]
    F --> L["_restore_nonpersistent_buffers"]
    H --> L
    J --> L
    K --> L
    L --> M["resolve_non_persistent_buffers"]
    M --> N["Register restored buffers on selected device"]
    M -. "unresolved or shape mismatch" .-> Y["NonPersistentBufferError; buffers stay meta"]
    classDef failure fill:#ffe8e8,stroke:#b30000,color:#111;
    class X,Y failure;
```

An explicit device remains authoritative for restored nonpersistent buffers.
If a required buffer cannot be reconstructed, the load fails with its owner path
and buffer name before the module is returned. See
[PR #3617](https://github.com/ModelCloud/GPTQModel/pull/3617) for the CUDA
reproducer and earlier device-selection rationale.

## Definition-declared checkpoint aliases and zero-padded rows

Layouts a reversed HF conversion map cannot express are declared as data on
the definition and passed by the loader; CheckpointSource has no model-type checks.
`lazy_checkpoint_aliases` holds `(regex, replacement)` rewrites tried once on
every runtime->checkpoint candidate (DeepSeek-V4 indexer, Qwen4Exp root PLE
tables). `lazy_zero_pad_row_suffixes` names tensors whose concatenated
checkpoint table may be shorter than the shell's (Qwen4Exp n-gram embedding).

`CheckpointTranslator` first tries the reversed conversion map, then
definition-declared rewrites and their converted forms. Generic container
spellings come next, including spellings of the already-converted paths.
Their converted forms come last, so a released name such as Nemotron-Omni's
`attn.proj.weight` can resolve through the `attention.o_proj.weight` alias.

```mermaid
flowchart TD
    A["BaseQModel.lazy_checkpoint_aliases<br/>lazy_zero_pad_row_suffixes"] --> B["CheckpointSource.load"]
    B --> C["_runtime_to_checkpoint_alias_candidates:<br/>renamings → declared rewrites and renamings<br/>→ container aliases → their renamings"]
    B --> D["_read_concat_checkpoint_source"]
    D --> E{"dim 0, declared suffix,<br/>fewer rows than shell?"}
    E -- Yes --> F["append zero rows"]
    E -- No --> G["assemble parts as read"]
    F --> H{"shape equals shell?"}
    G --> H
    H -- No --> X["RuntimeError: concatenated shape mismatch"]
    classDef failure fill:#ffe8e8,stroke:#b30000,color:#111;
    class X failure;
```

Padding applies to params and buffers alike, so a suffix must name a parameter.

For ChatGLM, the definition derives its lazy aliases and the eager loader's
key conversion from the same family inventory used by the standalone
decoder. The fused SwiGLU projection has one runtime owner, `mlp.fused_gate_up`.

| Boundary | Earlier behavior | Current behavior |
| --- | --- | --- |
| Eager dense load | The generic FFN mapping failed to bind the released and legacy fused names | `LocalModelLoader` validates the family rename against the runtime shell |
| Lazy materialization | Only the released `mlp.dense_h_to_4h` alias resolved | The translator tries the released name and the legacy `mlp.up` alias |
| Packed and standalone checkpoints | Each boundary declared both spellings independently | Both use the shared map, and exports publish the released name |

```mermaid
flowchart TD
    A["ChatGLM fused projection checkpoint names"] --> B["LocalModelLoader validates eager source names"]
    A --> C["CheckpointTranslator resolves lazy payload"]
    A --> D["Packed loader and StandaloneChatGLM normalize source names"]
    B --> E["mlp.fused_gate_up runtime owner"]
    C --> E
    D --> E
```

## Module-scoped checkpoint reads

`CheckpointSession` indexes the tensor names for its selected checkpoint once.
Alias resolution checks candidate prefixes against that index. Materialization
enumerates only the matching names in their original inventory order and reuses
the session's existing per-shard readers.

```mermaid
flowchart TD
    A["CheckpointSource receives a module request"] --> B["CheckpointTranslator checks alias candidates with CheckpointSession.has_prefix"]
    B --> C["CheckpointSession.names_with_prefix returns matching leaves"]
    C --> D["CheckpointSession.read reuses per-shard indexes"]
```

### Bulk sync reuse

`CheckpointSource.sync_all_meta` shares direct parameters or buffers only when
their source selections and destination conversions agree. The cache identity
includes the target shape and dtype, the transpose intent for a direct read,
the zero-padding policy for assembly, and the gradient flag for parameters.

| Situation | Previous behavior | Current behavior |
| --- | --- | --- |
| Same source and conversion | Decode again and discard the duplicate | Register the existing tensor without a second read |
| Same source, different target layout | The first cached layout can replace the decoded result | Decode and register each layout separately |

```mermaid
flowchart TD
    S["CheckpointSource.sync_all_meta"] --> D["_materialize_direct_meta_tensors resolves source and target layout"]
    D --> K{"Matching conversion in cache?"}
    K -->|Yes| P["Register cached tensor"]
    K -->|No| R["Read and transform checkpoint payload"]
    R -->|Success| C["Cache and register owned tensor"]
    R -->|Invalid source or shape| E["Report materialization error"]
```
