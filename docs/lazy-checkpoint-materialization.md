# Lazy checkpoint materialization

`GPTQModel.shell_direct_meta_materialize()` asks `LazyTurtle` to fill a module's
direct meta tensors from its checkpoint. Constructor-owned nonpersistent
buffers, such as rotary frequencies, have no checkpoint entry and must be
restored separately. An explicit `device` controls their destination. When the
caller leaves `device=None`, a materialized direct parameter establishes the
module's device; an existing direct buffer is the next choice, followed by CPU.

```mermaid
flowchart TD
    A["GPTQModel.shell_direct_meta_materialize"] --> B["LazyTurtle.materialize_direct_meta_tensors"]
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
    F --> L["Select meta or misplaced nonpersistent buffers"]
    H --> L
    J --> L
    K --> L
    L --> M["_restore_missing_nonpersistent_buffers"]
    M --> N{"Buffer is meta?"}
    N -- Yes --> O{"Constructor template available?"}
    O -- No --> Y["Buffer remains meta"]
    O -- Yes --> P["Register restored buffer on selected device"]
    N -- No --> P
    classDef failure fill:#ffe8e8,stroke:#b30000,color:#111;
    class X,Y failure;
```

The earlier default-device branch at `gptqmodel/utils/structure.py:1179-1189`
looked only at direct buffers and chose CPU when they were all meta. The
current branch at `gptqmodel/utils/structure.py:1179-1200` checks materialized
direct parameters first. The restored-buffer selection and call remain at
`gptqmodel/utils/structure.py:1201-1214`.

| `device=None` module state | Earlier restored-buffer device | Current device |
| --- | --- | --- |
| CUDA parameter, meta nonpersistent buffer | CPU | CUDA parameter's device |
| CUDA parameter, CPU nonpersistent buffer | CPU buffer left in place | CUDA parameter's device |
| No direct parameter, materialized direct buffer | Buffer's device | Buffer's device |
| No materialized direct tensor | CPU | CPU |

An explicit device remains authoritative for restored nonpersistent buffers.
If a meta buffer cannot be reconstructed from its module constructor, the
restoration helper leaves it meta; callers must handle that module's custom
initialization requirements.

See [PR #3617](https://github.com/ModelCloud/GPTQModel/pull/3617) for the
CUDA reproducer and change rationale.

## Definition-declared checkpoint aliases and zero-padded rows

Layouts a reversed HF conversion map cannot express are declared as data on
the definition and passed by the loader; LazyTurtle has no model-type checks.
`lazy_checkpoint_aliases` holds `(regex, replacement)` rewrites tried once on
every runtime->checkpoint candidate (DeepSeek-V4 indexer, Qwen4Exp root PLE
tables). `lazy_zero_pad_row_suffixes` names tensors whose concatenated
checkpoint table may be shorter than the shell's (Qwen4Exp n-gram embedding).

```mermaid
flowchart TD
    A["BaseQModel.lazy_checkpoint_aliases<br/>lazy_zero_pad_row_suffixes"] --> B["LazyTurtle.maybe_create"]
    B --> C["_runtime_to_checkpoint_alias_candidates:<br/>renamings, then declared rewrites"]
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
