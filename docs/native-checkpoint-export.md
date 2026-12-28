# Compose native checkpoint passthrough

Preserve source-native checkpoint names and untouched tensors, stream exact passthrough exports, reject incomplete publication trees (every module an EXL3 quant-log row names must be packed), and keep the tensor manifest out of the model config. Retain early auxiliary-source validation and the earlier atomic shard writer.

This page describes the shipped API and conditional calls carried from the working fork. It is a structural call map, with no invented execution ordering between public entry points. Solid edges name calls present in the source; dashed edges expose class entry points. Rejected states and propagated failures are marked separately.

```mermaid
flowchart TD
    S1["_exllamav3_checkpoint_passthrough_plan"]
    S2["_build_exllamav3_checkpoint_passthrough_state_dict"]
    S4["_exllamav3_owned_native_source_names"]
    S3["ModelWriter"]
    E["RuntimeError, TypeError, ValueError"]
    S1 -->|"raises on rejected input/state"| E
    S2 -->|"raises on rejected input/state"| E
    S2 -->|"scopes native entries"| S4
    S3 -->|"calls where selected"| S1
    S3 -->|"calls where selected"| S2
    S3 -->|"raises on rejected input/state"| E
    style E fill:#fee,stroke:#b22
```

| Before this extraction layer | Carried implementation |
|---|---|
| API absent in the previous stack layer (path/symbol checked) | `gptqmodel/models/writer.py::_exllamav3_checkpoint_passthrough_plan`: `_exllamav3_checkpoint_passthrough_plan` |
| API absent in the previous stack layer (path/symbol checked) | `gptqmodel/models/writer.py::_build_exllamav3_checkpoint_passthrough_state_dict`: `_build_exllamav3_checkpoint_passthrough_state_dict` |
| Previous stack layer: `gptqmodel/models/writer.py:799` | `gptqmodel/models/writer.py::ModelWriter`: `ModelWriter` |

## Indexed auxiliary tensor selection

The quantized writer preserves definition-selected auxiliary tensors such as
MTP weights. When a model index describes the source, the writers select keys
from its weight map before opening their owning shards. A declared selected
weight that cannot be read still aborts the export. When no index is
available, the readers scan the provided or discovered safetensors files.

| Source | Previous behavior | Current behavior |
| --- | --- | --- |
| Indexed source | Scan every shard header and reread the index to check missing selections | Read the index once and open only matching shards |
| Explicit files or no index | Scan available headers | Scan available headers |

```mermaid
flowchart TD
    S["_load_tensors_by_selectors"] --> I{"Source has an applicable weight map?"}
    I -->|Yes| M["Group selected keys by owning shard"]
    I -->|No| F["Scan explicit or discovered file headers"]
    M --> R["Read selected auxiliary payloads"]
    F --> R
    R -->|Complete| E["Merge selected tensors into exported state"]
    R -->|Missing indexed keys| X["Raise before checkpoint publication"]
```

## Passthrough ownership scope

The source index describes the whole on-disk checkpoint, not the loaded model. A
reduced `num_hidden_layers` copy of an 8B checkpoint still indexes every layer
above the cut, and MTP / next-token heads are commonly present even though the
model never instantiates them.

`_build_exllamav3_checkpoint_passthrough_state_dict` therefore asks
`_exllamav3_owned_native_source_names` which native entries the loaded model
owns before it publishes anything:

| Source entry | Published? |
| --- | --- |
| Its owning module exists in the model (the model's own state covers it) | yes, byte-for-byte from the source shard |
| A runtime parameter/buffer resolves to it through the checkpoint source's runtime -> checkpoint alias chain | yes, byte-for-byte from the source shard |
| No owning module and no alias resolves to it (a layer above the cut, an MTP head) | no, and the skipped names are logged |
| Ownership cannot be enumerated | every entry is kept (fail closed) |

The scope only removes entries the model cannot use; every retained entry still
comes from its original shard with its original dtype and bytes, and the packed
EXL3 tensors are published exactly as before.

The previous stack layer supplies dependencies. Standalone store/policy APIs are connected by the later processor, looper and model layers rather than being enabled implicitly here.

Validation for this extraction is limited to Python parsing, dependency inspection and whitespace checks. Existing regression/oracle tests are carried with the feature; no new model quantization, accelerator work, hardware benchmark or broad runtime revalidation was performed. The author reports successful prior use in the fork. This draft seeks initial feedback on value and scope before further refactoring or validation.

### Exact passthrough save preflight

A quantized save resolves its complete tensor inventory before opening output
files. Exact EXL3 passthrough preserves definition-declared auxiliary state in
addition to checkpoint-owned native buffers and newly packed tensors. Existing
packed and native owners keep precedence over auxiliary selectors.

| Save boundary | Previous behavior | Current behavior |
| --- | --- | --- |
| Destination overlaps a live tensor source | Write metadata and then reject | Reject before writing metadata |
| Declared auxiliary tensor outside the runtime model | Omit it during exact passthrough | Add it beside the owned tensors |
| Unrelated tensors in uninstantiated source layers | Exclude them | Exclude them |

```mermaid
flowchart TD
    D["Resolve export format and tensor owners"] --> A["Add declared auxiliary tensors"]
    A --> V{"Live references outside the destination?"}
    V -->|No| E["Reject before opening output files"]
    V -->|Yes| P["Publish metadata and packed checkpoint"]
```

### Staging and reusing a sharded publication

The quantized writer stages replacement shards, configuration and the new
index before it updates an existing destination. If a publication rename
fails, the previous files are restored from their retained copies. A GPTQ
export retains its existing ID only when the complete previous tensor
inventory and shard metadata authenticate against the current tensor plan.

| Save operation | Previous behavior | Current behavior |
| --- | --- | --- |
| A later shard write fails | Earlier shards could replace the existing generation | Existing checkpoint files retain their original bytes |
| A destination rename fails | Prior renames could leave mixed ownership | Restore the previously published files |
| Unchanged GPTQ export | Allocate a fresh ID and rewrite identical payloads | Reuse authenticated shard payloads and the existing ID |
| Changed packed payload | Allocate a fresh ID | Allocate a fresh ID |

```mermaid
flowchart TD
    P["Resolve the export tensor plan"] --> A{"Previous generation authenticates?"}
    A -->|Yes| E["Reuse its identity and matching shard files"]
    A -->|No| N["Stage replacement shards"]
    E --> M["Stage metadata and index"]
    N --> M
    M --> C["Publish files and index"]
    C -->|Rename fails| R["Restore previous files"]
    C -->|Success| D["Retire superseded shards"]
```

### Replacing a layer-split export with a flat export

During a flat save, `_save_quantized` snapshots the old model index's payload
paths. The writer completes the flat payloads and publishes their new index
atomically, or removes the old index for a single file. It then retires
superseded checkpoint-owned shards, including nested layer payloads and flat
global groups. Files outside the old model index keep their existing ownership.

| Transition | Previous behavior | Current behavior |
| --- | --- | --- |
| Layer-split to flat | Layer and global payloads survive without their index | Retire the superseded payloads after writing the new model |
| Subsequent `reshard` | An unindexed single-file export can expose duplicate tensors | The directory supplies one current owner per model tensor |

```mermaid
flowchart TD
    S["_save_quantized selects flat layout"] --> I["_read_safetensors_weight_map snapshots old payloads"]
    I --> W["streaming_state_dict_to_shards writes replacement payloads"]
    W -->|Complete| P["Publish or remove model index"]
    W -->|Write fails| F["Report write failure"]
    P --> C["Retire superseded checkpoint paths within destination"]
    C --> R["reshard finds current model payloads"]
```

### Live and exported model configuration

`_save_quantized` passes its detached publication config to
`_save_model_configs_without_weights`. The live model and its decoder continue
to share their original config. The exported artifact carries the save-time
quantization metadata and generation settings from that save.

| Operation | Previous behavior | Current behavior |
| --- | --- | --- |
| Save a newly quantized model | Replace the live outer config with the export copy | Serialize the copy directly |
| Update public cache policy after save | The decoder can follow a different config | The decoder follows the shared live config |

```mermaid
flowchart TD
    Q["_save_quantized"] --> C["Build detached export config"]
    C --> S["_save_model_configs_without_weights writes export metadata"]
    Q --> L["Live model and decoder retain shared config"]
    L --> F["Next forward observes updated public settings"]
```

### TT block-float layout changes

TT block-float exports use the standard flat or per-layer safetensors writer.
The packed codes, exponents, shape tensors and dense tensors use the same
payload bytes in both layouts. The writer publishes the index atomically and
then removes old checkpoint-owned shard files, including a root single file
that could otherwise shadow newly sharded weights.

| Save operation | Previous behavior | Current behavior |
| --- | --- | --- |
| Per-layer TT save | Write flat shards | Write indexed layer directories |
| Invalid split option | Accept the option silently | Reject it before export |
| Single-file to sharded TT replacement | Leave the old single file visible | Publish current owners and retire the old single file |

```mermaid
flowchart TD
    S["save validates ShardConfig"] --> T["save_blockfloat_model collects packed tensors"]
    T --> P["_write_shards selects flat or layer streaming writer"]
    P --> I["Publish model index atomically"]
    I --> R["Retire superseded checkpoint shards"]
    P -->|Write fails| E["Report write error"]
```


## Resuming a dense export

`dequantize_model(..., resume=True)` reads the source configuration and merges
in legacy quantization sidecar fields before deciding whether to reuse output
shards. Reuse requires a matching manifest and a readable shard.

| Resume input | Previous behavior | Current behavior |
| --- | --- | --- |
| Decode configuration or detected format changes | A matching path, shard layout and dtype could reuse the previous weights | Rebuild using the effective configuration and detected format |
| Dynamic rules change order | The manifest did not record rule order | Rebuild using the new first-match order |
| A replacement layout is interrupted | The first new progress record could lose track of obsolete files | Keep obsolete files on the cleanup list until the replacement index is published and the files are removed |

```mermaid
flowchart TD
    S["dequantize_model merges checkpoint configuration"] --> I["_resume_identity records config, format and source"]
    I --> M{"Matching manifest and readable shard?"}
    M -->|Yes| R["Reuse completed shard"]
    M -->|No| D["Retire old identity before writing replacement shards"]
    R --> P["Publish replacement index after all shards finish"]
    D --> W["Decode shard and record progress and pending cleanup"]
    W --> P
    P --> C["Remove obsolete shards and record final manifest"]
```
