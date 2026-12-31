# Checkpoint path containment

Checkpoint indexes, safetensors headers, and model configuration files are
untrusted input. Two kinds of values in them are used as filesystem paths:

1. **Tensor names** drive the per-layer directory names that `reshard()` and
   `model.save(dst=dst, config=SaveConfig(shard=ShardConfig(layout="per_layer")))` create.
2. **`weight_map` shard names** drive the files that a module-replacement
   `save()` reads and rewrites.

A value such as `../../../victim/model.layers.0.w` or an absolute
`/tmp/x/a.layers.3.w` used to be joined directly to the output directory, so a
checkpoint could write outside it. The same risk applies to auxiliary files:
`shutil.copy2` follows symlinks, so a repository containing
`README.md -> ~/.ssh/id_rsa` copied the key into the output directory.

All checkpoint-derived paths now pass through
`gptqmodel/utils/checkpoint_paths.py`. The helper is fail-closed: a name that
is absolute, drive-qualified, contains a backslash or NUL, or has an empty,
`.` or `..` component raises `CheckpointPathError` (a `ValueError`) before any
directory is created or file is opened. A path that is written must also
resolve (after `realpath`) under the destination root. A source shard may be a
Hugging Face cache symlink into the sibling blob store, so read-only
resolution is lexical; auxiliary symlinks are allowed only when they resolve
inside the source tree or its HF blob store.

## `reshard()`: tensor names to layer directories

`_resolve_layer_group()` derives a group name such as `model.layers.0` from a
tensor name. `_group_tensors()` now validates that group before
`_write_group()` calls `os.makedirs()`.

```mermaid
flowchart TD
    A["reshard(source_dir, target_dir)"] --> B["_scan_checkpoint"]
    B --> C["_group_tensors"]
    C --> D["_resolve_layer_group(name, prefixes)"]
    D --> E{"group name from tensor name?"}
    E -- "plain relative" --> F["_write_group: os.makedirs(directory)"]
    F --> G["_write_safetensors"]
    E -- "absolute, .., backslash, NUL" --> X["validate_relative_checkpoint_path raises ValueError"]
    X --> Y["staging directory removed; no escaped file"]
    classDef failure fill:#ffe8e8,stroke:#b30000,color:#111;
    class X,Y failure;
```

<a id="save_quantizedsplit_bylayer-staged-layer-directories"></a>

## `model.save(dst=directory, config=SaveConfig(shard=ShardConfig(layout="per_layer")))` and staged layer directories

`_resolve_layer_split_group()` falls back to the tensor-name prefix when a
name is outside the model definition's declared layer prefixes.
`_stream_state_dict_to_layer_dirs()` validates every non-empty group before it
constructs a directory or writes a shard. The staged directory is then
resolved again under the export's private staging root. Validation therefore
finishes before the first shard is written, and an invalid group cannot leave
a partial publication or escape the staging tree.

```mermaid
flowchart TD
    A["model.save with per_layer layout"] --> B["_stream_state_dict_to_layer_dirs"]
    B --> C["_resolve_layer_split_group(tensor name)"]
    C --> D["validate_relative_checkpoint_path(group)"]
    D -- invalid --> X["CheckpointPathError before first shard write"]
    D -- valid --> E["resolve_checkpoint_path(stage, group)"]
    E --> F["write safetensors shard under private stage"]
    F --> G{"all groups complete?"}
    G -- No --> X2["TemporaryDirectory cleanup; prior publication unchanged"]
    G -- Yes --> H["_publish_staged_checkpoint"]
    classDef failure fill:#ffe8e8,stroke:#b30000,color:#111;
    class X,X2 failure;
```

## Module replacement: `weight_map` shard names

The shard name is validated when the checkpoint source is built
(`_QuantizedCheckpointSource`, `CheckpointSource._load_weight_map`) and again at the
writer sink, so a fake or stale `_weight_map` cannot bypass the check.

```mermaid
flowchart TD
    A["_QuantizedCheckpointSource or CheckpointSource._load_weight_map"] --> B["validate_relative_checkpoint_path(shard_name)"]
    B -- invalid --> X["CheckpointPathError before header probe"]
    B -- valid --> C["weight map"]
    C --> D["_save_module_replacement_safetensors"]
    D --> E["resolve_checkpoint_path(model_local_path, shard_name, follow_symlinks=False)"]
    E --> F["resolve_checkpoint_path(save_dir, shard_name, follow_symlinks=True)"]
    F --> G["_atomic_shard_path + save_file"]
    classDef failure fill:#ffe8e8,stroke:#b30000,color:#111;
    class X failure;
```

## Auxiliary files: symlink containment

`reshard._copy_auxiliary_files`, `writer._copy_missing_checkpoint_files`, and
`utils.model.copy_py_files` call `assert_auxiliary_copy_allowed()` before
`shutil.copy2()`.

```mermaid
flowchart TD
    A["_copy_auxiliary_files / _copy_missing_checkpoint_files / copy_py_files"] --> B["assert_auxiliary_copy_allowed"]
    B --> C{"source is a symlink?"}
    C -- No --> G["shutil.copy2"]
    C -- Yes --> D{"realpath under source tree?"}
    D -- Yes --> G
    D -- No --> E{"realpath under HF blobs sibling?"}
    E -- Yes --> G
    E -- No --> X["CheckpointPathError; nothing copied"]
    classDef failure fill:#ffe8e8,stroke:#b30000,color:#111;
    class X failure;
```

## Declared auxiliary files

A definition lists the non-weight files a quantized checkpoint must keep in
`checkpoint_auxiliary_files`, for example `spk_dict.pt` (Qwen2.5-Omni) or the
standalone processor/tokenizer configs (Gemma 3, Gemma 4, Gemma 4 unified).
`_save_quantized` copies them with `writer._copy_declared_checkpoint_auxiliary_files`;
definitions have no per-model copy hook. A file the source does not ship is
skipped, with a warning unless the definition sets
`warn_missing_checkpoint_auxiliary_files = False` (optional legacy assets).

```mermaid
flowchart TD
    A["_save_quantized"] --> B["_copy_declared_checkpoint_auxiliary_files"]
    B --> C["for name in checkpoint_auxiliary_files"]
    C --> D["validate_relative_checkpoint_path"]
    D -- invalid --> X["CheckpointPathError"]
    D --> E{"source file exists?"}
    E -- No --> F["skip; log.warn if warn_missing_checkpoint_auxiliary_files"]
    E -- Yes --> G["assert_auxiliary_copy_allowed"]
    G -- "escaping symlink" --> X
    G -- "regular file, in-tree or HF blob link" --> H["shutil.copy2"]
    classDef failure fill:#ffe8e8,stroke:#b30000,color:#111;
    class X failure;
```

## Before / after

Line numbers are from audit revision `93d3ae7a`.

| Path | Before | After |
| --- | --- | --- |
| Reshard layer directory | `directory = os.path.join(staging_dir, group_name)` (`gptqmodel/reshard.py:882`) joined an unvalidated tensor-derived group | `_group_tensors` validates the group with `validate_relative_checkpoint_path` before `_write_group` |
| Layer-split save | `_stream_state_dict_to_layer_dirs` joined a tensor-derived fallback group directly under the staging root | each group is validated before shard writes and its staged directory is resolved under the private stage |
| Quantized checkpoint source | `_QuantizedCheckpointSource` only proved `safe_open` succeeded (`gptqmodel/models/base.py:304-312`) | every `weight_map` value is validated, then resolved lexically under `model_local_path` |
| Checkpoint source weight map | `_load_weight_map` returned raw index values (`gptqmodel/utils/structure.py:1494-1499`) | values are validated before they enter `_weight_map` |
| Writer shard target | `target_path = os.path.join(save_dir, shard_name)` (`gptqmodel/models/writer.py:506-524`) | `resolve_checkpoint_path` validates and realpath-checks both source and target |
| Auxiliary copies | bare `shutil.copy2` (`gptqmodel/reshard.py:729-741`, `gptqmodel/models/writer.py:530-549`, `gptqmodel/utils/model.py:2110-2116`) | `assert_auxiliary_copy_allowed` rejects escaping symlinks; HF blob links still copy |
| EXL3 passthrough | `_is_safe_relative_checkpoint_shard` had its own rule list (`gptqmodel/models/writer.py:1036`) | delegates to `validate_relative_checkpoint_path`, so one rule set covers every sink |

## Contract

| Situation | Result |
| --- | --- |
| Tensor-derived group is `../../../victim/model.layers.0` | `ValueError`; staging directory is removed |
| Tensor-derived group is `/tmp/x/a.layers.3` | `ValueError`; no absolute directory is created |
| Layer-split tensor group escapes the private stage | `CheckpointPathError` before the first shard write; prior publication remains unchanged |
| `weight_map` shard is `../outside.safetensors` or absolute | `CheckpointPathError` before the shard header is opened |
| Shard is `model.layers.0/layer.safetensors` | accepted (nested relative path) |
| Shard is a symlink into the HF blob store | accepted for reads |
| Auxiliary symlink resolves outside the source tree and blob store | `CheckpointPathError`; nothing is copied |
| Auxiliary symlink resolves into the HF blob store | copied as before |

Regression coverage lives in `tests/test_reshard.py`,
`tests/test_split_by_layer_save.py`, and
`tests/test_checkpoint_path_security.py`. The fix for issue #3969 introduced
the reshard and module-replacement portions of this contract.
