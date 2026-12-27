# Embedding checkpoint shard replacement

## Public save dispatch

`model.save(dst=directory)` selects a writer from the live model state.
The dense path delegates to the native model. Replacing an embedding or
output head preserves all unchanged weight shards. Packed projections
use the full checkpoint writer.

```mermaid
flowchart TD
    A["model.save(dst=directory)"] --> B{Model state}
    B -->|Dense| C["self.model.save(dst)"]
    B -->|Only endpoints replaced| D["_save_module_replacements"]
    B -->|Packed projections| E["_save_quantized"]
```

Introduced by [PR #5480](https://github.com/ModelCloud/GPTQModel/pull/5480).

`_save_module_replacements()` rewrites only the safetensors shards that contain
replaced modules, then copies missing source files. Each rewritten shard is
read from the source checkpoint. The complete set of replacement shards is
staged before any destination is changed. On a repeated save, indexed prior
tensor keys under each replaced module prefix, plus matching keys found in
affected shards, are removed before the current `module.state_dict()` is
written. An index, when present, is updated to match.

```mermaid
flowchart TD
    A["_save_module_replacements"] --> C["_save_module_replacement_safetensors resolves replacement prefixes"]
    C --> D{"Matching checkpoint shard?"}
    D -- No --> X["ValueError before shard rewrite"]
    D -- Yes --> E["Collect source keys by runtime prefix"]
    E --> F["Read source shard"]
    F --> G["Drop source keys under the replacement prefix"]
    G --> H["Insert current module.state_dict replacements"]
    H --> I["Write complete replacement into a private generation stage"]
    I --> J{"Every shard staged?"}
    J -- No --> Y["Discard stage; previous shards and index stay intact; raise"]
    J -- Yes --> K["_publish_staged_checkpoint backs up every destination"]
    K --> L{"Every staged shard installed?"}
    L -- No --> Z["Restore every previous shard; raise"]
    L -- Yes --> B["_copy_missing_checkpoint_files"]
    B --> N["_save_module_replacements removes old index keys and adds current keys"]
    classDef failure fill:#ffe8e8,stroke:#b30000,color:#111;
    class X,Y,Z failure;
```

| Step | Prior behavior or issue | Current contract |
| --- | --- | --- |
| Rewrite replacement shards | `save_file(tensors, target_path)` opened each destination directly (`gptqmodel/models/writer.py:448` before PR #3623). A later-shard I/O failure could leave an earlier replacement visible. | Every shard is written into a private generation stage; no destination changes until the complete set is ready. |
| Existing destination mode | A direct rewrite retained the file's mode. | `_publish_staged_checkpoint` applies each destination's mode before replacement. A new shard follows the process umask. |
| Failed write | The destination could be truncated, while its index still pointed to it. | No destination is touched until every replacement shard has been staged successfully. If publication itself fails, `_publish_staged_checkpoint` restores every destination. |
| Prior module keys on repeated save | Only source checkpoint keys and existing `weight`/`bias` keys were dropped. Old layout keys such as `proj.old_scale` stayed in the shard and index (`gptqmodel/models/writer.py:396-405` before this change). | `_save_module_replacement_safetensors` collects every indexed key under each runtime prefix and also filters such keys while reading a shard (`gptqmodel/models/writer.py:398-405, 442-449`). `_save_module_replacements` removes those names from the index before adding current keys (`gptqmodel/models/writer.py:942-945`). |

The guarantee covers the complete replacement generation. Before this change,
a failure on the second shard left the first shard published while the
unchanged index still named tensors from the previous generation. Replacement
shards are now staged together and published through the same rollback helper
as the normal streaming writer. The normal writer has used generation
transactionality since
[PR #3584](https://github.com/ModelCloud/GPTQModel/pull/3584).
The module-replacement writer gained per-shard protection in
[PR #3623](https://github.com/ModelCloud/GPTQModel/pull/3623).
Repeated saves also remove keys from prior replacement layouts as described in
[PR #3624](https://github.com/ModelCloud/GPTQModel/pull/3624).
