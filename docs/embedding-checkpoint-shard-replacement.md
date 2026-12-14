# Embedding checkpoint shard replacement

## Public save dispatch

`GPTQModel.save()` and `GPTQModel.save_pretrained()` route on the same model
state before either writer runs (`gptqmodel/models/writer.py:2034-2056`,
`gptqmodel/models/base.py:4267-4363`). A dense wrapper delegates to the wrapped
Transformers model. A checkpoint whose only changed payload is a module
replacement uses `save_quantized_embeddings()`. An ordinary quantized
checkpoint keeps the full `save_quantized()` writer.

Before this change `save_pretrained()` always called `save_quantized()`:

```mermaid
flowchart TD
    S["save_pretrained"] --> Q["save_quantized"]
    D["dense wrapper"] --> S
    R["module-replacement checkpoint"] --> S
    Q --> E["ValueError: model is not quantized"]
    Q --> W["dense model.embed_tokens.weight; packed endpoints dropped"]
    classDef failure fill:#ffe8e8,stroke:#b30000,color:#111;
    class E,W failure;
```

The current flow is shared by both public names:

```mermaid
flowchart TD
    A["GPTQModel.save"] --> B{"self.quantized?"}
    P["GPTQModel.save_pretrained"] --> B
    B -- No --> C["self.model.save_pretrained"]
    B -- Yes --> D{"_model_free_weight_only_replacements_only?"}
    D -- Yes --> E["save_quantized_embeddings"]
    D -- No --> F["save_quantized"]
    C -.-> X["writer errors propagate"]
    E -.-> X
    F -.-> X
    classDef failure fill:#ffe8e8,stroke:#b30000,color:#111;
    class X failure;
```

| Model state | Before `save_pretrained()` | Current contract |
| --- | --- | --- |
| Dense wrapper | `save_quantized()` raised `ValueError` (`gptqmodel/models/writer.py:2034-2042` before this change) | `self.model.save_pretrained()` owns config, tied weights and sharding (`gptqmodel/models/writer.py:2045-2046`) |
| Weight-only module replacement | `save_quantized()` rebuilt the checkpoint and wrote the dense embedding tensor, dropping the packed payload | `save_quantized_embeddings()` preserves the replaced modules (`gptqmodel/models/writer.py:2047-2052`) |
| Ordinary quantized | `save_quantized()` | unchanged (`gptqmodel/models/writer.py:2053-2054`) |

`save()` already selected the writer by state
(`gptqmodel/models/base.py:4319-4363`); the override now follows the same
branches, so the two public names cannot disagree.

Introduced by [PR #5480](https://github.com/ModelCloud/GPTQModel/pull/5480).

`save_quantized_embeddings()` rewrites only the safetensors shards that contain
replaced modules, then copies missing source files. Each rewritten shard is
read from the source checkpoint. The complete set of replacement shards is
staged before any destination is changed. On a repeated save, indexed prior
tensor keys under each replaced module prefix, plus matching keys found in
affected shards, are removed before the current `module.state_dict()` is
written. An index, when present, is updated to match.

```mermaid
flowchart TD
    A["save_quantized_embeddings"] --> C["_save_module_replacement_safetensors resolves replacement prefixes"]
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
    B --> N["save_quantized_embeddings removes old index keys and adds current keys"]
    classDef failure fill:#ffe8e8,stroke:#b30000,color:#111;
    class X,Y,Z failure;
```

| Step | Prior behavior or issue | Current contract |
| --- | --- | --- |
| Rewrite replacement shards | `save_file(tensors, target_path)` opened each destination directly (`gptqmodel/models/writer.py:448` before PR #3623). A later-shard I/O failure could leave an earlier replacement visible. | Every shard is written into a private generation stage; no destination changes until the complete set is ready. |
| Existing destination mode | A direct rewrite retained the file's mode. | `_publish_staged_checkpoint` applies each destination's mode before replacement. A new shard follows the process umask. |
| Failed write | The destination could be truncated, while its index still pointed to it. | No destination is touched until every replacement shard has been staged successfully. If publication itself fails, `_publish_staged_checkpoint` restores every destination. |
| Prior module keys on repeated save | Only source checkpoint keys and existing `weight`/`bias` keys were dropped. Old layout keys such as `proj.old_scale` stayed in the shard and index (`gptqmodel/models/writer.py:396-405` before this change). | `_save_module_replacement_safetensors` collects every indexed key under each runtime prefix and also filters such keys while reading a shard (`gptqmodel/models/writer.py:398-405, 442-449`). `save_quantized_embeddings` removes those names from the index before adding current keys (`gptqmodel/models/writer.py:942-945`). |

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
