<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# GigaChat 4 loading and decode

The `gigachat4` port runs Gated DeltaNet and MLA decoder layers. Sparse MLA
uses a DSA indexer to select visible keys. The published FP8 checkpoint stores
both FP8 and dense projections. The module plan uses plain AWQ and keeps
norm gates, the indexer, routers, and recurrent parameters in source precision
when quantizing to GPTQ or AWQ.

| Mechanism | Previous port | Replacement port |
| --- | --- | --- |
| Released tensor names | A GigaChat 4 rule renamed the two indexer projections during eager loading. The lazy loader used reverse aliases. | `_checkpoint_key_for_load` resolves released keys for eager, lazy, and FP8 loading. |
| FP8 shell slots | The model plan included the indexer query for FP8 and filtered modules through the checkpoint's ignore list. | `_select_export_shell_modules` selects projections from the translated FP8 tensor headers. |
| DSA selection | The indexer reduced per-head scores in query blocks and selected keys from the assembled score matrix. | `GigaChat4Indexer.select` scores and selects within each query block. Tied scores prefer the earlier key. |

```mermaid
flowchart LR
    A["GPTQModel.load"] --> B["GigaChat4QModel.loader"]
    B --> C["_checkpoint_key_for_load"]
    C --> D["LocalModelLoader / CheckpointSource"]
    C --> E["_select_export_shell_modules"]
    E --> F{"FP8 weight header maps to a projection?"}
    F -->|Yes| G["Install the FP8 slot"]
    F -->|No| H["Leave the shell as built"]
```

```mermaid
flowchart LR
    A["GigaChat4Attention.forward"] --> B["Append DSA index keys on the execution device"]
    B --> C["Cache.update appends K/V"]
    C --> D["GigaChat4Indexer.select scores and selects by query block"]
    C -->|Offloading enabled| E["Cache layer moves K/V and index keys together"]
    D --> F["Eager or SDPA attention"]
```

The indexer processes up to 256 query rows per score tile. The attention mask
still spans query and key positions. Hybrid caches retain the final linear
attention state and reject rollback. The standalone `GigaChat4MTPLayer` provides
draft hidden states and logits for an explicit caller.
