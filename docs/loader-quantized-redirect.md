<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Loading and saving checkpoints

Use `GPTQModel.load(path)` for source and packed checkpoints. Supply
`quantize_config=` to prepare a source for quantization. Packed checkpoints
supply their own settings. Use `model.save(directory)` for all three output
layouts. The source and packed loading strategies are private.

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

For configuration-only access, call `QuantizeConfig.load(directory)` and
`config.save(directory)`. Models use `LocalModelLoader.build(config)` for
an unpopulated shell and `LocalModelLoader.load(path)` for a populated model.
Downstream Transformers callers continue to own their own integration APIs.

Load individual assets from a local directory without constructing the network.
Use a checkpoint with processor metadata for the processor example.

```python
from gptqmodel import ModelConfig, Processor, Tokenizer

config = ModelConfig.load(directory)
tokenizer = Tokenizer.load(directory)
processor = Processor.load(directory, config=config, tokenizer=tokenizer)
config.save(output)
processor.save(output)
```
