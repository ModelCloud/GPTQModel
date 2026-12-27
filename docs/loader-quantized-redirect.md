<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Loading and saving checkpoints

Use `GPTQModel.load(model_id_or_path=path)` for source and packed checkpoints. Supply
`quantize_config=` to prepare a source for quantization. Packed checkpoints
supply their own settings. Use `model.save(directory)` for all three output
layouts. The source and packed loading strategies are private.

For keyword calls, replace `pretrained_model_name_or_path` with
`model_id_or_path` in native checkpoint loaders, processor base classes,
feature extractors, and custom generation loaders. Positional calls keep
the same argument order. The checkpoint format is unchanged.

Model-specific `load` methods also take `model_id_or_path=`. Replace
`path=`, `directory=`, or `model_local_path=` when calling these methods
directly. For example, a local speech checkpoint can be opened with
`GraniteSpeechProcessor.load(model_id_or_path=directory)`. The keyword
identifies the source. A loader that requires local files still needs a
local directory.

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

Call `asset.save(directory)` on a native config, tokenizer, feature extractor,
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
its base class. Use `GPTQModel.load(model_id_or_path=path)` for both dense and packed checkpoints.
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

config = ModelConfig.load(model_id_or_path="./checkpoint")
assert isinstance(config, ConfigBase)
config.save("./export")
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

tokenizer = Tokenizer.load(model_id_or_path="./checkpoint")
assert isinstance(tokenizer, TokenizerBase)
tokenizer.save("./export")
```

The standalone and integrated runtimes share the same classes. Import
`PythonBackend` or `TokenizersBackend` from `gptqmodel_torch.runtime` when
implementing a tokenizer. External class names in checkpoint metadata
remain data for the registry. The Python aliases have been removed.

```mermaid
classDiagram
    TokenizerBase <|-- PythonBackend
    TokenizerBase <|-- TokenizersBackend
```
