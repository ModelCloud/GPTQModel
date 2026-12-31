# Attention selection and architecture capabilities

Use the [generated architecture matrix](model-capabilities.md) to compare model types.
To inspect a model without opening a checkpoint, use its registered model type.

```python
from gptqmodel import ATTN, FEATURE, TRAIT, GPTQModel, SDPAttn

caps = GPTQModel.capabilities("llama")
assert ATTN.SDPA in caps.attention
assert GPTQModel.supports("llama", FEATURE.ROTATION)
models = GPTQModel.list_models(traits={TRAIT.MOE}, supports={FEATURE.ATTN_FLEX})

model = GPTQModel.load("./checkpoint", attn=SDPAttn())
print(model.attn, model.traits, model.explain_attention())
```

Pass a package config as `GPTQModel.capabilities(model_type, config=config)` to resolve
a task-specific definition. The default matrix covers registry keys. A loaded wrapper
uses its actual definition and checkpoint spelling. Empty trait sets indicate no
declared traits. A model without selectable attention can explicitly declare an
empty feature set.

| Load request | Selection |
|---|---|
| Omitted or `AutoAttn()` | Existing loader and port defaults |
| `EagerAttn()` | Port eager implementation |
| `SDPAttn()` | PyTorch scaled dot product attention |
| `Flash2Attn()`, `Flash3Attn()`, `Flash4Attn()` | Explicit external FlashAttention generation |
| `FlexAttn()` | PyTorch FlexAttention |

The removed `attn_implementation` load keyword still raises `TypeError`.
Use `AttnConfig(ATTN.SDPA)` or the named presets. The config constructor now accepts
a registered backend in the `backend` field. Its read-only `implementation` property
supplies the string required by local ports.

## Reading the matrix

* The `TRAITS` and `SUPPORTS` sets belong to each concrete definition. A subclass
  explicitly adopts or changes the sets. `SUPPORTS_BY_TYPE` replaces the default
  set for an alias. For example, only the `llama` spelling on the shared Llama
  definition opts into rotation, OST and Omni.
* A generation declaration indicates a route to the corresponding package attention
  interface. The shared Flash profile names the three registered generations.
  A port with only family-level evidence uses `FEATURE.FLASH_FAMILY`. Specific
  generation queries exclude these rows. An explicit request on such a port
  proceeds to port and kernel validation. SDPA's own internal kernel choice is
  independent of the external Flash routes.
* `model.attn` reports the configured top-level backend. `model.available_attention()`
  filters declared candidates by local placement and importability.
  `model.explain_attention()` gives the reason for exclusions. These checks do
  not download optional kernels. GPU architecture, operation, dtype, head shape,
  mask, cache mode and component-specific restrictions can still reject a forward.
  These APIs do not attest to a successful GPU execution.

Regenerate with `python -m scripts.model_capabilities`. Export JSON with
`python -m scripts.model_capabilities --json model-capabilities.json`.
The registry test checks ownership and enum types, and the matrix test checks drift.

## Loader flow

| Previous decision on 5ab9f96 | Result |
|---|---|
| `gptqmodel/models/auto.py:1750-1753` | The public entry point converted a typed request to a string before resolving the definition. |
| `gptqmodel/models/loader.py:4306-4315` | The quantized loader forwarded explicit choices only under the accelerated Flash gate. |

```mermaid
flowchart TD
  A[GPTQModel.load] --> B{Removed keyword or invalid type?}
  B -->|yes| E[TypeError]
  B -->|no| C[check_and_get_model_definition]
  C --> D{Explicit backend?}
  D -->|no| F[Existing automatic policy]
  D -->|yes| G[ModelCapabilities.validate]
  G -->|unsupported| H[ValueError]
  G -->|declared or conditional| I{Checkpoint}
  I -->|dense| J[_load_source]
  I -->|packed| K[_quantized_attention_args]
  J --> L{Compatible device?}
  K --> L
  L -->|no| H
  L -->|yes| M[Local port config and kernel checks]
  F --> M
  M -->|incompatible| N[Port or kernel error]
  M -->|accepted| O[Configured backend]
  classDef failure fill:#fdd,color:#400
  classDef success fill:#dfd,color:#040
  class E,H,N failure
  class O success
```
