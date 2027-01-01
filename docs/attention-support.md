# Attention selection and architecture capabilities

Use the [generated architecture matrix](model-capabilities.md) to compare model types.
To inspect a model without opening a checkpoint, use its registered model type.

```python
from gptqmodel import ATTN, FEATURE, TRAIT, GPTQModel, SDPAttn

caps = GPTQModel.capabilities("llama")
assert ATTN.SDPA in caps.attention
assert GPTQModel.supports("llama", FEATURE.ROTATION)
models = GPTQModel.list_models(traits={TRAIT.MOE}, supports={FEATURE.ATTN_FLEX})

def load_checkpoint(path):
    model = GPTQModel.load(path, attn=SDPAttn())
    print(model.attn, model.traits, model.explain_attn())
    return model
```

Pass a package config as `GPTQModel.capabilities(model_type, config=config)` to resolve
a task-specific definition. The default matrix covers registry keys. A loaded wrapper
uses its actual definition and checkpoint spelling. A model without selectable attention can explicitly declare an
empty feature set.

HRM Text enables PrefixLM by default. Its four-dimensional mask supports
eager, SDPA and FlexAttention. For a checkpoint with `prefix_lm=False`,
`GPTQModel.capabilities("hrm_text", config=config)` also reports the three
FlashAttention routes.

## Switching native attention

Use `attn=SDPAttn()` at load time. To switch an existing native model between
requests, call `model.set_attn_implementation(ATTN.SDPA)` on the underlying
native model. The runtime validates the requested backends across components
before applying the change. It binds the attention kernel and mask builder
together so forward passes can reuse them. Eager attention uses the model's
own implementation.

The bound plan is runtime state and is excluded from checkpoint configs.
The private `_attn_implementation` field has no compatibility alias. Finish
active forwards before switching and recapture CUDA graphs afterwards.

## Load requests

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
* A generation declaration indicates a route to the corresponding package
  interface. GPT-Neo uses an explicit class table for eager and FA2. HY-V4
  uses its own indexed eager implementation. A port that forwards the selected
  name to the shared Flash bridge can declare all three supported generations.
  SDPA's internal kernel choice is independent of those explicit routes.
* `model.attn` reports the top-level choice. `model.available_attn()` and
  `model.explain_attn()` check materialized devices, compute dtype, head size
  and local kernel imports. Inspection never downloads a kernel. Explicit loads
  can also use the existing optional Hub kernel provider.
* `AttnTarget` checks each selected device. The CUDA eligibility policy requires
  compute capability 8 or later for FA2, major version 9 for FA3, and 9 or later
  for FA4. ROCm is eligible for FA2. The Flash preflight checks FP16 or BF16
  compute and head sizes from 1 through 256 when known. These are preliminary
  checks. Architecture-specific kernels, masks, cache mode and individual
  components can impose additional restrictions at execution.

## Adding or changing an architecture

1. Inspect the package loader and follow its selected forward through inherited
   methods and any per-layer, text, audio or vision implementations. Identify
   intrinsic traits independently of selectable execution features.
   Declare the native port's available kernels in its immutable `attn_features`
   set using the same feature constants as definitions, e.g. `caps.SDPA | caps.FLASH2`.
   A derived port can narrow this set. Continuous batching checks each Flash
   version against the port before probing device availability. A checkpoint
   definition may further restrict which routes the public loader exposes.
2. Import `from gptqmodel import capabilities as caps`. On **every** definition
   write a nonempty `TRAITS` frozenset and an explicit `SUPPORTS` frozenset.
   A model without selectable attention may declare `SUPPORTS = frozenset()`.
   Include feature extractors and task variants selected outside `MODEL_MAP`.
   Explicitly reference a shared profile where the implementation is shared.
3. For example, a causal decoder with only eager and FA2 routes can declare
   `TRAITS = frozenset({caps.TRAIT.CAUSAL})` and
   `SUPPORTS = caps.EAGER | caps.FLASH2`. Only use `caps.FLASH` after checking
   all three generations. To narrow an alias, supply the **complete** replacement
   set, for example `SUPPORTS_BY_TYPE = {"my_alias": caps.EAGER}`.
   Never copy rotation, OST or Omni eligibility based on the module tree alone.
4. Test the concrete dispatch and a rejected backend. Extend the port fixture for
   a checkpoint that needs special metadata. Run the commands below from the
   repository root and commit the regenerated table. Review the generated diff.
   Include accelerator execution evidence for a newly qualified kernel.

```bash
python -m scripts.model_capabilities
python -m pytest -q tests/test_model_capabilities.py tests/module_tree/test_attn_declarations.py
python -m pytest -q tests/test_model_port_policy.py tests/test_modeling_vocabulary.py
python -m pytest -q -rs tests/test_attn_gpu_capabilities.py
```

Export JSON with `python -m scripts.model_capabilities --json model-capabilities.json`.
A meta model checks the selected implementation. Only an execution test checks
the optional kernel on the named hardware.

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
  G -->|declared| I{Checkpoint}
  I -->|dense| J[_load_source]
  I -->|packed| K[_quantized_attn_args]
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
