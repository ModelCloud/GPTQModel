# QuantLinear capabilities

Use the [kernel matrix](kernel-capabilities.md) to compare the selectable registry.
The [model matrix](model-capabilities.md) covers architecture features including attention.
Both expose immutable trait and feature sets. Kernels additionally declare constraints.

## Query without loading weights

```python
import torch
from gptqmodel import GPTQModel, KERNEL_FEATURE, KERNEL_TRAIT

caps = GPTQModel.kernel_capabilities(backend="torch", method="gptq", format="gptq")
print(caps.constraints.bits)
kernels = GPTQModel.list_kernels(
    traits=[KERNEL_TRAIT.GROUPED], supports=[KERNEL_FEATURE.RAW_PACKING],
    device="cpu", bits=4, dtype=torch.float16,
)
print([k.__name__ for k in kernels])
report = GPTQModel.compatibility(
    "llama", backend="torch", device="cpu", dtype=torch.float16,
    bits=4, group_size=128, in_features=4096, out_features=4096,
)
print(report.kernel, report.explain())
```

Listing intersects declared domains. Runtime compatibility uses the registered
architecture, attention checks and the actual kernel selector, including AUTO.
Pass an attention specification through `attn` and a config through `config`
for head dimension checks. Each issue has a component and reason. Kernel
selection may run native probes or compile extensions. A successful preflight
covers the supplied inputs only. Checkpoint content, masks, caches and individual
layer shapes still need validation at load or execution.

## Describe behavior in execution specs

Declare each property at its owner. Kernel constraints describe supported
methods and formats. Fusion planners consume the physical layout and the
operations that the executor supports. A method or class name cannot answer
whether a projection can trace, concatenate weights, or share a group map.

For ordinary packed matrices, `FusionKernelSpec("packed", packed_axis=0)`
packs input channels and `packed_axis=1` packs output channels. The axis
describes the packed dimension before fusion. The concatenation axes are
specified separately. Use `zero_name=None` when there is no stored zero-point
operand.

Set `shared_input_index` to the name of the tensor that must agree across
projections, such as `"g_idx"` for a group map or `"int8_input_perm"` for a
permutation. The planner checks the tensor and tracks it for cache invalidation.
Leave it as `None` when no shared index is required.

`compiled_projection_bits` defaults to an empty frozenset. A kernel can opt in
to a registered projection operator with `compiled_projection_bits=frozenset({4})`.
Only INT4 is registered today. Other widths bypass compiled fusion. Adding a
width requires a validated operator and an explicit declaration on each
eligible kernel.

Declare `rebuild_from_buffers` for kernels that construct a new executor from
the concatenated buffers and implement `_build_fused_linear` on the owner.
Projection LoRA, equal-width QKV restrictions and the native traced INT4
operator have independent eligibility checks. In particular, support for
compilation does not establish graph capture safety. Keep runtime device,
dtype, input shape and hook checks even when a trait is present.

## Migration for kernel authors

Before

```mermaid
flowchart LR
    Flags[Individual class attributes] --> Registry
    Flags --> Validator
    Flags --> Packing
```

After

```mermaid
flowchart LR
    A[TRAITS and SUPPORTS] --> C[KernelCapabilities]
    B[KernelConstraints] --> C
    C --> Queries
    C --> Matrix
    A --> R[Registry and runtime checks]
    B --> R
    R --> Preflight
```

Every concrete QuantLinear class must explicitly own three declarations.
The former `SUPPORTS_*` fields are removed. See the
[external registration example](backend-selection.md).

| Declaration | Meaning | Examples |
|---|---|---|
| `TRAITS` | Frozen set of `KERNEL_TRAIT` describing structure and storage | Grouped, packed grouped, weight only, portable fallback, format V2 |
| `SUPPORTS` | Frozen set of `KERNEL_FEATURE` describing operations | Raw packing, training, sharded load, CPU offload, graph capture |
| `CONSTRAINTS` | Frozen `KernelConstraints` with ordered domains and read-only mappings | Bit widths, group sizes, devices, formats, dtypes, shape divisibility, compile levels |

Use `dataclasses.replace` to specialize a parent contract. Explicitly review
device overrides. `COMPILE` enables compiled generation only with performance
evidence. `compile_level` describes the highest demonstrated capability.
`GRAPH_CAPTURE` separately qualifies eager capture. A format priority of zero
permits explicit selection only. Exclude role-specific wrappers from discovery
by omitting `BACKEND_SELECTION`. Register external kernels with `register_kernel`.

Regenerate the matrix with `python -m scripts.kernel_capabilities`. Export full
domains with `python -m scripts.kernel_capabilities --json kernels.json`.
Run `python -m pytest tests/test_kernel_capabilities.py tests/kernels/test_selection.py`
and validate the claimed device and packed format on hardware.

## Quantization and attention preflight

Use `quantization=` for a weight recipe and `kv=KVCacheConfig(quantization=...)`
for cache compression. The earlier keywords `quant=`, `quantize_config=` and
`quantize=` are rejected by the loader. The stored `model.quantize_config`
attribute, serialized checkpoint keys and `model.quantize()` action retain
their names. When opening an already packed model, omit the weight recipe.
The loader reads the checkpoint settings and rejects a second recipe.

```python
import torch
from gptqmodel import GPTQConfig, GPTQModel, KVCacheConfig, METHOD_FEATURE, SDPAttn

recipe = GPTQConfig(bits=4, group_size=128)
print(GPTQModel.list_methods(supports=[METHOD_FEATURE.QUANTIZE], bits=4))
print(GPTQModel.method_capabilities(recipe))
print(GPTQModel.attn_capabilities(SDPAttn()))
report = GPTQModel.compatibility(
    "llama", quantization=recipe, device="cpu", backend="torch",
    attn=SDPAttn(), dtype=torch.float16, kv=KVCacheConfig(),
)
print(report.selected_kernel, report.explain(), report.recommendations)
```

A method identifier describes the factory default. Pass an instance for
specialized recipes such as RTN that share GPTQ's identifier. A recipe owns
the bit width, group size, symmetry, activation ordering, format, method,
packing dtype and dynamic rules. Pass those fields individually only when
omitting the recipe. The selector checks the exported format's reader.

The attention registry describes device eligibility. A Flash generation
also requires a compatible installed implementation or provider. Pass
`local_only=True` to check the local implementation. An optional model
`config` enables head dimension and dynamic KV layout checks. Eligibility
of live cache hooks, actual masks and per-layer geometry still depends on
the loaded model.

Before

```mermaid
flowchart LR
    A[Manual selector fields] --> B[Kernel validation]
    C[Attention request] --> D[Architecture check]
```

After

```mermaid
flowchart LR
    A[Quantization recipe] --> B[Export method and format]
    B --> C[Kernel selector]
    D[Architecture and attention registry] --> E[Device and dtype checks]
    F[KV policy and model config] --> G[Cache layout check]
    C --> H[Compatibility report]
    E --> H
    G --> H
```
