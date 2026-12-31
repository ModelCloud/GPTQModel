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
