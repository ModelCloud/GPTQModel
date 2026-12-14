<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Backend selection and configuration

GPT-QModel accepts one execution argument: `backend=BACKEND.MARLIN` selects
Marlin with defaults; `backend=MarlinConfig(fp32=False)` selects Marlin with
custom settings. Existing enum members, strings and legacy aliases retain
their selection semantics. Backend compatibility checks still apply to the
checkpoint's method, format, device, dtype and shape.

```python
from gptqmodel import GPTQModel
from gptqmodel.backend import BACKEND, MarlinConfig, RuntimeConfig
from gptqmodel.quantization import GPTQConfig

model = GPTQModel.load("org/model", backend=BACKEND.MARLIN)
model = GPTQModel.load("org/model", backend=MarlinConfig(fp32=False))

# Shared run controls live separately from backend-specific execution options.
qcfg = GPTQConfig(bits=4, runtime=RuntimeConfig(max_packers=2))
model = GPTQModel.load("org/unquantized-model", quantize_config=qcfg,
                      backend=MarlinConfig(fp32=False))
# model.quantize(CalibrationConfig(dataset=calibration_dataset)) retains that typed backend selection.
```

`GPTQModel.from_pretrained`, `GPTQModel.from_quantized`, and `model.quantize`
also accept typed backend configurations. A quantization-time `backend=`
overrides the selection retained by the loader. Use `backend=BACKEND.AUTO`
without a retained selection to run the existing automatic chooser.

A dense load's explicit selection is retained for a later
`quantize(backend=AUTO)` whether it was written as a typed configuration or as
the equivalent enum/string:

| dense load | `quantize(backend=AUTO)` |
| --- | --- |
| `backend=AwqTorchConfig()` | `AWQ_TORCH` with that configuration |
| `backend=BACKEND.AWQ_TORCH` | `AWQ_TORCH` with defaults |
| `backend=BACKEND.AUTO` | the automatic chooser |

An invalid backend value raises at the load boundary; it is never replaced by
`AUTO`.

```mermaid
flowchart TD
    A["load(backend=X)"] --> B{"BackendConfig instance?"}
    B -- "yes" --> C["qcfg._backend_config = X"]
    B -- "no" --> D["normalize_backend(X)<br/>invalid -> ValueError/TypeError"]
    D --> E{"X == AUTO?"}
    E -- "no" --> F["qcfg._load_backend = X"]
    E -- "yes" --> G["no retained selection"]
    C --> H["quantize(backend=AUTO)"]
    F --> H
    G --> H
    H --> I{"typed or enum retained?"}
    I -- "yes" --> J["resolve the retained selection"]
    I -- "no" --> K["BACKEND.AUTO chooser"]
    classDef failure fill:#ffe0e8,stroke:#b30000,color:#111;
    class D failure;
```

## Types and options

`BackendConfig` is abstract. Concrete configurations inherit it, declare a
fixed `BACKEND` identity, and validate their options at construction. They are
frozen dataclasses; their backend cannot be supplied as a constructor option.
`MarlinConfig()` has the same execution defaults as `BACKEND.MARLIN`.

Import configurations from `gptqmodel.backend` or `gptqmodel`.

| Configuration | Selects | Options (unprefixed within the configuration) |
| --- | --- | --- |
| `MarlinConfig` | `MARLIN` | `fp32` (GPTQ and AWQ Marlin reductions) |
| `TorchConfig` | `GPTQ_TORCH` | `streaming`, `stream_tile`, `triton_dequant`, `rocm_gemv`, `rocm_gemm` |
| `AwqTorchConfig` | `AWQ_TORCH` | Default selection |
| `AwqGemmConfig` | `AWQ_GEMM` | `fp32_accum`, `fused_splitk_reduce` |
| `AwqTritonConfig` | `AWQ_GEMM_TRITON` | `fp32_accum`, `schedule` |
| `SwordfishConfig` | `SWORDFISH` | `dense_m`, `deterministic` |
| `GGUFTorchConfig` | `GGUF_TORCH` | Fused CPU/CUDA row and matrix-size gates and chunk sizes |
| `GGUFCPPConfig` | `GGUF_CPP_CPU` | GGUF options plus `native_matmul`, `threads` |
| `GGUFCUDAConfig` | `GGUF_CPP_CUDA` | Default selection; ggml-cuda runs every matmul, so the Torch fused-forward gates do not apply |
| `ParoCUDAConfig` | `PARO_CUDA` | `fp32_accum`, `fused_splitk_reduce`, runtime/rotation dtype caching, `cpu_avx512` |
| `ParoTritonConfig` | `PARO_TRITON` | Paro options plus autotuning and `decode_max_rows` |
| `BitsAndBytesConfig` | `BITSANDBYTES` | `cpu_packed`, `cpu_int8_dense`, `triton` |
| `TTBlockFloatConfig` | `TT_BLOCKFLOAT` | `cublas` |

Backends without typed tuning options continue to use `BACKEND` selectors.
Shared quantizer, worker and host controls use `RuntimeConfig`, accepted by
the loaders as `runtime=` or attached to `QuantizeConfig.runtime`. The
[legacy field reference](kernel-config.md#fields) gives the defaults and
units; typed execution options omit the backend prefix (for example
`TorchConfig(stream_tile=256)` maps to `KernelConfig.torch_stream_tile`).
Shared quantizer options keep their names, such as `gptq_fused_block_update`.
`RuntimeConfig` also carries the device-pool controls `cpu_workers`,
`cuda_workers` and `pool_intraop_threads`; a later load that changes any of
them rebuilds the process pool. `BitsAndBytesConfig(triton=True)` forces the
Triton 4-bit GEMM where a measured tile exists; like the legacy field, it is
read from the process policy that the load installs. The legacy
`torch_cache_weights` and `torch_lookahead` fields are not exposed: dense
weight caches are refused, and those fields only warn.

## Resolution and ownership

```mermaid
flowchart TD
    A["GPTQModel.load / from_pretrained / from_quantized<br/>BaseQModel.quantize"] --> B["resolve_backend_config(backend, kernel, runtime)"]
    A -- "quantization config present" --> R["resolve_quantize_backend<br/>argument or QuantizeConfig.kernel / .runtime"]
    R -- "legacy kernel + typed backend or runtime<br/>(any source)" --> E
    R --> B
    B --> C{"BackendConfig instance?"}
    C -- yes --> D{"Legacy kernel supplied?"}
    D -- yes --> E["ValueError: ambiguous policy"]
    D -- no --> F["backend.backend + backend.kernel_options()<br/>merge RuntimeConfig.kernel_options()"]
    C -- no --> G["normalize_backend(enum or string)<br/>legacy kernel or RuntimeConfig adapter"]
    B -- "runtime + legacy kernel" --> E
    F --> H["BACKEND + validated KernelConfig"]
    G --> H
    H --> I["Existing backend compatibility / selection"]
    I -- "unsupported method / device / shape" --> J["Existing selection error"]
    R -. "policy" .-> Q["QuantizeConfig._resolved_kernel<br/>(never QuantizeConfig.kernel)"]
    Q --> K["resolve_kernel_config(qcfg)<br/>make_quant / quant_linear_init_kwargs / loopers"]
    I --> K
    K --> L["BaseQuantLinear.__init__<br/>snapshot_kernel_config"]
    L --> M["module.kernel<br/>constructor settings and native op arguments"]
    H --> N["configure_kernel<br/>shared quantizer / host fallback"]
    classDef failure fill:#ffe0e0,stroke:#b00,color:#600
    class E,J failure
```

`resolve_kernel_config` accepts a `KernelConfig` directly, then prefers the
policy an API boundary resolved for the owner (`_resolved_kernel`), then the
owner's caller-supplied `kernel`, then its `runtime`, then the process fallback. Each quantized
linear owns a fresh copy. Loading another model or mutating the legacy policy
after construction does not retune existing modules. Native AWQ, Swordfish,
block-float and GGUF CPU calls receive the relevant module settings explicitly.
GGUF's shared native CPU backend sets the selected module's thread count under
its existing execution lock.

Shared quantization/host utilities still use a process-wide fallback guarded
by an `RLock`. Concurrent model quantization with different shared runtime
settings is not isolated by this API. `configure_kernel(None)` resets that
fallback to defaults; it does not modify constructed modules.
Both loopers resolve an unset run policy with `use_process_default=False` to
reset to defaults before quantization instead of inheriting a previous run.

## Reusing a quantization config

`QuantizeConfig.kernel` and `QuantizeConfig.runtime` hold only settings a
caller supplied: on the config itself, or as the loader's `kernel=` / `runtime=`
argument, which replaces the field of the same kind. The policy derived from
them and a typed backend is kept in the private `_resolved_kernel`, so loading
the same config again, or calling `quantize(backend=...)` on its model, never
mistakes the previous result for a caller's legacy `kernel=`.

```mermaid
flowchart TD
    A["resolve_quantize_backend(backend, qcfg, kernel, runtime, inherit)<br/>utils/backend_config.py:258"] --> I{"inherit and backend is AUTO?"}
    I -- yes --> T["backend = qcfg._backend_config (the load's typed choice)"]
    I -- no --> S
    T --> S["effective kernel = kernel arg or qcfg.kernel<br/>effective runtime = runtime arg or qcfg.runtime<br/>:281-282"]
    S --> C{"effective kernel with typed backend<br/>or effective runtime?"}
    C -- yes --> F["ValueError naming each source<br/>(kernel= / QuantizeConfig.kernel, runtime= / QuantizeConfig.runtime)<br/>nothing recorded"]
    C -- no --> P["resolve_backend_config → (BACKEND, policy)"]
    P --> W["record kernel/runtime args on qcfg :299-301<br/>qcfg._backend_config = typed backend or None :302<br/>qcfg._resolved_kernel = policy :303"]
    W --> L["load: configure_kernel(policy), pool resize<br/>loopers: resolve_kernel_config(qcfg, use_process_default=False)"]
    classDef failure fill:#ffe0e0,stroke:#b00,color:#600
    class F failure
```

Before this change (`gptqmodel/utils/backend_config.py:265-278` at `489aed6`),
the resolver read `qcfg.kernel` as the caller's legacy policy and then wrote its
own generated policy into that field:

```mermaid
flowchart LR
    A["load #1: runtime= or typed backend"] --> B["policy generated"]
    B --> C["qcfg.kernel = policy (:277-278)"]
    C --> D["load #2 / quantize(): kernel = qcfg.kernel (:265-266)"]
    D -- "typed backend or runtime=" --> E["ValueError: cannot be supplied together"]
    D -- "enum backend" --> G["previous typed settings applied again"]
    classDef failure fill:#ffe0e0,stroke:#b00,color:#600
    class E,G failure
```

Only the typed-backend path had an identity escape (`_backend_kernel`), so a
`runtime=`-only config failed on its second load, and `QuantizeConfig.runtime`
plus `kernel=` silently dropped the runtime settings instead of raising.

| Second call on the same config | Before | Now |
| --- | --- | --- |
| `GPTQConfig(runtime=R)`, then `backend=TorchConfig(...)` (load or `quantize`) | `ValueError` | Torch settings merged with `R` |
| `runtime=R1`, then `runtime=R2` | `ValueError` | `R2` replaces `R1` |
| `backend=TorchConfig(streaming=True)`, then `backend=BACKEND.TORCH` | streaming stays on | Torch defaults |
| `GPTQConfig(runtime=R)` plus `kernel=K` | `R` silently dropped | `ValueError` |
| `GPTQConfig(kernel=K)` plus `runtime=R` or a typed backend | `ValueError` | `ValueError` |

`GPTQModel.load` and `GPTQModel.from_pretrained` forward the caller's own
`backend`, `kernel` and `runtime` to the model definition, which resolves them
again against the same config; the redirect to `from_quantized` receives the
resolved `(BACKEND, policy)` pair because it does not receive the config.
`from_quantized` stores its policy in the checkpoint config's
`_resolved_kernel`, not in `kernel`.

## Before and after

Locations in the second column refer to the code before this API change.

| Mechanism | Before (`gptqmodel/` location) | Current behavior |
| --- | --- | --- |
| Execution choice | `models/auto.py:872,1005,1129`: normalize enum/string | `resolve_backend_config` additionally accepts a `BackendConfig` and extracts its fixed identity |
| Execution tuning | `models/auto.py:839`: `kernel=` installs a mixed policy | A typed `backend=` selects and tunes; `runtime=` carries shared controls; legacy `kernel=` remains accepted |
| Module policy | `nn_modules/qlinear/__init__.py:288`: stores only the selector; `utils/model.py:623`: forwards qcfg kwargs | `BaseQuantLinear` snapshots an explicit policy, also forwarded by `make_quant` |
| Runtime fallback | `utils/kernel.py:404-414`: owner policy or current global | Direct policy objects are honored; modules keep snapshots; shared utilities retain the global fallback |

```mermaid
flowchart LR
    A["Before: backend enum/string"] --> B["normalize_backend"]
    C["Before: kernel=KernelConfig"] --> D["configure_kernel / optional owner.kernel"]
    B --> E["module backend selection"]
    D --> F["constructor or forward reads active policy"]
    G["Later load replaces active policy"] --> F
```

## AUTO pack backend in `quantize()`

`resolve_pack_backend` checks a backend inherited from a dense load with
`select_quant_linear(..., pack=True)`. A compatible inherited backend is
kept. RTN with GEMM export also requires the retained packer to support every
module width. A failed compatibility check sends the inherited choice through
AUTO.
An explicit `quantize(backend=...)` request goes directly to pack validation.

When `quantize()` resolves to `BACKEND.AUTO` (or `None`), it packs with
`default_pack_backend(qcfg, format_code, export_quant_method)` in
`gptqmodel/models/base.py`. The result is recorded as `model.quantize_backend`.
For every method except EXL3, it is then checked by
`select_quant_linear(..., pack=True)` before calibration.

```mermaid
flowchart TD
    A["quantize()"] --> R["resolve_pack_backend"]
    R -- "Inherited backend" --> V["_backend_can_pack<br/>select_quant_linear(pack=True)"]
    V -- "Accepted" --> P["Use inherited pack backend"]
    V -- "Rejected" --> D
    R -- "Explicit backend" --> X["Use requested pack backend"]
    R -- "AUTO without a retained backend" --> D["device_type = _quant_device_type(qcfg.device)"]
    D --> W{"export_quant_method == AWQ?"}
    W -- yes --> N{"npu and format != GEMM?"}
    N -- yes --> E1["ValueError: NPU AWQ requires FORMAT.GEMM"]
    N -- no --> F{"format_code"}
    F -- GEMM --> G1["awq_gemm_pack_backend"]
    F -- BITBLAS --> G2["AWQ_BITBLAS"]
    F -- GEMV --> G3["awq_gemv_pack_backend"]
    F -- "GEMV_FAST / LLM_AWQ" --> G4["awq_gemv_fast_pack_backend"]
    F -- other --> E2["ValueError: Unsupported FORMAT"]
    W -- no --> Q{"qcfg.method"}
    Q -- QQQ --> Q1["QQQ_TORCH if IS_ROCM or cpu/npu, else QQQ"]
    Q -- MACAQ --> M1["MACAQ_TRITON if cuda/rocm and triton_mxfp4_available, else MACAQ_TORCH"]
    Q -- other --> T["_METHOD_PACK_BACKEND.get(method, GPTQ_TORCH)"]
    classDef failure fill:#ffe0e0,stroke:#b00,color:#600
    class E1,E2 failure
```

`_METHOD_PACK_BACKEND` lists the methods whose backend is a constant: VPTQ,
NF12, CPTC, PARO, EXL3, GGUF (`AUTO`) and BitsAndBytes. This replaced an
11-arm `if/elif` that was written inline in `quantize()` and chose the same
backends. That chain also parsed the device type twice; both places now call
`_quant_device_type`.

| Retained load choice | Previous probe in `_backend_can_pack` | Packing probe |
| --- | --- | --- |
| AWQ GEMM with mixed module widths | Inference selection could reject the model-wide backend | Packing selection keeps the backend for the global width and leaves per-module selection to `AWQProcessor` |
| RTN GEMM with mixed module widths | The inherited packer had to support every width | The inherited packer still has to support every width |
| `AUTO_TRAINABLE` with no compatible packer | A candidate's validation error could abort quantization | AUTO uses the method default |

## Kernel membership and registration

Only kernels shipped in `gptqmodel.nn_modules.qlinear` are selectable by
default. Use `iter_quant_linear_kernels()` to inspect imported classes that
declare their own `SUPPORTS_FORMATS` and allow backend selection.
`get_kernel_inventory()` returns the shipped kernels and explicit registrations
used by `get_kernel_for_backend()`, the AUTO maps and the portable fallback.
Both accessors live in `gptqmodel.utils.importer`.

```mermaid
flowchart LR
    subgraph before["Before explicit registration"]
        B1["iter_quant_linear_kernels()"] --> B2["get_kernel_for_backend()<br/>portable fallback"]
        B2 -- "explicit lookup with two owners" --> B3["ValueError"]
        B1 -- "shipped package only" --> B4["AUTO maps"]
    end
    subgraph after["With explicit registration"]
        A1["Shipped kernels"] --> A5["_registry_kernel_classes()"]
        A2["register_kernel(cls)"] --> A3["Validate capabilities and resolve<br/>backend for each method"]
        A3 -- "invalid declaration or occupied triple" --> E["ValueError"]
        A3 -- "valid, unclaimed triples" --> A5
        A5 --> A7["get_kernel_inventory()"]
        A5 --> A6["get_kernel_for_backend()<br/>AUTO maps<br/>portable fallback"]
    end
    classDef failure fill:#ffe0e0,stroke:#b00,color:#600
    class B3,E failure
```

**Migration.** A downstream subclass that previously participated in implicit
discovery declared its own `SUPPORTS_FORMATS`. Call `register_kernel()` to
make that class selectable. Each concrete kernel declares the required
`SUPPORTS_*` attributes in its own class body. The example below reuses
`TorchLinear`'s implementation and capabilities for a distinct backend and
format combination, then checks explicit lookup and CPU AUTO selection.

```python
import torch

from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import FORMAT, METHOD
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.importer import get_kernel_for_backend, register_kernel, select_quant_linear


@register_kernel
class MyLinear(TorchLinear):
    locals().update({k: v for k, v in vars(TorchLinear).items() if k.startswith("SUPPORTS_")})
    SUPPORTS_BACKENDS = [BACKEND.GPTQ_TORCH_ATEN]
    SUPPORTS_METHODS = [METHOD.GPTQ]
    SUPPORTS_FORMATS = {FORMAT.GPTQ_P: 5}


assert get_kernel_for_backend(BACKEND.GPTQ_TORCH_ATEN, METHOD.GPTQ, FORMAT.GPTQ_P) is MyLinear
candidates = select_quant_linear(
    bits=4, group_size=128, desc_act=False, sym=True, device="cpu",
    format=FORMAT.GPTQ_P, pack_dtype=torch.int32, multi_select=True,
)
assert MyLinear in candidates
```

Registration calls `verify_supports_params()` before publishing the class.
A missing required capability such as `SUPPORTS_DEVICES` raises at
registration. The class also needs a non-empty `SUPPORTS_FORMATS` dictionary
mapping formats to integer priorities and non-empty `SUPPORTS_BACKENDS` and
`SUPPORTS_METHODS` declarations with recognized values.

Registration, explicit lookup and the AUTO maps resolve backend aliases for
each declared method. For GPTQ, `BACKEND.TORCH` and `BACKEND.GPTQ_TORCH`
refer to the same backend. Registering either spelling for an already owned
backend, method and format raises `ValueError` naming both classes. A
successful registration publishes the class and invalidates the derived maps
under the registry lock.

| Declaration | Before registration validation | After registration validation |
| --- | --- | --- |
| Missing required `SUPPORTS_DEVICES` | Registration succeeds and AUTO can raise during device filtering. | Registration rejects the class and existing AUTO candidates remain usable. |
| Legacy alias for an occupied triple | AUTO can select the external class while explicit lookup selects the shipped owner. | Registration rejects the conflict and both routes retain the original owner. |

A `SUPPORTS_FORMATS` priority of `0` leaves the reader reachable through
explicit lookup. A reader that declares `PORTABLE_FALLBACK` (or
`PORTABLE_CPU_FALLBACK`) can also serve a supported device family through
portable fallback. Positive priorities enter AUTO.

### AUTO portable-fallback draining

When no positive-priority AUTO kernel validates, `select_quant_linear()` scans
every portable reader that declares the requested method and format on every
target family. Readers are ordered by their effective AUTO priority with a
stable sort, then validated in that order. The first valid reader serves the
layer. If every reader rejects the contract, the selector raises one
`ValueError` that names each checked reader and its rejection reason.

```mermaid
flowchart TD
    A["select_quant_linear(AUTO)"] --> B["Validate positive-priority AUTO candidates"]
    B -- "valid candidate" --> C["Use AUTO kernel"]
    B -- "none valid" --> D["Collect method, format and family-eligible<br/>PORTABLE_FALLBACK readers"]
    D --> E["Stable sort by effective AUTO priority"]
    E --> F["Validate next portable reader"]
    F -- "valid" --> G["Use portable reader"]
    F -- "rejected, readers remain" --> F
    F -- "all rejected" --> H["ValueError names every reader<br/>and rejection reason"]
    classDef failure fill:#ffe0e0,stroke:#b00,color:#600
    class H failure
```

| Flow | Before | After |
| --- | --- | --- |
| Portable selection | `_portable_fallback()` returned the first eligible reader in registry order. | `_portable_fallback_candidates()` returns every eligible reader in effective-priority order. |
| Validation | One reader was validated, so an unavailable first reader masked later readers. | Each reader is validated until one succeeds, so an unavailable reader falls through to the next. |
| Failure | The last AUTO validation error could omit the portable reader that blocked selection. | One aggregate error names every checked portable reader and its rejection reason. |
| Tie handling | Registry order decided the first eligible reader. | Stable sorting preserves registry order among equal priorities. |

`tests/kernels/test_selection.py` pins a failing first reader followed by a
successful reader, a higher-priority reader declared later in registry order,
and the aggregate failure when every portable reader rejects the contract.

`SUPPORTS_BACKEND_SELECTION = False` is a hard exclusion, not a default that
registration may override: such a class is rejected by `register_kernel()`,
because the flag marks something the selector must never pick (a
quantized-embeddings module, a compile-only probe).

An explicit registration is a user declaration rather than a cache entry, so it
survives `build_kernel_support_maps.cache_clear()`; only the derived maps and
the kernel-import snapshot are dropped.

## Kernel validation

Selection, construction and fusion all ask a kernel class `cls.validate(...)`
whether it serves a layer contract. `BaseQuantLinear.validate` is the one
orchestrator: it runs the cached runtime probe (`cached_validate_once()`), then
`cls._validate(**contract)`. A kernel adds its own checks in a `_validate`
override that calls `super()._validate(**kwargs)` first, so the shared checks
always run before the kernel-specific ones.

```mermaid
flowchart TD
    A["select_quant_linear / constructor / fusion"] --> B["BaseQuantLinear.validate"]
    B --> C["cached_validate_once()<br/>runtime probe, cached per class"]
    C -- "probe fails" --> X["False, probe error"]
    C -- "ok" --> D["BaseQuantLinear._validate<br/>verify_supports_params once per class,<br/>adapter, pack_dtype, dtype, platform,<br/>device, training, bits, dynamic bits, shape"]
    D --> E["GroupedQuantLinear._validate<br/>group_size, sym, desc_act,<br/>one loop over dynamic rules"]
    E --> F["kernel _validate override<br/>Machete, Swordfish, AwqGEMVTriton, ..."]
    D -- "unsupported" --> Y["False, NotImplementedError"]
    E -- "unsupported" --> Y
    F -- "unsupported" --> Y
    F -- "ok" --> Z["True, None"]
    classDef failure fill:#ffe0e0,stroke:#b00,color:#600
    class X,Y failure
```

`verify_supports_params` raises `ValueError` when a class does not declare a
`SUPPORTS_*` value that its template leaves `None` (`BaseQuantLinear`, plus
`GroupedQuantLinear` for grouped kernels). A failing class is checked again on
every call.

A few kernels keep a `validate` override because a check must run before the
probe or the probe runs differently:

| Kernel | Before `BaseQuantLinear.validate` |
| --- | --- |
| `QQQLinear` (and subclasses) | raises `ValueError` for an unsupported in/out shape |
| `AwqGEMVLinear`, `AwqGEMVTritonLinear`, `AwqGEMVTorchLinear` | resolves `group_size=-1` to `in_features` and rejects non-native groups |
| `AwqGemvMlxQuantLinear` | calls `BaseQuantLinear.validate` directly, skipping the GEMV gate |
| `TritonV2Linear` | XPU check, then `_validate`; the Triton probe is not consulted |
| `W4AFP8Linear`, `W4ANVFP4Linear` | `_validate`, ROCm/CUDA/capability checks, then the probe last |

## Checkpoint-format admission

Some checkpoint layouts can only be read by a few backends. `from_quantized`
admits them from one table, `_CHECKPOINT_BACKENDS` in
`gptqmodel/models/loader.py`: native GGUF `Q1_0`/`Q2_0` (keyed by GGML type),
EXL3, bitsandbytes, Marlin and BitBLAS. Each entry lists the backends kept as
requested, what AUTO resolves to, and the error type and message for any other
backend; `_admit_checkpoint_backend` applies it, and `_ROTATION_BACKENDS` uses
the same shape for model-wide rotation. vLLM and SGLang read Marlin and BitBLAS
checkpoints themselves, so those formats (`_KERNEL_ADMITTED_FORMATS`) are
admitted after the engine hand-off. After the checkpoint load,
`_UNSHARDED_KERNELS` rejects sharded checkpoints for Machete, Marlin and
Swordfish, and dtypes other than fp16/bf16 for Marlin and Swordfish (#6427).

```mermaid
flowchart TD
    A["backend after normalize_backend<br/>and _auto_select_mlx_backend"] --> K["admission_key: GGML type name<br/>for native GGUF, else format_code"]
    K --> H1["_admit_checkpoint_backend<br/>skipped for Marlin and BitBLAS"]
    H1 -- "not admitted" --> X["entry error type and message"]
    H1 --> X3["EXL3: AUTO to _resolve_exl3_auto_backend<br/>EXL3_EXLLAMA_V3 needs CUDA or ROCm"]
    X3 --> E{"VLLM or SGLANG?"}
    E -- "yes" --> V["_validate_external_backend_format<br/>engine load, return"]
    E -- "no" --> H2["_admit_checkpoint_backend<br/>Marlin and BitBLAS formats"]
    H2 -- "not admitted" --> X
    H2 --> R{"resolve_model_rotation?"}
    R -- "yes" --> H3["_admit_checkpoint_backend<br/>with _ROTATION_BACKENDS"]
    H3 -- "not admitted" --> X
    R -- "no" --> M["make_quant, checkpoint load"]
    H3 --> M
    M --> U{"_UNSHARDED_KERNELS"}
    U -- "sharded, or not fp16/bf16 on Marlin/Swordfish" --> XV["ValueError"]
    U -- "ok" --> D["dispatch"]
    classDef failure fill:#ffe0e0,stroke:#b00,color:#600
    class X,XV failure
```

## Failure and compatibility contract

```mermaid
flowchart LR
    A["Concrete BackendConfig or RuntimeConfig"] --> B["KernelConfig validation"]
    B -- "valid" --> C["resolve_backend_config"]
    B -- "wrong type / range / unknown field" --> D["TypeError / ValueError"]
    C -- "typed backend + legacy kernel<br/>or runtime + legacy kernel<br/>(argument or QuantizeConfig field)" --> E["ValueError before loading"]
    C -- "valid selector and policy" --> F["existing backend validation"]
    F -- "incompatible checkpoint or hardware" --> D
    classDef failure fill:#ffe0e0,stroke:#b00,color:#600
    class D,E failure
```

Existing `kernel=KernelConfig(...)` and `kernel={...}` remain supported with
enum/string selectors. A typed backend cannot be combined with legacy
`kernel=`, including one on `QuantizeConfig`; use `runtime=` for shared controls.
Configurations and effective policies are runtime-only and are not written to
checkpoint metadata. Checkpoints continue to describe their numerical format;
callers choose execution settings on reload.
