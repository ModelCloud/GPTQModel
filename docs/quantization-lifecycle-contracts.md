# Quantization lifecycle contracts

A quantization run now uses four explicit contracts:

1. `QuantizationRunPlan` records the method, format, backends, batch size, and ordered processor chain.
2. `ProcessorLifecycleConfig` declares replay behavior, calibration policies, and checkpoint support on each processor.
3. `ResolvedModuleConfig` freezes the first matching `dynamic` rule and its values for one module.
4. `ModuleConstructorConfig` normalizes one module's effective constructor settings for packing and checkpoint restore.

The flow keeps quantization math and packing on the same resolved values while making unsupported processor chains fail before tensor work begins.

## Abstraction boundary

The redesign follows two rules:

- A shared lifecycle property is declared only when multiple processors or lifecycle stages consume the same decision.
- Method math, kernel selection, capture storage, and method-specific failure rules stay inside the processor that owns them.

| Shared contract | Consumers | Why it is shared |
| --- | --- | --- |
| `QuantizationRunPlan.processors` | `BaseQModel`, `ModuleLooper`, checkpoint preflight | GPTQ, QQQ, AWQ, Paro, EXL3, weight-only, native, and EoRA runs need one ordered chain. |
| `ProcessorLifecycleConfig.forward` | subset planning, layer replay, capture hooks | Multiple calibrated methods use the same replay decisions. |
| `ProcessorLifecycleConfig.calibration` | GPTQ, QQQ, AWQ, Paro, VPTQ, subset planning | Those methods require calibration traffic before quantizing a module. |
| `ProcessorLifecycleConfig.checkpointing` | checkpoint adapter and checkpoint preflight | Primary and EoRA adapter processors compose in the same continuation chain. |
| `ResolvedModuleConfig` | quantization and packing | Multiple methods consume the same first-match dynamic rule, and both stages must see one snapshot. |
| `ModuleConstructorConfig` | `create_quant_module`, checkpoint capture, checkpoint restore | Packing and restore must agree on bits, group size, symmetry, packing dtype, format, kernel, and method-specific options. |

The four contracts do not introduce a generic quantization algorithm, a processor registry for every method, or a shared math interface. Those details remain local because they change for reasons unrelated to the common lifecycle.

## New flow

```mermaid
flowchart TD
    A["GPTQModel.quantize"] --> B["QuantizationRunPlan.build"]
    B --> C{"Checkpoint requested?"}
    C -- yes --> D{"run_plan.checkpoint_supported"}
    D -- no --> X1["NotImplementedError<br/>unsupported processor chain"]
    D -- yes --> E["processor_class(step)"]
    C -- no --> E
    E --> F["ModuleLooper"]
    F --> G["_resolve_subset_calibration_coverage_policy"]
    G --> H["ProcessorLifecycleConfig.calibration"]
    H --> I["processor.preprocess"]
    I --> J["QuantizeConfig.resolve_module_config"]
    J --> K{"first rule excluded?"}
    K -- yes --> X2["skip module<br/>record dynamic exclusion"]
    K -- no --> L["bind_resolved_module_config"]
    L --> M["quantize using snapshot"]
    L --> N["ModuleConstructorConfig<br/>pack + checkpoint schema"]
    F --> O["QuantizationCheckpointAdapter.bind"]
    O --> P["ProcessorLifecycleConfig.checkpointing"]

    classDef failure fill:#ffd6d6,stroke:#b42318,color:#7a271a;
    classDef contract fill:#dbeafe,stroke:#2563eb,color:#1e3a8a;
    class X1,X2 failure;
    class B,H,J,L contract;
```

The run plan is immutable after preflight. `BaseQModel.quantization_run_plan` exposes it for diagnostics:

```python
from gptqmodel import BACKEND, CalibrationConfig
from gptqmodel.models import ProcessorStep, QuantizationRunPlan

model.quantize(CalibrationConfig(dataset=calibration), backend=BACKEND.AUTO)
print(model.quantization_run_plan.describe())

assert ProcessorStep.GPTQ in model.quantization_run_plan.processors
```

Example result for GPTQ with EoRA:

```json
{
  "method": "gptq",
  "export_method": "gptq",
  "format": "gptq",
  "pack_backend": "gptq_torch",
  "loop_backend": "auto",
  "batch_size": 1,
  "weight_only": false,
  "processors": ["gptq", "eora"],
  "checkpoint_supported": true
}
```

Exact backend values depend on the method and device. The plan reports the values selected by preflight.

## Processor lifecycle API

Processors declare lifecycle behavior instead of being recognized through class lists:

```python
from gptqmodel import CalibrationConfig
from gptqmodel.looper.loop_processor import (
    CalibrationTypes,
    CheckpointSupport,
    ForwardConfig,
    LoopProcessor,
    ProcessorLifecycleConfig,
)

class ExampleProcessor(LoopProcessor):
    lifecycle = ProcessorLifecycleConfig(
        forward=ForwardConfig(
            required=True,
            replay_after_process=True,
            subset_early_stop=True,
        ),
        calibration=CalibrationTypes.EACH_MODULE_NEEDS_INPUT,
        checkpointing=CheckpointSupport.PRIMARY,
    )

    def __init__(
        self,
        calibration: CalibrationConfig,
        forward: ForwardConfig | None = None,
        **kwargs,
    ):
        super().__init__(
            calibration=calibration,
            **kwargs,
            lifecycle=self.lifecycle.use(
                forward or self.lifecycle.forward
            ),
        )
```

Processor constructors accept one complete `ForwardConfig` and one complete `CalibrationConfig`; they do not expose their fields as separate parameters.

```python
calibration = CalibrationConfig(
    dataset=dataset,
    concat_size=2048,
    sort="desc",
    concat_separator=None,
    batch_size=1,
).bind(model.prepare_dataset)

processor = ExampleProcessor(
    tokenizer=model.tokenizer,
    qcfg=model.quantize_config,
    calibration=calibration,
    forward=ForwardConfig(
        required=True,
        replay_after_process=True,
        subset_early_stop=True,
    ),
)
```

`ForwardConfig` contains all forward controls: whether a forward is required, when the authoritative replay runs, combined-pass replay, subset early stopping, activation capture, and layer-context capture. `CalibrationConfig` contains the dataset and its preparation policy. `CalibrationTypes.EACH_MODULE_NEEDS_INPUT` makes uncovered modules fail or be pruned according to the existing fallback policy; a pruned module is handed to `LoopProcessor.prune_uncovered_module`, which a processor that tracks per-layer state beyond `tasks` (AWQ) must extend so the module neither gates layer completion nor reaches `submodule_finalize` ([uncovered-module prune](quantizer-moe.md#5-uncovered-module-prune-with-fallbacknone)). `CheckpointSupport.PRIMARY` permits the processor as the first checkpoint owner; `CheckpointSupport.SECONDARY` permits an EoRA-style second processor.

`subset_early_stop` is a per-forward control, not a per-subset-stage one. The pending-member set and the `forward_hook_last` flag describe one calibration batch: the stage refills the set and clears the flag on every batch, because routing and module call order change from batch to batch. A flag left over from the previous batch stops the next forward at the first member that fires, so only one module of the subset captures that batch ([#4738](https://github.com/ModelCloud/GPTQModel/issues/4738)). The state also belongs to one forward replica: `ForwardExecutor.run_parallel` forwards a deep copy of the layer per device on separate worker threads, so the pending set is thread-local, and the completing member sets the flag on the module that actually ran and on no other replica ([#4904](https://github.com/ModelCloud/GPTQModel/issues/4904)).

A processor that cannot run without calibration data sets the class attribute `calibration_dataset_owner`. `ModuleLooper` calls `LoopProcessor.verify_calibration_dataset(p_index)` once per processor before the loop starts:

```mermaid
flowchart TD
    A["verify_calibration_dataset(p_index)"] --> B{"calibration_dataset_owner<br/>is None?"}
    B -->|yes| N["return None<br/>dataset not read"]
    B -->|no| C{"calibration_dataset<br/>is None?"}
    C -->|no| T["return True"]
    C -->|yes| E["raise ValueError<br/>owner's calibration_dataset must be provided."]
    classDef fail fill:#fdd,stroke:#c00
    class E fail
```

EoRA (index-dependent reuse of the previous processor's cache), `DequantizeProcessor` and `ModulePreProcessor` (return `False`) keep their own overrides.

The checkpoint adapter accepts `(PRIMARY,)` and `(PRIMARY, SECONDARY)`. Other chains raise `NotImplementedError` before the quantization loop starts.

### Processor capabilities

`module_looper.py` and `stage_layer.py` do not import processor classes. They read boolean class attributes and call no-op hooks declared on `LoopProcessor`; subclasses inherit them (G2PTQ from GPTQ).

| Capability | True on | Consumer |
| --- | --- | --- |
| `native_capture` | Native | W4A replay toggle; previous side of `_reusable_initial_capture` |
| `reuses_native_capture` | GPTQ | current side of `_reusable_initial_capture` (still also needs `gptaq` or `foem`) |
| `heavy_finalize` | Paro | `_should_drain_finalize_futures_synchronously`, `_should_empty_cache_after_sync_finalize` |
| `offloads_finalized_modules` | GPTQ, QQQ, AWQ, Paro | disk offload after `submodule_finalize` |
| `uses_awq_layer_modules` | AWQ, Paro | `is_awq_quantize` for `simple_layer_modules`/`full_layer_modules` |
| `preprocess_receives_loop_fallback` | GPTQ | `preprocess(fallback=, region_timer=)`; other processors get `preprocess(module)` |
| `adopt_previous_calibration()` | EoRA (previous dataset and cache), Dequantize (empty) | `_loop_impl` when `verify_calibration_dataset` is falsy |
| `on_named_module_created()` | EoRA | `create_named_modules` |
| `prewarm_runtime()` | Paro | before the first layer |

EoRA declares `ForwardConfig(allow_auto_dtype_cast=False)`, the same switch Native uses, so its forward consumes the quantized module in the tree.

```mermaid
flowchart TD
    L["_loop_impl: each processor"] --> V{"verify_calibration_dataset"}
    V -- "falsy" --> A["adopt_previous_calibration(previous)"]
    V -- "raises (GPTQ, AWQ, ... without data)" --> X["ValueError"]
    V -- "True" --> R{"previous.native_capture and<br/>reuses_native_capture and gptaq/foem"}
    R -- yes --> C["clone Native first-layer capture"]
    R -- no --> F["cache_inputs forward"]
    style X fill:#fde2e1
```

### Optional stage hooks

`stage_subset.py`, `stage_layer.py`, `forward_executor.py` and `module_looper.py` call these hooks directly. Each `LoopProcessor` default returns the value the stage used when a processor lacked the hook, so a processor overrides only the hooks it needs.

| Hooks | Default | Overridden by |
| --- | --- | --- |
| `restore_subset_capture_frontier`, `restore_subset_capture_batches`, `commit_subset_capture_frontier`, `validate_subset_capture_readiness` | `False` (forward runs), otherwise no-op | EXL3 |
| `subset_forward_capture_context` | `nullcontext()` | EXL3 |
| `plan_subset_zero_route_recovery`, `finish_subset_zero_route_recovery` | `()` (no recovery). `finish` raises, because it only runs after a plan | EXL3 |
| `forward_committed_batch_indices`, `forward_batch_completed` | `frozenset()` (no batch skipped), no-op | EXL3 |
| `bind_moe_quant_devices`, `prepare_runtime_weight_for_forward` | no-op, `None` (module unchanged) | EXL3 |
| `uses_grouped_optimization`, `needs_pristine_layer_clone` | `False`, `uses_grouped_optimization()` | Paro, G2PTQ |
| `clean_group_layer_inputs`, `receive_clean_layer_inputs`, `receive_pristine_layer_module` | the given `layer_inputs`, no-op, no-op | Paro, G2PTQ |
| `capture_layer_forward_context_during_subset` | `True` | Paro |
| `begin_activation_scale_probe`, `end_activation_scale_probe` | `False` (no NVFP4 probe forward), no-op | GPTQ (and G2PTQ) |

`install_moe_affinity_hooks`, `prepare_layer_post_quantize` and `calibration_keep_mask` already had `LoopProcessor` defaults and are called the same way.

```mermaid
flowchart LR
    S["stage call site"] --> H["processor.hook(...)"]
    H --> O{"overridden?"}
    O -- "EXL3 / Paro / G2PTQ / GPTQ" --> I["processor implementation"]
    O -- "no" --> D["LoopProcessor default<br/>old absent-hook value"]
```

## Per-module settings API

Resolve a module once when inspecting or integrating a processor:

```python
from gptqmodel.quantization.config import QuantizeConfig

config = QuantizeConfig(
    bits=4,
    group_size=128,
    dynamic={
        r"-:^model\.layers\.0\.mlp\.down_proj$": {},
        r"+:^model\.layers\.0\.": {"bits": 3, "group_size": 64},
    },
)

snapshot = config.resolve_module_config("model.layers.0.self_attn.q_proj")
assert snapshot.source_pattern == r"+:^model\.layers\.0\."
assert snapshot.get("bits") == 3

excluded = config.resolve_module_config("model.layers.0.mlp.down_proj")
assert excluded.excluded
```

The snapshot is immutable and retains the ordered winning rule. Later edits to `config.dynamic` affect new resolutions; they do not change an existing snapshot. Processors bind the snapshot to `NamedModule.state["resolved_module_config"]`, and `create_quant_module` consumes it during packing. This prevents quantization and packing from resolving different values after a concurrent or late dynamic edit.

Packing then resolves the snapshot into one `ModuleConstructorConfig`:

```python
from gptqmodel.quantization.module_config import resolve_module_constructor_config

constructor_config = resolve_module_constructor_config(
    bits=config.bits,
    group_size=config.group_size,
    desc_act=config.desc_act,
    sym=config.sym,
    pack_dtype=config.pack_dtype,
    format=config.format,
    overrides=snapshot.overrides if not snapshot.excluded else False,
)
assert constructor_config.bits == 3
```

`packed_module_config()` derives the same object from the packed module, and `restore_packed_module()` consumes it. The checkpoint therefore persists the selected kernel plus the validated constructor settings instead of maintaining a second field inventory. Method-specific values (FP8 subtype and scales, BitsAndBytes block settings, Paro rotation options) live in the config's `options`.

Checkpointed quantization records the resolved packing fields and winning rule for each completed packed module. The adapter restores each module with its own `bits`, `group_size`, `sym`, `desc_act`, `pack_dtype`, and format instead of reusing global settings. Dynamic exclusions remain dense source modules, and trailing excluded layers are omitted from the checkpoint execution plan.

### QQQ permutation tables during checkpoint restore

`restore_packed_module()` constructs packed modules inside
`torch.device("meta")` so their checkpoint buffers allocate no data before
loading. QQQ also needs fixed permutation tables for packing and unpacking.
`QQQLinear._get_perms()` now inverts the Python permutation first, then builds
those small, device-independent tables explicitly on CPU. They remain real
while packed buffers are meta, and inference moves them to the packed weight's
device when needed. The four tensor tables hold 2,144 int64 indices (17,152
bytes) per module; they are format metadata, not expanded weights.

```mermaid
flowchart TD
    A["restore_packed_module()"] --> B["torch.device(meta)"]
    B --> C["QQQLinear.__init__()"]
    C --> D["packed checkpoint buffers on meta"]
    C --> E["QQQLinear._get_perms()"]
    E --> F["Python perm list"]
    F --> G["_invert_permutation(perm)<br/>CPU tensor"]
    F --> H["torch.tensor(perm, device=cpu)"]
    D --> I["to_empty(device=target)<br/>load_state_dict()"]
    G --> J["QQQTorchLinear._unpack_weight_codes()"]
    H --> J
    I --> X{"load_state_dict succeeds?"}
    X -- yes --> J
    X -- no --> Y["missing or mismatched checkpoint tensor raises"]
    J --> K["copy permutation to B.device<br/>unpack and infer"]
    style Y fill:#ffd6d6,stroke:#b42318,color:#7a271a
```

| QQQ restore step | Before (`35987dfb7`) | Current |
| --- | --- | --- |
| Invert permutation | `qqq.py:260` called `perm.tolist()` after `torch.tensor(perm)` inherited the meta device | `qqq.py:264` inverts the Python list before tensor construction |
| Preserve static metadata | `_invert_permutation()` and `torch.tensor(perm)` inherited the meta device | `qqq.py:66,265` place fixed permutation tables on CPU, so later `.to(B.device)` has data to copy |

## Execution plan authority

`ModuleLooper` builds one `LoopPlan` and passes it, with the extension cursor, into `run_layer_stage()`. The stage iterates the planned steps, maps each step to its display index, and publishes that exact step object to extensions. The plan therefore decides which layers run and where observers see boundaries; the stage no longer recomputes its own stopping condition. The resume cursor is a plan position, distinct from the model-layer index used by layer-boundary recovery.

```python
from gptqmodel.looper.extension import LoopContext, LoopPlan, LoopStep
from gptqmodel.looper.stage_layer import run_layer_stage

plan = LoopPlan((
    LoopStep("input_embeddings", -1, "input_embeddings"),
    LoopStep("layer", 0, "model.layers.0"),
    LoopStep("layer", 1, "model.layers.1"),
    LoopStep("output_embeddings", 2, "output_embeddings"),
))
cursor = extensions.start(LoopContext(plan, model, processors, shared_state, looper))
run_layer_stage(..., plan=plan, cursor=cursor)
```

## Before and after

| Decision | Before | After |
| --- | --- | --- |
| Processor selection | `_quantize_with_calibration` branched over methods and imported processors inline (`base.py:2161-2260` in the parent revision). | `QuantizationRunPlan.build` returns an ordered `ProcessorStep` tuple; `processor_class` loads only the selected processor. |
| Calibration input requirement | `stage_subset.py:233-235` matched a hard-coded processor class tuple. | `stage_subset.py:271` reads `ProcessorLifecycleConfig.calibration`. |
| Missing calibration dataset | Eight processors each copied a `verify_calibration_dataset` body (`gptq_processor.py:1416`, `native_processor.py:308`, `qqq_processor.py:462`, `exllamav3_processor.py:3239`, `macaq_processor.py:386`, `awq_processor.py:7591`, `vptq_processor.py:324`, `paro_processor.py:3112` in the parent revision). | `LoopProcessor.verify_calibration_dataset` reads the declared `calibration_dataset_owner`. |
| Checkpoint admission | `gptq_checkpoint.py:249-265` matched a hard-coded processor-type set. | `gptq_checkpoint.py:244` validates declared `checkpointing` values. |
| Shared-stage processor branches | 12 `isinstance` checks over six processor classes in `module_looper.py` and `stage_layer.py`. | [Processor capabilities](#processor-capabilities) declared on `LoopProcessor`. |
| Optional stage hooks | 19 hooks probed with `getattr(processor, name, None)` plus `callable(...)` in the stages (for example `stage_subset.py:932-961` and `stage_layer.py:226-232` in the parent revision). | [Optional stage hooks](#optional-stage-hooks) are `LoopProcessor` methods with the old absent-hook value as default. |
| Per-module settings | GPTQ repeated `dynamic_get` for each field (`gptq_processor.py:129-164` in the parent revision). | `resolve_module_config` caches the first ordered match and returns one immutable snapshot (`config.py:3238`). |
| Pack settings | Packing called `create_quant_module` with the base dynamic mapping and re-resolved rules. | `create_quant_module(..., resolved_module_config=snapshot)` uses the quantization snapshot (`utils/model.py:609`). |

## Failure and ambiguity contract

| Situation | Result |
| --- | --- |
| Calibrated method has no processor mapping | `QuantizationRunPlan.build` raises `ValueError` before the looper starts. |
| Weight-only config requests EoRA or native capture | `QuantizationRunPlan.build` raises `NotImplementedError`. |
| Checkpoint processor chain is unsupported | `quantize()` raises `NotImplementedError` before processor construction. |
| Processor declares `calibration_dataset_owner` but has no calibration dataset | `verify_calibration_dataset` raises `ValueError("<owner>'s calibration_dataset must be provided.")` before the loop starts. |
| Supplied `forward` conflicts with `lifecycle.forward` | `LoopProcessor.__init__` raises `ValueError`. |
| Negative dynamic rule wins | The module is skipped and the exclusion is recorded by the existing calibration policy. |
| Snapshot name differs from the packed module name | `create_quant_module` raises `ValueError`; a snapshot cannot leak across modules. |

The new types live in `gptqmodel/looper/loop_processor.py`, `gptqmodel/models/quantization_run_plan.py`, `gptqmodel/quantization/config.py`, and `gptqmodel/quantization/module_config.py`.
