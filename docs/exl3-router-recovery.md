# Expose ranked router candidates for route recovery

Preserve native live top-k choices at tied boundaries while exposing ranked softmax and grouped-sigmoid candidates for bounded recovery. Model bindings are introduced with the model integrations.

This page describes the shipped API and conditional calls carried from the working fork. It is a structural call map, with no invented execution ordering between public entry points. Solid edges name calls present in the source; dashed edges expose class entry points. Rejected states and propagated failures are marked separately.

```mermaid
flowchart TD
    S0["learned_router_ranked_choices"]
    S1["bind_softmax_router_recovery"]
    S2["bind_sigmoid_grouped_router_recovery"]
    E["RuntimeError, ValueError"]
    S0 -->|"raises on rejected input/state"| E
    S1 -->|"raises on rejected input/state"| E
    S2 -->|"raises on rejected input/state"| E
    style E fill:#fee,stroke:#b22
```

| Before this extraction layer | Carried implementation |
|---|---|
| API absent in the previous stack layer (path/symbol checked) | `gptqmodel/utils/exl3_router_candidates.py:148`: `learned_router_ranked_choices` |
| API absent in the previous stack layer (path/symbol checked) | `gptqmodel/utils/exl3_router_candidates.py:298`: `bind_softmax_router_recovery` |
| API absent in the previous stack layer (path/symbol checked) | `gptqmodel/utils/exl3_router_candidates.py:311`: `bind_sigmoid_grouped_router_recovery` |

The same module owns the routed-expert identity (`routed_expert_identity`), the
natural-route evidence contract (`validate_route_evidence`) and the zero-route
recovery recipe and validators. They moved here when the EXL3 error ledger,
their former home, was removed; route capture, recovery, projection
checkpoints and capture frontiers still use them.

## Zero-route recovery context

`zero_route_recovery_context(gptq_model, *, looper, processor, layer_module,
subset, task_names)` in the same module is the one learned-router top-up
implementation. A definition opts in with `zero_route_recovery = True`
(`BaseQModel` default `False`); today DeepSeek-V4, Dots3 Note, GLM-MoE-DSA and
GLM-5 Next do. A definition whose decoder blocks are not `model.layers`/`mtp`
also provides `zero_route_recovery_block_identity(layer_module)`.

```mermaid
flowchart TD
    A["stage_subset._run_single_subset_pass"] --> B["processor.plan_subset_zero_route_recovery"]
    B -->|"no tasks"| Z["skip"]
    B -->|"tasks"| C{"gptq_model.zero_route_recovery"}
    C -->|"False"| E["RuntimeError: no direct-expert recovery"]
    C -->|"True"| D["zero_route_recovery_context(gptq_model, ...)"]
    D --> F["run_forward_batches unless the context yields False"]
    F --> G["processor.finish_subset_zero_route_recovery"]
    style E fill:#fee,stroke:#b22
```

The previous stack layer supplies dependencies. Standalone store/policy APIs are connected by the later processor, looper and model layers rather than being enabled implicitly here.

Validation for this extraction is limited to Python parsing, dependency inspection and whitespace checks. Existing regression/oracle tests are carried with the feature; no new model quantization, accelerator work, hardware benchmark or broad runtime revalidation was performed. The author reports successful prior use in the fork. This draft seeks initial feedback on value and scope before further refactoring or validation.


## Router ranking and recovery scratch

`learned_router_ranked_choices` owns the score plane and masks the grouped
policy in place; it no longer clones the full score plane to mask selected
indices before the remaining top-k. The recovery context retains at most the
expert's remaining sample budget across all candidate ranks: rows from a lower
rank that fill the budget trim already-retained higher-rank rows, and the final
expert input is filled into one preallocated tensor instead of concatenating
rank and expert copies. Selection order, reported histograms and captured
Hessians are unchanged; see
[EXL3 router candidate and capture frontier scratch](kernel-scratch-lifecycle.md#exl3-router-candidate-and-capture-frontier-scratch).
