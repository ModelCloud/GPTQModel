# EXL3 runtime weight lifecycle

EXL3 packs a projection into trellis/sign tensors and then drops the dense
source weight. The dense weight is reconstructed only for the layer forward
that produces the next layer's calibration inputs, and is replaced by the
packed module at finalization. This page describes that lifecycle, the layer
wide refresh that keeps it correct across subsets, and the 128-channel geometry
contract for the generic `EXL3Processor`. The refresh was introduced with
[PR #4026](https://github.com/ModelCloud/GPTQModel/pull/4026).

## Why the layer inventory is refreshed, not only the subset

One decoder layer is quantized in subsets. After subset `n` is packed,
`EXL3Processor._stage_runtime_weight` (`gptqmodel/looper/exllamav3_processor.py:2432`)
replaces that subset's dense weight with a META placeholder and stores a marker
in `NamedModule.state`. The layer forward that follows still executes every
module in the layer: earlier subsets are already packed, and later subsets are
still dense. Therefore the subset that is currently being quantized is not the
set of modules whose runtime weights must be ready.

`prepare_layer_runtime_weights_for_forward`
(`gptqmodel/looper/loop_processor.py:87`) walks the complete layer inventory
and offers every `NamedModule` to each processor's
`prepare_runtime_weight_for_forward` hook. The hook materializes a deferred
dense weight directly on the forward device and clears the marker, so a second
call is a no-op. The two call sites are the subset capture forward
(`gptqmodel/looper/stage_subset.py:943`) and the post-process replay
(`gptqmodel/looper/stage_layer.py:321`).

## The inventory entry must stay a NamedModule

The sweep can only reach a processor's deferred state through the
`NamedModule` wrapper: `prepare_runtime_weight_for_forward` reads and clears
`NamedModule.state`. AUTO_NF12 used to replace the inventory entry with the raw
live module after the capture forward and again after the quant source was
restored. Those raw entries were skipped, so a projection packed by an earlier
subset kept EXL3's META placeholder and the next layer forward raised
`NotImplementedError: Cannot copy out of meta tensor; no data!` (issue #4063).

The inventory now keeps the `NamedModule` in both places.
`_prepare_layer_direct_state_for_forward` already unwraps `.module`, so the
direct-META exclusion still targets the live tree module, and
`_prepare_named_module_for_quantization` updates `NamedModule.module` in step
with the module it installs in the tree.

```mermaid
flowchart TD
    A["create_named_modules: full[name] = NamedModule"] --> B["AUTO_NF12 swaps the live submodule"]
    B --> C["_prepare_named_module_for_forward"]
    C --> D{"inventory entry type?"}
    D -- "raw module (before)" --> E["prepare_layer_runtime_weights_for_forward skips it"]
    E --> F["META weight reaches HookedLinear.forward"]
    F --> G["NotImplementedError: Cannot copy out of meta tensor"]
    style G fill:#ffd6d6,stroke:#b00020,stroke-width:2px
    D -- "NamedModule (after)" --> H["processor.prepare_runtime_weight_for_forward"]
    H --> I["dense replay weight materialized on the forward device"]
    I --> J["layer forward runs every projection"]
```

| Old mechanism | Location | New mechanism |
| --- | --- | --- |
| Replace `full[name]` with the raw AUTO_NF12 wrapper after the capture forward | `gptqmodel/looper/stage_subset.py` (pre-fix, `_run_single_subset_pass`) | Keep the `NamedModule`; the sweep reads its state |
| Replace `full[name]` with the raw restored quant source after quant preparation | `gptqmodel/looper/gptq_processor.py` call site in `stage_subset.py` (pre-fix) | Keep the `NamedModule`; `.module` is updated by the quantizer |

```mermaid
flowchart TD
    A["run_subset_stage: subset n of N"] --> B["_run_single_subset_pass"]
    B --> C["_prepare_layer_direct_state_for_forward"]
    C --> D["prepare_layer_runtime_weights_for_forward"]
    D --> E["prepare_runtime_weight_for_forward for every NamedModule in full"]
    E --> F{"deferred marker present?"}
    F -- "yes" --> G["reconstruct_exl3_tensors on forward device"]
    G --> H["_restore_module_weight crops padded output columns"]
    H --> I["clear exl3_deferred_runtime_weight marker"]
    F -- "no" --> J["return None, leave module unchanged"]
    I --> K["_run_forward_batches for the whole layer"]
    J --> K
    K --> L["process subset n and stage its META placeholder"]
    L --> M["_replay_layer_outputs"]
    M --> D
    M --> N["prepare_layer_post_quantize: terminal layer retires META to sentinel"]
    N --> O["submodule_finalize installs ExllamaV3Linear"]
```

## Before the fix

Only the current subset was prepared before its forward, and the layer-wide
sweep ran only for a fully skipped layer. A projection packed by an earlier
subset therefore reached the next forward as a META parameter.

```mermaid
flowchart TD
    A["subset 0 capture forward"] --> B["subset 0 process: stage META weight"]
    B --> C["subset 1 capture forward"]
    C --> D["_prepare_named_module_for_forward for subset 1 only"]
    D --> E["layer forward executes subset 0 projections"]
    E --> F["META weight reaches HookedLinear.forward"]
    F --> G["NotImplementedError: Cannot copy out of meta tensor; no data"]
    style G fill:#ffd6d6,stroke:#b00020,stroke-width:2px
```

| Old mechanism | Location | New mechanism |
| --- | --- | --- |
| Prepare only `subset.values()` before a subset forward | `gptqmodel/looper/stage_subset.py` (pre-fix loop over the subset) | `prepare_layer_runtime_weights_for_forward(..., full=full)` before every subset forward |
| Prepare `full` only when the whole layer is skipped | `gptqmodel/looper/stage_layer.py` (pre-fix skipped-layer branch) | The same sweep runs inside `_replay_layer_outputs` for every replay |
| Deferred weight is reconstructed without an output crop | `_restore_module_weight` | Padded stored columns are cropped back to the logical `out_features` |

## 128-channel geometry contract

EXL3 applies a 128-wide signed Hadamard transform to the weight and the
captured Hessian, and the runtime reconstructs in 128-wide output blocks.
`validate_exl3_quantization_geometry`
(`gptqmodel/exllamav3/modules/quant/exl3_lib/quantize.py:48`) enforces the
contract:

| Dimension | Rule | Action |
| --- | --- | --- |
| `in_features` | must be a positive multiple of 128 | reject in `EXL3Processor.preprocess` and in `quantize_exl3`, before capture |
| `out_features` | any positive value | zero-pad stored columns to `ceil(out_features / 128) * 128`; `ExllamaV3Linear.forward` crops the result |
| weight layout passed to `quantize_exl3` | `(in_features, stored_out_features)` | `_quant_input_weight` builds the padded tensor |

Input channels are not padded. The runtime's `_stored_features` requires
`trellis.shape[0] * 16 == in_features` and has no activation-padding boundary,
so a padded input would change the stored module geometry. Failing before
calibration is the supported behavior for such models; output padding is fully
supported because the runtime already crops padded stored features.

```mermaid
flowchart TD
    A["EXL3Processor.preprocess"] --> B["validate_exl3_quantization_geometry"]
    B --> C{"in_features % 128 == 0?"}
    C -- "no" --> D["ValueError with module name and in_features"]
    style D fill:#ffd6d6,stroke:#b00020,stroke-width:2px
    C -- "yes" --> E["build capture task"]
    E --> F["_quant_input_weight pads output columns"]
    F --> G["quantize_exl3 validates the same geometry again"]
    G --> H["packed trellis stores padded outputs"]
```

## Native mul1 half-bit rates

Pass `EXL3Config(bits=2.5, codebook="mul1")` when loading a model for
quantization. The same 1.5, 2.5 and 3.5 rates are accepted for `head_bits`
and in per-module `dynamic` rules. Each half-bit tile uses alternating
transition widths of `floor(bits)` and `floor(bits) + 1`, starting with the
smaller transition. The 256-weight tiles occupy 24, 40 and 56 int16 words,
respectively. The checkpoint identifies the codebook through the `mul1`
marker and the decoder derives the exact rate from the tile width.

| Operation | Prior runtime | Runtime with half-bit tiles |
| --- | --- | --- |
| Config validation | Accept integer EXL3 rates | Also accept 1.5, 2.5 and 3.5 with `mul1` |
| Quantization | Fixed transition width and `pack_trellis` | Alternate widths with native Viterbi and `pack_trellis_frac` |
| Save and reload | Integer rate and `16 * bits` words per tile | Half-bit rate preserved in JSON and in the packed tensor shape |
| Inference | Derive integer depth from shape | Read the exact packed rate for CUDA or portable Torch |

```mermaid
flowchart LR
    A["EXL3Config"] --> B{"Integer rate or supported mul1 half rate?"}
    B -- "yes" --> C["EXL3Processor._build_quant_args"]
    B -- "no" --> D["Reject before packing"]
    style D fill:#ffd6d6,stroke:#b00020,stroke-width:2px
    C --> E["quantize_exl3 and pack_trellis"]
    E --> F["Packed safetensors and tensor_storage"]
    F --> G["trellis_rate checks tile width and codebook marker"]
    G --> H["CUDA and portable Torch forward"]
```

`3inst`, `mcg`, and `mul1` still support integer rates. Use
`dynamic` to express a mix of per-projection rates. MLX inference and the
RCO EXL3 allocator support integer rates. The transition layout is from
[ExLlamaV3 1.6.7](https://github.com/turboderp-org/exllamav3/blob/8c593e4e5c88da76a4aaf8f1b1838bb7c1fce4e0/exllamav3/exllamav3_ext/quant/frac.cu).

## Output head rate selection

`BaseQModel.lm_head` is the definition's canonical full module path
(`gptqmodel/models/base.py:1939`), and `BaseQModel.quantize` passes it to
`EXL3Processor` as `lm_head_name` (`gptqmodel/models/base.py:4910`).
`EXL3Processor.preprocess` resolves every `NamedModule` with
`clone_exllamav3_config_for_module(self.qcfg, module.full_name,
lm_head_name=self.lm_head_name)`. Both the per-module config resolver and
`EXL3Processor._is_lm_head` compare that canonical full path; they must not
compare the leaf name. A short custom head name such as `proj`, `head`,
`output`, or `decoder` would otherwise classify unrelated projections that
share the leaf as the output head and apply `head_bits` to them.

Before the fix, `clone_exllamav3_config_for_module` accepted either the full
path or the leaf (`gptqmodel/looper/exllamav3_processor.py:816`, pre-fix),
and `EXL3Processor._is_lm_head` accepted either `module.full_name` or
`module.name` (`gptqmodel/looper/exllamav3_processor.py:2334`, pre-fix). A
model whose head was `proj` therefore sent `model.layers.0.self_attn.proj`
through the head-bit path.

```mermaid
flowchart TD
    A["EXL3Processor.preprocess<br/>module_full_name"] --> B["clone_exllamav3_config_for_module"]
    B --> C{"lm_head_name equals full path or leaf?"}
    C -- "yes" --> D["qcfg_clone.head_bits = head_bits"]
    C -- "no" --> E["qcfg_clone.head_bits = None"]
    D --> F["EXL3Processor._target_bits"]
    E --> F
    F --> G["EXL3Processor._is_lm_head<br/>compares full path or module.name"]
    G --> H{"is head and head_bits is not None?"}
    H -- "yes" --> I["build_exl3_quant_args uses head_bits"]
    H -- "no" --> J["build_exl3_quant_args uses runtime_bits"]
    style I fill:#ffd6d6,stroke:#b00020,stroke-width:2px
```

The shipped flow matches the full path in both decisions. A same-leaf
projection receives `head_bits=None` from the resolver and takes the
`runtime_bits` path in `_target_bits`; the real head still takes `head_bits`
when the definition declares a canonical path. If a definition supplies a
leaf or an incorrect path instead of the canonical full path, no module
matches the head and `head_bits` is not applied (fail-closed).

```mermaid
flowchart TD
    A["EXL3Processor.preprocess<br/>module_full_name"] --> B["clone_exllamav3_config_for_module"]
    B --> C{"module_full_name == lm_head_name?"}
    C -- "yes" --> D["qcfg_clone.head_bits = head_bits"]
    C -- "no" --> E["qcfg_clone.head_bits = None"]
    D --> F["EXL3Processor._target_bits"]
    E --> F
    F --> G["EXL3Processor._is_lm_head<br/>module.full_name == lm_head_name"]
    G --> H{"is head and head_bits is not None?"}
    H -- "yes" --> I["build_exl3_quant_args uses head_bits"]
    H -- "no" --> J["build_exl3_quant_args uses runtime_bits"]
    C -. "definition path is not canonical" .-> K["no head match<br/>head_bits not applied"]
    style I fill:#d6f5d6,stroke:#006400,stroke-width:2px
    style J fill:#d6f5d6,stroke:#006400,stroke-width:2px
    style K fill:#ffd6d6,stroke:#b00020,stroke-width:2px
```

| Removed mechanism | Location | Shipped mechanism |
| --- | --- | --- |
| `is_head = lm_head_name in (module_full_name, module_full_name.rsplit(".", 1)[-1])` | `gptqmodel/looper/exllamav3_processor.py:816` (pre-fix) | `is_head = module_full_name == lm_head_name` at `gptqmodel/looper/exllamav3_processor.py:820` |
| `return module.full_name == self.lm_head_name or module.name == self.lm_head_name` | `gptqmodel/looper/exllamav3_processor.py:2334` (pre-fix) | `return module.full_name == self.lm_head_name` at `gptqmodel/looper/exllamav3_processor.py:2338` |

## Failure and ambiguity contract

| Situation | Before | After |
| --- | --- | --- |
| Earlier subset packed, next subset forward runs | META tensor reaches the forward | Whole layer is refreshed first |
| Deferred weight exists during post-process replay | Not prepared unless a device override touched it | Refreshed before `_run_forward_batches` |
| `in_features` is not 128-aligned | bare `AssertionError` after calibration | `ValueError` from `preprocess` before capture |
| `out_features` is not 128-aligned | bare `AssertionError` in the quantizer | zero-padded stored columns, cropped at forward |
| Module has no deferred marker | unchanged | unchanged; the hook returns `None` |
| AUTO_NF12 projection packed by an earlier subset | raw inventory entry was skipped, META reached the forward | `NamedModule` stays in the inventory and is refreshed |
| Unrelated projection shares a custom short head leaf, for example `model.layers.0.self_attn.proj` with `lm_head_name="proj"` | Classified as the head and received `head_bits` | Not a head; keeps `runtime_bits` |
| Definition `lm_head` is a leaf or wrong path | Leaf match could classify another module as the head | Full-path comparison matches nothing; `head_bits` is not applied |

## Not in scope

This page does not add activation padding for non-128-aligned input widths.
That would require a runtime input boundary and a different stored geometry.

## Process-global torch constants are built outside inference mode

`ExllamaV3TorchLinear` derives its Hadamard matrices, tensor-core permutations
and codebook LUTs from process-global `functools.lru_cache` factories in
`gptqmodel/nn_modules/exllamav3_torch.py`. The cache is keyed by device, dtype
and codebook, never by caller, so whichever forward fills an entry decides the
tensor kind every later forward receives.

Before #5213 those factories built the constants in the caller's context. The
first EXL3 torch forward in a process running under `torch.inference_mode()`
(`generate()`, an eval loop, a server warmup) cached an inference tensor. Every
later grad-mode forward of **any** model then raised
`RuntimeError: Inference tensors cannot be saved for backward` in
`_apply_hadamard_right` until the process restarted. A `.clone()` taken inside
inference mode is still an inference tensor, so cloning the cached value cannot
repair the entry; the construction context itself has to be grad-safe.

After #5213 each factory is decorated with `@torch.inference_mode(False)` and
`@torch.no_grad()` under `@lru_cache`. The constants never need grad, so an
ordinary tensor is valid in both modes, and the extra context runs only on a
cache miss (once per device/dtype/codebook key), never per forward.

| | Before | After |
| --- | --- | --- |
| Context that fills a cache entry | the caller's mode | `inference_mode(False)` + `no_grad()` |
| Entry built by an inference-mode forward | inference tensor | ordinary tensor |
| Grad-mode forward of a second model afterwards | `RuntimeError` in `_apply_hadamard_right` | works |
| Cache hit | returns whichever kind was built first | always grad-safe |

Regression: `tests/test_exl3_torch_constant_cache_5213.py` warms the cache with
model A under `inference_mode()`, then forwards a fresh model B in grad mode and
checks that every cached constant is an ordinary tensor.
