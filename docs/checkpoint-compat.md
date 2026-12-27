<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Checkpoint compatibility

A GPT-QModel checkpoint is read by three very different consumers: GPT-QModel
itself, plain Transformers (`AutoModelForCausalLM`), and inference servers such
as vLLM. They do not agree on how much metadata they need, and none of them
fail loudly when a key is missing or written in an older shape. This page
records the rules that keep the three cases apart: what a legacy checkpoint
still means, when a head can be quantized at all, and which metadata a
non-GPT-QModel loader needs to reproduce the same numbers.

The flows below are the shipped code, not a design sketch. `file:line`
references point at the current implementation; the "before" column names the
parent commit's behaviour.

## 1. Legacy `meta.gptaq` booleans

GPTQModel 5.4.x stored the GPTAQ switch as a bare boolean and kept its
coefficient and device in sibling keys. 5.x replaced the boolean with a
`GPTAQConfig` object, and the normalizer rejected everything else, so every
5.4.x checkpoint failed to parse.

```mermaid
flowchart TD
    A["quantize_config.json<br/>meta.gptaq = false or true"] --> B["_normalize_gptaq<br/>gptqmodel/quantization/config.py"]
    B --> C{"value is a boolean?"}
    C -->|"no"| D["object or dict<br/>unchanged"]
    C -->|"yes"| E{"true?"}
    E -->|"false"| F["None<br/>GPTAQ disabled"]
    E -->|"true"| G["GPTAQConfig<br/>alpha from meta.gptaq_alpha<br/>device from meta.gptaq_memory_device"]
    B -.->|"parent commit"| X["ValueError: gptaq must be a<br/>GPTAQConfig, dict, or None"]:::fail

    classDef fail fill:#ffdddd,stroke:#cc0000,color:#660000
```

`_normalize_foem` takes the same shapes. No released build wrote a boolean
`meta.foem`, but the two normalizers had the same contract before the object
form, and a boolean there has one unambiguous meaning.

| Mechanism | Before | After |
| --- | --- | --- |
| boolean `meta.gptaq` | rejected (`config.py:3513` on the parent commit) | `False` maps to `None`, `True` maps to `GPTAQConfig` (`config.py:2187`) |
| `meta.gptaq_alpha` | no config field, dropped as unknown | folded into `GPTAQConfig.alpha` |
| `meta.gptaq_memory_device` | no config field, dropped as unknown | folded into `GPTAQConfig.device` |
| boolean `meta.foem` | rejected (`config.py:3523` on the parent commit) | same on/off mapping (`config.py:3578`) |
| top-level boolean `gptaq` / `foem` | rejected | same mapping through the payload normalizer |

## 2. The `lm_head` quantization stage

`lm_head=True` adds a pseudo-layer after the decoder layers. Unlike a decoder
layer it *is* the projection, so anything that replaces the live module also
replaces the stage's own reference to it.

```mermaid
flowchart TD
    A["run_layer_stage<br/>step kind = lm_head"] --> B["module = get_module<br/>model, lm_head"]
    B --> C["pre_quantize + materialize_model"]
    C --> D["build_layer_subset_plans"]
    D --> E{"_maybe_auto_dtype_cast_forward_module<br/>replaced the live head?"}
    E -->|"no"| F["module unchanged"]
    E -->|"yes, AUTO_NF12"| G["re-read module from the model tree<br/>stage_layer.py"]
    G --> H["refresh full and cur_layer_device"]
    F --> I["_prepare_layer_direct_state_for_forward"]
    H --> I
    I --> J["calibration forward<br/>quantize subset"]
    J --> K["submodule_finalize<br/>create_quant_module"]
    K --> L["post_quantize moves the head to CPU"]
    D -.->|"stale reference kept"| X["get_module_name<br/>utils/model.py:818<br/>ValueError"]:::fail

    classDef fail fill:#ffdddd,stroke:#cc0000,color:#660000
```

Two independent defects lived in that path:

| Mechanism | Before | After |
| --- | --- | --- |
| stage reference after subset planning | stale `HookedLinear`, no longer in the tree, so direct-state materialization raised `Could not find the given module within the target model` (`utils/model.py:818`) | re-read from `model.named_modules()` (`stage_layer.py:948`) |
| AUTO_NF12 packing of the head | packed the head as a forward wrapper, detaching the quant source from the tree so `post_quantize` never moved it and `create_quant_module` saw CUDA tensors | the head is excluded from the calibration-source pack (`models/base.py:3938`); its dense source stays the module in the tree |
| tied head | identity check missed lazily loaded shells, so quantization ran until `Cannot reload quantization source: missing checkpoint tensors ['weight']` (`models/base.py:3607` on the parent commit) | `_lm_head_is_tied` also asks the checkpoint (`module_looper.py:1384`) |

## 3. Detecting a tied head in a lazy shell

`find_tied_parameters` compares materialized parameter identities. A lazily
loaded model keeps the embedding and the head as independent META parameters
until the loader ties them, so identity never matches even though the
checkpoint has one weight.

```mermaid
flowchart TD
    A["_lm_head_is_tied"] --> B{"find_tied_parameters<br/>matches lm_head.weight?"}
    B -->|"yes"| R["tied"]:::warn
    B -->|"no"| C{"config.tie_word_embeddings?"}
    C -->|"no"| N["untied"]
    C -->|"yes"| D{"head weight is META?"}
    D -->|"no"| N
    D -->|"yes"| E["CheckpointSource.has_checkpoint_tensor<br/>utils/structure.py"]
    E --> F{"checkpoint owns lm_head.weight?"}
    F -->|"no"| R
    F -->|"yes"| N
    R --> Z["NotImplementedError:<br/>tied lm_head quantization is unsupported"]:::warn

    classDef warn fill:#fff3cd,stroke:#cc8800,color:#664400
```

`has_checkpoint_tensor` resolves the same runtime-to-checkpoint aliases as the
materializers but never loads a tensor, so the check stays cheap on a 70B
checkpoint.

## 4. Metadata for non-GPT-QModel loaders

Two checkpoint shapes are valid for GPT-QModel and wrong for another loader.
Both are now reported at save time, and the AWQ exclusion list is written where
HF and vLLM look for it.

```mermaid
flowchart LR
    A["quantize_config"] --> B{"method == AWQ?"}
    B -->|"yes"| C["excluded_module_patterns<br/>config.py"]
    C --> D["-: dynamic rules<br/>+ declared list"]
    D --> E["modules_to_not_convert<br/>in quantize_config.json and config.json"]
    B -->|"no"| F["no key written"]
    A --> G["hf_compat_warnings<br/>models/writer.py"]
    G --> H{"lm_head quantized?"}
    H -->|"yes"| I["warn: HF random-initializes the head"]:::warn
    G --> J{"8-bit AWQ?"}
    J -->|"yes"| K["warn: vLLM awq_marlin decodes the wrong lane order"]:::warn

    classDef warn fill:#fff3cd,stroke:#cc8800,color:#664400
```

| Mechanism | Before | After |
| --- | --- | --- |
| AWQ `-:` exclusions in the payload | absent (`config.py:5200` on the parent commit), so HF built uninitialized AWQ layers | written to `modules_to_not_convert` (`config.py:5299`) |
| quantized `lm_head` | silent | save-time warning from `hf_compat_warnings` (`writer.py:319`) |
| 8-bit AWQ | silent | save-time warning from `hf_compat_warnings` |

`modules_to_not_convert` is a compatibility mirror, not a second source of
truth: the `-:` rules in `dynamic` stay authoritative and the mirror is
recomputed on every save.

## 5. 8-bit AWQ lane order

GPT-QModel packs and reads 8-bit AWQ in natural lane order: lane `i` of a
32-bit word is output column `i`. vLLM's `awq_marlin` repack and AutoAWQ undo a
`[0, 2, 1, 3]` interleave for every non-4-bit width, which swaps lanes 1 and 2.
Only the 4-bit layout is interleaved in GPT-QModel.

This change keeps natural order as GPT-QModel's canonical layout and warns on
export instead of silently writing a checkpoint vLLM decodes incorrectly. The
reasoning is in the [AWQ packed layout](awq-packed-layout.md#8-bit-lane-order-and-vllm)
page.

Measured with an independent FP64 oracle (`out_features=64`,
`in_features=128`, `group_size=32`, 8-bit codes):

| Decode | Max absolute weight error vs the FP64 oracle |
| --- | --- |
| natural order (GPT-QModel) | 4.12e-07 |
| vLLM `[0, 2, 1, 3]` order | 8.42 |

## 6. Legacy weight-file resolution

`_save_quantized` always writes the canonical `model` base name
(`gptqmodel/models/writer.py`), but older exports used
`gptq_model-<bits>bit-<group>g.safetensors`. `_load_quantized` probed the
legacy name first, so a directory that held both files silently reloaded the
stale export while `config.json` / `quantize_config.json` described the new
one.

Before, `possible_model_basenames` in `gptqmodel/models/loader.py` listed the
legacy name first:

```mermaid
flowchart TD
    A["_load_quantized"] --> B["possible_model_basenames<br/>legacy first, then model"]
    B --> C{"legacy file exists?"}
    C -- "yes" --> D["load stale gptq_model weights"]
    C -- "no" --> E["load model.safetensors"]
    classDef error fill:#f9d5d5,stroke:#af3b3b,color:#222
    class D error
```

After, `_quantized_checkpoint_basenames` puts the canonical name first and the
writer removes the stale legacy name that belongs to the saved layout:

```mermaid
flowchart TD
    A["_load_quantized"] --> B["_quantized_checkpoint_basenames<br/>model first, legacy fallback"]
    B --> C{"model checkpoint exists?"}
    C -- "yes" --> D["load canonical model checkpoint"]
    C -- "no" --> E["fallback to legacy gptq_model name"]
    F["_save_quantized"] --> G["_cleanup_stale_legacy_weight_files<br/>bits and group from quantize_config"]
    G --> H{"legacy name matches this save?"}
    H -- "yes" --> I["remove stale legacy file"]
    H -- "no" --> J["keep other exports"]
    classDef good fill:#d1e7dd,stroke:#0f5132,color:#0f5132
    classDef warn fill:#fff3cd,stroke:#8a6d3b,color:#222
    class D good
    class I good
    class E warn
```

- `_quantized_checkpoint_basenames(qcfg)` returns `["model",
  "gptq_model-<bits>bit-<group>g"]`; the legacy entry only resolves when no
  canonical file exists.
- `_cleanup_stale_legacy_weight_files` removes the legacy single file, its
  `.index.json`, and `gptq_model-<bits>bit-<group>g-NNNNN-of-NNNNN.safetensors`
  shards for the saved bits/group. A legacy export for a different layout is
  left alone.
- The canonical file wins even when the stale legacy file has different
  weights; the writer no longer leaves that ambiguity behind a fresh save.

## Contracts

- A checkpoint written by GPTQModel 5.4.x parses on 5.x; `meta.gptaq: false`
  never becomes an enabled GPTAQ objective.
- `lm_head=True` is supported for untied heads and rejected with
  `NotImplementedError` for tied ones, before any source reload is attempted.
- `lm_head` quantization is not packed as an AUTO_NF12 calibration source; its
  dense source stays the module in the model tree.
- AWQ `-:` exclusions appear in `modules_to_not_convert`; a checkpoint without
  exclusions writes no such key.
- A save that produces a checkpoint a plain HF loader cannot consume logs the
  reason instead of leaving the caller with random weights.
- 8-bit AWQ stays in natural lane order and is documented as not loadable by
  vLLM `awq_marlin`.
- The loader probes `model` before `gptq_model-<bits>bit-<group>g`; a save
  removes the legacy name that matches its own bits/group.

## Validation

| Test | Invariant |
| --- | --- |
| `tests/test_checkpoint_compat.py::test_legacy_boolean_gptaq_false_disables_gptaq` | 5.4.x `false` maps to no GPTAQ |
| `tests/test_checkpoint_compat.py::test_legacy_boolean_gptaq_true_keeps_alpha_and_device` | `true` keeps the recorded coefficient and device |
| `tests/test_checkpoint_compat.py::test_legacy_boolean_foem_meta` | the sibling normalizer follows the same contract |
| `tests/test_checkpoint_compat.py::test_awq_dynamic_exclusions_are_written_to_modules_to_not_convert` | literal `-:` rules reach the HF/vLLM key; unresolved regexes omit the key |
| `tests/test_checkpoint_compat.py::test_hf_compat_warning_for_quantized_lm_head` | the head caveat is reported |
| `tests/test_checkpoint_compat.py::test_hf_compat_warning_for_8bit_awq` | the 8-bit AWQ caveat is reported |
| `tests/test_checkpoint_compat.py::test_awq_8bit_lane_order_is_natural` | the 8-bit packer matches an independent lane-order reference |
| `tests/test_checkpoint_compat.py::test_awq_8bit_vllm_order_would_swap_lanes_one_and_two` | the vLLM undo is not this layout |
| `tests/test_checkpoint_compat.py::test_untied_lm_head_quantizes_and_reloads` | untied head quantizes, saves, reloads, forwards |
| `tests/test_checkpoint_compat.py::test_tied_lm_head_is_rejected_with_the_explicit_error` | tied head raises `NotImplementedError` |
| `tests/test_checkpoint_legacy_shadow_5723.py::test_loader_basename_order_prefers_the_canonical_name` | the loader probes `model` first |
| `tests/test_checkpoint_legacy_shadow_5723.py::test_loader_prefers_the_fresh_canonical_checkpoint` | a stale legacy file does not shadow the fresh save |
| `tests/test_checkpoint_legacy_shadow_5723.py::test_save_removes_a_stale_legacy_export` | the writer drops only its own legacy name |

Introduced in [PR #4034](https://github.com/ModelCloud/GPTQModel/pull/4034) for
[issue #4013](https://github.com/ModelCloud/GPTQModel/issues/4013).

### Defused dense projections

`hf_compat_warnings` checks the live module's Defuser marker or known class
before looking for the split gate and up pair. It reports the pair actually
present in the checkpoint. This covers canonical `gate` and `up` output from
Phi-3 as well as older split spellings. Dense MLPs that have always owned split
projections do not need that compatibility warning.

| Weight owner | Previous behavior | Current behavior |
| --- | --- | --- |
| Marked canonical defused MLP | Omit compatibility warning | Report canonical split keys and the expected fused key |
| Released split spelling | Report legacy split keys | Report actual split keys |
| Native split MLP | No warning | No warning |

```mermaid
flowchart TD
    S["hf_compat_warnings"] --> D["_defused_dense_gate_up_modules inspects live owner"]
    D --> G{"Defused with both split children?"}
    G -->|Yes| W["Report split payload keys and Transformers fused owner"]
    G -->|No| E["No defused-projection warning"]
```
