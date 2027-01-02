---
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
name: gptqmodel-model-porting
description: Independently implement a model in gptqmodel/models/ports on the Transformers 5.26 ABI. Use external modeling only as a behavioral reference. Apply when adding a model, alias or definition, or when editing a typed port or standalone model.
---

# Model porting on the Transformers 5.26 ABI

## The contract

GPT-QModel targets the Transformers 5.26 ABI when Transformers is installed
(a test-only dependency in `requirements/test.txt`, not a runtime requirement;
when installed it must be `transformers>=5.26.0,<5.27`). The vendored
sources are versioned per Transformers minor, so a bump means re-vendoring
plus parity, see
docs/transformers5-model-ports.md). Every supported model is selected by its definition's
`LocalModelLoader` and runs GPT-QModel's own config and modeling code from
`gptqmodel/models/ports/<port>/`. There are no exceptions:

1. **Every `MODEL_MAP` definition has a `LocalModelLoader`.** No definition
   loads through `AutoModel*`, `AutoConfig`, checkpoint `auto_map` or
   `trust_remote_code`. A model that Transformers implements natively is still
   ported, so a Transformers upgrade cannot change GPT-QModel's math, module
   names or state_dict keys.
2. **Use package-owned framework primitives.** Runtime code must never
   import Transformers or PEFT, including through lazy imports. Use
   `gptqmodel.models.ports.runtime` for model bases, generation, caches and
   attention. Keep optional processor dependencies local to their consumers.
3. **5.26 conventions only, zero back-compat.** Follow existing GPT-QModel
   implementations such as `ports/ergo` and `ports/exaone`:
   - positions from `position_ids` / `cache.get_seq_length()`; no
     `cache_position` parameters or bookkeeping;
   - caches are `Cache` subclasses or 5.26 cache layers; kwarg
     `cache`; no tuple caches, `from_legacy_cache`,
     `to_legacy_cache`, `get_usable_length`, `seen_tokens`, `_reorder_cache`;
   - masks from the package runtime (`create_causal_mask`,
     `create_sliding_window_causal_mask`, `create_bidirectional_mask`, ...);
     no `_prepare_4d_*`, `AttentionMaskConverter`, `_update_causal_mask`;
   - attention through `ALL_ATTN_FUNCTIONS` / `eager_attn_forward`;
     layers subclass `GradientCheckpointingLayer`;
   - outputs via `@merge_with_config_defaults`, `@capture_outputs`,
     `_can_record_outputs` and `@can_return_tuple`; no manual
     `all_hidden_states` / `all_self_attns`, `use_return_dict`, or
     `if not return_dict: return tuple(...)`;
   - config fields `rope_parameters`, `dtype`, `layer_types`; heads take
     `logits_to_keep`; `_tied_weights_keys` is a dict;
   - rotary embeddings subclass `RotaryEmbedding` (single pattern) or
     `PatternRotaryEmbedding` (per layer type) from
     `gptqmodel/models/ports/rotary.py`; declare `layout` and override
     `compute_frequencies` only, never re-register buffers or rebuild the
     cos/sin phase;
   - weight init through `gptqmodel/models/ports/runtime/initialization.py`
     (`from ...runtime import initialization as init`); never `transformers.initialization`;
   - no `_supports_cache_class` / `_supports_static_cache` /
     `_supports_quantized_cache` / `_supports_flash_attn_2`, no version
     checks, no `try/except ImportError` around Transformers symbols.
   A released `config.json` may still contain an old field such as
   `rope_scaling`; convert it once at config-parse time. Nothing downstream
   reads the old name.
4. **No global changes to Transformers.** Ports never register with
   `AutoConfig`/`AutoModel`, and GPT-QModel never patches, monkeypatches or
   registers into Transformers or the HF ecosystem (optimum, OpenVINO,
   safetensors, huggingface_hub), not even temporarily or scoped. GPT-QModel
   checkpoints load through `GPTQModel.load`.
   `tests/test_transformers_unpatched.py` enforces this.
5. **Checkpoint fidelity.** Preserve the released checkpoint's tensor owners,
   shapes, and numerics. Compare against the pinned reference implementation,
   including when the reference uses a newer Transformers framework.
6. **Independent implementation.** Do not copy, translate, or mechanically
   adapt external source, including Hugging Face Transformers modeling,
   configuration, or processor modules. The release and reference specify
   the behavior. The GPT-QModel implementation owns the code and structure.

## Declare traits and capabilities

Read [the capability contract](../../../docs/attention-support.md#adding-or-changing-an-architecture)
before editing a port, definition or alias. Each definition owns a nonempty
`TRAITS` and an explicit `SUPPORTS`, including task classes outside the map.
Trace the selected model class, inherited forwards, component overrides and
`ALL_ATTN_FUNCTIONS` or the port's own dispatch table. A generic Flash flag
alone cannot qualify a generation. Verify FA2, FA3 and FA4 separately.
Gate configuration-dependent differences in the definition resolver and
device eligibility in `models/attn_support.py`. Keep typed `attn=` through
both loader paths. Regenerate the matrix and run the linked checks.

## Continuous decoder onboarding

Follow the [paged KV contract](../../../contracts/model/paged-kv.md). Route new
text heads through `resolve_dispatch_model` or the shared standalone decoder.
Pass the supplied cache and stable layer index after positional transforms.
Preserve the shared dispatcher defaults and forward `kv_cache` overrides.
Use `cache.attend` for ordinary single-query softmax when available, falling
back to `cache.update` only when it returns None. Never update twice.
Use complete-boundary snapshots for recurrent state and keep media private.

Add a native parity fixture for every new causal head. The fixture sweep in
`tests/test_continuous_dispatch_families.py` checks late admission, actual
reuse and cold greedy parity. Standalone and specialized ports need equivalent
coverage. Verify with `tests/test_paged_kv.py` and the model's own fixture.
Document replay or private-state exceptions in the model's coverage entry.

## Modeling vocabulary

Read the [repository modeling vocabulary](../../../MODELING_VOCABULARY.md)
before adding or editing a model in either runtime. Use the same module,
config field, tensor, and operation names as existing consumers with the same
semantics. For split attention projections and operands, use `q`, `k`, and
`v`. Register the canonical leaf as the actual module attribute and parameter
path. Do not keep a checkpoint spelling as a runtime alias. Reuse the
corresponding shared operation when its contract fits.

Use `Attn` in model class names and `attn` in model functions, methods,
local objects and factories. Preserve external API fields and checkpoint
spellings at the boundary. Run `tests/test_model_nodes.py` to check names.

Register projections under the canonical module names and use those names
for newly exported tensors. Resolve legacy tensor paths, config defaults,
and optional layouts at ingress. Populate `node_name` and `node_path`
during assembly and keep them when replacing modules. Preserve required
framework signatures at the wrapper boundary. Modeling code reads explicit
normalized fields and must not probe alternate config keys or optional module
attributes with `getattr`, `hasattr`, or `config.get`. Put every external
spelling and layout in a config or checkpoint adapter. When a concept needs a
new term, amend the vocabulary in the same PR and define its role and any
relevant shape or unit. Review the changed modeling code against the
vocabulary before publishing.

Import framework primitives from `gptqmodel/models/ports/runtime`, not from
`transformers.modeling_*`. That package owns the attention backends, gradient
checkpointing layer, forward decorators, output-capture hooks
(`capture_outputs`, `OutputRecorder`), flash-attention kwargs, output
dataclasses, and generic task heads. Ports inherit the package-owned base in `runtime/model_base.py`.
Use [runtime checkpoint I/O](../../../gptqmodel/models/ports/runtime/checkpoint_io.py)
for native pretrained loads and saves.

The vocabulary keeps a *Known runtime deviations* table of modules that still
register a released spelling. Do not add to it. A new `gate_name` /
`up_name` / `down_name` / `up_multiplier` override, or any other new released
runtime module name, is a regression. Migrating an existing entry requires
its checkpoint adapter and a save/load round trip in the same change.

Register every self-attention block's container as `self_attn`, including
text-decoder, vision-tower, and audio-tower blocks. Cross-attention,
including encoder-decoder attention, uses `cross_attn`; `encoder_attn` is its
checkpoint-boundary spelling, never a runtime container. Register a block's
feed-forward block as `mlp`. The spellings `self_attention`, `attention`,
`attn`, and `attentions` are never block-level runtime container
names. A family-specific inner wrapper keeps its own name under the canonical
container, for example `self_attn.attn`, or `cross_attn.multihead_attn`. The sole exception is a
BERT/Roberta-style encoder block that owns the nested `attention.self` /
`attention.output` decomposition and keeps `attention`.

XLNet's two-stream relative attention keeps `rel_attn`. It is a
family-qualified concept with raw rank-three `q`/`k`/`v`/`o`/`r` parameters,
not a standard `q`/`k`/`v` self-attention block, and the released XLNet schema
uses `rel_attn`.

## Canonical container checklist

Run these scans from the repository root before claiming a modeling change is
canonical, and account for every hit:

```bash
rg -n 'self\.(self_attention|attention|attn)\s*=' --glob '*.py' gptqmodel/models/ports gptqmodel_torch
rg -n 'attention_name\s*=\s*"attention"|attention_name\s*=\s*"attn"' --glob '*.py' gptqmodel gptqmodel_torch
rg -n '"(self_attention|attention|attn)"\s*:' gptqmodel/models/definitions
rg -n 'getattr\(|hasattr\(' gptqmodel_torch gptqmodel/models/ports --glob '*.py'
```

Classify each hit:

- **Genuine violation:** a block-level self-attention container is not
  `self_attn`, a cross-attention container is not `cross_attn`, or a
  feed-forward block is not `mlp`.
- **Allowed nested wrapper:** the hit is an inner module under a canonical
  block-level container, such as `self_attn.attn` or
  `cross_attn.multihead_attn`.
- **Config or operation name:** the spelling names a behavior or callable,
  not a module container, such as `block_type == "attention"` or
  `self.attn_fn = attn_fn`.
- **BERT/Roberta exception:** the block keeps the `attention.self` /
  `attention.output` decomposition.

The last scan returns many legitimate cache and output probes. Report the
forward-path hits that discover model geometry or select a module.

## Procedure

1. **Derive the contract.** Read the original configuration, checkpoint
   inventory, and reference forward pass. Record tensor names, equations,
   shape transformations, cache semantics, and input/output behavior.
   Record the reference paths and revisions in the port's `NOTICE`.
2. **Implement.** Start from empty package files and follow existing
   GPT-QModel modeling patterns. Reuse package primitives across families
   where the contracts match. Use the derived contract and the tests to drive
   the new code. Review the diff for external source or mechanically
   translated implementations before publishing.
3. **Bind.** Give the definition a `LocalModelLoader(config_class=...,
   model_class=..., processor_class=..., tokenizer_class=...)`; set
   `config_architectures` only for released configs that omit `model_type`.
4. **Prove it.**
   - **Nested assets.** Exercise the definition's own loader with a
     non-default subfolder and the [nested checkpoint fixtures](../gptqmodel-regression-test-design/references/model-ports.md#nested-checkpoint-assets).
     Compare the selected asset with a direct load. Include any auxiliary
     files the port reads after the base model returns.
   - **Native-family oracle:** on a tiny random config, the port's logits,
     generated tokens (cached generation vs no-cache full forward), and
     state_dict keys and shapes match the pinned reference class after
     accounting for explicit released-to-runtime key pairs.
     Load translated weights strictly into the receiving model. Keep local
     equations and AWQ group assertions in the runtime vocabulary. See
     [parity across a rename](../gptqmodel-regression-test-design/references/model-ports.md#released-checkpoint-names-and-config-fields).
     The oracle may import `transformers.models.*` **in tests only**.
   - **Cache rollback.** For ports that restore caller state on failure,
     [test the supported cache implementations](../gptqmodel-regression-test-design/references/failure-and-concurrency.md#kv-cache-rollback)
     through a failed update and retry on the same object.
     For beam search, [change cache rows](../gptqmodel-regression-test-design/references/state.md#cache-row-selection-and-rollback)
     before continuation and any supported rollback.
   - **Batched media.** Trace [complete projected groups](../gptqmodel-regression-test-design/references/model-ports.md#projected-media-across-prompt-rows)
     into each prompt. For variable-resolution towers, test [interpolation during capture](../gptqmodel-regression-test-design/references/configuration-and-replay.md#vision-interpolation-during-calibration)
     through each wrapper that selects the encoder.
   - **Module ownership.** When changing a base class, wrapper or registered
     name, check inherited properties and class defaults against the actual
     owner. Exercise token-ID lookup after a supported embedding replacement
     and include headless variants of shared decoders. See the
     [forward lookup fixtures](../gptqmodel-regression-test-design/references/model-ports.md#registered-modules-and-forward-lookup).
   - **Rotary placement.** If a backbone owns shared rotary buffers, exercise
     cached prefill and continuation with an attention layer on a different
     device. Use a prefix longer than the window for hybrid attention and
     compare continuation logits with a dense forward. Rotary tables must
     cover the visible keys for each pattern and travel with the layer inputs.
   - **Release inventory:** compare the full-size meta model's keys and shapes
     in the release namespace with the pinned inventory (store a sha256, not
     the JSON). For a renamed slot, also load a released-key sentinel. For a
     grouped config, construct the consuming layer from non-default flat
     fields. See the [released checkpoint fixtures](../gptqmodel-regression-test-design/references/model-ports.md#released-checkpoint-names-and-config-fields).
   - **Checkpoint initialization.** List the destinations of each initializer,
     including child parameters. Guard writes so supplied slots retain their
     checkpoint values. Test a missing child with its parent fully loaded
     and a missing parent slot with its child fully loaded. For a meta load,
     verify that missing non-persistent buffers are rebuilt from the
     resolved constructor arguments or loaded dependencies. See the
     [native port checkpoint fixtures](../gptqmodel-regression-test-design/references/model-ports.md#native-port-checkpoint-fixtures).
   - **Half-precision loads and optional RoPE:** when replacing a backbone,
     check its protected checkpoint values on a half-precision load and retain
     the release's active layer types when shrinking rotary configurations.
     Use the [native port checkpoint fixtures](../gptqmodel-regression-test-design/references/model-ports.md#native-port-checkpoint-fixtures).
   - **Shared layers.** Match each family's [scale placement, dropout and gain rounding](../gptqmodel-regression-test-design/references/model-ports.md#shared-layer-arithmetic)
     through the layer that selects the implementation. Check the input
     precision supplied by its caller.
   - **Attention policy.** Test [backend defaults, rejection and switching](../gptqmodel-regression-test-design/references/model-ports.md#attention-backend-selection)
     through each component that runs attention. For hybrid decoders, compare
     [visible keys per query](../gptqmodel-regression-test-design/references/configuration-and-replay.md#calibration-mask-meaning-and-shape)
     in native forward and calibration under each supported policy.
     For encoder-decoder ports, check [source visibility](../gptqmodel-regression-test-design/references/model-ports.md#encoder-and-cross-attention-visibility)
     during unpadded prompt processing and cached decoding. Exercise
     [generation and labeled scoring](../gptqmodel-regression-test-design/references/model-ports.md#generation-and-labeled-logits)
     with the same position selector. For causal heads, verify that
     [aligned targets and accumulation counts](../gptqmodel-regression-test-design/references/model-ports.md#causal-loss-options)
     reach scoring through every public wrapper.
   - **Routed experts and packed vision.** Test [router selection](../gptqmodel-regression-test-design/references/arithmetic.md#router-precision)
     before fixing the expert IDs for a multiplication test.
     For grouped routing, distinguish inactive scores from negative winners
     and verify which scores supply the final weights.
     When an expert representation changes,
     hand-label physical rows in released checkpoint order. Use distinct gate
     and up values and a fractional routing weight that distinguishes BF16
     rounding before and after multiplication. Compare each executable route
     with the same hand-computed output. For checkpoint changes, test
     [fused expert banks](../gptqmodel-regression-test-design/references/model-ports.md#released-checkpoint-names-and-config-fields)
     against the actual registered projection names before routing can skip
     an incorrectly loaded expert. For packed vision, use unequal image
     lengths and an explicit per-image, per-head attention oracle. Mark learned
     positions on a rectangular patch grid that spans two merge blocks.
   - **Isolation:** loads without `trust_remote_code` and without the bypass,
     and ignores a hostile `auto_map`.
   - **Plans:** module-plan tests and an explicit AWQ policy
     ([model-plan tests](../gptqmodel-model-plan-tests/SKILL.md),
     [AWQ onboarding](../gptqmodel-awq-model-onboarding/SKILL.md)).
   - **Guard:** run the [port policy](../../../tests/test_model_port_policy.py)
     and [dependency inventory](../../../tests/test_transformers_dependency_inventory.py).
     Exercise [cold imports](../gptqmodel-regression-test-design/references/configuration-and-replay.md#optional-dependency-isolation)
     through the definition's actual loader paths.
5. **Keep it lean.** Ship only runtime code/data in the package. Test fixtures
   live under `tests/fixtures/ports/<port>/`; prefer digests to large JSON.
