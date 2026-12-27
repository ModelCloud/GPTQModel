---
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
name: gptqmodel-regression-test-design
description: Construct regression tests for GPT-QModel bug fixes and behavior-changing refactors, especially checkpoint/offload round trips, partial-failure retries, concurrency and cache ownership, mutable config propagation, calibration replay, and numerical/layout boundaries. Require evidence that tests detect the broken behavior rather than merely exercising the fix.
---

# GPT-QModel regression-test design

## Define the regression

Identify the public entry point, the state transition that fails, and the
next consumer that observes it. Start with the closest test family and an
independent expected result. Include a valid neighbor that takes a different
branch. Select additional cases only where a separate implementation, storage
representation, or failure boundary can change the outcome.

## Prove the test can detect the defect

1. Run the new test against the broken implementation in an isolated worktree,
   or temporarily reintroduce only the defective operation in a disposable
   checkout. Do not discard unrelated work or rewrite shared history.
2. Verify it fails at the intended behavioral assertion. Import errors, a
   missing newly added symbol, collection failures, timeouts unrelated to the
   defect, and skips are not red evidence. If a pre-fix run is infeasible,
   report why and mark detection evidence unverified.
3. Assert the trigger actually occurred: a nonzero off-block update, a second
   replay pass, a native dispatch, a partial tile, an injected failure, or
   overlapping owners. A test that never reaches its branch can pass forever.
4. Apply the fix and run the regression plus the affected family suite. Keep
   the negative/control case proving that valid behavior still works and that
   unrelated errors are not swallowed.

Build expected results independently: checkpoint tensors before transformation,
a fresh reference run, native model execution, explicit token rows, or a Torch
oracle. Never derive the expected answer using the same converter, normalizer,
cache, or quantizer under test. Random data supplements adversarial fixtures;
all-zero weights, identity scales, diagonal Hessians, and uniform masks can
remove the very effect being tested.

Mocks may isolate an external dependency or inject a failure at its boundary.
Do not mock away the mutation, conversion, replay, or dispatch under test.
Call-count/source-text assertions are supporting evidence, not substitutes for
observable tensor values, selected policy, restored state, or released owners.

**Test what importing a fixture does to the next caller.** A module-level kernel
double can enter discovery during pytest collection. Give stand-ins that declare
kernel formats `SUPPORTS_BACKEND_SELECTION = False`. In a fresh interpreter,
resolve a known backend/method/format triple, import the fixture, then resolve
it again and assert the same concrete class. Check explicit lookup as well as
the AUTO map when both consume discovery. For a CPU model oracle, set the
device on load and reload. If an optional accelerator package can change a
CPU forward, scope the existing eager reference fixture to that call and let
the following caller see the original binding.

**Prove the guard runs where it belongs.** When adding or moving a regression,
check both the CI path filter and the job's pytest selection. Run the affected
nodes with `pytest -rs` in the intended dependency profile. Keep a CPU policy
test runnable without optional native dependencies: scope integration imports,
fixtures and skips to the nodes that need them. For a native-path guard, use
the backend's actual runtime/build prerequisite and assert which implementation
served the call. Collection, a skipped node, or a passing fallback is not a
pass for the target path. In a mixed backend matrix, [gate each case before
construction](../gptqmodel-device-families/SKILL.md#validation). Check the
skip list alongside the portable cases that must still run.

Calling a context-manager or decorator factory such as
`torch._dynamo.disable()` without applying its result is a no-op. Drive the
guarded entry point from an outer `torch.compile` and assert the body observes
eager execution, while a control shows the outer trace is active.

## Test the relevant transition, not only construction

### Checkpoint layout, dtype, and model ownership

- Capture a packed module whose stored shape, dtype or optional fields differ
  from constructor defaults. Restore it in a fresh target. Compare persistent
  keys, exact packed bytes, dtypes, shapes, and fixed-input outputs after the
  next forward and re-save. For deferred state, run the first materialization.
- Exercise both copy and replacement loads when either is supported. An
  inference-mode pack can create buffers that accept replacement but reject
  an in-place copy. Try the second load into an already initialized target.
- Vary descriptor and payload independently. Include a pair that agrees on a
  layout forbidden by the kernel, and one valid non-default layout. Assert
  rejection before publishing or replacing state.
- For export, distinguish the source and target format's representable options.
  Test each writer that owns a separate conversion. Seed a previous export in
  the same directory for retry or shard-selection changes. Verify the complete
  published inventory and load it through the target reader.
- For model or tokenizer settings, distinguish an absent field, an explicit
  null, and an explicit override with different values. Preserve released
  attention, RoPE, tokenizer and dtype metadata when shrinking a fixture.
  Use the [serialization skill](../gptqmodel-checkpoint-serialization/SKILL.md)
  for container and index requirements.

#### Tied embeddings and independent heads

Vary the checkpoint keys, parameter objects and storage independently. For
[strict loading](../../../tests/test_weight_loader.py), store a tied pair
under each name in turn. Overwrite the destination with a sentinel first.
Assert one loaded key for the pair, no missing alias, restored values and
the original tie.
Omit both keys and check that the load report names both. For a
[lazy shell](../../../tests/test_lm_head_tied_detection.py), give a shared
meta placeholder an explicitly empty tie snapshot. Check that the looper
allows head quantization. Meta pointers cannot establish sharing.

When both keys are stored for a declared tie, clone the FP32 tables and
vary just the last head entry. Pair an embedding value of 1 with 1,
`1 + 2**-12` and 1.5. Prove the middle pair differs on disk but agrees
after an FP16 or BF16 cast. Only the equal checkpoint pair should share
a parameter. Compare eager, strict in-place and disk loads at the same
requested dtype. Check each value against its own cast source and inspect
the bindings separately. For a missing third alias, point it at each
source in turn and verify its binding and the first dispatched forward.
See the [duplicate-copy fixtures](../../../tests/test_weight_loader.py).

Repeat the empty-snapshot eligibility check with materialized weights.
Sharing the same parameter or wrapping the same bytes must block head
quantization. An equal independent clone must allow it. This catches a
guard that always trusts the snapshot or always trusts object identity.

For a transform that unties a materialized head, stamp the tie with
`snapshot_tied_weights_keys`. Run once with the same parameter. On a
fresh model, wrap the embedding weight as `nn.Parameter(weight.detach())`
and clear the config flag. Assert distinct objects with identical storage
and data pointers. Use `nn.Parameter(weight.detach().clone())` with the
same flag as the independent control. After [OSTQuant](../../../tests/test_ostquant_transforms.py),
check logit neutrality, independent storage, the cleared flag and removal
of the pair from the snapshot. Inject a failure after splitting and check
restoration of the original bindings, values, flag and snapshot before retry.

#### Re-saving a loaded packed checkpoint

Save once, load through `GPTQModel.load`, then save **the loaded model** and
reload it. Saving the original model twice bypasses the export shell that
interprets the on-disk words. For a [planar GPTQ fixture](../../../tests/test_planar_model_e2e.py),
include a 5-, 6- or 7-bit layer. Assert a nonempty, identical set of
`qzeros` keys, exact words and dtypes across both files, and matching logits
on fixed tokens after each load. Planar words already encode logical zeros.
Applying the v1 offset again changes values without changing tensor shapes.

On a GPTQ v1 checkpoint, keep the format fixed and change one field after load
(`sym`, `desc_act`, `bits`, `group_size` or `pack_dtype`). Require an error
naming the field and identical paths and file contents in a pre-existing
destination. Pair this with an unchanged save and a supported GPTQ v1 to v2
conversion. For the conversion compare decoded zero points across layouts.
See the [re-save controls](../../../tests/test_resave_layout_field_guard_9629.py).

#### Released checkpoint names and config fields

**Renamed tensor slots.** Hand-write the affected released safetensors keys
from the family's inventory. Give same-shaped neighbors distinct values and
name their expected runtime slots explicitly. For example, a released
`mlp.gate.weight` can belong to the MoE router while
`mlp.experts.0.gate_proj.weight` belongs to the expert's FFN gate. A
checkpoint saved by the port already has its export spellings and can bypass
the failing rename. Keep that checkpoint as the identity control when the
export uses canonical names.

Load the same released tensors into fresh targets through the affected
readers. On the direct pretrained path, compare each live slot to its source
value. On the lazy path, start the slot on meta, materialize it on CPU through
`CheckpointSource`, then make the same comparison. A successful load can
leave an initialized weight in place, and checking the translator's candidate
names alone stops before the copy. The [lazy mapping fixtures](../../../tests/test_lazy_turtle_conversion_mapping.py)
provide small shells and local shard helpers.

**Published module names.** Name the source, runtime and export paths
independently. A local reload can accept aliases that an external reader
rejects. For an [LFM3 GPTQ export](../../../tests/test_lfm3_local_port.py),
expect the packed runtime `mlp.gate` at `feed_forward.w1.qweight` and keep
`self_attn.g_proj.weight` dense in the same decoder layer.

- Check the saved shard keys and any index against hand-written full paths.
  When Optimum needs `modules_in_block_to_quantize`, check the list of lists
  and compare its flattened entries with the exact published packed owners.
  Reject duplicates and any entry matching the end of an excluded gate path.
  Deriving expectations from the writer's converter can hide the same wrong
  name in both places.
- For a supported plain Transformers export, use a separate
  `AutoModelForCausalLM.from_pretrained` test. Check that the projection
  has `qweight` and the excluded gate is still a dense linear. Keep the
  artifact checks runnable without Optimum.
- For [header inspection](../../../tests/test_standalone_checkpoint_inspection.py),
  vary only the accepted path spelling. For each name, check the logical
  parameter count, then corrupt the `qzeros` width and require the same
  row-major AWQ embedding error under both spellings.

**Parity across a rename.** Name each side of the comparison. A local
equation or AWQ group reads the port's `self_attn.q`. A pinned Qwen3
reference expects `self_attn.q_proj`. Translate the weights once in the
direction of the receiving model and load strictly. For a pure rename,
check that distinct source keys have distinct destinations before building
the dictionary. Swapping same-shaped K and V can pass a strict load.
Give them distinct values and check each destination against its named
source before comparing outputs. See the [Ovis2.5 reference export](../../../tests/test_ovis2_5_local_port.py)
and [Kimi vision import](../../../tests/test_kimi_k25_local_port.py).

**Fused expert banks.** Vary the source layout and target names independently.
A shell with only `gate_proj`, `up_proj` and `down_proj` children can pass
while canonical children stay on meta. For a dense, gate-first bank, write
`experts.gate_up_proj` shaped `[2, 6, 4]` and `experts.down_proj` shaped
`[2, 4, 3]` with distinct values at every coordinate. For each expert `e`,
expect `gate.weight` from `gate_up[e, :3]`, `up.weight` from `gate_up[e, 3:]`
and `down.weight` from `down[e]`. Check all six tensors by name and value.

On the lazy path, materialize a canonical meta shell on CPU. On standalone,
pass the model to `checkpoint_tensors` so the family splits the bank and
the loader resolves the final names. Repeat with equivalent per-expert
weights as a control. For shared experts, mirror the real owner in the
fixture. A direct parameter can disappear from a lookup that walks only
child modules. See the [Mixtral split control](../../../tests/test_standalone_mixtral.py)
and [lazy checkpoint helpers](../../../tests/test_lazy_turtle_conversion_mapping.py).

**Released root prefix with split experts.** Write defused per-expert tensors
under the released root prefix (for example `backbone.` when the runtime uses
`model.`) and load through the normal loader. The split-expert matcher must run
on the same post-renaming keys as the conversion pass; matching raw checkpoint
keys silently leaves the fused bank missing while every split tensor is
reported unexpected. Assert the fused bank equals the stacked source tensors
and that the load report has no missing or unexpected keys. Keep an incomplete
split checkpoint as the control that still reports the fused bank missing.
Mix prefixes across expert indices in one bank to check the row order.
Derive expected rows by normalized expert index and check that same order
before assigning shard slices. The order of raw checkpoint keys can differ
between projections of the same expert.

**Flat fields at the consumer.** When checkpoint fields move into a typed
group, pass a literal flat dictionary to the entry point that accepts it.
Build the equivalent grouped input separately. Starting both cases with
`model_dimensions` or the group's serializer can hide a missing conversion.
Pick a non-default value with an observable consequence. For example,
Gemma 4 vision with `patch_size=8` must build an RGB patch projection with
192 input features in both cases. A default group would build 768. For a
group that accepts both forms together, give one member conflicting values
and assert that ingestion rejects the conflict. See the [vision tower](../../../gptqmodel_torch/gemma4_composite.py)
and [patch projection](../../../gptqmodel_torch/gemma4_media.py).

#### Registered modules and forward lookup

**Embedding replacement.** A wrapper setter can register a second table
that its getter finds first while the decoder still reads the original.
Start with the [tiny MiniCPM-O 2.6 model](../../../tests/test_minicpm_o_local_port.py).
Record its state keys and `llm.model.token_embedding`. Pass a new table
of the same shape and dtype to the wrapper's `set_input_embeddings`. Assert that
`get_input_embeddings()` and the original slot both hold the replacement
by identity and that the key set is unchanged. Hook both tables, run
`input_ids=torch.tensor([[2, 5]])` through the wrapper and check that only
the replacement served those IDs. Remove the hooks in `finally`.
Supplying `inputs_embeds` can bypass the lookup entirely.

**Output head identity.** A definition's `lm_head` is a canonical full module
path. When a processor or config resolver decides whether a module is the
output head, compare that full path; matching the leaf name misclassifies
unrelated projections that share a custom short head name (`proj`, `head`,
`output`, `decoder`). Test the real head and a same-leaf projection through
both the per-module config resolver and the processor's head-bit selector,
and include a nested head path as a control.

**Follow the head across consumers.** A default head hides a hard-coded
path because its role and name coincide. Pin the registered path from the
fixture. For [BioGPT's execution plan](../../../tests/test_execution_plan_lm_head_name_10206.py),
expect exactly one head step with `(kind, name) == ("lm_head", "output_projection")`
when enabled. Keep the default Llama control. For [A-SINQ](../../../tests/test_sinq.py),
toggle head quantization on fresh untied models and check that only the
head enters or leaves the target set. Check the resulting module types too.

For a property alias, assigning to `lm_head` can register a second module
while forward still reads the old one. After [replacement](../../../tests/test_tt_blockfloat_tied_head_10194.py),
check the getter and registered slot by identity, reject a shadow registration,
and verify a token forward calls the replacement. For tied TT block-float
export, check that the duplicate head weight key is absent, the embedding
codes are present and fixed-token logits match after reload.
An untied dense control must retain its own weight.

**Inherited properties and defaults.** A class attribute can hide a
registered child, and a property can call itself when its owner is `self`.
For a shared decoder change, construct both a [headless Qwen2-VL](../../../tests/test_standalone_model_config.py)
and a nested Qwen2 on CPU. Compare `embed(ids)` with the indexed rows of
`state_dict()["token_embedding.weight"]` on the headless model and
`state_dict()["model.token_embedding.weight"]` on the nested model.
For an optional child, compare the live attribute by
identity with its entry in `dict(model.named_modules())` when enabled.
Check the disabled branch separately as in the [Granite hybrid fixture](../../../tests/test_standalone_granitemoehybrid.py).

#### Dense export to a stock model

A stock loader can initialize a missing weight and still return finite
logits. Export a tiny packed checkpoint through `dequantize_model`. Load the
**same export** twice through Transformers `from_pretrained` with different
initialization seeds. For a complete fixture, request `output_loading_info=True`
and assert empty `missing_keys` and `unexpected_keys`. Compare fixed-token
logits in evaluation mode. Seed agreement alone misses a deterministic
layout error. Compare the saved and reloaded tensors with independently
arranged decoded values, as in the [VPTQ fixtures](../../../tests/test_vptq_dense_export.py).

- For Conv1D, use a non-symmetric square weight so a missed or repeated
  transpose preserves shape. Check the published matrix for both a linear
  decoder and a sidecar that already specifies its orientation.
- For a fused target, give gate, up and each expert distinct values. Verify
  in the source index that fragments span shards. Check the receiving key,
  gate/up order and expert order, and reject leftover split keys. Repeat with
  `resume=True`. Drop a required fragment and require an error before the
  exporter publishes a complete index. See the [sharded export tests](../../../tests/test_model_dequant_dense.py).

#### Native port checkpoint fixtures

**Offloaded child modules.** When a block reads a descendant's weight directly,
give that descendant its own disk placement. Compare prefill and cached decode
with resident weights. Offloading a parent can materialize the whole subtree
and hide a forward that skips the descendant's load hook.

**Strict FP32 slots.** A backbone rewrite can preserve keys, shapes and FP32
logits while losing the policy that protects a router bias or SSM transition
on a half-precision load. Name the expected slot from the pinned reference
and store an FP32 value such as `1 + 2**-12` there. It rounds to 1 in both
FP16 and BF16. Load a fresh instance through `GPTQModel.load` for each
supported half dtype. Assert the live slot is FP32 and equals the checkpoint
exactly, and that an ordinary projection has the requested dtype. This catches
both a narrow-then-widen copy and an overbroad FP32 exemption. For an affected
offload path, check the value after first materialization and after save/reload.
See the [Falcon-H1 load](../../../tests/test_awq_falcon_h1_parallel_branch_4741.py)
and [router buffer round trip](../../../tests/test_offload_fp32_router_bias_5203.py).

**Checkpoint-aware initialization.** Give each affected parameter and
persistent buffer a distinct non-default value. Clone the expected tensors
before loading through the port's pretrained loader. Start with a complete
checkpoint, then omit one key at a time. Check every supplied value exactly
and the missing slot against its reference initializer. For Nemotron-H,
check `A_log` against the log of the one-based head indices and check the
configured range after `softplus(dt_bias)`.

When a parent initializes a child, omit **only the child** with every
direct parent slot loaded. Then omit a parent slot too. The second omission
can force a skipped callback to run. For the [FalconMamba mixer](../../../tests/test_falcon_mamba_support.py),
drop `dt_proj.weight` and `dt_proj.bias` separately, each with and without
`A_log`. For a missing weight, check the constant scheme first. Generic
linear defaults can fall inside the random scheme's bounds. For a missing
bias, check the effective time-step range after `softplus`. Reverse the
omission to check a supplied child with a missing parent slot. A parent
with no direct tensors can rewrite children even on a complete load.

For a derived buffer, load a non-default dependency and omit one dependent
key. Compute the expected value from the saved dependency independently.
For example, compare MiniMax decay and fixed-token logits with a complete
checkpoint built from the same slope. See the [runtime fixtures](../../../tests/test_runtime_initialization.py).

A round trip using only constructor defaults can pass even if the initializer
overwrites every saved value. See the [Whisper position table](../../../tests/test_minicpm_o_local_port.py)
and [Nemotron-H mixer parameters](../../../tests/test_nemotron_h_local_port.py).

**Non-persistent buffers built on meta.** Use a nonconstant position buffer,
such as `position_ids = arange(n)[None]`, and assert its key is absent from
the checkpoint and from the loaded model's `state_dict()`. Give a persistent
sibling that initially shares storage a distinct saved value. Load fresh
meta shells through [eager](../../../tests/test_runtime_checkpoint_io.py),
[recursive lazy and direct lazy paths](../../../tests/test_offload_files.py)
where supported. Check exact values, dtype and device, and compare the first
lookup or forward with an independent CPU reference using the same saved
weights. Check that the persistent sibling loads independently and that
non-persistent views retain shared storage, strides and offsets.

Force a rebuild shape mismatch. Require the error to name the slot and
leave pending aliases on meta. For a missing constructor argument or an
unusable template, enable `torch.use_deterministic_algorithms(True)` and
`torch.utils.deterministic.fill_uninitialized_memory = True` in a fresh
process to expose unwritten storage. Verify the designated initializer
writes the expected values or the load fails before use. Preserve an
already-materialized sentinel. See the [loader fixtures](../../../tests/test_non_persistent_buffer_contract_10407.py).

**Optional rotary embeddings.** Vary the configured RoPE parameters and the
layers that consume them independently. For OLMo Hybrid, preserve the released
null `rope_theta`, assert the rotary module is absent and compare an attention
forward with the pinned reference at nonzero positions. For Dots3 Note, leave
a sliding-attention entry in `rope_parameters` while only indexed layers run.
Check that frequency buffers exist only for indexed attention. Activate both types
with unequal rotary widths as the control and check each buffer has half its
type's rotary width. See the [OLMo Hybrid parity test](../../../tests/test_native_port_parity.py)
and [Dots3 Note layer-type fixtures](../../../tests/module_tree/test_dots3_note_fork_plan.py).

### Cold kernel discovery and meta templates

Run [backend selection](../../../tests/test_lazy_kernel_registry_import.py)
in a fresh interpreter under `with torch.device("meta"):`. Import the
selector inside the scope. Check that the codec under test enters
`sys.modules` during discovery and assert the selected class. For example,
selecting AWQ can import FITQ. A warm registry hides import-time reads
such as `.item()` on a meta tensor.

Check [packed templates](../../../tests/test_meta_packed_module_buffers.py)
both by direct construction under meta and through `restore_packed_module`.
Compare every persistent tensor's key, shape and dtype with a nonempty
CPU control, including optional bias and transform buffers. Require every
template tensor to be on meta before materialization. Moving a CPU fixture
to meta after construction hides the allocation.

### Packed checkpoint validation

When a base class validates checkpoints in `post_init()`, load the same valid
state and run that hook on each concrete backend that inherits it. A portable
subclass can supply helpers absent on the native class. If initialization is
device-independent, exercise the native class on CPU with only its hardware
gate isolated, and report kernel execution separately.

Exercise the writer and reader independently. For the reader, clone a valid
checkpoint, corrupt one stored factor, and load it into a fresh instance through
the production initialization path. Passing an invalid argument to the packer
only exercises the writer. Calling a private validator directly can also pass
when the loader never calls it.

**Derived layout and encoded scales.** Use two legal layouts with the same
payload length and different decoded outputs. For [variable-rate FTQ](../../../tests/test_ftq.py),
swap row rates `[24, 40]` and `[40, 24]`. Prove the outputs differ on a
separate control so the destination stays [unlocked](../../../contracts/kernel/forward-dtype.md).
Load with copy and `assign=True` on fresh targets. Compare the first
identity-input forward and decoded weights with the source before re-saving.
A fresh constructor can repair stale row offsets and hide the failure.

For an INT32 buffer carrying FP32 scale bits, write a NaN or negative
value through `scales.view(torch.float32)` while preserving shape and
storage dtype. Exercise direct state loading and the [FTQ model loader](../../../tests/models/test_ftq_real_model.py)
with single-file and indexed shards. Require the scale diagnostic and
keep zero and positive controls. For a rejected direct load, compare all
buffers with pre-load clones and retry a valid state on that target.

**Finite fields can overflow together.** Keep shapes, dtypes and individual
fields legal. Change only the selected codes at a fixed extreme scale.
For [MACaQ](../../../tests/test_qlinear_decode_finite_validation_10630.py),
E8M0 byte `254` represents `2**127`. Packed byte `0x77` selects magnitude
six twice, which overflows FP32 after scaling. Require a decode error at
load or `post_init()`. With `0x00` and the same scale, require a successful
load and exact zero decode. A check of fields alone accepts both, while a
worst-case bound alone can reject both.

Test the [order of operations](../gptqmodel-torch-oracle-numerics/SKILL.md#loaded-weight-range)
and the values the loader installs. For FTQ, start with a valid built-in
table and corrupt only its incoming copy. Separately load FP32 bias
`65536` into a fresh FP16 destination per mode. Require a bias error on
copy and the exact FP32 value with `assign=True` where supported.

**Packed index fields.** When a codec decodes integer words into table indices,
validate every field against its table size at the public decoder entry before
table gathers or kernel launches, and mirror the same checks in the loader's
state validation. Reject reserved, sign-extended and high-bit values; include a
valid neighbor so the guard does not reject legal words. Test the dispatch path
so an invalid word fails before a kernel runs. Keep the validation traceable at
the kernel's declared compile level: a Python branch on a device value breaks
fullgraph tracing, so cover valid fullgraph execution and malformed-word
rejection together. Match the codec's diagnostic so a generic compiler
assertion or a decoder failure cannot satisfy the regression.

For a zero scale, check the format's encoded zero (the midpoint for biased
unsigned codes). Pack an all-zero group and a distinguishable active neighbor,
then check their stored codes and decoded values at their logical coordinates.
Repeat with one nonzero weight in the zero-scale group and verify rejection.
A fixture that clears every scale at once cannot detect a swapped group or
channel. For per-output factors, also try a singleton where one value per
output is required. Broadcasting can hide a malformed shape.

Corrupt one packed tensor's storage dtype independently of its shape: store an
`int32` `qweight`/`qzeros` as `int16`, and a floating slot as an integer. The
load must name the tensor, its file, and the stored and expected dtypes.
Packed words and index buffers have no lossless cross-dtype cast, so accepting
one and reinterpreting it silently changes the decoded weights. Keep a
floating-slot control (`fp16` checkpoint into a requested `bf16` model) that
still loads, because that cast is the documented load policy.

Account for temporary storage during load validation. A small fixture can pass
while every layer expands its packed weights. If codes are needed only for
zero scales, verify the all-positive case skips unpacking, then put a zero in
one group and record the largest slice decoded. Increasing the number of
untouched groups should leave that slice bounded.

For factored scales, vary one factor across the rounding boundary of the
stored ratio while holding the group weights and raw scale fixed. In grouped
QQQ, a raw scale of `2^-20` divided by channel scale 16 stores exactly
`2^-24` in FP16. Changing only the channel scale to 32 puts the ratio at
the halfway point, which rounds to zero. Use a group with a nonzero code
relative to its midpoint. Assert the stored ratio on the accepted pack and
the pack-time error on the other. A finiteness check passes for both ratios.
See the [grouped QQQ storage tests](../../../tests/test_qqq_group_scale_storage_6825.py).

### Stateful execution

- Activation checkpointing must recompute each layer with the state it saw on
  the original forward. Use a reader whose shared KV or index selection differs
  from a later layer's state. Compare the reader's projection gradients and the
  KV owner's gradients with a forward and backward without checkpointing.
- For recurrent prefill, include a one-token chunk with a masked row and an
  unmasked row. Compare valid logits after cache continuation with an
  unchunked forward. A one-token prefill chunk can still contain padding.
- A state-dict copy can bypass fitting and leave derived state stale.
  [Load into a quantizer with a different grid](../gptqmodel-quantization-quality/SKILL.md#quantizer-state-transfer)
  and check the first quantized output before any refit.
- For [resumed Hessian capture](../gptqmodel-quantization-quality/SKILL.md#resuming-hessian-capture),
  append new rows after materialization and after adoption. Check both the
  combined statistic and the earlier snapshot. Fail a later merge after
  the first partial has been released and test reuse of the same task.
- Inject failure after the first state change. Compare a supported retry
  on the same owner with a fresh run. If a write may have left uncounted
  rows in a live sum, verify that reuse fails. For overlapping work, vary
  completion order and distinguish result readiness from storage lifetime.
  [Failure, retry, concurrency and caches](references/failure-and-concurrency.md)
- For [KV cache rollback](references/failure-and-concurrency.md#kv-cache-rollback),
  exercise both runtime and caller-supplied framework caches where supported.
- When replacing cache slice assignments with indexed writes, check whether
  the write still accepts stored state produced under autocast. Keep the
  public input dtype fixed and change the autocast scope between prefill and
  decode. Compare the next output and cached state with the original path.
- For cache-wide operations such as `crop`, `reset` and `reorder_cache`,
  include an untouched layer after construction and after `reset()`. An
  override can dereference `keys` or `values` that stay `None` until the first
  `update`, even when the base layer returns early. Assert the untouched
  layer's length and storage stay empty, and keep an initialized control that
  still mutates the cached state.
- For hybrid attention, exercise static-cache `generate()` across prefill and
  decode. Generation can supply a dictionary of prebuilt masks keyed by layer
  type. Compare scores with dynamic-cache generation on a left-padded prompt
  longer than the sliding window.
- For multimodal RoPE, compare `generate(output_logits=True)` step by step
  with a direct forward on unequal image grids. Compare both cache and
  full-prefix paths. Text-only positions injected during generation can
  overwrite the image axes without changing the winning tokens.
- For changed configuration, test [inherited options](references/configuration-and-replay.md#inherited-quantizer-options)
  globally and per layer. Give the override and default different observable
  effects and follow resolution into dispatch. For calibration replay, preserve
  the original rows, mask, routing and RNG state in an independent control.
  [Configuration, placement and replay](references/configuration-and-replay.md)
- For a fast-path dispatch cache, toggle each state input in its signature and
  assert the selected path changes. Include `torch.is_grad_enabled()` and the
  `requires_grad` flag of every differentiable operand: warm the cache under
  `torch.no_grad()`, run a grad-enabled forward, and check that the output
  requires grad and every expected `.grad` is populated and matches the dense
  path.
- For a fused kernel that latches an inference layout, warm it under
  `torch.no_grad()` or `torch.inference_mode()`, then run a grad-enabled
  forward with `scales` (and any bias folded into the fused op) requiring grad.
  Assert the differentiable path runs and each operand gradient matches the
  dense reference, in both eager and compiled forwards.
- For [calibration masks](references/configuration-and-replay.md#calibration-mask-meaning-and-shape),
  test the same values at dataset ingestion and decoder replay. Check
  which keys each query can attend to separately from token retention.
- For [ByteLevel tokenizers](../gptqmodel-tokenizer-normalization/SKILL.md#added-literals-and-byte-runs),
  decode before and after extending the vocabulary on the same instance.

#### KV cache retention and calibration

- Prefill beyond sliding windows 1 and 2, then decode twice. Compare each
  decode's K/V with the previous `window - 1` tokens plus the new token and
  check the mask length and offset. For window 1, require zero retained
  tokens and bytes between ordinary updates. A `-0:` slice keeps everything
  and a `:0` view can still pin the allocation. With
  past recording enabled, check retention after [crop and rollback](../../../tests/test_runtime_cache.py).
- For [dense accounting](../../../tests/test_kv_cache_calibration_storage.py),
  share a short tail of one large allocation across layers. Count logical
  bytes per view and backing bytes once at the first owner. Use compact,
  independent tensors as the equality control. For [packed caches](../../../tests/test_kv_cache_calibration_10403.py),
  interleave dummy and populated layers. Check zeroes at the original
  dummy indices and reconcile the per-layer sum with `cache.storage_bytes()`.
- Run [two calibration lengths](../../../tests/test_kv_cache_calibration_cache_lifetime_10405.py).
  Keep only weak references in the probe. Inside the second forward,
  require the previous cache to be gone and the current one to be live.
  Checking after the loop misses a result reference held across rows.

### Measurement windows, batching and logit capture

- For PPL, label token positions and enumerate the original next-token pairs.
  Count each scored target exactly once across overlapping windows, adjacent
  windows and the short tail. Use a position-local model with unequal losses
  to compare the public PPL against the unsliced-row calculation. Real models
  can change their predictions when their available context changes.
- Check padding twice. Pass left- and right-padded mapping rows through
  `build_token_rows` and compare window IDs and scored counts with the
  unpadded row. Keep a real token equal to the pad ID. Separately give
  `mean_negative_log_likelihood` the padded tensors directly. With mask
  `[0, 1, 1, 0]` only position 1 predicts position 2 (zero-based). Compare
  both loss sum and count with that isolated pair. Trimming at ingestion
  can hide a scorer that checks only the target mask.
  [Window tests](../../../tests/test_measure_windows.py) · [Metric tests](../../../tests/test_measure_metrics.py)
- For top-k overlap, roll ascending logits over 64 vocabulary entries by
  one place. At `k=1, 4, 32` the expected overlap is `(k-1)/k`. Record the
  shapes of temporary comparison tensors. A full vocabulary mask wastes
  memory at top-1, while a pairwise comparison at `k=32` uses 1,024 booleans
  per position. Check that the largest comparison uses at most
  `min(k², 64)` booleans per position. Include mask creation in the check
  since an in-place scatter can report zero allocated bytes.
- For sampled metrics, hold the input rows and sampling cap fixed. Put the
  only changed prediction in a short row beside longer rows, then vary batch
  size to include a partial final batch. Check the sampled position count
  and calculate each metric over the concatenated sample. For normalized
  RMSE, accumulate reference energy across the same elements before dividing.
- Exercise capture through `BaseQModel.measure`. Swap two FP32 logits that
  round to the same FP16 value and assert the top-1 flip and nonzero error.
  On a separate BF16 model, compare a finite logit above 65504 with itself
  and require exact zero divergence. These probes distinguish rounding away
  a real change from introducing one during capture.

### Empty linear batches

An empty output can have the right shape while decoding the entire weight
or dropping a gradient. For positive input width `K`, call the public layer
with `(0, K)` and `(2, 0, K)`. Check leading dimensions, output width, device
and dtype. Make [dense decode](../../../tests/test_awq_torch_empty_batch_10260.py)
and native launch fail if reached. For callers of
`BaseQuantLinear.empty_linear_output`, **keep the guard active** for
`(2, 0)`, `(0, K + 1)` and `(2, 0, K + 1)`. Require the specific width
error. A later matmul can also reject the shape after decoding the weight.
Outside the guard, prove a one-row control reaches normal dispatch.
Exercise eval separately when training delegates to a different backend.

An alternate decode can bypass a patched helper. On CUDA, warm up a
zero-row forward under `no_grad()`, synchronize, reset peak stats and
subtract live allocated bytes from the next forward's synchronized peak.
Repeat with a larger prebuilt layer. Bound both the peak increase and its
growth with weight size as in the [shared linear fixtures](../../../tests/test_zero_row_linear_contract_10289.py).

Make the zero-row call the **first** eager forward on a fresh, inference-eligible
[CPU layer](../../../tests/test_cpu_torch_empty_batch_10639.py) in eval mode
under `no_grad()`. Allow packed layout preparation while forbidding dense
decode and GEMM. Snapshot named buffer dtypes after that call. On the same
instance, run one real row of the same dtype and verify fused dispatch,
the expected values and [unchanged buffer dtypes](../../../contracts/kernel/forward-dtype.md).
A warm-up can hide setup deferred past the dtype lock.

For [differentiable paths](../../../tests/test_torchlinear_empty_batch_autograd_10267.py),
start with a frozen input and enable each supported trainable operand
(scales, bias or adapter) in isolation. Repeat with a differentiable input,
which can keep the output connected even when a parameter drops out. Start
with gradients set to `None`, call `out.sum().backward()`, and require a
present, correctly shaped zero gradient for every participating leaf.
Check that frozen leaves keep `grad is None` and `no_grad()` builds no graph.

**Vary the empty axis.** Where [zero output width](../../../tests/test_zero_output_width_linear_10603.py)
is supported, pass real data of shape `(2, 3, K)` with positive `K` and
require `(2, 3, 0)`. A guard on `x.numel()` misses all six rows. Verify
width and activation dtype errors still surface on fresh instances. For a
flattened adapter, check one call with shapes `(6, K)` and `(6, 0)`. After
backward, check the input's full-sized zero gradient. Test `K = 0` with
positive output width separately under the backend's input-width policy.

**Match each dispatch path.** Make activation quantization, tiled decode and
fused launches fail if reached for a valid empty output. Use a positive-size
control to prove which path runs and which leaves receive gradients. Match
that set on the empty call. For example, [Paro](../../../tests/test_paro_empty_batch_gradients_10602.py)
keeps bias, rotation angles and channel scales connected on both paths.
Only the Torch path differentiates the packed layer's weight scales.

### Adapter application across linear paths

Trace each return to the point where the adapter runs. The tensor helper
`empty_linear_output(x, out_features)` builds the base result. The module
method `self.empty_linear_output(x)` already applies the adapter. Two calls
can produce the same empty values and zero gradients as one.

- Attach an adapter that records its `apply(x=..., out=...)` arguments.
  Require [one call per empty forward](../../../tests/test_empty_batch_adapter_once_10337.py)
  for `(0, K)` and `(2, 0, K)`. Check the shapes seen by the adapter and the
  public result separately since some paths flatten the input.
- On a rank-three input with bias, record the adapter-free result. Have the
  adapter return a new tensor with an exactly representable update such as
  `out + 1`. Choose small values so zero, one and two updates differ. Assert
  one call and compare the returned values, shape, dtype and device with the
  expected single update. A call alone misses a discarded return value.
- For metadata forwards, test a real adapter both before its weights are bound
  and with materialized projections. Check that the metadata call leaves the
  projection objects and dtype lock intact, then verify a same-dtype real
  forward still produces the expected update.
- Exercise each affected dispatch branch. For [SINQ](../../../tests/test_sinq_tiled_adapter_10364.py),
  change uniform 1D to NF4 or 2D scales to reach tiled decode. Force
  multiple tiles and a short tail as in
  [`test_sinq_tiled_forward_decodes_bounded_columns`](../../../tests/test_sinq.py).
  Verify one update on the complete output across all columns.

### Quantized embedding lookups

**Token bounds.** For vocabulary size `V`, mix valid IDs with one invalid
ID at a time. Require rejection of `-1`, `V` and an int64 ID such as
`2**32 + 1` that becomes a valid row after narrowing. For each decoder,
first confirm dispatch with a valid query containing `0` and `V - 1`.
Keep the query shape fixed when replacing an ID. Distinguish an empty
query from nonempty IDs into a zero-width table. The latter still requires
bounds checks even when there is no column to gather.

For [device assertions](../../../tests/test_quantized_embeddings.py), run
each invalid case in a fresh subprocess. Synchronize a valid control and
emit a readiness marker before the bad lookup. Synchronize again and check
for the expected device error so a setup crash cannot pass. Separately
verify that valid eager lookups avoid host synchronization after warmup.
Exercise compiled validation where supported.

**Decode cost.** On accelerators, vary vocabulary size at fixed query length.
For an eligible table, check [row decode](../../../tests/test_embedding_gpu_row_decode_10248.py)
at `V // 12` tokens and whole-table decode one token beyond. For tables
below the 64 MiB threshold, look up one token and
compare [split-plane and single-plane GPTQ_P](../../../tests/test_planar_embedding_row_decode_10291.py)
at identical dimensions. Only split planes bypass the size floor. Use meta
tensors for policy checks. On device, compare requested rows with an
independent reference, guard against full dequantization on the row path
and measure incremental peak allocation after warmup. A correct result can
hide a temporary vocabulary-sized unpack.

### Native kernel input bounds

When fixing a native entry-point validator, derive each accepted alignment from
the loads and stores in every kernel it dispatches. Record the tile width, the
last lane accessed, and the predicate or documented padding that covers it.
Use the kernel's access width to choose test inputs. Copying the validator's
divisor into a source assertion can preserve the same alignment error in both.

Check pipeline startup separately from the steady-state loop. For each split
and kernel variant, compare the number of tiles it owns with the number of
stages it preloads. Trace the predicates for activations, packed weights and
metadata separately. Even a tile-aligned partition can contain fewer tiles
than the pipeline preloads.

Choose regressions from those two independent bounds. Check that the public
entry point rejects an unsupported partial tile before launch, and that a
supported short partition produces the expected result. For CUDA memory bounds,
run the supported case under Compute Sanitizer memcheck on the target hardware.
A read from an unused stage can leave the numerical result unchanged. If the
device is unavailable, record the static reasoning and identify the pending
native test separately.

When a Python decoder accepts negative axes and forwards them to a native op
that accepts only non-negative axes, normalize against the logical output rank
before dispatch. Test each negative axis against its positive equivalent with
non-uniform scales so the axis changes the result, and keep an out-of-range
control that still fails. Scalar or full-shape scales that ignore the axis do
not exercise normalization.

#### Audit the whole entry point, not only the validator

When you change a native entry point, take responsibility for the whole function.
Check every launch it can reach:

- **Stream:** every launch passes `at::cuda::getCurrentCUDAStream()`. A bare
  `<<<grid, block, smem>>>` uses the legacy default stream. It is unordered
  with the producer of its input and breaks CUDA graph capture. Check each
  sibling path too: prefill, decode, split-K and fallbacks.
- **Device and errors:** a device guard runs before any allocation, and a
  launch check runs after the last launch.
- **Degenerate shapes:** zero rows, zero batch and zero tokens. A new validator
  or launch check turns a zero-grid launch into an error. Return an empty
  output of the correct shape and dtype without launching.
- **Cooperative retry:** finish the block-wide decision before a warp can
  overwrite shared state that other warps read to make that decision. Check
  that all threads reach the same barriers and run racecheck on an input that
  actually triggers the retry.

Check the module's `SUPPORTS_*` declarations against the validator in the same
change. Every shape they advertise must pass the validator on every dispatched
path. Every capability they claim, such as graph capture, must hold for every
launch. Kernel selection reads these flags, so a mismatch picks a kernel that
then rejects the layer. Add a test that builds a shape from the declarations and
checks that the validator accepts it.

On target hardware, call the public op with an empty input and with a rejected
misaligned shape. Compare a decode call replayed from a `torch.cuda.graph`
capture with an eager call. A source-text assertion shows only that the code is
present, not that it works.

### Non-finite and overflow guards

Put the guard on the value that is packed or persisted, not only on the source.
Trace every transform between the source and the packer: scale divides,
rotations, block sums, accumulations and casts. A finite value near the dtype
maximum can overflow in any of them. Pair the non-finite source regression with
a finite source that overflows after the transform, and require the same
quantize-time error. A comment that claims an invariant ("never", "always")
needs a guard on the final value; otherwise correct the comment.

For a [scale search](../gptqmodel-quantization-quality/SKILL.md#scale-candidates-and-checkpoint-storage),
separate an invalid fold from a finite fit that fails only at the storage
cast. Check which candidate wins and pack it. A packer rejection alone
leaves the search free to discard a valid alternative.

If a caller and a callee both run the same check, keep both only when the
caller must fail earlier, for example to avoid a misleading error. Record that
reason in a comment.

### Arithmetic and tensor geometry

Use the [numerical oracle](../gptqmodel-torch-oracle-numerics/SKILL.md)
for discrete codes, cast order, fusion, bias and acceptance limits. For
calibration objectives and candidate ranking, use the
[quantization quality skill](../gptqmodel-quantization-quality/SKILL.md).

- For bitwise parity between native solvers, verify pivot order, explicit
  fused operations under each entry point's build flags, and the diagonal
  epilogue. Use a cancellation residual and a finite quotient whose
  precomputed reciprocal overflows or becomes subnormal. Call the native
  entry points directly so a library fallback cannot satisfy the test.
- Follow source → fit → stored fields → decoded output. Test the last
  representable value, its first unrepresentable neighbor, and exact zero.
  Put opposite finite extrema in one group to expose span overflow. For tiny
  signals, measure relative error so a collapsed tile cannot pass.
- Isolate where a finite result can be lost. Exercise [decode and reduction
  overflow](../gptqmodel-torch-oracle-numerics/SKILL.md#kernel-scale-operands)
  separately. For [wide bias](../gptqmodel-torch-oracle-numerics/references/kernel-bias.md#reduction-and-dispatch),
  put the low bits in the bias and then in the dot product.
- For refits, choose a candidate that improves the wide objective but fails
  after storage rounding. Split a group across processing blocks to expose
  stale updates. Compare packed codes and replay with an independent serial
  solve. For a trellis, compare traceback from the final transition.
- Corrupt a single packed field in the second block and verify the adjacent
  block independently. For nearest-code searches, reverse an exact match and
  a one-ULP neighbor. Exercise ties separately.
- Vary stride, tile boundary and partition count at the public wrapper. Check
  actual dispatch, retained storage, output shape and dtype. For folding or
  fusion, compare with the unfused reference before and after storage rounding
  and verify rollback on rejection.
- For routed experts stored in weight banks, repeat a fixed routing pattern
  at different token counts. Check growth in temporary allocations against
  the routed activation shapes, routing indices, and backend workspace.
  Advanced indexing into the weight bank can allocate a full projection per
  routing slot. Use peak live allocated bytes for a peak-workspace claim.
- For [float64 work on MPS](../gptqmodel-device-families/SKILL.md#float64-work-on-mps),
  exercise the recheck or indexed product after the CPU calculation. A CPU-only
  comparison hides operands left on different devices.
- Vary [ambient autocast](../gptqmodel-quantization-quality/SKILL.md#ambient-autocast-during-capture-and-solve)
  independently during first capture, later accumulation and solve. Check
  moment values and selected codes. FP32 storage can hide a rounded product.
- For [per-device reductions](../gptqmodel-quantization-quality/SKILL.md#per-device-calibration-reductions),
  permute arrival with fixed partials. Prove an unordered sum loses a
  residual and check each statistic where the solver consumes it.
- For [row-normalized codebooks](../gptqmodel-quantization-quality/SKILL.md#row-normalized-codebook-fitting),
  use a ranking reversal to test assignment and a single cluster with
  unequal member scales to isolate the centroid update.

#### Router precision

Fixed expert IDs bypass selection. For [Gemma 4 routing](../../../tests/test_gemma4_router_precision.py),
choose two BF16 logits near 0 and 0.001 with one winner. Verify independently
that FP32 softmax preserves the gap and casting its probabilities to BF16
collapses it. Check the probability gap, selected ID and normalized weight
through the real router. A tie can pick the right ID by chance. Swap the
logits and require the winner to switch. Follow the model's selection rules
for actual ties. For the expert-parallel combine, reverse two expert slots
with opposite outputs and unequal FP32 weights. Check the residual after
restoring slot order and the returned expert dtype.

#### Effective weight in model coordinates

A correct forward can bypass `effective_weight()` entirely. Call it on each
concrete packed class used for dense reconstruction. Choose unequal input
and output widths and check the documented axes before comparing values.
[TWLA](../../../tests/test_twla.py) returns `[out, in]` and
[SINQ](../../../tests/test_sinq.py) returns `[in, out]`. Check the next
consumer's projection or weight error against the same independent matrix.

Pair a nonidentity rotation or nonuniform column scale with an identity
control. Build the [model-frame oracle](../gptqmodel-torch-oracle-numerics/SKILL.md#effective-weight)
from stored values. Prove omitting the transform changes the expected
result. With activation quantization and adapters disabled, compare the
bias-free forward on the original input with the dense projection.
When [activation precision](../../../tests/test_effective_weight_10629.py)
is configurable, vary it on fresh modules with identical weight payloads
and require the same effective weight.

#### AWQ affine rounding

Use two INT4 groups to separate rounding order from quotient precision.
Pad with zeros to a supported group size. Derive the scale from the extrema
in wide arithmetic, round it to storage, then divide by that stored value.

- **True ties.** With extrema `[-7, 8]`, scale 1 and zero point 7, both
  `-0.5` and `0.5` encode as 7. Rounding after adding the odd zero point
  gives 6 and 8. Include the next representable input outward on each side.
- **False tie.** With FP32 extrema `[0, 17.934118270874023]`, the stored
  scale is `1.1956079006195068`. For `5.38023567199707`, assert that FP32
  division gives 4.5 while widening both operands first gives a value above
  4.5. Expect code 5. Mirror the sign and include both adjacent FP32 inputs.

Compare exact scales, packed zeros and weight words with an independent
oracle for each affected standalone and module packer. Agreement between
two paths sharing a rounding helper can hide the same error. For range
repair, check the endpoint after decode in the storage dtype. A wide product
just above the dtype maximum can still round to a finite endpoint.
See the [affine grid](../../../tests/test_awq_affine_range.py) and
[endpoint](../../../tests/test_standalone_awq_codec.py) fixtures.

#### Asymmetric GPTQ scale storage

Pair two INT4 grids with zero point 0 that round to the same FP16 scale, 4368.
The fitted FP32 scale determines code recovery. The stored scale determines
the value those codes decode to.

| Supplied FP32 scale | Largest admissible code for FP16 replay | Expected stored scale |
| --- | --- | --- |
| `65504 / 15` rounded to FP32 | 15 | 4364, since `15 * 4368` overflows FP16 |
| `4366.93359375` | 14 | 4368, since the fitter already excluded code 15 |

Through each affected packer, assert the exact stored scale and unpacked codes,
then decode a selected row. Include an input near a code threshold: 6549 on
the supplied first grid selects code 1, while using 4364 to recover it selects
code 2. Mirror the sign with zero point 15. For bounded grids, also exercise
an interior code whose product overflows after the scale cast. Derive the
expected codes independently of the production bound helper. See the
[asymmetric scale storage fixtures](../../../tests/test_gptq_asym_scale_storage_overflow.py).

#### When batch size changes where a weight rounds

Keep the packed module and activation dtype fixed. Repeat one input row across
the batch sizes that select GEMV, GEMM or a fallback. Compare every output row
with the same independent wide dot product, rounded to the promised output
dtype. On the target device, observe which implementation ran. Include an
ordinary scale that still takes the fast path so that forcing every call
through the fallback fails the test.

Choose scales from the operand each path narrows. In uniform SINQ, an affine
weight of `2**-24` times a column scale of `0.5` folds to `2**-25`, which
rounds to zero in FP16. With 2048 such terms and an activation of 512, the
expected output is exactly `1/32`. Moving the scale one FP32 step above 0.5
makes premature narrowing round *up* to the smallest FP16 subnormal. Both
wrong answers are finite. Check exact values for this fixture and exercise
the separate lower bound used by the dispatcher.
See the [SINQ CPU fixtures](../../../tests/test_sinq.py) and
[device batch comparison](../../../tests/test_sinq_gpu.py).

At the upper end, pair the target dtype's overflow midpoint with the preceding
value in the source dtype. Multiply by a small activation so both correct
outputs fit, and include a zero row to expose `0 * inf`. A conservative
payload bound can send both boundary cases to the wide path. Use a separate
in-range payload for the fast-path control, as in the
[BF16 block-decode tests](../../../tests/test_fp8_block_bf16_range.py).

#### Mixed scale and activation precision

When a packed decoder's stored scale dtype can differ from the activation
dtype, test every supported scale/activation pair and require the standalone
and integrated paths to choose the same decode dtype. Include a scale value
that round-trips through the activation dtype exactly and its nearest inexact
neighbor; a range-only check accepts the lossy neighbor. When the activation is
wider than the scales, require decoding at the activation precision. Compare
both paths with an independent wide oracle and keep a separate range-overflow
case for the FP32/FP64 fallback.

Call the full forward on each runtime with a low bit that would disappear if
the input were rounded before decode dtype selection. Use a fresh module per
activation dtype as required by the [forward dtype contract](../../../contracts/kernel/forward-dtype.md).

## Make coverage executable and report it honestly

The PR's validation table must name: invariant/trigger, test node, red evidence,
green command/result, and hardware/dependency skips. State which sibling paths
remain unverified. Mocks, CPU runs, and skipped GPU tests must never be reported
as native qualification. Documentation-only updates need link/frontmatter and
evidence checks, not claims that these new runtime requirements already pass.

## Separate test gaps from structural contract failures

Escalate beyond another isolated test when fixes repeatedly transfer ownership
between consumers, duplicate representation conversion or retry preparation,
or depend on undocumented ordering of mutation, publication, and cleanup.
A missing stride case or boundary fixture alone does not justify a redesign.

Describe the violated invariant, current owner(s), and recurrence evidence.
Propose one explicit ownership/transition contract, a bounded migration using
existing extension points, and conformance tests for every affected consumer.
Distinguish already-landed fixes from proposed architecture and unverified bug
reports. Preserve storage, compatibility, memory, and concurrency constraints;
do not substitute a broad rewrite or dense weight cache for a precise contract.

When the user requests an issue for structural findings, publish the proposal
with evidence links and acceptance criteria, and append `@Qubitium`. Otherwise
report the recommendation for approval rather than opening an unsolicited issue.
