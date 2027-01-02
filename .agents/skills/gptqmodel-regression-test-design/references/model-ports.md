<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Released keys, config, forward lookup, dense exports and native port fixtures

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
names alone stops before the copy. The [lazy mapping fixtures](../../../../tests/test_lazy_turtle_conversion_mapping.py)
provide small shells and local shard helpers.

**Published module names.** Name the source, runtime and export paths
independently. A local reload can accept aliases that an external reader
rejects. For an [LFM3 GPTQ export](../../../../tests/test_lfm3_local_port.py),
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
- For [header inspection](../../../../tests/test_standalone_checkpoint_inspection.py),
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
source before comparing outputs. See the [Ovis2.5 reference export](../../../../tests/test_ovis2_5_local_port.py)
and [Kimi vision import](../../../../tests/test_kimi_k25_local_port.py).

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
child modules. See the [Mixtral split control](../../../../tests/test_standalone_mixtral.py)
and [lazy checkpoint helpers](../../../../tests/test_lazy_turtle_conversion_mapping.py).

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
and assert that ingestion rejects the conflict. See the [vision tower](../../../../gptqmodel_torch/gemma4_composite.py)
and [patch projection](../../../../gptqmodel_torch/gemma4_media.py).

#### Nested checkpoint assets

An outer load can succeed while a second reader silently selects a different
file. Put valid, distinct assets at the root and in a selected subfolder.
Call the public `load(src=..., auth=...)` with a synthetic marker, a specific
revision and `local_files_only=True`. Exercise the child directly and through
its parent with the child omitted. Supplying a ready tokenizer can bypass
the entire lookup.

- Wrap the package's file resolver and delegate to the real local read.
  Check the requested file, effective revision, folder, offline flag and
  marker on each relevant read. Native loaders take `auth`, Hub readers take
  `token`. For a materialized path, check the selected folder occurs once.
  Assert [token IDs](../../gptqmodel-tokenizer-normalization/SKILL.md#tokenizer-provider-selection),
  media values or the [speaker map](../../../../tests/test_qwen2_5_omni_lm_head.py).
  For post-load hooks, check both the bare model and `output_loading_info=True`
  and verify the caller still receives the loading report.
- Force a supported fallback by omitting only the preferred file. Check the
  fallback and the next sibling retain the selection. For [generation settings](../../../../tests/test_model_io.py),
  distinguish the selected config's EOS ID from the root's and the model
  default. Check which ports keep the default when the preferred file is absent.
- Reject boolean and blank credentials before lookup. Repeat with omitted
  auth to catch state carried across calls. Check the marker is absent from
  [serialized components](../../../../tests/test_runtime_processing.py) and
  [unused options](../../../../tests/test_runtime_configuration.py), and that
  an unrelated unused option survives where supported.

#### Registered modules and forward lookup

**Embedding replacement.** A wrapper setter can register a second table
that its getter finds first while the decoder still reads the original.
Start with the [tiny MiniCPM-O 2.6 model](../../../../tests/test_minicpm_o_local_port.py).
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
fixture. For [BioGPT's execution plan](../../../../tests/test_execution_plan_lm_head_name_10206.py),
expect exactly one head step with `(kind, name) == ("lm_head", "output_projection")`
when enabled. Keep the default Llama control. For [A-SINQ](../../../../tests/test_sinq.py),
toggle head quantization on fresh untied models and check that only the
head enters or leaves the target set. Check the resulting module types too.

For a property alias, assigning to `lm_head` can register a second module
while forward still reads the old one. After [replacement](../../../../tests/test_tt_blockfloat_tied_head_10194.py),
check the getter and registered slot by identity, reject a shadow registration,
and verify a token forward calls the replacement. For tied TT block-float
export, check that the duplicate head weight key is absent, the embedding
codes are present and fixed-token logits match after reload.
An untied dense control must retain its own weight.

**Inherited properties and defaults.** A class attribute can hide a
registered child, and a property can call itself when its owner is `self`.
For a shared decoder change, construct both a [headless Qwen2-VL](../../../../tests/test_standalone_model_config.py)
and a nested Qwen2 on CPU. Compare `embed(ids)` with the indexed rows of
`state_dict()["token_embedding.weight"]` on the headless model and
`state_dict()["model.token_embedding.weight"]` on the nested model.
For an optional child, compare the live attribute by
identity with its entry in `dict(model.named_modules())` when enabled.
Check the disabled branch separately as in the [Granite hybrid fixture](../../../../tests/test_standalone_granitemoehybrid.py).

#### Attention backend selection

An explicit eager fixture hides an inherited SDPA default. Remove the override
from the root and child configs. Check each live component against its family
reference. For example, [Donut](../../../../tests/module_tree/test_donut_local_port.py)
defaults to SDPA at the root and eager in the vision encoder. Request SDPA
explicitly on the eager-only component and require its rejection. Keep an
SDPA-capable sibling using the shared layer as a positive control.

Where switching is supported, reapply the mixed settings through
`set_attn_implementation`, then switch one child and back. Check both the
reported mapping and the next forward. Profile the encoder and decoder
separately with attention reporting off. Count SDPA calls and compare each
output with a fresh reference for that backend. A root setting can overwrite
a shared config or miss a copied one. Trace [layer-local settings](../../../../tests/module_tree/test_sam_port.py)
through self- and cross-attention too. After a rejected switch, repeat the
checks to catch a partially applied update.

#### Shared layer arithmetic

Build the layer through each affected family with the same weights as its
pinned reference. Include a sibling that needs the opposite rounding order.
Use fresh [fixed-dtype instances](../../../../contracts/kernel/forward-dtype.md)
for FP16 and BF16. Check that moving the operation actually changes the
observable result beyond the test tolerance.

- **Attention scaling.** Use head width 8, multiple visible keys, distinct
  values and unsaturated scores. With dropout off and scale `s = 8**-0.5`,
  compare `(q * s) @ k.mT` and `(q @ k.mT) * s` at the reference precision.
  Check that the difference survives softmax and multiplication by V. A power-of-two
  scale can hide the difference. For prescaled queries the backend scale
  must be explicitly 1. Check eager probabilities and projected output,
  then compare supported SDPA output with its own reference. Exercise
  self- and cross-attention separately where present. See [OPT and BioGPT](../../../../tests/test_biogpt_local_port.py)
  and the [shared decoders](../../../../tests/test_seq_decoders_local_port.py).
- **Dropout.** Enable attention dropout alone, then residual or projection
  dropout alone where supported. Compare training outputs with RNG reset
  before each matching reference and local call on the same backend. Verify
  eval output against a zero-dropout control. For returned post-dropout
  probabilities, count dropped entries only among visible keys with positive
  eval probability. Vary unrelated flags such as [ALiBi](../../../../tests/test_rw_local_port.py).
  Prove which backend ran with attention reporting off, since requesting
  weights can force eager execution. Include [standalone callers](../../../../tests/test_standalone_classic_gpt.py)
  when they dispatch separately.
- **Normalization.** Use nonuniform, non-unit gains and an active gate
  where applicable. Compare rounding the normalized values before gain
  with rounding the product. Follow the family's [gain order](../../../../tests/test_rmsnorm_gain_precision.py).
  Also exercise the [whole mixer](../../../../tests/test_mamba_mixer_norm_precision.py)
  when a scan supplies FP32 values. Check the norm input and the values
  entering the output projection against the reference. A correct norm
  called on an already narrowed scan loses precision.

#### Encoder and cross-attention visibility

A decoder hint can reach both source self-attention and cross-attention.
For bidirectional sources, pass `is_causal=True` through the public wrapper
with an **unpadded** source longer than a multi-token decoder prompt.
Verify SDPA actually sees multiple queries and no explicit source mask.
A one-token step or an explicit mask can suppress the faulty causal branch.

- Compare encoder states and **every** prompt logit with a dropout-free
  eager reference using full source visibility and causal target attention.
  Repeat with fixed precomputed encoder states to isolate cross-attention.
  Compare a cached continuation with full recomputation and check that the
  cross-attention cache still spans the source. See [Whisper](../../../../tests/test_native_aligned_logits.py)
  and [LED](../../../../tests/module_tree/test_led_local_port.py).
- Make a late valid source value affect an early query. In separate controls,
  changing a future decoder token or a masked source value must leave earlier
  valid logits unchanged. Compare each padded row to its trimmed run, as in
  the [Florence-2 and BART tests](../../../../tests/module_tree/test_florence2_port.py).

#### Projected media across prompt rows

A flattened scatter can consume exactly the right number of features while
putting part of one clip in another prompt. Derive each indivisible group's
length from the fixture after projection. Count valid frames for
[padded audio](../../../../tests/test_omniasr_local_port.py). For
[images with crops](../../../../tests/test_step5_cleanroom.py), include
the overview and every crop in one group. Check each modality separately.

Use two distinguishable groups of lengths `[3, 5]`. Start with matching
placeholder counts, then move one placeholder across rows to get `[4, 4]`.
Assert the total still matches and the port rejects the split before the
decoder runs. Where grouping is supported, accept `[0, 8]` to catch a guard
that requires one group per row. Compare the inserted embeddings on valid
rows with separately projected groups in source order. Exercise explicit
positions and generation prefill when they have their own insertion paths.

#### Generation and labeled logits

Start with all logits in eval mode and hold the decoder inputs fixed.
For [aligned seq2seq targets](../../../../tests/module_tree/test_speech_to_text_local_port.py),
request `logits_to_keep=1` first without labels, then with a full label row.
Check that generation projects only the final position and matches the last
full logit row. With labels, require all positions and compare loss with
FP64 cross entropy on the full reference logits. Include an ignored target
and finite FP16 logits whose summed loss exceeds FP16 range while the mean
fits. Check the projection input length and returned logits dtype separately.

For heads that score selected positions, use different columns per example
and a Boolean mask with unequal counts. Index the full logits by hand and
pair each row with its expected target. Follow the head's shift convention
exactly once. Exercise explicit pre-shifted targets where supported. See
[BART](../../../../tests/test_native_aligned_logits.py) and
[BLIP](../../../../tests/module_tree/test_blip_caption_port.py).

#### Causal loss options

Exercise each public causal head, including wrappers that call the same
decoder. A default loss can pass when a wrapper drops every option. Hold
inputs fixed in eval mode, verify logits vary by class and vary one loss
option at a time with labels present.

- Start with the ordinary next-token shift. Supply `shift_labels` that
  disagree with it and prove the two reference losses differ. Include a
  valid final target and change `ignore_index` with a matching sentinel.
- Choose `num_items_in_batch` different from the local valid count. Compare
  with FP32 summed cross entropy on the scored rows divided by the supplied
  global count.
  Sum two unequal microbatch losses using the same global count and compare
  with one combined run. See the [causal head matrix](../../../../tests/test_port_causal_loss_options.py).
- Repeat with `logits_to_keep` where supported. Derive rows from a full
  forward. [Molmo2](../../../../tests/module_tree/test_molmo2_port.py) scores
  selected rows with aligned targets. [Step5](../../../../gptqmodel/models/ports/step5/modeling_step5.py)
  scores all rows before slicing the returned logits. Check both the loss
  and the returned positions against the family's policy.

#### Dense export to a stock model

A stock loader can initialize a missing weight and still return finite
logits. Export a tiny packed checkpoint through `dequantize_model`. Load the
**same export** twice through Transformers `from_pretrained` with different
initialization seeds. For a complete fixture, request `output_loading_info=True`
and assert empty `missing_keys` and `unexpected_keys`. Compare fixed-token
logits in evaluation mode. Seed agreement alone misses a deterministic
layout error. Compare the saved and reloaded tensors with independently
arranged decoded values, as in the [VPTQ fixtures](../../../../tests/test_vptq_dense_export.py).

- A packed token table can inherit from a linear. Pair it with a real
  projection. After [in-memory conversion](../../../../tests/test_dequantize_model_embedding_10880.py),
  look up repeated integer IDs including the last valid token and compare
  with hand-decoded rows. Check the neighbor's linear projection too.
  On disk, verify logical `[vocab, hidden]` after trimming packing padding.
  Use a custom key and a non-symmetric square table for [resume](../../../../tests/test_model_dequant_dense.py).
  Change only `meta.embedding_modules` from `[]` to a list containing that prefix.
  Require the saved values to change orientation and match a fresh export.
  Separately omit the field on a legacy token name to exercise inference.
- For Conv1D, use a non-symmetric square weight so a missed or repeated
  transpose preserves shape. Check the published matrix for both a linear
  decoder and a sidecar that already specifies its orientation.
- For a fused target, give gate, up and each expert distinct values. Verify
  in the source index that fragments span shards. Check the receiving key,
  gate/up order and expert order, and reject leftover split keys. Repeat with
  `resume=True`. Drop a required fragment and require an error before the
  exporter publishes a complete index. See the [sharded export tests](../../../../tests/test_model_dequant_dense.py).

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
Put a large integer sentinel in any counter under the same FP32 declaration
and assert its original dtype and exact value through the eager load and
packed reload.
See the [Falcon-H1 load](../../../../tests/test_awq_falcon_h1_parallel_branch_4741.py)
and [router buffer round trip](../../../../tests/test_offload_fp32_router_bias_5203.py).

**Checkpoint-aware initialization.** Give each affected parameter and
persistent buffer a distinct non-default value. Clone the expected tensors
before loading through the port's pretrained loader. Start with a complete
checkpoint, then omit one key at a time. Check every supplied value exactly
and the missing slot against its reference initializer. For Nemotron-H,
check `A_log` against the log of the one-based head indices and check the
configured range after `softplus(dt_bias)`.

When a parent initializes a child, omit **only the child** with every
direct parent slot loaded. Then omit a parent slot too. The second omission
can force a skipped callback to run. For the [FalconMamba mixer](../../../../tests/test_falcon_mamba_support.py),
drop `dt_proj.weight` and `dt_proj.bias` separately, each with and without
`A_log`. For a missing weight, check the constant scheme first. Generic
linear defaults can fall inside the random scheme's bounds. For a missing
bias, check the effective time-step range after `softplus`. Reverse the
omission to check a supplied child with a missing parent slot. A parent
with no direct tensors can rewrite children even on a complete load.

For a derived buffer, load a non-default dependency and omit one dependent
key. Compute the expected value from the saved dependency independently.
For example, compare MiniMax decay and fixed-token logits with a complete
checkpoint built from the same slope. See the [runtime fixtures](../../../../tests/test_runtime_initialization.py).

A round trip using only constructor defaults can pass even if the initializer
overwrites every saved value. See the [Whisper position table](../../../../tests/test_minicpm_o_local_port.py)
and [Nemotron-H mixer parameters](../../../../tests/test_nemotron_h_local_port.py).

**Non-persistent buffers built on meta.** Use a nonconstant position buffer,
such as `position_ids = arange(n)[None]`, and assert its key is absent from
the checkpoint and from the loaded model's `state_dict()`. Give a persistent
sibling that initially shares storage a distinct saved value. Load fresh
meta shells through [eager](../../../../tests/test_runtime_checkpoint_io.py),
[recursive lazy and direct lazy paths](../../../../tests/test_offload_files.py)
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
already-materialized sentinel. See the [loader fixtures](../../../../tests/test_non_persistent_buffer_contract_10407.py).

**Optional rotary embeddings.** Vary the configured RoPE parameters and the
layers that consume them independently. For OLMo Hybrid, preserve the released
null `rope_theta`, assert the rotary module is absent and compare an attention
forward with the pinned reference at nonzero positions. For Dots3 Note, leave
a sliding-attention entry in `rope_parameters` while only indexed layers run.
Check that frequency buffers exist only for indexed attention. Activate both types
with unequal rotary widths as the control and check each buffer has half its
type's rotary width. See the [OLMo Hybrid parity test](../../../../tests/test_native_port_parity.py)
and [Dots3 Note layer-type fixtures](../../../../tests/module_tree/test_dots3_note_fork_plan.py).
