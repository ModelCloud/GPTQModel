<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Checkpoint layout, dtype, ownership, tied heads and packed re-saves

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
- For resumable exports, change only the decode configuration while keeping
  shard bytes fixed: checkpoint format, bits, group size, a legacy sidecar,
  and the first-match order of dynamic rules. Assert resume rebuilds and
  matches a fresh export, with an equivalent-config reuse control. Preserve
  JSON value types in the identity so an invalid edit cannot bypass decoding.
  For a changed layout, interrupt after a replacement shard is recorded and
  check that retry still retires every obsolete shard.
- For model or tokenizer settings, distinguish an absent field, an explicit
  null, and an explicit override with different values. Preserve released
  attention, RoPE, tokenizer and dtype metadata when shrinking a fixture.
  Use the [serialization skill](../../gptqmodel-checkpoint-serialization/SKILL.md)
  for container and index requirements.

#### Tied embeddings and independent heads

Vary the checkpoint keys, parameter objects and storage independently. For
[strict loading](../../../../tests/test_weight_loader.py), store a tied pair
under each name in turn. Overwrite the destination with a sentinel first.
Assert one loaded key for the pair, no missing alias, restored values and
the original tie.
Omit both keys and check that the load report names both. For a
[lazy shell](../../../../tests/test_lm_head_tied_detection.py), give a shared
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
See the [duplicate-copy fixtures](../../../../tests/test_weight_loader.py).

Repeat the empty-snapshot eligibility check with materialized weights.
Sharing the same parameter or wrapping the same bytes must block head
quantization. An equal independent clone must allow it. This catches a
guard that always trusts the snapshot or always trusts object identity.

For a transform that unties a materialized head, stamp the tie with
`snapshot_tied_weights_keys`. Run once with the same parameter. On a
fresh model, wrap the embedding weight as `nn.Parameter(weight.detach())`
and clear the config flag. Assert distinct objects with identical storage
and data pointers. Use `nn.Parameter(weight.detach().clone())` with the
same flag as the independent control. After [OSTQuant](../../../../tests/test_ostquant_transforms.py),
check logit neutrality, independent storage, the cleared flag and removal
of the pair from the snapshot. Inject a failure after splitting and check
restoration of the original bindings, values, flag and snapshot before retry.

#### Mixed GPTQ zero points

Two inverse conversions using the same wrong width can pass a round trip.
Put [different layouts](../../../../tests/test_qzero_offsets.py) in one model
with a 3-bit default. Start with zero-filled canonical v1 words. Before
converting back, assert the v2 label, dtype and exact words on every layer.
The 4-bit int32 layer must contain `0x11111111`, the 2-bit int16 layer
`0x5555`. Pack 32 logical ones independently for the 3-bit int32 control,
including both fields that cross word boundaries. Then check the restored
v1 words and labels. For [checkpoint export](../../../../tests/test_qzeros_format_invariant.py),
compare the published words separately and verify the live v2 buffers
and fixed-input output survive the save.

#### Re-saving a loaded packed checkpoint

Save once, load through `GPTQModel.load`, then save **the loaded model** and
reload it. Saving the original model twice bypasses the export shell that
interprets the on-disk words. For a [planar GPTQ fixture](../../../../tests/test_planar_model_e2e.py),
include a 5-, 6- or 7-bit layer. Assert a nonempty, identical set of
`qzeros` keys, exact words and dtypes across both files, and matching logits
on fixed tokens after each load. Planar words already encode logical zeros.
Applying the v1 offset again changes values without changing tensor shapes.

On a GPTQ v1 checkpoint, keep the format fixed and change one field after load
(`sym`, `desc_act`, `bits`, `group_size` or `pack_dtype`). Require an error
naming the field and identical paths and file contents in a pre-existing
destination. Pair this with an unchanged save and a supported GPTQ v1 to v2
conversion. For the conversion compare decoded zero points across layouts.
See the [re-save controls](../../../../tests/test_resave_layout_field_guard_9629.py).
