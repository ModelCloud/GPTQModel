<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Cold discovery, meta templates and packed checkpoint validation

### Cold kernel discovery and meta templates

Run [backend selection](../../../../tests/test_lazy_kernel_registry_import.py)
in a fresh interpreter under `with torch.device("meta"):`. Import the
selector inside the scope. Check that the codec under test enters
`sys.modules` during discovery and assert the selected class. For example,
selecting AWQ can import FITQ. A warm registry hides import-time reads
such as `.item()` on a meta tensor.

Check [packed templates](../../../../tests/test_meta_packed_module_buffers.py)
both by direct construction under meta and through `restore_packed_module`.
Compare every persistent tensor's key, shape and dtype with a nonempty
CPU control, including optional bias and transform buffers. Require every
template tensor to be on meta before materialization. Moving a CPU fixture
to meta after construction hides the allocation.

### Quantization source materialization

Run the public quantize entry point with a deferred source on a target device.
When the looper materializes a source projection, its task must accept the
replacement through `task.module`, and the solver must read from that module.
A CPU round trip can keep the original projection and miss the rebind. Verify
the packed payload and logits through save and reload on the target device.

### Rejected pack and retry

Use two valid payloads A and B whose first copied buffer differs. Pack A
without forwarding, then corrupt only a late field of B. Reusing A for
both calls hides writes before rejection. Try a truncated factor and a
broadcastable singleton where the format requires an exact shape. Also
change a finite [derived row sum](../../../../tests/test_quik_linear.py)
while keeping its codes and scales fixed.

Require a field-specific error from `pack` and any direct result loader.
Compare registered names, shapes, dtypes, cloned contents and derived state
with the snapshot taken after A. Repeat on a deferred target to expose
premature allocation. Retry valid B on each [unlocked target](../../../../contracts/kernel/forward-dtype.md)
and compare packed bytes and the first forward with a fresh B control.
See [Tetra and FITQ](../../../../tests/test_tetra_fitq_pack_validation.py).

Exercise both directions of a [source and target bias mismatch](../../../../tests/test_macaq_pack_bias_11684.py)
where declarations must agree. For [paired rotations](../../../../tests/test_twla.py),
omit each factor separately. Check the legal all-absent default and verify
that two supplied nonidentity factors survive packing.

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
payload length and different decoded outputs. For [variable-rate FTQ](../../../../tests/test_ftq.py),
swap row rates `[24, 40]` and `[40, 24]`. Prove the outputs differ on a
separate control so the destination stays [unlocked](../../../../contracts/kernel/forward-dtype.md).
Load with copy and `assign=True` on fresh targets. Compare the first
identity-input forward and decoded weights with the source before re-saving.
A fresh constructor can repair stale row offsets and hide the failure.

For an INT32 buffer carrying FP32 scale bits, write a NaN or negative
value through `scales.view(torch.float32)` while preserving shape and
storage dtype. Exercise direct state loading and the [FTQ model loader](../../../../tests/models/test_ftq_real_model.py)
with single-file and indexed shards. Require the scale diagnostic and
keep zero and positive controls. For a rejected direct load, compare all
buffers with pre-load clones and retry a valid state on that target.

**Finite fields can overflow together.** Keep shapes, dtypes and individual
fields legal. Change only the selected codes at a fixed extreme scale.
For [MACaQ](../../../../tests/test_qlinear_decode_finite_validation_10630.py),
E8M0 byte `254` represents `2**127`. Packed byte `0x77` selects magnitude
six twice, which overflows FP32 after scaling. Require a decode error at
load or `post_init()`. With `0x00` and the same scale, require a successful
load and exact zero decode. A check of fields alone accepts both, while a
worst-case bound alone can reject both.

Test the [order of operations](../../gptqmodel-torch-oracle-numerics/references/epilogues.md#loaded-weight-range)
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
See the [grouped QQQ storage tests](../../../../tests/test_qqq_group_scale_storage_6825.py).
