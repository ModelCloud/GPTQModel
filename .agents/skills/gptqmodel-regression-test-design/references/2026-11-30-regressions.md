<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Regression fixtures from the Nov 28–30 audit

In the 48 hours ending Nov 30 at 01:00 UTC, 183 first-parent commits landed
on `main`. The fixtures below come from repeated fixes after the previous
audit. [Audited revision](https://github.com/ModelCloud/GPTQModel/commit/1c51b32a723eb4f4279691b0648ff86d00f84bda) ·
[Nov 29 audit](2026-11-29-regressions.md)

## Legacy GPTQ zero points

A legacy producer tag covers both ordinary and truncated `qzeros` tensors.
For INT4, use 64 inputs, group size 32, and two output widths. At width 128
both writers store 16 words per group. At width 112 the legacy writer stored
12 and the portable kernel needs 14. Keep the producer tag identical. Check
that the 128-wide tensor is visible in the expected keys before Accelerate
dispatch. Load the truncated symmetric case on a resident device and inspect
the rebuilt `(2, 14)` words. On a v2 Torch kernel every decoded nibble should
be 8. A truncated asymmetric tail has no recoverable constant.
[Legacy load #6274](https://github.com/ModelCloud/GPTQModel/pull/6274) ·
[Aligned-width fix #6409](https://github.com/ModelCloud/GPTQModel/pull/6409) ·
[Width fixtures](../../../../tests/test_deferred_qzeros_dispatch_6396.py)

Exercise both placement decisions. A meta zero-point placeholder can coexist
with resident CPU weights. Drive HF post-init through Marlin-to-Torch
reselection and assert that the replacement owns a packed buffer in its own
geometry. With nonzero scales, feed basis vectors and compare the first
forward with weights reconstructed from hand-chosen codes and the midpoint.
On supported hardware, drive the aligned case through real mixed-map dispatch
and keep a resident Marlin control. A CPU class-swap fixture covers the
handoff only. The design issue proposes carrying the checkpoint decision to
the final kernel, which would own the representation it reads.
[CPU reselection #6391](https://github.com/ModelCloud/GPTQModel/pull/6391) ·
[Registration fix #6395](https://github.com/ModelCloud/GPTQModel/pull/6395) ·
[Post-init fixtures](../../../../tests/test_hf_bridge_cpu_offload_5022.py) ·
[Handoff proposal #6455](https://github.com/ModelCloud/GPTQModel/issues/6455)

## Scale folds

**AWQ consumer coverage.** Dots 3 Note omitted genuine readers of
`input_layernorm`, including the attention gate and two projections on
indexed layers. DeepSeek V4 admitted a non-reader when its grouped output
projection happened to match the norm width. On a native tiny model, capture
the norm output and the input to every linear in the block. Use distinguishable
activations and enough tokens to execute the indexer. Pin the observed reader
set for each variant, compare it with the fold's targets **and** compensated
consumers, then compare native outputs before and after a nonuniform fold.
Use this native check to qualify the existing per-variant fold declarations
before refreshing the plan snapshot.
[Fold declarations #6263](https://github.com/ModelCloud/GPTQModel/pull/6263) ·
[Missing readers #6453](https://github.com/ModelCloud/GPTQModel/pull/6453) ·
[Extra reader #6454](https://github.com/ModelCloud/GPTQModel/pull/6454) ·
[Indexed and sliding fixtures](../../../../tests/module_tree/test_dots3_note_awq_relationships.py) ·
[Same-width control](../../../../tests/module_tree/test_deepseek_v4_local_port.py)

**SmoothQuant verification.** A strict peak bound rejected legitimate BF16
folds. Relaxing it admitted a single corrupted logit per row, and a BF16-only
positive fixture missed legitimate FP16 rounding. In the BF16 suite, raise
each row's winning logit by 20% of the global peak. Check that argmax stays
fixed and global relative RMS passes, then require rejection. Pair that with
distributed drift observed for a correct fold that exceeds the old strict
bound. Use the separate FP16 drift fixture at its measured scale, keep a
BF16-sized error that FP16 must reject, and exercise the strict FP32 control.
Compute peak, RMS and argmax from the fixture tensors before testing the gate.
[#6356](https://github.com/ModelCloud/GPTQModel/pull/6356) ·
[#6372](https://github.com/ModelCloud/GPTQModel/pull/6372) ·
[#6382](https://github.com/ModelCloud/GPTQModel/pull/6382) ·
[BF16 controls](../../../../tests/test_smoothquant_bf16_bound_6349.py) ·
[FP16 controls](../../../../tests/test_smoothquant_fp16_bound_6371.py)

## Generation padding on load

The tokenizer repair overrode checkpoint generation settings. Preserving them
on a normal load still missed the quantization-config path that constructs
the model without reading the generation sidecar. Give a usable tokenizer
pad ID 0, then put ID 1 or an explicit null in the sidecar. With an implicit
tokenizer, check both load paths preserve the declared value. Remove the file
and expect the derived ID 0. Supply a tokenizer with ID 2 and check its
explicit override wins. Quantize and save the pinned case and read the
published generation JSON. A fixture where both sources say 0 hides the bug.
[#6386](https://github.com/ModelCloud/GPTQModel/pull/6386) ·
[#6411](https://github.com/ModelCloud/GPTQModel/pull/6411) ·
[#6431](https://github.com/ModelCloud/GPTQModel/pull/6431) ·
[Normal load](../../../../tests/test_generation_pad_token_id_6402.py) ·
[Quantization and save](../../../../tests/test_generation_pad_token_id_quantize_config_6402.py)

## Historical CPU checks

At [the parent of #6409](https://github.com/ModelCloud/GPTQModel/commit/97ef567975cc44d0e53cbf34cc772e2308118787),
the aligned constructor deferred the tensor. The quantization-config loader
returned pad ID 0 for both the pinned and explicit-null cases. At
[the parent of #6453](https://github.com/ModelCloud/GPTQModel/commit/1d4420a07081022eaa5e9a7952f44ecea71d4ae2),
the indexed and sliding Dots folds produced relative L2 errors of 0.0660
and 0.0040 respectively. All five CPU cases passed on the audited revision.
