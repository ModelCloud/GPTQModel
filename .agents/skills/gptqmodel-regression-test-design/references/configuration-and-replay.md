<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

## Inherited quantizer options

Derive the cases from what each solver and packed runtime can represent.
Enumerate sibling configs independently of the validator. A missing rule
otherwise removes its own test.

- Request an unsupported value twice, first globally and then only in one
  `dynamic` entry with a valid global default. Require construction to
  reject each before calibration and identify the offending option or layer.
  Use `sym=False` for [QQQ](../../../../tests/test_qqq_config.py) and
  [Paro](../../../../tests/test_paro.py). Keep a symmetric control.
- For a historically ignored option, also inject the old metadata directly
  into a checkpoint payload. For `static_groups=True` on Tetra, LLVQ and
  FITQ, check that `QuantizeConfig.from_quant_config` restores the default
  and drops the dynamic override. Check that GPTQ still accepts both forms.
  Extend the [option matrix](../../../../tests/test_config_unapplied_options_5583.py).
  Apply this cleanup only to fields that never affected the stored weights.

## Configuration reaches the actual consumer

Test non-default values through the public API, resolution, actual dispatch,
and serialization/reload, not only construction or `to_dict()`. Cover enum and
typed backend forms, inherited load policy versus explicit quantize override,
and the default/AUTO control where applicable. Reuse the same config for two
operations; derived runtime policy must not contaminate caller-owned settings.

For Hessian-based solvers with low-coverage fallback, supply a usable Hessian
and a **positive** sample count. Zero samples or a failed inverse can
select recovery even when the threshold is ignored. With 10,000 expected
tokens and the default 0.5% threshold, 49 should take the low-coverage path
and exactly 50 the calibrated path. Hold weights and Hessian fixed. Observe
factorization on the covered run and its absence on the low-coverage run.
Check the reported decision and pack the fallback result for a fixed-input
forward against its reconstructed weight. When changing processor wiring,
pass a per-module override that reverses the global decision through
`preprocess`. FITQ overrides Tetra's solve, so run both
[FITQ](../../../../tests/test_fitq.py) and [Tetra](../../../../tests/test_tetra.py)
threshold fixtures.

For a new checkpoint-capable processor, build the run plan from its real config
and assert the selected steps and public `checkpoint_supported` result. A
successful model save/reload never asks whether an interrupted quantization
can resume. Exercise the processor lifecycle's role at adapter admission too.
Include a method-level veto such as OSTQuant, whose GPTQ step supports resume
but whose preceding fusion is absent from layer checkpoints. See the
[Tetra admission test](../../../../tests/test_tetra.py) and
[OSTQuant plan control](../../../../tests/test_ostquant_config.py).

Warm caches before mutating a nested typed leaf in place, replacing it, and
clearing an override. A fresh resolution must see the new content while an
already-issued immutable snapshot keeps its old value. Construct module A
under policy P1, change the process policy to P2, construct B, then forward A
again: assert each module uses its documented snapshot. Test every setting
that participates in cache/pool identity, not only the most obvious field.

Unknown options, unsupported targets, and conflicting forms need explicit
rejection tests before mutation. Do not silently accept an option the consumer
ignores. Select runtime behavior through config/API arguments, never retired
environment switches.

For public signature or config migrations, search for the retired spelling in
scripts, README/docs and skill examples as well as Python callers. Exercise
the replacement through the documented public import and call; parsing a
snippet cannot catch a removed keyword. Check the old form against the stated
compatibility policy. Extend the [docs contract tests](../../../../tests/test_docs_contract_refs.py)
for affected examples.

For loader placement, feed the same checkpoint and explicit map through native
load and the supported Transformers bridge. Include integer ordinal `0` (valid
but falsey), a nonzero control, and an absent target when exercising map
resolution. For mixed CPU/accelerator maps, check AUTO selects an offload-safe
kernel without silently overriding an explicit backend. Inspect the **packed
buffer's actual device** and run a first forward against a reference; a
plausible device map or correct logits alone can hide a copy on every call.

For whole-model offload, run a **root-only** placement through both
`WeightLoader.dispatch` and the quantized load path (`simple_dispatch_model`).
Use a tiny multi-block model and a resident reference. With `disk>cpu`,
store a tied embedding and head under one key and read both in two successive
forwards. Check logits and the return to disk-backed meta slots between calls.
With `cpu>accel:0`, observe a middle block's execution device and the caller's
output device. Check live weight and packed-buffer residency after dispatch
and after each return, including the final block. A whole-model copy can give
correct logits twice. Compare synchronized live accelerator bytes with the
resident control when testing that leak. See the [loader fixtures](../../../../tests/test_weight_loader.py)
and [quantized residency check](../../../../tests/test_cpu_offload_whole_model_residency_6592.py).

For packer selection, vary supported global widths through the public quantize
entry point and check the actual packed class. Pair shape-free backend selection
with concrete per-layer validation. Carry an inference-only backend from a
dense load into an AUTO quantize call, then repeat with that backend explicitly
requested at quantize time. Assert the inherited choice permits a capable
packer, the explicit unsupported choice raises before calibration, and a
packable inherited choice survives. For replacement placement, give a packed
module a CPU metadata buffer and accelerator payload, then inspect the payload
after rehoming. Exercise resident dispatch hooks that own execution placement.

When multiple processors share a source module, drive their real sequence.
A planning processor that performs no forward must leave the source dense.
Check the temporary capture representation during the statistics forward and
the restored dense source at quantizer preprocessing, followed by final packing.
Use a fused expert fixture with distinct gate/up rows, scales and bias to check
the checkpoint-to-defused-source handoff.

### Compatibility and kernel selection

Drive `GPTQModel.compatibility` with equivalent explicit fields and a
typed recipe. Compare the selected class and observe the exact values
reaching real validation. Two requests can pick the same class after
losing information.

- In the [capability tests](../../../../tests/test_capability_resolver.py),
  keep FITQ rates 2.5 and 3.5 distinct and reject 2.75 before selection.
  For iterative GPTQ mirror mode, expect explicit zero points in the
  exported layout and verify the caller's symmetric initialization survives.
- Give two devices different capabilities so only the second qualifies.
  Check that [ordinal 1 and `cuda:1`](../../../../tests/kernels/test_selection.py)
  both select the requested kernel. Require a device issue and no kernel
  for an unavailable ordinal. A homogeneous host hides family-wide checks.

### Optional dependency isolation

Use a fresh interpreter for each case. A preloaded module bypasses import
hooks and a swallowed import failure leaves no entry in `sys.modules`.

- Install a recording finder before importing GPT-QModel. Run the
  [native load, quantize, save, reload and generation fixture](../../../../tests/test_optional_transformers_import.py)
  with Transformers discoverable and again with the finder blocking it.
  Require zero probes for the package and its submodules, finite reloaded
  logits and generated tokens beyond the prompt.
- With [vision extras unavailable](../../../../tests/test_no_transformers_family_imports.py),
  resolve the config, model and tokenizer symbols declared by the actual
  loader. Importing the package alone can miss a sibling processor pulled
  in by a lazy export.
- [Preload Transformers](../../../../tests/test_transformers_unpatched.py)
  and check its bindings by identity across native import and load. For
  inbound integration changes, run a plain Transformers packed forward with
  `device_map="cpu"` after GPT-QModel import and with Optimum importing it
  during load. Check [Accelerate hooks](../../../../tests/test_hf_bridge_accelerate_hooks.py)
  and compare placement ownership with native `GPTQModel.load` using
  `placement`. For hook changes, resize a hooked embedding, check its new
  hook owner and forward the new token. Run a Trainer step for training
  changes. See [Accelerate scope](../../../../docs/weight-loader.md#accelerate-scope).

## Calibration representations and repeated replay

Represent the same explicit token rows as each affected supported input form:
row lists, row/column mappings (including non-`dict` Mapping/column objects),
tensors, and one-shot generators. Compare exact prepared IDs, masks, row count,
and row order through the real consumer. A generator test must reach all passes
that consume it (native plus EoRA/GPTAQ when enabled); do not replace it with a
list in the test. Keep re-iterable streams lazy where that is the contract.

Include empty/malformed rows, left/right padding, concatenation, the final
partial batch, and unequal per-sample masks/positions where relevant. Boolean
keep masks and additive causal masks have different semantics: an all-zero
additive mask is not an all-padding boolean mask. Test BOS-present and BOS-less
tokenizers, not the assumption that position zero is always a special token.
Run consecutive batches/layers/parallel branches with distinct context and
assert no stale mask or KV state leaks between them.

Keep actual processor containers through capture and replay. Use `BatchFeature`
with mixed sliding/full attention layers, padding and unequal conversations at
batch size two. Compare every replay mask and layer output with a native forward.

For recurrent decoders, capture a native full forward with multiple core visits
and post-loop layers. Compare every invocation's hidden input, positional state,
mask and output. Assert later-visit inputs differ from the first visit. Include
the architecture's complete head-input transform. Replay distinguishable batches
in scheduler order (for example `0, 4, 1, 5, 2, 6, 3, 7`) and repeat subset replay.
Require each batch's native head input and one final-state entry per batch.
Use both unequal lengths and equal-shaped distinct values. Verify a new run
releases old state.

### Vision interpolation during calibration

A wrapper that extracts only pixels can drop `interpolate_pos_encoding`.
Passing every field through can instead send a vector into a scalar branch.
Exercise both the [standalone tower and detector](../../../../tests/module_tree/test_owlvit_port.py)
or paired wrapper where supported.

Drive `quantize` with a prebatched pair, a rectangular patch grid different
from the checkpoint grid and `torch.tensor([True, True])`. Verify both
examples reach capture together. Compare the first vision block's inputs
with a direct dense forward on the same pixels and weights using scalar
`True`. A packed layer alone cannot prove which positions were used.
Check omission and uniform false on the native grid. Where resizing requires
opt-in, verify the same off-grid input fails with false. Where the encoder
requires agreement, reject both mixed orders before capture. An unchecked
`.all()` silently turns either mixed order into false.

### Calibration mask meaning and shape

**Measure attention visibility.** A truthy modality policy can let text
attend to future tokens while preserving mask shape and token counts.
For [Gemma 4 text under `"vision"`](../../../../tests/test_gemma4_vision_replay_mask.py),
use a sequence longer than the sliding window. At each attention call,
probe the selected backend with the actual mask and causal settings,
zero queries and keys, identity values and dropout off. Each positive
output coordinate identifies a visible key. Require a native visit and
calibration visits to both patterns. Check every visit on valid queries
against `key <= query`, excluding padding and, for sliding layers, keys
with `query - key >= window`. Include an explicitly bidirectional control
so forcing every policy causal also fails.

Pass IDs `[[10, 11, 12], [20, 21, 22]]` with float masks
`[[1.0, 0.5, 0.0], [0.0, 0.0, 0.0]]` through a row list, a column
mapping and a Dataset object directly. Set `calibration_data_min_length=0`
and `batch_size=1`. After edge trimming expect only `[10, 11]` with both
tokens kept. Casting before testing positivity loses 11. Classifying each
row alone can admit the entire second row. Compare with explicit integer
masks `[[1, 1, 0], [0, 0, 0]]`. As an additive control, set every float
entry in both rows to zero and expect all six tokens.
For quantization changes, follow the [fractional mask fixture](../../../../tests/test_calibration_fractional_mask_9104.py)
and compare packed tensors on a non-degenerate dataset.

Reject a transposed `[3, 2]` mask for those `[2, 3]` IDs even though the
element count matches. For one three-token row, pass integer counts
`[[0, 1, 1, 2]]` to both boundaries. [Dataset preparation](../../../../tests/test_calibration_normalisation.py)
must reject the extra column. [Compressed decoder replay](../../../../tests/test_attn_mask.py)
must keep positions 0 and 2. Check the layer argument separately from the
processor keep vector. With [batching disabled](../../../../tests/test_ernie_calibration_replay_8266.py),
capture a nonempty causal mask and compare replay output to the native layer.

### Packed rows and expert capture

For packed token replay, make row **identity** observable, not just row count.
For example, use a padded grid `[[11, 12, PAD], [21, 22, 23]]`: kept row 2
must carry token 21, not PAD. Give each hidden row a distinct marker and assert
its token-aligned kwargs at the replay consumer against hand-listed pairs.
Include excluded sinks when applicable and an all-kept control. Do not use the
production row-index helper to build the expected pairs.

For bounded AWQ capture, route one expert through a plan match, a routed
mismatch, then another match with a partial quota (e.g. local rows 0 and 2).
With spare capacity, enumerate every expected row and its replay position.
At capacity, check which sources survive across early and late batches.
Exercise both one-row and partial multi-row quotas across enough batches to
observe a full sink-selection period. Assert which batches include position
zero and its share of **retained rows**. Include empty and fully retained
batches as controls. Test explicit sink exclusion separately
with a sparse boolean mask and check the surviving rows.

Follow [tokenizer ownership](../../gptqmodel-tokenizer-normalization/SKILL.md) for
reusable normalization and [AWQ safety](../../gptqmodel-awq-model-onboarding/SKILL.md)
for native replay, routing, and source/consumer qualification. Do not duplicate
those architecture gates with tree-generated fake models.
