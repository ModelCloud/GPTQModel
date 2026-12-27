---
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
name: gptqmodel-audit-and-review
description: Audit GPT-QModel quantization pipeline and math, packing, and inference kernel accuracy. File verified findings as they emerge, review fixes in the context of upstream owners and downstream consumers, and update agent skills so a confirmed high-priority bug class does not recur.
---

# GPT-QModel audits and reviews

## Audit the full path

Start from the public entry points. Follow values and metadata across Python
and native code, and inspect the contracts where stages hand off to each other.
Prioritize these paths in a repository-wide correctness audit:

| Area | What to check |
| --- | --- |
| Quantization pipeline and math | Trace calibration inputs, capture and replay, quantizer updates, and scales, zero points, and codes. Check agreement with the method's math and precision contract. |
| Packing and checkpoints | Trace layout, bit order, padding, dtypes, and metadata from pack and save through load and the kernel's first use. Check the round trip, including supported legacy checkpoints. |
| Inference kernel accuracy | Trace backend selection, unpacking or dequantization, accumulation, and the output epilogue. Exercise the actual native path and relevant fallbacks, shapes, dtypes, and device families. |

Use the [Torch oracle skill](../gptqmodel-torch-oracle-numerics/SKILL.md) for
independent numerical references, tolerance and tie rules, and target-device
evidence. State which paths were exercised and what remains unverified.

For a paper-backed format, review the encoder and decoder math and the saved
payload against the pinned paper and reference. Recompute BPW from the
checkpoint with the stated denominator before accepting a quality-at-size
claim. Use the [paper and reference fidelity procedure](../gptqmodel-quantization-quality/SKILL.md#paper-and-reference-fidelity).

## File findings as they are verified

Open a new GitHub issue in `ModelCloud/GPTQModel` for each distinct defect as
soon as there is enough evidence to establish it. Check briefly for an existing
report of the same defect and link it if one exists. Continue the audit after
filing each issue. Add further reproduction or fix evidence to the issue as it
becomes available.

For a dependency-owned defect, also file or link the upstream issue and link the
fix PR when available. Use the
[upstream ownership guide](../gptqmodel-agent-workflow/SKILL.md#contribute-fixes-and-features-upstream)
to route the fix. Keep the GPT-QModel issue focused on its downstream impact.

Include the audited commit, the affected code and entry point, the trigger,
the expected and observed behavior, and the user impact. For numerical bugs,
include relevant backend, device architecture, format, dtype, and shape, plus
the measured error and reference where available. Include a minimal runnable
reproduction in a fenced code block when applicable. When the likely fix is
clear, name the owning code and include a fenced code or diff snippet where
applicable. Label proposed changes and any untested configurations. File a
verified defect promptly even if an optional snippet is still being prepared.

When reviewing a PR, also post findings relevant to the diff in the review
and link any corresponding repository issues.

## Review the root cause and its consumers

- For modeling reviews, check the changed modules, config, tensors, and
  operations against the [modeling vocabulary](../../../MODELING_VOCABULARY.md).
  Require the existing term or an amendment with a defined meaning in the
  same PR. Check that projections are registered and exported with canonical
  names and that every self-attention block registers its container as
  `self_attn` (vision and audio towers included), with `cross_attn` for
  cross-attention, including encoder-decoder attention (`encoder_attn` is its
  boundary spelling), and `mlp` for the feed-forward block. `self_attention`,
  `attention`, `attn`, and `attentions` are never block-level
  runtime container names, except for the BERT/Roberta-style
  `attention.self` / `attention.output` decomposition. A family-specific
  inner wrapper may keep its name under the canonical container, for example
  `self_attn.attention`. XLNet's two-stream relative attention keeps
  `rel_attn`: it is a family-qualified concept with raw `q`/`k`/`v`/`o`/`r`
  parameters, not a standard self-attention block, and the released schema
  uses that name. Check that legacy tensor paths resolve only in config
  or checkpoint adapters. Reject alternate-key and optional-attribute probing
  in a forward path. Verify that replacement modules retain the node name and
  path of their slot. When a boundary spelling changes, trace where the
  fixture gets its input. Check that a module registers the canonical leaf
  rather than a released spelling; the *Known runtime deviations* table in
  [MODELING_VOCABULARY.md](../../../MODELING_VOCABULARY.md) lists the
  remaining exceptions and their canonical targets. A PR that adds a new
  released runtime name, or a new `gate_name` / `up_name` / `down_name` /
  `up_multiplier` override, is a regression. A PR that migrates one entry
  must add the checkpoint adapter and a save/load round-trip test in the same
  change. A port's own export or an already-normalized config
  can skip the translation used by a released checkpoint. Check the [released
  checkpoint fixtures](../gptqmodel-regression-test-design/SKILL.md#released-checkpoint-names-and-config-fields).
  For expert banks, trace one nonzero expert index from source rows to
  standalone weights and back from a canonical lazy leaf to its source.
  Check whether the fixture represents direct parameters or child linears.
  For renamed modules, check which model receives each oracle state dict
  and which names the local equations read. Trace inherited properties,
  wrapper setters and the next forward to the registered owner. A getter
  can agree with a setter that created a stray module. Look for a
  [token-ID forward after replacement](../gptqmodel-regression-test-design/SKILL.md#registered-modules-and-forward-lookup).
  For an output head, compare the registered path with the placement key,
  calibration targets, loop step name and saved keys. A default head can
  hide a consumer that substitutes the role name for the path.

- For [KV cache rollback](../gptqmodel-regression-test-design/references/failure-and-concurrency.md#kv-cache-rollback),
  check which concrete cache and layer types the port accepts. Verify the
  injected failure reaches the active runtime after a write and that retry
  preserves the caller's cache identity.
- For [tied heads](../gptqmodel-regression-test-design/SKILL.md#tied-embeddings-and-independent-heads),
  trace storage and the resolved snapshot through the split, rollback,
  looper and writer. Check whether casting before comparison can erase a
  checkpoint difference. Look for two distinct parameters sharing bytes.
- For [inherited quantizer options](../gptqmodel-regression-test-design/references/configuration-and-replay.md#inherited-quantizer-options),
  check whether a layer override bypasses global validation and how the
  loader handles previously serialized values.
- For [scale searches](../gptqmodel-quantization-quality/SKILL.md#scale-candidates-and-checkpoint-storage),
  check whether every scoring branch excludes a winning fit whose scale
  fails the packer's storage requirements.
- For [optional dependencies](../gptqmodel-regression-test-design/references/configuration-and-replay.md#optional-dependency-isolation),
  check that the import probe starts before package import and covers lazy
  symbol resolution. Verify preloaded downstream bindings separately.
- For [router precision](../gptqmodel-regression-test-design/SKILL.md#router-precision),
  check that rounding would erase a gap across the selection boundary and
  that the test observes probabilities even if the selected ID survives.
- For [calibration masks](../gptqmodel-regression-test-design/references/configuration-and-replay.md#calibration-mask-meaning-and-shape),
  check which tokens reach the processor and which keys each layer can see.
  Trace modality policy through both native forward and replay.
- For [resumed capture](../gptqmodel-quantization-quality/SKILL.md#resuming-hessian-capture),
  trace which rows the published sum and count each cover. At a
  [retry](../gptqmodel-regression-test-design/references/failure-and-concurrency.md#failure-cancellation-and-retry-after-partial-progress),
  check whether the failed chunk wrote to shared storage and whether
  earlier partials are still available to rebuild the sum.
- For [MPS host arithmetic](../gptqmodel-device-families/SKILL.md#float64-work-on-mps),
  trace every operand through the first operation combining the host result
  with a scale, index or activation from the original device.
- For [autocast](../gptqmodel-quantization-quality/SKILL.md#ambient-autocast-during-capture-and-solve),
  check where the test enters and exits the scope. A correct Hessian can
  still feed a narrowed solve that selects different codes.
- Trace [per-device reductions](../gptqmodel-quantization-quality/SKILL.md#per-device-calibration-reductions)
  through auxiliary moments and any first-record target selection. Check
  that the expected order is independent of the production sort helper.
- For [codebook fits](../gptqmodel-quantization-quality/SKILL.md#row-normalized-codebook-fitting),
  derive the mean from the decoded error. Check whether the test repeats
  an unweighted update even though scales vary across cluster members.
- For [quantizer state transfer](../gptqmodel-quantization-quality/SKILL.md#quantizer-state-transfer),
  check that the destination starts with conflicting derived state and that
  the test observes the first use before a refit repairs it.
- For [ByteLevel decode](../gptqmodel-tokenizer-normalization/SKILL.md#added-literals-and-byte-runs),
  check a literal whose characters all have byte mappings. A lookup-error
  test alone misses silent corruption.
- For measurement changes, check that padding reaches the scorer in a
  separate test from row trimming. For overlap workspace, inspect allocations
  at both top-1 and large k. See the [measurement fixtures](../gptqmodel-regression-test-design/SKILL.md#measurement-windows-batching-and-logit-capture).
- Trace the violated invariant back to the code that owns it. Search for
  callers, sibling implementations, and shared helpers outside the diff before
  proposing a fix. A bad output can originate in an earlier stage.
- For [packed checkpoint validation](../gptqmodel-regression-test-design/SKILL.md#packed-checkpoint-validation),
  trace incoming fields through each concrete loader and check peak decode
  storage. Check that equal-size layout changes refresh derived offsets
  and that scale validation reads the encoded floating values. Use two
  legal code streams at the same scale where only one overflows, and
  check the first failing intermediate and its dtype.
- For [meta construction](../gptqmodel-regression-test-design/SKILL.md#cold-kernel-discovery-and-meta-templates),
  check which import first populates the registry and inspect the persistent
  tensors before any device move. A successful selection can still leave
  the restored template holding real CPU storage.
- For [re-saves](../gptqmodel-regression-test-design/SKILL.md#re-saving-a-loaded-packed-checkpoint),
  verify which instance produced the second export and whether a changed
  layout field reaches validation on the same-format path.
- For a [checkpoint rename](../gptqmodel-regression-test-design/SKILL.md#released-checkpoint-names-and-config-fields),
  follow one packed projection and one excluded neighbor through the shards,
  module selection metadata and receiving loader. Check whether the expected
  paths came from the same mapping under review.
- For [dense export](../gptqmodel-regression-test-design/SKILL.md#dense-export-to-a-stock-model),
  check whether the receiving model initialized a missing projection and
  whether a shape-preserving transpose or expert swap would fail the test.
- For [KV cache measurements](../gptqmodel-regression-test-design/SKILL.md#kv-cache-retention-and-calibration),
  trace each reported byte count to a view, backing allocation or packed
  payload. Check which caches are live during the next forward.
- Choose the smallest coherent fix at the owning layer. Reuse an existing
  contract or implementation where it fits and avoid duplicating conversions,
  guards, or state across consumers. Check the scope of a shared fix before
  applying it to other backends.
- Identify which callers rely on current behavior and test the next consumer
  through a normal entry point. Check applicable native and fallback paths,
  existing checkpoints, model variants, and eager or compiled execution.
  Follow the [regression-test skill](../gptqmodel-regression-test-design/SKILL.md)
  for red/green evidence and a control case that preserves valid behavior.
- When a port changes base classes, trace inherited FP32 declarations to a
  concrete checkpoint parameter or buffer. Check that the test names that
  slot independently. Iterating the rewritten class's declarations can make
  every assertion disappear with the declaration. For initializer changes,
  compare the tensors used to skip each callback with every tensor it writes.
  Check whether a fully loaded parent hides a missing child or a parent
  with no direct parameters overwrites a supplied child. For non-persistent
  buffers, trace the first read to the constructor or initializer that
  supplies their values when template reconstruction fails. See the
  [native port checkpoint fixtures](../gptqmodel-regression-test-design/SKILL.md#native-port-checkpoint-fixtures).
- Review the whole function a fix touches, not only the diff lines. For a new
  validator, guard or launch check, confirm the following:
  - every launch's stream and graph-capture safety
  - [empty outputs](../gptqmodel-regression-test-design/SKILL.md#empty-linear-batches)
    from zero rows or zero output columns, including width rejection before
    decode, scratch growth with weight size and missing operand gradients
    masked by an input that requires grad
  - `SUPPORTS_*` declarations that match the validator
  - guards on the value that is actually persisted after transforms

  Check each invariant that a new comment claims. Report gaps in the same
  review, before merge. See
  [native entry points](../gptqmodel-regression-test-design/SKILL.md#audit-the-whole-entry-point-not-only-the-validator)
  and
  [non-finite guards](../gptqmodel-regression-test-design/SKILL.md#non-finite-and-overflow-guards).
- When sibling kernels apply a scale at different stages, check that each
  dispatch predicate bounds the operand its kernel reads. Look for a
  [same-row batch comparison](../gptqmodel-regression-test-design/SKILL.md#when-batch-size-changes-where-a-weight-rounds)
  that distinguishes an unsafe narrow path from a valid fast path.
- For [wide arithmetic](../gptqmodel-regression-test-design/SKILL.md#arithmetic-and-tensor-geometry),
  check which intermediate first overflows or loses a bit. Verify that
  rounding that intermediate early actually fails the assertion.
- For [effective weights](../gptqmodel-regression-test-design/SKILL.md#effective-weight-in-model-coordinates),
  trace the axes and each fixed transform from packed storage through the
  dense consumer. Would returning the raw rotated matrix fail the test?
- For [linear adapters](../gptqmodel-regression-test-design/SKILL.md#adapter-application-across-linear-paths),
  trace which helper owns the update on each return. Check that the test
  catches both a repeated empty call and a dropped nonempty result.
- For [embedding dispatch](../gptqmodel-regression-test-design/SKILL.md#quantized-embedding-lookups),
  ask which operation sees the original token IDs when the output has zero
  columns. Verify that a memory comparison actually reached distinct decoders.
- For [AWQ rounding](../gptqmodel-regression-test-design/SKILL.md#awq-affine-rounding),
  check that the oracle widens before division and distinguishes a true
  half-step from one created by FP32 division.
- When a packer repairs an affine scale, compare the codes the fitter admits
  with those used to justify the repair. Check a [reachable and an excluded
  endpoint](../gptqmodel-regression-test-design/SKILL.md#asymmetric-gptq-scale-storage).
- Treat an unstable `sort`/`argsort` or a raw `topk` on a quantization path as a
  bug, not a style issue: ties then pick different columns or survivors on CPU
  and CUDA. See the
  [deterministic ordering contract](../../../contracts/quantization/deterministic-ordering.md).

### Canonical container checklist

Run these scans from the repository root and account for every hit before
approving a modeling change:

```bash
rg -n 'self\.(self_attention|attention|attn)\s*=' --glob '*.py' gptqmodel/models/ports gptqmodel_torch
rg -n 'attention_name\s*=\s*"attention"|attention_name\s*=\s*"attn"' --glob '*.py' gptqmodel gptqmodel_torch
rg -n '"(self_attention|attention|attn)"\s*:' gptqmodel/models/definitions
rg -n 'getattr\(|hasattr\(' gptqmodel_torch gptqmodel/models/ports --glob '*.py'
```

Categorize each hit as a genuine block-level container violation, an allowed
nested wrapper under a canonical container, a config or operation name that
must not be renamed, or the BERT/Roberta `attention.self` / `attention.output`
exception. The last scan returns many legitimate cache and output probes;
report the forward-path hits that discover model geometry or select a module.

## Prevent the bug class from recurring

A high-priority bug is wrong numerics, corrupt or unloadable checkpoints,
memory-safety faults, crashes on supported inputs, or a silently wrong kernel
choice. When an audit or review confirms one in existing code or in a PR, ask
why the authoring and review guidance missed it. If an existing skill or
`AGENTS.md` rule would have caught it, the guidance worked and only the code
needs fixing. Otherwise, update the guidance in the same PR as the fix, or in a
linked follow-up:

1. Name the class, not the instance. State the invariant that was broken and
   the check that would have found it, such as "every launch uses the current
   stream" or "guard the persisted value, not the source".
2. Add that check to the skill that owns the work: the test-design skill for
   fix authors, this skill for reviewers, and the domain skill for that area.
   Add a skill-map row to `AGENTS.md` only when a new trigger needs routing.
3. Keep it precise. Write one rule with a short rationale and a concrete check
   or test pattern. Use generic symbols and shapes. Do not cite commits, PRs,
   issue numbers or dates; those belong in the PR and the issue. Extend an
   existing section instead of adding a near-duplicate.
4. Do not update the guidance for a one-off typo, for a defect that an existing
   rule already covers, or for a dependency-owned bug. Instead, route that bug
   upstream.
