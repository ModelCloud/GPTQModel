<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# KV cache, configuration, dependencies, calibration, scoring and tokenization

- For [KV cache rollback](../../gptqmodel-regression-test-design/references/failure-and-concurrency.md#kv-cache-rollback),
  check which concrete cache and layer types the port accepts. Verify the
  injected failure reaches the active runtime after a write and that retry
  preserves the caller's cache identity.
- For [beam selection](../../gptqmodel-regression-test-design/references/state.md#cache-row-selection-and-rollback),
  follow the row indices into deferred prefixes and recorded history. Which
  assertion reads them after the next update or crop?
- Before [media insertion](../../gptqmodel-regression-test-design/references/model-ports.md#projected-media-across-prompt-rows),
  can a prompt end inside a projected group while the batch total matches?
- For [vision calibration](../../gptqmodel-regression-test-design/references/configuration-and-replay.md#vision-interpolation-during-calibration),
  check how each capture override converts a collated flag to the encoder's
  scalar option and which activation proves the option took effect.
- For [partitioned attention](../../gptqmodel-regression-test-design/references/arithmetic.md#partitioned-attention),
  does the second query chunk see the broadcast bias? Do unequal KV pages
  retain their relative softmax mass under a finite padding bias?
- For [compatibility reports](../../gptqmodel-regression-test-design/references/configuration-and-replay.md#compatibility-and-kernel-selection),
  trace the exported rate, zero points and concrete device into the kernel validator.
- For [inherited quantizer options](../../gptqmodel-regression-test-design/references/configuration-and-replay.md#inherited-quantizer-options),
  check whether a layer override bypasses global validation and how the
  loader handles previously serialized values.
- For [optional dependencies](../../gptqmodel-regression-test-design/references/configuration-and-replay.md#optional-dependency-isolation),
  check that the import probe starts before package import and covers lazy
  symbol resolution. Verify preloaded downstream bindings separately.
- For [calibration masks](../../gptqmodel-regression-test-design/references/configuration-and-replay.md#calibration-mask-meaning-and-shape),
  check which tokens reach the processor and which keys each layer can see.
  Trace modality policy through both native forward and replay.
- For [resumed capture](../../gptqmodel-quantization-quality/references/capture.md#resuming-hessian-capture),
  trace which rows the published sum and count each cover. At a
  [retry](../../gptqmodel-regression-test-design/references/failure-and-concurrency.md#failure-cancellation-and-retry-after-partial-progress),
  check whether the failed chunk wrote to shared storage and whether
  earlier partials are still available to rebuild the sum.
- For [MPS host arithmetic](../../gptqmodel-device-families/SKILL.md#float64-work-on-mps),
  trace every operand through the first operation combining the host result
  with a scale, index or activation from the original device.
- For [autocast](../../gptqmodel-quantization-quality/references/capture.md#ambient-autocast-during-capture-and-solve),
  check where the test enters and exits the scope. A correct Hessian can
  still feed a narrowed solve that selects different codes.
- For [per-sample gradients](../../gptqmodel-quantization-quality/references/capture.md#per-sample-gradients-for-routed-projections),
  use a routed and a bypassed sample to check the Fisher denominator.
- Trace [per-device reductions](../../gptqmodel-quantization-quality/references/capture.md#per-device-calibration-reductions)
  through auxiliary moments and any first-record target selection. Check
  that the expected order is independent of the production sort helper.
- For [codebook fits](../../gptqmodel-quantization-quality/references/codebooks.md#row-normalized-codebook-fitting),
  derive the mean from the decoded error. Check whether the test repeats
  an unweighted update even though scales vary across cluster members.
- For [quantizer state transfer](../../gptqmodel-quantization-quality/references/storage.md#quantizer-state-transfer),
  check that the destination starts with conflicting derived state and that
  the test observes the first use before a refit repairs it.
- For [ByteLevel decode](../../gptqmodel-tokenizer-normalization/SKILL.md#added-literals-and-byte-runs),
  check a literal whose characters all have byte mappings. A lookup-error
  test alone misses silent corruption.
- For measurement changes, check that padding reaches the scorer in a
  separate test from row trimming. For overlap workspace, inspect allocations
  at both top-1 and large k. See the [measurement fixtures](../../gptqmodel-regression-test-design/references/measurement.md#measurement-windows-batching-and-logit-capture).
- For [KV cache measurements](../../gptqmodel-regression-test-design/references/state.md#kv-cache-retention-and-calibration),
  trace each reported byte count to a view, backing allocation or packed
  payload. Check which caches are live during the next forward.
