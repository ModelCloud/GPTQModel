<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Modeling, port inheritance, checkpoint ownership, exports and meta construction

- Before approving modeling changes, enforce the [modeling vocabulary](../../gptqmodel-model-porting/SKILL.md#modeling-vocabulary)
  and run the [canonical container scans](../../gptqmodel-model-porting/SKILL.md#canonical-container-checklist).
  Account for every hit and report forward probes for geometry or module selection.
  Trace boundary spellings to fixture inputs. A port export or normalized config
  can bypass translation. Check the [released checkpoint fixtures](../../gptqmodel-regression-test-design/references/model-ports.md#released-checkpoint-names-and-config-fields).
  For expert banks, trace one nonzero expert index from source rows to
  standalone weights and back from a canonical lazy leaf to its source.
  Check whether the fixture represents direct parameters or child linears.
  For renamed modules, check which model receives each oracle state dict
  and which names the local equations read. Trace inherited properties,
  wrapper setters and the next forward to the registered owner. A getter
  can agree with a setter that created a stray module. Look for a
  [token-ID forward after replacement](../../gptqmodel-regression-test-design/references/model-ports.md#registered-modules-and-forward-lookup).
  For an output head, compare the registered path with the placement key,
  calibration targets, loop step name and saved keys. A default head can
  hide a consumer that substitutes the role name for the path.

- For [attention backends](../../gptqmodel-regression-test-design/references/model-ports.md#attention-backend-selection),
  can a root default or switch override a child's explicit choice? Check
  which attention operation ran in each component after the switch.
- For [shared layers](../../gptqmodel-regression-test-design/references/model-ports.md#shared-layer-arithmetic),
  would a swapped query scale order, disabled training dropout or early
  cast before normalization fail through the family's actual caller?
- Trace decoder hints through both stacks. Would the [visibility test](../../gptqmodel-regression-test-design/references/model-ports.md#encoder-and-cross-attention-visibility)
  catch a causal encoder even if cross-attention were correct, and vice versa?
  For [labeled scoring](../../gptqmodel-regression-test-design/references/model-ports.md#generation-and-labeled-logits),
  check which rows reach the head and which target each row scores.
  Would dropping just the [accumulation count or aligned targets](../../gptqmodel-regression-test-design/references/model-ports.md#causal-loss-options)
  change the expected loss through the outer wrapper?
- For [nested assets](../../gptqmodel-regression-test-design/references/model-ports.md#nested-checkpoint-assets),
  trace the selection through each native loader and Hub read. Check whether
  consuming options for one child changes a sibling's lookup and whether a
  valid root asset would hide a lost subfolder.
- For [tied heads](../../gptqmodel-regression-test-design/references/checkpoint-layout.md#tied-embeddings-and-independent-heads),
  trace storage and the resolved snapshot through the split, rollback,
  looper and writer. Check whether casting before comparison can erase a
  checkpoint difference. Look for two distinct parameters sharing bytes.
- For in-place module replacement, distinguish a registered child slot from a
  path to that slot. Expand each owner's children once and update every alias
  slot. Use nested shared containers to check traversal cost and inject a
  failure during assignment or config cleanup to check slot rollback.
- For a [rejected pack](../../gptqmodel-regression-test-design/references/packed-validation.md#rejected-pack-and-retry),
  locate the first destination write and the last input check. Would the
  fixture detect copying a valid prefix before rejecting a later field?
- For [packed checkpoint validation](../../gptqmodel-regression-test-design/references/packed-validation.md#packed-checkpoint-validation),
  trace incoming fields through each concrete loader and check peak decode
  storage. Check that equal-size layout changes refresh derived offsets
  and that scale validation reads the encoded floating values. Use two
  legal code streams at the same scale where only one overflows, and
  check the first failing intermediate and its dtype.
- For [meta construction](../../gptqmodel-regression-test-design/references/packed-validation.md#cold-kernel-discovery-and-meta-templates),
  check which import first populates the registry and inspect the persistent
  tensors before any device move. A successful selection can still leave
  the restored template holding real CPU storage.
- For [re-saves](../../gptqmodel-regression-test-design/references/checkpoint-layout.md#re-saving-a-loaded-packed-checkpoint),
  verify which instance produced the second export and whether a changed
  layout field reaches validation on the same-format path. For
  [mixed GPTQ widths](../../gptqmodel-regression-test-design/references/checkpoint-layout.md#mixed-gptq-zero-points),
  check the intermediate words before an inverse conversion can mask the error.
- For a [checkpoint rename](../../gptqmodel-regression-test-design/references/model-ports.md#released-checkpoint-names-and-config-fields),
  follow one packed projection and one excluded neighbor through the shards,
  module selection metadata and receiving loader. Check whether the expected
  paths came from the same mapping under review.
- For [dense export](../../gptqmodel-regression-test-design/references/model-ports.md#dense-export-to-a-stock-model),
  check whether the receiving model initialized a missing projection and
  whether a shape-preserving transpose or expert swap would fail the test.
  Trace token-table ownership through both dequantizers. Can a metadata-only
  role change reuse a stale shard with exactly the expected dimensions?
- When a port changes base classes, trace inherited FP32 declarations to a
  concrete checkpoint parameter or buffer. Check that the test names that
  slot independently. Iterating the rewritten class's declarations can make
  every assertion disappear with the declaration. For initializer changes,
  compare the tensors used to skip each callback with every tensor it writes.
  Check whether a fully loaded parent hides a missing child or a parent
  with no direct parameters overwrites a supplied child. For non-persistent
  buffers, trace the first read to the constructor or initializer that
  supplies their values when template reconstruction fails. See the
  [native port checkpoint fixtures](../../gptqmodel-regression-test-design/references/model-ports.md#native-port-checkpoint-fixtures).
