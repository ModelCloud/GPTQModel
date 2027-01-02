---
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
name: gptqmodel-regression-test-design
description: Design and prove regressions for GPT-QModel fixes and behavior-changing refactors across checkpoint, replay, concurrency, dispatch, layout and numerical boundaries.
---

# GPT-QModel regression-test design

## Define the regression

Identify the public call, failing transition and next affected consumer.
Use the closest test family, independent expectations and a valid neighbor
taking another branch. Add cases for distinct implementations, representations
or failure boundaries that can change the result.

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
kernel formats `no KERNEL_FEATURE.BACKEND_SELECTION`. In a fresh interpreter,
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

Read every applicable procedure before working on these paths.

- [Checkpoint layout, dtype, ownership, tied heads and packed re-saves](references/checkpoint-layout.md)
- [Released keys, config, nested assets, forward lookup, dense exports and native port fixtures](references/model-ports.md)
- [Attention backend selection and switching](references/model-ports.md#attention-backend-selection)
- [Attention scaling, training dropout and normalization precision](references/model-ports.md#shared-layer-arithmetic)
- [Encoder and cross-attention visibility, generation and labeled logits](references/model-ports.md#encoder-and-cross-attention-visibility)
- [Causal targets and gradient accumulation through public heads](references/model-ports.md#causal-loss-options)
- [Projected media across prompt rows](references/model-ports.md#projected-media-across-prompt-rows)
- [Vision interpolation during calibration](references/configuration-and-replay.md#vision-interpolation-during-calibration)
- [Cache row selection and rollback](references/state.md#cache-row-selection-and-rollback)
- [Attention masks across query chunks and KV pages](references/arithmetic.md#partitioned-attention)
- [Cold discovery, meta templates, pack rejection and packed checkpoint validation](references/packed-validation.md)
- [State, retries, concurrency, configuration, replay, KV cache and calibration](references/state.md)
- [Exported layout and device identity in kernel selection](references/configuration-and-replay.md#compatibility-and-kernel-selection)
- [Measurement windows, batching and logit capture](references/measurement.md)
- [Empty batches, linear adapters and quantized embeddings](references/linear.md)
- [Native bounds, launch audits, overflow and non-finite guards](references/native.md)
- [Logical signs at raw pointer launches](references/native.md#logical-signs-at-raw-pointer-launches)
- [One-sided affine groups and literal grid fallback](references/arithmetic.md#one-sided-affine-groups)
- [Token loss before normalization](references/arithmetic.md#token-loss-before-normalization)
- [Tensor geometry, router precision and group selection, effective weights, AWQ, GPTQ and rounding](references/arithmetic.md)

## Paged decoder changes

Apply the [paged KV contract](../../../contracts/model/paged-kv.md).
Use two requests sharing a full page, a divergent dense tail and a zero-budget
control. Assert hit counts, live ownership after eviction, packed storage and
the final token replay. Compare against full-context attention for dense KV
and a separate cold run for SealKV. Check that a failed forward publishes
nothing and a cancelled request releases its private state.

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
