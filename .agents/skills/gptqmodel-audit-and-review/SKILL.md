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

Review kernel specs and contracts, fusion, compiler and graph declarations
against the [capability rule](../../../AGENTS.md#capability-declarations-for-kernels-and-execution).
Flag capabilities inferred from names, concrete types, method presence,
quantization methods or formats. Ask which property actually controls safety.
Verify a compatible new implementation can participate by declaring that
property, and removing the trait disables the route. Check that compile
support alone never implies graph capture safety.

Flag production kernel math implemented in PyTorch, Triton or Gluon, including
fallbacks. Verify the native CUDA, HIP or low-level SDK path actually ran and
that the independent PyTorch oracle is isolated from production dispatch.

Use the [Torch oracle skill](../gptqmodel-torch-oracle-numerics/SKILL.md) for
independent numerical references, tolerance and tie rules, and target-device
evidence. State which paths were exercised and what remains unverified.

For a paper-backed format, review the encoder and decoder math and the saved
payload against the pinned paper and reference. Recompute BPW from the
checkpoint with the stated denominator before accepting a quality-at-size
claim. Use the [paper and reference fidelity procedure](../gptqmodel-quantization-quality/SKILL.md#paper-and-reference-fidelity).

## File findings as they are verified

Immediately open a `ModelCloud/GPTQModel` issue per verified defect. Briefly
check for and link existing reports. Continue the audit and append new evidence.
For PR reviews, also post relevant findings with issue links on the diff.
For dependency defects, file or link the upstream issue and eventual fix PR per
[ownership guidance](../gptqmodel-agent-workflow/SKILL.md#contribute-fixes-and-features-upstream).
Describe downstream impact here.

Include commit, code, entry point, trigger, expected and actual behavior and
user impact. For numerical defects add backend, architecture, format, dtype,
shape and available error/reference measurements. Where applicable fence a
minimal runnable repro and a proposed fix or diff naming its owner. Label
proposals and untested configurations. Never delay filing for optional snippets.

## Review the root cause and its consumers

- Trace the violated invariant back to the code that owns it. Search for
  callers, sibling implementations, and shared helpers outside the diff before
  proposing a fix. A bad output can originate in an earlier stage.
- Choose the smallest coherent fix at the owning layer. Reuse an existing
  contract or implementation where it fits and avoid duplicating conversions,
  guards, or state across consumers. Check the scope of a shared fix before
  applying it to other backends.
- Identify which callers rely on current behavior and test the next consumer
  through a normal entry point. Check applicable native and fallback paths,
  existing checkpoints, model variants, and eager or compiled execution.
  Follow the [regression-test skill](../gptqmodel-regression-test-design/SKILL.md)
  for red/green evidence and a control case that preserves valid behavior.
- Review the whole function a fix touches, not only the diff lines. For a new
  validator, guard or launch check, confirm the following:
  - every launch's stream and graph-capture safety
  - [logical signs](../gptqmodel-regression-test-design/references/native.md#logical-signs-at-raw-pointer-launches)
    when a launcher reads raw storage or reuses a pointer table
  - [empty outputs](../gptqmodel-regression-test-design/references/linear.md#empty-linear-batches)
    from zero rows or zero output columns, including width rejection before
    decode, scratch growth with weight size and missing operand gradients
    masked by an input that requires grad
  - `TRAITS, SUPPORTS, CONSTRAINTS` declarations that match the validator
  - guards on the value that is actually persisted after transforms

  Check each invariant that a new comment claims. Report gaps in the same
  review, before merge. See
  [native entry points](../gptqmodel-regression-test-design/references/native.md#audit-the-whole-entry-point-not-only-the-validator)
  and
  [non-finite guards](../gptqmodel-regression-test-design/references/native.md#non-finite-and-overflow-guards).

Apply all matching review checks before approval.

- [Modeling, port inheritance, checkpoint ownership, exports and meta construction](references/models.md)
- [KV cache, configuration, dependencies, calibration, scoring and tokenization](references/execution.md)
- [Scale searches, routers, kernels, adapters, rounding and ordering](references/numerics.md)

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
