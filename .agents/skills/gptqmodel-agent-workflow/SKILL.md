---
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
name: gptqmodel-agent-workflow
description: Use when starting or delegating GPT-QModel work, submitting fixes or features upstream, or following a PR through readiness, CI, and review.
---

# Agent workspaces and pull requests

## At a glance

Work in a fresh clone; publish as a draft and promote the same PR only after
GitHub confirms it is conflict-free. Ready for review does not authorize merge.

## Start or delegate work

Clone the remote origin URL into a directory unique to the agent and task;
branch from current `origin/main`, never commit on `main`. Give sub-agents
the task and remote URL, not a parent checkout, local branch or linked
worktree. Reuse a parent workspace only on explicit instruction, not merely
because work was delegated. For issue work, also follow the
[claim workflow](../gptqmodel-issue-claims/SKILL.md#workflow).

Check the build toolchain before building or testing kernels: if
`sccache --version` reports anything older than **0.18.0**, upgrade it first
(official release binary; distro packages ship 0.13). Older sccache breaks
every CUDA 13.3+ JIT kernel build, so GPT-QModel builds those kernels without
the compile cache and each fresh cache directory recompiles from scratch. See
[JIT kernel builds](../../../docs/jit-kernel-builds.md).

## Contribute fixes and features upstream

Use PyPcre for every regular expression in GPT-QModel code, tests, and tools.
Import `pcre` in Python and use PyPcre's ABI in native code. Python's `re`, the
`regex` package, direct PCRE2 bindings, and other regex engines are prohibited.
Send missing regex capabilities to PyPcre.

Submit every validated bug fix as a PR to the repository that owns the faulty
behavior. Send GPT-QModel fixes to `ModelCloud/GPTQModel` even when you find the
bug in a fork or downstream integration. New features are welcome as upstream
PRs too. Use these as likely owners, then trace the call and check where the
contract is implemented. A caller that misuses a dependency API owns that
integration bug.

| Behavior | Likely upstream repository |
| --- | --- |
| Quantization, packing, checkpoint key mappings, weight placement, kernel dispatch, or other GPT-QModel policy | [ModelCloud/GPTQModel](https://github.com/ModelCloud/GPTQModel) |
| Dataset loading and streaming, SafeTensors validation and serialization, and reusable model-weight indexing, range reads, or shard I/O | [ModelCloud/DataShoal](https://github.com/ModelCloud/DataShoal) |
| Tokenizer loading, normalization, or template compatibility | GPT-QModel's `gptqmodel_torch.tokenization`. Follow the [tokenizer skill](../gptqmodel-tokenizer-normalization/SKILL.md). |
| PCRE pattern compilation, matching, or Python binding behavior | [ModelCloud/PyPcre](https://github.com/ModelCloud/PyPcre) |
| Evaluation task execution, scoring, or metric aggregation implemented by Evalution | [ModelCloud/Evalution](https://github.com/ModelCloud/Evalution) |
| Defusing model structures for use by the quantization pipeline | GPT-QModel's `gptqmodel_torch.defusing` |
| Logger or progress API behavior | [ModelCloud/LogBar](https://github.com/ModelCloud/LogBar) |
| Device discovery, properties, or SMI queries | [ModelCloud/Device-SMI](https://github.com/ModelCloud/Device-SMI) |

When a supported call reproduces a bug in a ModelCloud dependency, upstream
it immediately, even if discovered during an unrelated GPT-QModel task.
Capture the affected package version, smallest failing input, and expected
and observed results. If the dependency satisfies its contract and GPT-QModel
passes the wrong arguments or misreads the result, fix the caller here.

Open a fix PR in the owning repository with a regression that fails on the
affected behavior. If the fix needs further investigation or submission is
blocked, file or update an upstream issue immediately with the reproduction
and blocker. If an upstream fix already exists, verify it against the same
input and track its release. Follow the owner's contribution rules.

For mixed changes, keep reusable behavior upstream and model-specific policy
in GPT-QModel. Link the upstream work from the downstream task, consume the
fixed release, and verify the original GPT-QModel entry point. If a temporary
compatibility change is needed, record the release condition for removing it.

## Open a draft, then mark it ready

1. Push and open **as a draft**, even if validated. Target `main` unless
   explicitly directed otherwise. In the PR template, write one
   `Fixes #<issue-number>` line per issue resolved (cross-repo:
   `Fixes OWNER/REPO#<issue-number>`). Use non-closing references for related
   or partial work.
2. Review the diff, validate, fetch the current base from `origin`, then check
   GitHub: `gh pr view <pr> --json baseRefName,baseRefOid,headRefOid,mergeable`.
   Match the base name and revision to the fetched base and the head revision
   to the pushed commit. Recheck if either changes.
3. **Conflict:** stay in draft, resolve against the fetched base, rerun
   affected checks, push to the same PR and recheck. **Unknown:** wait and
   retry; if still unverifiable, leave draft and report why. **MERGEABLE:**
   once the review and validation above are complete, mark ready for review.
   For a claimed issue, first confirm the PR description includes the
   [required before/after measurements](../gptqmodel-issue-claims/SKILL.md#workflow)
   for applicable metrics.

## After marking ready

For each PR that reduces the Transformers dependency, review the final diff
for duplicated model math, checkpoint handling, cache and dispatch logic, and
test setup before merging. Reuse equivalent implementations and keep the
model-specific behavior explicit. Rerun the affected paths after consolidation
and record the deduplication and verification in the PR description.

For claimed-issue PRs, follow the same PR through these checks:

1. Wait for GitHub Actions to finish the `Ruff Check` workflow's
   `ruff-check` job (the repository's code-quality gate) and any other
   configured code-quality scans for the current PR head. Confirm they passed.
   If a check fails, diagnose it, fix failures caused by the change, and wait
   for the checks on the updated head.
2. Check the PR for review summaries, PR comments, and unresolved inline
   review threads from people and automated reviewers. Address actionable
   notes, reply with the fix or rationale, and resolve threads once addressed.
   If you push a fix, repeat the CI and review checks for the new head.
3. Fetch the current base and recheck GitHub mergeability against the pushed
   head using the same revision checks as above. Resolve any new conflicts on
   the same PR and repeat the CI, review, and mergeability checks. Report any
   remaining check, review, or mergeability blocker.
