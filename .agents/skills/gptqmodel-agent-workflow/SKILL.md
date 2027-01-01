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

Include the [repository kernel policy](../../../AGENTS.md#repository-wide-rules)
in kernel assignments. Require custom CUDA, HIP or low-level SDK implementations,
PyTorch only for the numerical oracle, and no Triton.

## Start or delegate work

Give each agent and task a fresh clone of the remote origin URL. Branch from
current `origin/main` and never commit on `main`. Delegate with task and URL.
Parent checkout, local branch or linked worktree reuse requires explicit
instruction. For issues, follow [claims](../gptqmodel-issue-claims/SKILL.md#workflow).

Before building or testing kernels, check `sccache --version`. Upgrade versions
below **0.18.0** using the official binary (distro packages ship 0.13).
Older versions break CUDA 13.3+ JIT builds, forcing uncached compilation
in each fresh cache directory. See [JIT builds](../../../docs/jit-kernel-builds.md).

## Contribute fixes and features upstream

Follow the [repository PyPcre rule](../../../AGENTS.md#repository-wide-rules) for code, tests and tooling.

Submit every validated fix upstream, including GPT-QModel bugs found in forks
or integrations. Features are welcome too. Trace the call to confirm ownership.
Callers own API misuse.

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

For any supported call exposing a ModelCloud dependency bug, even incidentally:

1. Immediately capture version, minimal input, expected and actual results.
   Follow upstream rules and open a fix PR with a failing regression. If blocked
   or investigating, immediately file or update the issue with repro and blocker.
   Verify existing fixes on that input and track release.
2. Keep reusable fixes upstream and model policy here. Link upstream work,
   consume the fixed release and retest the original GPT-QModel entry point.
   Document the release condition for removing any temporary workaround.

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
