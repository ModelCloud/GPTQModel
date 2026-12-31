<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Quantization contract: deterministic ordering

Quantization often has to *order* or *select* values: `desc_act` and
group-aware column permutations, `g_idx` layouts, beam-search survivors,
candidate pools. When two keys are equal, the result must not depend on the
device, the backend algorithm or the torch build.

`torch.topk`, and `torch.sort`/`argsort` without `stable=True`, leave the order
of equal keys unspecified. CPU and CUDA really do return different orders, and
the PyTorch docs allow it. Exact ties are common, not rare: dead columns give
zero Hessian diagonals, masked branches cost `inf`, and quantized grids share
levels. One unstable call is enough for the same calibration data to produce
two different checkpoints (#6817: GAR local permutation; FITQ beam survivors).

## Rule

- **O1. Ties resolve by position.** Wherever an order or a selected set can
  reach checkpoint contents, a kernel layout, or a later quantization decision,
  equal keys keep their index order: the result equals a stable sort.
- **O2. Sorts are stable.** Every `torch.sort`, `torch.argsort` and
  `Tensor.sort`/`argsort` in `gptqmodel/{quantization,looper,utils,nn_modules,exllamav3}`
  passes `stable=True`, including value-only and permutation-inverting sorts,
  so the rule needs no case-by-case judgment. NumPy uses `kind="stable"`.
- **O3. Top-k is deterministic.** Use
  [`deterministic_topk`](../../gptqmodel/utils/deterministic_order.py), which
  returns the first `k` entries of a stable sort on every device. Float64
  inputs stably sort signed integer value keys at full precision. Both zeros
  share a key, and all NaNs share a key above positive infinity. Do not
  hand-roll unique keys or epsilon offsets: index-scaled epsilons fail on zero
  ties and change order between nearly equal values.
- **O4. Same inputs, same order.** The contract covers bit-identical inputs.
  It does not promise that CPU and CUDA *compute* the same Hessian; it promises
  that equal keys never decide by device.

## Violations

- `torch.topk` or `.topk` in scope, unless listed below.
- `sort`/`argsort` without `stable=True` in scope.
- Breaking a tie with float arithmetic (`x - i * eps`, random jitter) instead of
  an exact index tie-break.
- A test that compares CPU and CUDA orders only on random, tie-free inputs.

## Allowed

- A raw `topk` whose keys are unique by construction (for example
  `exllamav3/r4nx.py` packs cost bits and state into one int64).
- A raw `topk` that must reproduce a model's own forward: MoE routers and their
  recovery replays. They mirror upstream semantics, and the model ports under
  `gptqmodel/models` are out of scope.
- CPU-only selection over seeded fp64 random priorities (AWQ reservoirs),
  diagnostics, warmups, and training losses that use the set but not its order.

Each allowed raw `topk` is listed with its reason in
`RAW_TOPK_ALLOWED` in `tests/test_sort_determinism_contract.py`. Adding one
needs the same review as a contract change.

## Enforcement

- `tests/test_sort_determinism_contract.py` parses the in-scope sources and
  fails on any sort without `stable=True` and any raw `topk` not in the reviewed
  allowlist. It also fails when an allowlisted site disappears, so the list
  cannot go stale.
- `tests/test_deterministic_order.py` checks `deterministic_topk` against a
  CPU stable sort on CPU and CUDA: random, few-level, signed-zero, `inf`-masked
  and NaN inputs, both directions, any `dim`, fp16/bf16/fp32/fp64. For fp64,
  exercise distinct NaN signs and payloads on wide rows.

## Tests for new ordering code

- Use tie-heavy inputs: all-equal, a few levels, zeros mixed with `-0.0`, `inf`
  masks. Random floats almost never tie and prove nothing.
- Compare CPU and CUDA results with `torch.equal` on the indices, not only on
  the values.
- For a top-k, put ties across the k-th position so the selected *set*, and
  not only its order, depends on the tie-break.
- Measure speed against the code it replaces. `deterministic_topk` costs about
  one extra candidate over native `topk` when there are no ties at the boundary.
  A full stable sort or an int64-key `topk` over a large row is several times
  slower; keep those for rows that need them.
