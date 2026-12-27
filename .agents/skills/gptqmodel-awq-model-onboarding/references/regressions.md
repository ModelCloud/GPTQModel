<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Required regression evidence for every AWQ change

## 4. Required regression evidence

Add model-specific tests in the same PR; do not just rerun generic tests.
Cover each applicable row below, or explain precisely why it is inapplicable.

| Invariant | Required evidence |
| --- | --- |
| Native ownership and grouping | Real model class plus normal conversion, live `state_dict()` owners, paths/tags and aliases/variants per the model-plan skill; compare inferred groups with native forward relationships. |
| Neutral final folds | For every usable group, apply non-unit, non-uniform channel scales **without quantization**, compare full decoder/model outputs with a fresh native baseline, and restore state between groups. A local target-only comparison misses omitted siblings. Assert groups were actually exercised; zero groups is not a preservation pass. |
| Neutral candidate search | With identity quantization, every candidate preserves outputs and router logits/selected experts. Check intermediate candidates, not only the selected scale or final fold. |
| Correct search objective | Compare candidate losses/selected scales with a separately transformed computation using actual quantization and all affected branches. The oracle must not call the search implementation to generate expected values. |
| Complete replay | Verify every declared target executes. Include a negative incomplete-branch/unobserved-expert case and assert configured fallback/error; do not disable observation guards to make MoE tests pass. |
| Context and chunk parity | Compare replay with native forwards and candidate loss/selected scale across chunked and legacy search, unchunked and micro-batched replay, distinct per-sample padding, head layouts and partial final chunks. Perturb future tokens and check earlier causal outputs remain unchanged. |
| Rollback | Inject reference, quantizer and candidate-forward failures; assert exact weight restoration and hook cleanup on success and failure. |
| Unsafe/ambiguous cases | Regress wrong-source width collisions, nonlinear/residual boundaries, conflicting sources, overlapping/tied targets, and filtering that could hide conflicts where relevant to the model/change. |
| Safe degradation | Test permitted fallback and `fallback=None`, plus architecture-level no-group modes. Confirm **all** supported linears still quantize and pack; empty groups must not finalize an unquantized layer. |

Use non-degenerate inputs, non-identity scales, deterministic seeds, native
evaluation mode, and dtype-appropriate measured tolerances. Include FP32 and
supported low-precision replay dtypes where applicable; use the numerical
oracle skill for quantization-math changes. Tiny native configs need no trained
checkpoint download for these invariants. Generation or low perplexity alone
does not replace them; checkpoint smoke tests are complementary evidence.

Useful working references (extend the relevant patterns, not their expected
outputs):

- Vary capture coverage independently of fold membership. On a tiny shared
  source, hand-list its live readers and the projections selected for packing.
  Omit a dynamic-excluded reader's key, then exercise an eligible reader with
  zero captured rows. Include a seeded-empty MoE root with a captured sibling
  when testing expert groups. Check the affected planner's search input and
  the full compensation set for any surviving fold. Use the full-capture case
  as a positive control and a config-disabled zero-element source as a
  structural drop. See the [excluded-reader](../../../../tests/module_tree/test_awq_dynamic_excluded_reader.py)
  and [empty-root](../../../../tests/test_awq_declaration_empty_capture.py) fixtures.
- Carry the sparse capture into clipping and packing. Keep an independent
  fully covered group active so a whole-layer fallback cannot hide a missing
  clip input. With clipping enabled and fallback permitted, check which
  weights were clipped, that the excluded reader stays dense, and that every
  selected projection has its format's packed payload and runs a forward.
  Test a missing key and a present zero-row tensor at the clip boundary.
  See the [clip-search fixtures](../../../../tests/test_awq_clip_empty_feature_4679.py).
- When narrowing a generic group, assert the exact surviving producers and
  consumers on each affected variant. A loop that checks neutrality for every
  emitted group also passes for an empty plan. Run a known unsafe group on a
  disposable layer with nonuniform scales and check that the full output
  changes. PanGu's top query and Inkling's post-attention norm are
  worked examples.
- `tests/module_tree/test_awq_relationships.py`: native full-output neutral
  folds, parallel branches, nonlinear boundaries, nested/shared consumers.
- `tests/test_awq_scale_search_safety.py`: identity candidates, independent
  folded-model objective, rollback, observation, and pre-filter conflicts.
- `tests/test_awq_moe_router_scaling.py`: real MoE routing and compensation.
- `tests/test_bloom_awq_replay.py` and
  `tests/module_tree/test_bloom_awq_relationships.py`: native causal/padding
  context, packed-head chunking, residual variants, and CPU quantization.

Run the new/updated model-specific tests **and** this CPU regression baseline:

```bash
python -m pytest -q \
  tests/test_awq_scale_search_safety.py \
  tests/test_awq_moe_router_scaling.py \
  tests/test_awq_empty_groups.py \
  tests/test_awq_position_kwargs.py \
  tests/test_awq_scale_search_memory.py \
  tests/test_bloom_awq_replay.py \
  tests/module_tree/test_awq_relationships.py \
  tests/module_tree/test_bloom_awq_relationships.py \
  tests/module_tree/test_registered_module_plans.py \
  tests/module_tree/test_definition_subset_ordering.py
```

Run additional affected folding, norm, scaling-group, and math tests as needed.
Record interpreter/dependency versions, exact commands, pass/skip counts, test
nodes, and coverage limits. CPU is sufficient for these structural/native
replay invariants; it does not qualify a GPU kernel. An unavailable modeling
implementation may skip with a precise reason, but registry checks still run
and the skipped variant is **unverified**, not AWQ-qualified.
