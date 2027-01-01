---
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
name: gptqmodel-torch-oracle-numerics
description: Validate quantization math, packed formats, and inference kernels against a Torch oracle, including linear bias storage and epilogues. Enforce quantized persistent weight storage for inference, dispatch, and cache changes. Adjudicate near-tie mismatches.
---

# Torch oracle for numerical changes

## At a glance

- **Kernel implementations must use custom CUDA, HIP, or a target SDK's
  low-level native APIs.** Use PyTorch only as an independent numerical
  oracle for kernel math. Framework bindings may validate metadata, allocate
  tensors, select devices and streams, and launch native code.
- No Triton or Gluon kernels, wrappers, generated implementations, dependencies,
  or fallback routes. Do not implement production kernels by composing PyTorch
  operations or compiling them with Inductor. Apply this rule to new kernels,
  replacements, optimizations and fallbacks. Migrate touched legacy kernels
  to a native implementation. Leave unrelated legacy code out of scope.
- Prefix every GPTQModel-owned native GPU kernel entry with
  `cutlass_`, including kernels unrelated to CUTLASS. For native, generated,
  embedded and standalone
  sources run `python scripts/prefix_kernels.py --write`, review callers and
  verify with `python scripts/prefix_kernels.py`. Keep host APIs unchanged.
- Check a compiled symbol against [the naming contract](../../../docs/kernel-names.md).
  A `cutlass_` name alone proves neither library usage nor speedup.

For changes or audits of quantizers, packers, inference kernels, dispatch,
fusion and weight storage, compare the path with an independent Torch oracle:
same inputs/configuration, separate arithmetic, never the kernel's outputs or
intermediates as expected values. Test boundaries, storage after repeated
forwards, and the [acceptance limits](#acceptance-limits) on target hardware.
Select packers, threads and paths via config/API arguments, not environment
variables. Start in `gptqmodel/{quantization,nn_modules/qlinear}/` and
`gptqmodel_ext/`; see [fusion](references/weights.md#fusion-backends) and [MLX](references/mlx.md) inventories.

## Persistent inference weight storage

The repository-wide storage rule in `AGENTS.md` is an acceptance gate for all
quantization methods and all inference backends and devices. Temporary
dequantization for the current computation is allowed; moving an expanded
cache to another device, marking it non-persistent, or hiding it behind an
opt-in flag does not make it allowed. After an operation
finishes consuming temporary weights, no inference-owned reference may retain
a dense, dequantized, or expanded copy for reuse. Apply the gate to optimized
and fallback paths, eager execution, JIT/compiled execution, warmup, and
optional configurations. Disabling a prohibited cache by default is not a fix;
environment flags and public opt-in APIs are not exceptions.

Judge storage by representation and lifetime, not names or dtypes. Native
quantized weights, packed alternate layouts, scales, zero points, format
codebooks, and indexing metadata may persist. Full-layer unpacked INT4 codes
stored as INT8, or reconstructed FP16/BF16/FP32 weights, may not. This rule is
about expanded weight copies, not ordinary activation/KV caches or weights
already stored in their native quantized format.

Keep dequantized scratch local to its consuming computation, preferably in
bounded tiles. Release references once all consuming work completes, including
asynchronous work. Do not retain it in module attributes, buffers, containers,
closures, global/thread-local caches, compiled graph constants, or backend
objects. `persistent=False`, detaching a tensor, offloading it to CPU, and
changing its precision do not change its lifetime. Allocator-reserved free
memory is not a live weight cache; do not add per-forward allocator flushes.
Explicit export/dequantization APIs and independent test oracles may return
dense tensors to callers without installing them as inference caches.

For changed inference/storage paths:

- Inspect persistent state after the first and repeated forwards, including
  each supported fallback and opt-in path. Add targeted regression coverage
  that demonstrates no dense/expanded weight is retained; do not only check a
  cache's name or serialization behavior.
- For inference-only Torch paths, drive a forward in grad mode with an
  activation that requires gradients. Use saved tensor hooks to check that
  autograd retains no decoded weights on either the single-tile or tiled path.
- Verify allowed packed caches invalidate on weight/scale mutation or
  replacement, checkpoint loading, device moves, and dtype casts made before
  the first forward. A dtype cast after a forward must raise
  ([forward dtype contract](../../../contracts/kernel/forward-dtype.md)). Exercise the shared
  explicit-clear contract for inference tensors without version counters.
- Apply the same invalidation rule to quantization-time derived caches (for
  example, a sanitized grid keyed on fitted scale/zero buffers): key on tensor
  identity plus version counters, and rebuild without caching when a source
  tensor has no version counter.
- Report retained weight/cache bytes and temporary dequantization storage
  alongside accuracy and speed. Distinguish unchanged checkpoint storage,
  additional packed caches, and transient scratch. A historical dense-cache
  benchmark may be shown only as a clearly labeled comparison, never as an
  eligible production optimization.
- Remove violations encountered in the implementation under review. Record
  any remaining audited violations with file references; do not claim that
  documentation alone establishes compliance for every existing kernel.

Read every applicable procedure before working on these paths.

- [Effective weights and fusion](references/weights.md)
- [Bias, deferred scaling, scale operands, loaded range and mixed precision](references/epilogues.md)

## Acceptance limits

- **Quantization:** Packed codes, indices, and other discrete outputs must match
  exactly except for adjudicated floating-point rounding ties described below.
  Floating quantization outputs must satisfy both relative and absolute
  tolerances of `1e-6` or tighter away from those ties. For scale-dependent matrix intermediates such
  as Hessians, apply the `1e-6` limit to normalized matrix error
  `||actual - oracle|| / ||oracle||`, and check for nonfinite values. Use a
  float64 Torch oracle for accumulated matrices when float32 accumulation
  error would consume the allowed tolerance.
- **Inference:** Floating outputs may use relative and absolute tolerances up to
  `2e-3`. Discrete outputs, including selected token IDs, must match exactly
  when the test fixes sampling and tie behavior.

## Quantization boundary cases

For [pack validation](../gptqmodel-regression-test-design/references/packed-validation.md#rejected-pack-and-retry),
change the first buffer and invalidate a later field in the same call.
Verify rejection preserves the destination and a valid retry succeeds.

For every changed packer or quantizer, test values exactly at and one
representable input step on each side of relevant rounding thresholds. Also
cover clamp/saturation endpoints, positive and negative values, zero (including
signed zero when its packed bits matter), and scale or zero-point selection ties
when the format has them. Exercise casts used by supported input dtypes. Random
inputs are supplemental; they cannot replace boundary cases.

For AWQ, pair an odd zero point with an exact half-step and a separate
[FP32 false tie](../gptqmodel-regression-test-design/references/arithmetic.md#awq-affine-rounding).
Check the centered quotient before adding the zero point.

For asymmetric GPTQ packing, check code recovery against the supplied grid
and decoded values against the stored scale. Use the [paired FP16 scale
fixtures](../gptqmodel-regression-test-design/references/arithmetic.md#asymmetric-gptq-scale-storage)
to catch both a missed overflow and a scale lowered for an unreachable code.

For a power-of-two block scale, test adjacent peaks across an exponent
boundary as well as across a code midpoint. Include the minimum encoded scale
and compare packed bytes for a small nonzero block and a power-of-two-rescaled
control. A rounded logarithm can pick the next exponent, and reciprocal-based
normalization can lose a representable scale when it is subnormal.

Compare complete packed bytes or codes with the independent Torch oracle.
Reproduce any *specified* format precision and tie rule exactly: a packer with
defined bytes cannot claim a rounding exception. For iterative quantizers that
do not specify bitwise equivalence to Torch, investigate each code mismatch
before rejecting a path or replacing GPU arithmetic with a slower Torch-matching
operation. Trace the pre-rounding value, scale, zero point, and preceding
updates; measure its distance in code units from the half-step. Adjudicate
suspected ties with independent higher-precision arithmetic on the same source
values and Hessian, including their actual stored precision. A one-ULP change
may flip a code at a true half-step without indicating an inaccurate kernel.
Check that mismatches away from proven ties still meet the exact-code and
`1e-6` floating limits. Keep explicit threshold-neighbor and endpoint tests;
do not turn a broad numerical tolerance into a blanket code exception.
Report total mismatches, adjudicated tie mismatches, maximum output drift,
maximum floating drift away from ties, and the reference precision in the PR.

For integer reductions or offset products, derive the last safe size from
the operand bounds and intermediate dtype. Test it and the first overflowing
size against an independently widened oracle (widen **before** multiplying).
For reductions use same-sign extremal terms so cancellation cannot hide wrap;
check the scaled public output as well as the [raw sum](../../../tests/test_qqq_jit.py).
For offsets, probe the index arithmetic without allocating an oversized tensor.

## Deterministic ordering

Follow the [deterministic ordering contract](../../../contracts/quantization/deterministic-ordering.md)
for any column permutation, `g_idx` layout, candidate pool or beam search:

- Write `torch.sort(..., stable=True)` / `torch.argsort(..., stable=True)`,
  including value-only sorts and permutation inverses. Never use `torch.topk`
  for a quantization decision; use `deterministic_topk`. It equals a stable
  sort's first `k` on every device and costs about one extra candidate over
  native `topk`.
- Do not break ties with `eps * index` or jitter. Zero ties survive scaling,
  and a float offset can reorder nearly equal values.
- Test with ties: all-equal, few levels, `0.0`/`-0.0`, `inf` masks, and for
  top-k, ties straddling position `k`. Compare CPU and CUDA indices with
  `torch.equal`. Random-only inputs do not test this.
- For [GAR permutations](../../../tests/test_gar_local_perm_stability.py),
  use a width below one group and a width with a partial tail. Compose
  both an empty list and a zero-group tensor, check the identity tail and
  reject nonpositive group sizes even for empty inputs. Test `invert_perm`
  directly with a non-self-inverse permutation such as `[2, 0, 1]` in
  int16, int32 and int64. Composition produces long indices, which can hide
  a dtype bug. Check dtype and device separately from
  `inv[perm.long()]` equaling the identity.
- Report the speed against the replaced call. If a deterministic path costs
  more than a few percent of the enclosing quantization step, change the
  approach (for example, redo only the rows that have ties) instead of
  accepting the slowdown.

## Running and reporting

Use representative sizes and supported dtypes. Synchronize asynchronous
backends before reading results or timing them. Run the tests on the target
hardware. Report the tested shapes, dtypes, tolerances, observed errors, and
benchmark method in the pull request.

Read every applicable procedure before working on these paths.

- [MLX kernel verification](references/mlx.md)

## Execution paths and failures

Cover each execution path used by the kernel, including native and dense
fallback paths when both exist. If FP16 or BF16 is unsupported, test its
explicit rejection and document the limitation instead of omitting that dtype.

For shape-dependent dispatch, trace the operand that each kernel rounds.
GEMV can consume a scaled operand in FP32 while GEMM stages the folded weight
in FP16. Derive each path's range checks from that operand and compare both
for the [same packed weights and repeated input row](../gptqmodel-regression-test-design/references/arithmetic.md#when-batch-size-changes-where-a-weight-rounds).

Every fused or specialized fast path must also gate on autograd. When
`torch.is_grad_enabled()` and any differentiable operand (activation, scale,
bias, adapter, or rotation parameter) requires grad, either register a correct
backward or fall back to the differentiable path. A cached dispatch verdict
must include grad mode and the relevant `requires_grad` flags in its key, and
its regression must warm the cache under `torch.no_grad()`, then assert the
grad-enabled forward produces the expected gradients on every operand.

For a graph-capture claim, warm up the actual format on device, capture, then
replay with changed input and compare with eager output. A compile trace alone
is not capture evidence. Check the negative dispatch case too: a per-format
probe may narrow support, never re-enable a subclass that opted out. See the
[GGUF capture tests](../../../tests/kernels/test_gguf_kquant_graph_capture_5014.py).

If an optimized path exceeds a limit, investigate the numerical cause before
changing it. Fix genuine arithmetic or format errors and rerun the A/B tests.
Record unresolved mismatches as merge blockers; retain a faster accurate path
when only proven natural rounding ties differ, with the evidence above.
