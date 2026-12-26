---
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
name: gptqmodel-torch-oracle-numerics
description: Validate quantization math, packed formats, and inference kernels against a Torch oracle, including linear bias storage and epilogues. Enforce quantized persistent weight storage for inference, dispatch, and cache changes. Adjudicate near-tie mismatches.
---

# Torch oracle for numerical changes

## At a glance

For changes or audits of quantizers, packers, inference kernels, dispatch,
fusion and weight storage, compare the path with an independent Torch oracle:
same inputs/configuration, separate arithmetic, never the kernel's outputs or
intermediates as expected values. Test boundaries, storage after repeated
forwards, and the [acceptance limits](#acceptance-limits) on target hardware.
Select packers, threads and paths via config/API arguments, not environment
variables. Start in `gptqmodel/{quantization,nn_modules/qlinear}/` and
`gptqmodel_ext/`; fusion and MLX test inventories are listed below.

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
- Verify allowed packed caches invalidate on weight/scale mutation or
  replacement, checkpoint loading, device moves, and dtype casts made before
  the first forward. A dtype cast after a forward must raise
  ([forward dtype contract](../../../contracts/kernel/forward-dtype.md)). Exercise the shared
  explicit-clear contract for inference tensors without version counters.
- Report retained weight/cache bytes and temporary dequantization storage
  alongside accuracy and speed. Distinguish unchanged checkpoint storage,
  additional packed caches, and transient scratch. A historical dense-cache
  benchmark may be shown only as a clearly labeled comparison, never as an
  eligible production optimization.
- Remove violations encountered in the implementation under review. Record
  any remaining audited violations with file references; do not claim that
  documentation alone establishes compliance for every existing kernel.

## Effective weight

Compute the linear map on the original model input. If forward multiplies
`x @ R.T` by `W_stored.T`, the reference in `[out, in]` order is
`W_stored @ R`. Exclude bias, adapters and input-dependent quantization.
For the [TWLA fixture](../../../tests/test_twla.py), reconstruct each entry
as `trit * stored_group_scale + stored_group_shift`. Multiply the matrix
in FP64 by `torch.kron(left.contiguous(), right.T.contiguous())`. Choose
nonsymmetric factors to expose a reversed transpose. Check raw decode
separately where it promises the rotated matrix. Use a tiny fixture for
the explicit Kronecker product.

## Fusion backends

Fusion backend changes must preserve AUTO's native kernel selection. Each newly
admitted kernel needs an explicit native-layout contract and actual-device
numerical tests; a portable substitution or mocked dispatch does not qualify
it. Cover supported activation dtypes, unequal QKV widths, gate/up, native
shape boundaries, workspace and descriptor lifecycle, mutation, direct source
calls, exact packed-weight restoration, and persistent storage. Keep the
kernel inventory and measured device report in
`tests/module_tree/test_fusion_kernel_backends.py` current; unavailable
architectures, dependencies, and formats need explicit coverage reasons.
Model-level fusion eligibility is covered by `gptqmodel-model-plan-tests`.

## Linear bias

Trace the bias from pack or load to the final epilogue for each affected path,
including dispatch and fallbacks. Select regressions from the
[kernel bias examples](references/kernel-bias.md).

- Preserve the registered bias's checkpoint values, dtype, logical shape, and
  column order through loading, `post_init`, forward, and re-save. At pack
  time follow the format's bias storage contract independently of scales and
  activations. Prove exact representability before a required narrowing or
  reject the pack before writing the checkpoint. Derive padded, permuted, or
  converted launch operands without rewriting the registered tensor.
- For FP16/BF16 outputs, keep the floating reduction, scaled product, and
  bias add at FP32 or higher. Scale integer accumulators in that wide
  epilogue. Add the bias once to the complete reduction before the single
  cast to the public output dtype. Reuse `_numerics.py` helpers whose selected
  device and dtype branch preserves this ordering, including under autocast.
- Keep eligible native paths for bias-free and representable cases. A narrow
  launch operand requires an exact value round trip and a native epilogue that
  adds it before rounding. For wider bias, use a supported wide native epilogue
  or add the bias to a wide native result. Exercise the supported fallback or
  explicit rejection when the native path cannot honor the contract.

## Deferred scaling

When a kernel applies a weight scale in an epilogue instead of to the weight,
bound the reduction on the **unscaled** operands. A decoded weight inside the
activation dtype's finite range does not make the unscaled product safe: a
large inverse scale (or a small multiplier) multiplies the stored codes, so an
otherwise finite result can exceed the accumulator's range before the epilogue
divides it back (for example an FP32 reduction feeding a BF16 output). Test an
activation at the top of its dtype range with a scale that decodes the stored
code to an ordinary weight, and require a finite output equal to the
decoded-weight oracle. When the unscaled bound can overflow, move an exact
power-of-two part of the scale before the multiply-add, or take the
scale-before-multiply path, and keep the residual in the wide epilogue.

Test a row containing both large and small activations with an output that
selects the small term. A power-of-two shift can push that term into the
subnormal range or to zero. Also test a finite bias that cancels a product
outside the accumulator's range. Keep enough range through magnitude
restoration, weight scaling, and bias addition to round only the final result.

## Kernel scale operands

Check that every scale handed to a native kernel is representable in the dtype
the kernel reads, not only that the source scale is finite. Converting a stored
inverse scale to a multiplier can overflow the kernel's FP32 operand: a finite
`2**-128` inverse scale has no finite FP32 reciprocal, so the kernel returns
`inf`/`NaN` even when the decoded weight and the final output are representable.
When the transformed multiplier overflows, preserve the activation
quantization contract and bound the decoded weight as well as the final dot
product. For tensor and row scales, reduce the unscaled codes in FP32 and
apply scales and bias in FP64 when a decoded weight can exceed FP32. Cover the
native boundary, a decoded weight outside FP32 with a finite final result,
and a zero row. Check any cached verdict against the live scale payload before
using it during capture or tracing.

For [MXFP8 W8A16](../../../tests/kernels/test_nvfp4_w4a16.py), separate
decode overflow from reduction overflow. Decode E4M3 code `0x7e` as
`448 * 2**(scale_byte - 127)` in FP64. With BF16 inputs, use E8M0 bytes
`246` and `247` with activation `2**-100`. Only the second weight exceeds
FP32. Then keep byte `246` and put `2`, `-2` and `0.25` at indices
`0`, `128` and `255` of an otherwise zero row with `block_k=64`.
The weight fits, but the first product overflows FP32 before cancellation.
Include a unit-scale channel in the same output tile. Compare both channels
exactly after rounding the FP64 result once to BF16.

## Loaded weight range

For a format requiring finite FP32 decode, evaluate selected codes in the
decoder's operation order. Track the range at each FP32 step alongside
the wide reference. In [FITQ](../../../tests/test_qlinear_decode_finite_validation_10630.py),
choose a finite unit that overflows the centered code product before a
zero or tiny row scale is applied. Multiplying the scales together first
can hide that overflow. Conversely, a large unused CPTC table entry can
exceed the bound without affecting any selected value. Check that the
loaded layer still returns the expected finite output in that case.

## Mixed scale and activation precision

A decoder must not narrow stored scales into the activation dtype unless every
stored scale value round-trips through that dtype exactly. A range check alone
accepts a lossy cast, for example BF16 scales with FP16 activations or FP32
scales with half activations. When the activation is wider than the stored
scales, decode at the activation precision rather than the scale dtype.

Test every supported scale/activation dtype pair with an exactly representable
scale and its nearest inexact neighbor, and require the standalone and
integrated entry points to select the same decode dtype and match an independent
wide oracle. Keep the range-safe FP32/FP64 fallback as a separate case.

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

For every changed packer or quantizer, test values exactly at and one
representable input step on each side of relevant rounding thresholds. Also
cover clamp/saturation endpoints, positive and negative values, zero (including
signed zero when its packed bits matter), and scale or zero-point selection ties
when the format has them. Exercise casts used by supported input dtypes. Random
inputs are supplemental; they cannot replace boundary cases.

For AWQ, pair an odd zero point with an exact half-step and a separate
[FP32 false tie](../gptqmodel-regression-test-design/SKILL.md#awq-affine-rounding).
Check the centered quotient before adding the zero point.

For asymmetric GPTQ packing, check code recovery against the supplied grid
and decoded values against the stored scale. Use the [paired FP16 scale
fixtures](../gptqmodel-regression-test-design/SKILL.md#asymmetric-gptq-scale-storage)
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

## MLX kernels

For MLX weight quantizers, packers, and inference kernels, include every
projection in `tests/qwen38_27b_shapes.py`: full-attention Q/K/V/O, fused
linear-attention QKV/O, and MLP gate/up/down. Use the checkpoint's bfloat16
dtype where the kernel supports it. Compare quantization against the independent
Torch oracle over the complete output, including every packed byte or an
individually adjudicated quantizer tie. Compare
inference outputs using the limits above. Benchmark every applicable projection
shape against the corresponding main-branch path with inputs already resident;
report per-shape timings and the aggregation method. Keep small boundary tests
in addition to this model-scale matrix. If a projection or dtype cannot run,
name the specific limitation and cover the closest supported configuration.

For every MLX inference kernel, test FP16 and BF16 activations separately.
Assert `output.dtype == input.dtype` for each supported activation dtype and
compare both outputs against an independent Torch oracle. Keep the FP32
arithmetic comparison separate from the visible-output comparison. Also compare
the visible output with the Torch oracle rounded to the same dtype, so kernel
error can be distinguished from mandatory output rounding. Report both error
measurements; keep `rtol=atol=2e-3` or tighter and do not hide raw-oracle drift
caused by low-precision output rounding.

## Execution paths and failures

Cover each execution path used by the kernel, including native and dense
fallback paths when both exist. If FP16 or BF16 is unsupported, test its
explicit rejection and document the limitation instead of omitting that dtype.

For shape-dependent dispatch, trace the operand that each kernel rounds.
GEMV can consume a scaled operand in FP32 while GEMM stages the folded weight
in FP16. Derive each path's range checks from that operand and compare both
for the [same packed weights and repeated input row](../gptqmodel-regression-test-design/SKILL.md#when-batch-size-changes-where-a-weight-rounds).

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
