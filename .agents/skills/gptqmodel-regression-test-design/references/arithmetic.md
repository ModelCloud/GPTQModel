<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Tensor geometry, router precision, effective weights, AWQ, GPTQ and rounding

### Arithmetic and tensor geometry

Use the [numerical oracle](../../gptqmodel-torch-oracle-numerics/SKILL.md)
for discrete codes, cast order, fusion, bias and acceptance limits. For
calibration objectives and candidate ranking, use the
[quantization quality skill](../../gptqmodel-quantization-quality/SKILL.md).

- For bitwise parity between native solvers, verify pivot order, explicit
  fused operations under each entry point's build flags, and the diagonal
  epilogue. Use a cancellation residual and a finite quotient whose
  precomputed reciprocal overflows or becomes subnormal. Call the native
  entry points directly so a library fallback cannot satisfy the test.
- Follow source → fit → stored fields → decoded output. Test the last
  representable value, its first unrepresentable neighbor, and exact zero.
  Put opposite finite extrema in one group to expose span overflow. For tiny
  signals, measure relative error so a collapsed tile cannot pass.
- Isolate where a finite result can be lost. Exercise [decode and reduction
  overflow](../../gptqmodel-torch-oracle-numerics/references/epilogues.md#kernel-scale-operands)
  separately. For [wide bias](../../gptqmodel-torch-oracle-numerics/references/kernel-bias.md#reduction-and-dispatch),
  put the low bits in the bias and then in the dot product.
- For refits, choose a candidate that improves the wide objective but fails
  after storage rounding. Split a group across processing blocks to expose
  stale updates. Compare packed codes and replay with an independent serial
  solve. For a trellis, compare traceback from the final transition.
- Corrupt a single packed field in the second block and verify the adjacent
  block independently. For nearest-code searches, reverse an exact match and
  a one-ULP neighbor. Exercise ties separately.
- Vary stride, tile boundary and partition count at the public wrapper. Check
  actual dispatch, retained storage, output shape and dtype. For folding or
  fusion, compare with the unfused reference before and after storage rounding
  and verify rollback on rejection.
- For routed experts stored in weight banks, repeat a fixed routing pattern
  at different token counts. Check growth in temporary allocations against
  the routed activation shapes, routing indices, and backend workspace.
  Advanced indexing into the weight bank can allocate a full projection per
  routing slot. Use peak live allocated bytes for a peak-workspace claim.
- For [float64 work on MPS](../../gptqmodel-device-families/SKILL.md#float64-work-on-mps),
  exercise the recheck or indexed product after the CPU calculation. A CPU-only
  comparison hides operands left on different devices.
- Vary [ambient autocast](../../gptqmodel-quantization-quality/references/capture.md#ambient-autocast-during-capture-and-solve)
  independently during first capture, later accumulation and solve. Check
  moment values and selected codes. FP32 storage can hide a rounded product.
- For [per-device reductions](../../gptqmodel-quantization-quality/references/capture.md#per-device-calibration-reductions),
  permute arrival with fixed partials. Prove an unordered sum loses a
  residual and check each statistic where the solver consumes it.
- For [row-normalized codebooks](../../gptqmodel-quantization-quality/references/codebooks.md#row-normalized-codebook-fitting),
  use a ranking reversal to test assignment and a single cluster with
  unequal member scales to isolate the centroid update.

#### Partitioned attention

Compare with one dense FP32 softmax over all keys. Force the split and
check the output on both sides of the boundary.

- For [query chunks](../../../../tests/test_qep_qesc_memory.py), use a
  nonconstant key bias with a singleton query axis and one excluded key.
  Compare every query with the explicitly expanded reference. Repeat
  with a query-dependent mask so always reusing the first row also fails.
- For [KV pages](../../../../tests/test_paged_kv.py), split 17 equal scores
  into 16 and 1 with values 0 through 16. Add `torch.finfo(torch.float32).min`
  to every score. The expected mean is 8. FP32 can round each page's
  log-sum-exp back to its maximum and lose the token count. Separately
  exclude the first page with a Boolean mask and require the tail value.

#### Token loss before normalization

Make the FP32 sum overflow while the token mean fits. For example, two
losses of `2**127` have a finite mean and an unrepresentable FP32 sum.
Confirm both conditions independently. Compare the public loss with an
FP64 oracle that widens before squaring and weights each batch by its
token count. Split the same tokens into unequal batches with different
means to catch averaging batch means equally.

For [ReCast](../../../../tests/test_recast_solver.py), compare gradients
for predictions and targets too. Exercise the [batch accumulator](../../../../tests/test_recast_e2e.py)
separately with a single batch loss that exceeds FP32 before averaging
with a zero-loss batch. For [ResComp and Qronos](../../../../tests/test_token_loss_scaling.py),
scale both calibration streams by the same power of two. Check identical
reconstruction and quadratic loss scaling with a full block and a short
final block. Include an ordinary finite control and check the documented
error or retry path for genuinely non-finite loss.

#### Router precision

Fixed expert IDs bypass selection. For [Gemma 4 routing](../../../../tests/test_gemma4_router_precision.py),
choose two BF16 logits near 0 and 0.001 with one winner. Verify independently
that FP32 softmax preserves the gap and casting its probabilities to BF16
collapses it. Check the probability gap, selected ID and normalized weight
through the real router. A tie can pick the right ID by chance. Swap the
logits and require the winner to switch. Follow the model's selection rules
for actual ties. For the expert-parallel combine, reverse two expert slots
with opposite outputs and unequal FP32 weights. Check the residual after
restoring slot order and the returned expert dtype.

For teacher-mask calibration with direct logits and precomputed top-k inputs,
rank in the teacher/source precision and cast only the selected values to the
optimizer precision. Test both public paths on adjacent FP64 values, exact
ties, and chunk boundaries; compare selected indices, loss, and updated
weights. Casting the full logits tensor to compute dtype first can collapse
adjacent values into a tie and select a different expert.

For bounded calibration replay, include raw and precomputed teacher
targets. Measure peak live bytes by device with the original captures
excluded. Use a batch larger than the validation chunk and multiple CPU
batches feeding a device solver. This catches whole-batch validation
temporaries and per-batch device masks that accumulate before solving.

For [grouped selection](../../../../tests/test_grouped_router_selection.py),
make **every corrected score negative**. With two groups of two, keep one
group and select two experts. Use corrected scores `[-0.1, -0.4, -0.7, -0.8]`
and swap the groups on a second token. For hard exclusion, expect IDs
`{0, 1}` then `{2, 3}`. Filling inactive slots with zero selects the opposite
group. Check the pinned policy separately for families that specify zero fill.
Choose unequal raw probabilities and verify the weight paired with each ID
from the model's raw or corrected scores, normalization and scale. Compare
native, standalone and [defused dispatch](../../../../tests/test_glm_group_routing.py)
against those expectations with distinct expert outputs. For a keep-all
control, swap the two middle scores and require a winner from each group.

#### Effective weight in model coordinates

A correct forward can bypass `effective_weight()` entirely. Call it on each
concrete packed class used for dense reconstruction. Choose unequal input
and output widths and check the documented axes before comparing values.
[TWLA](../../../../tests/test_twla.py) returns `[out, in]` and
[SINQ](../../../../tests/test_sinq.py) returns `[in, out]`. Check the next
consumer's projection or weight error against the same independent matrix.

Pair a nonidentity rotation or nonuniform column scale with an identity
control. Build the [model-frame oracle](../../gptqmodel-torch-oracle-numerics/references/weights.md#effective-weight)
from stored values. Prove omitting the transform changes the expected
result. With activation quantization and adapters disabled, compare the
bias-free forward on the original input with the dense projection.
When [activation precision](../../../../tests/test_effective_weight_10629.py)
is configurable, vary it on fresh modules with identical weight payloads
and require the same effective weight.

#### One-sided affine groups

A bounded integer zero point forces zero into the representable interval.
Fitting only the observed span can collapse distinct weights onto one code.
Use separate full groups `[10, 20]` and `[-20, -10]` at two bits. Zero
padding can accidentally supply the missing endpoint.

- For [TesseraQ](../../../../tests/test_tesseraq_math.py) with scale refinement
  off, expect scale `20 / 3` rounded to storage and zero points 0 and 3
  respectively. Check distinct codes within each group and decode them
  independently with `scale * (code - zero)`. The outer endpoint should
  reconstruct within storage rounding error. Repeat as a short tail.
- For [TSGO literal search](../../../../tests/test_tsgo.py), compare the
  one-sided winner with independent affine candidate enumeration using the
  stored scale and the same objective. Include a zero endpoint. Keep a
  mixed-sign group `[-3, 4]` in the same batch and assert its literal zero
  point stays 0. This catches a fallback applied to every row.

#### AWQ affine rounding

Use two INT4 groups to separate rounding order from quotient precision.
Pad with zeros to a supported group size. Derive the scale from the extrema
in wide arithmetic, round it to storage, then divide by that stored value.

- **True ties.** With extrema `[-7, 8]`, scale 1 and zero point 7, both
  `-0.5` and `0.5` encode as 7. Rounding after adding the odd zero point
  gives 6 and 8. Include the next representable input outward on each side.
- **False tie.** With FP32 extrema `[0, 17.934118270874023]`, the stored
  scale is `1.1956079006195068`. For `5.38023567199707`, assert that FP32
  division gives 4.5 while widening both operands first gives a value above
  4.5. Expect code 5. Mirror the sign and include both adjacent FP32 inputs.

Compare exact scales, packed zeros and weight words with an independent
oracle for each affected standalone and module packer. Agreement between
two paths sharing a rounding helper can hide the same error. For range
repair, check the endpoint after decode in the storage dtype. A wide product
just above the dtype maximum can still round to a finite endpoint.
See the [affine grid](../../../../tests/test_awq_affine_range.py) and
[endpoint](../../../../tests/test_standalone_awq_codec.py) fixtures.

#### GPTQ feedback across a block boundary

Use a non-unit inverse-Hessian pivot and a nonzero off-block factor.
Place the next block's first weight close enough to a code midpoint that
propagating the raw residual instead of the pivot-normalized error selects
a different code. Compare single-column and multi-column blocks with an
independent sequential Torch oracle on the same frozen grid.

#### Asymmetric GPTQ scale storage

Pair two INT4 grids with zero point 0 that round to the same FP16 scale, 4368.
The fitted FP32 scale determines code recovery. The stored scale determines
the value those codes decode to.

| Supplied FP32 scale | Largest admissible code for FP16 replay | Expected stored scale |
| --- | --- | --- |
| `65504 / 15` rounded to FP32 | 15 | 4364, since `15 * 4368` overflows FP16 |
| `4366.93359375` | 14 | 4368, since the fitter already excluded code 15 |

Through each affected packer, assert the exact stored scale and unpacked codes,
then decode a selected row. Include an input near a code threshold: 6549 on
the supplied first grid selects code 1, while using 4364 to recover it selects
code 2. Mirror the sign with zero point 15. For bounded grids, also exercise
an interior code whose product overflows after the scale cast. Derive the
expected codes independently of the production bound helper. See the
[asymmetric scale storage fixtures](../../../../tests/test_gptq_asym_scale_storage_overflow.py).

#### When batch size changes where a weight rounds

Keep the packed module and activation dtype fixed. Repeat one input row across
the batch sizes that select GEMV, GEMM or a fallback. Compare every output row
with the same independent wide dot product, rounded to the promised output
dtype. On the target device, observe which implementation ran. Include an
ordinary scale that still takes the fast path so that forcing every call
through the fallback fails the test.

Choose scales from the operand each path narrows. In uniform SINQ, an affine
weight of `2**-24` times a column scale of `0.5` folds to `2**-25`, which
rounds to zero in FP16. With 2048 such terms and an activation of 512, the
expected output is exactly `1/32`. Moving the scale one FP32 step above 0.5
makes premature narrowing round *up* to the smallest FP16 subnormal. Both
wrong answers are finite. Check exact values for this fixture and exercise
the separate lower bound used by the dispatcher.
See the [SINQ CPU fixtures](../../../../tests/test_sinq.py) and
[device batch comparison](../../../../tests/test_sinq_gpu.py).

At the upper end, pair the target dtype's overflow midpoint with the preceding
value in the source dtype. Multiply by a small activation so both correct
outputs fit, and include a zero row to expose `0 * inf`. A conservative
payload bound can send both boundary cases to the wide path. Use a separate
in-range payload for the fast-path control, as in the
[BF16 block-decode tests](../../../../tests/test_fp8_block_bf16_range.py).

#### Mixed scale and activation precision

When a packed decoder's stored scale dtype can differ from the activation
dtype, test every supported scale/activation pair and require the standalone
and integrated paths to choose the same decode dtype. Include a scale value
that round-trips through the activation dtype exactly and its nearest inexact
neighbor; a range-only check accepts the lossy neighbor. When the activation is
wider than the scales, require decoding at the activation precision. Compare
both paths with an independent wide oracle and keep a separate range-overflow
case for the FP32/FP64 fallback.

Call the full forward on each runtime with a low bit that would disappear if
the input were rounded before decode dtype selection. Use a fresh module per
activation dtype as required by the [forward dtype contract](../../../../contracts/kernel/forward-dtype.md).
