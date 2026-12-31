<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Scale searches, routers, kernels, adapters, rounding and ordering

- For [scale searches](../../gptqmodel-quantization-quality/references/storage.md#scale-candidates-and-checkpoint-storage),
  check whether every scoring branch excludes a winning fit whose scale
  fails the packer's storage requirements.
  For [one-sided groups](../../gptqmodel-regression-test-design/references/arithmetic.md#one-sided-affine-groups),
  can distinct inputs collapse after zero-point clamping? Check decoded
  values and the fallback decision for neighboring rows.
- For [token loss](../../gptqmodel-regression-test-design/references/arithmetic.md#token-loss-before-normalization),
  check the range of each partial sum and weighted batch contribution
  before division. Can a finite mean or gradient be lost at either step?
- For stochastic calibration solvers, compare saved candidates on identical
  rows and recompute the returned weight's reported loss on the declared score
  set. Replay the same row stream with different batch boundaries when capture
  promises uniform reservoir sampling.
- For [router precision](../../gptqmodel-regression-test-design/references/arithmetic.md#router-precision),
  check that rounding would erase a gap across the selection boundary and
  that the test observes probabilities even if the selected ID survives.
  For grouped selection, check whether an inactive slot can outrank a
  negative winner and whether correction bias belongs in the returned weight.
- When sibling kernels apply a scale at different stages, check that each
  dispatch predicate bounds the operand its kernel reads. Look for a
  [same-row batch comparison](../../gptqmodel-regression-test-design/references/arithmetic.md#when-batch-size-changes-where-a-weight-rounds)
  that distinguishes an unsafe narrow path from a valid fast path.
- For [blocked GPTQ feedback](../../gptqmodel-regression-test-design/references/arithmetic.md#gptq-feedback-across-a-block-boundary),
  trace the pivot-normalized error through the within-block update and the
  matrix product that updates later columns.
- For [wide arithmetic](../../gptqmodel-regression-test-design/references/arithmetic.md#arithmetic-and-tensor-geometry),
  check which intermediate first overflows or loses a bit. Verify that
  rounding that intermediate early actually fails the assertion.
- For [effective weights](../../gptqmodel-regression-test-design/references/arithmetic.md#effective-weight-in-model-coordinates),
  trace the axes and each fixed transform from packed storage through the
  dense consumer. Would returning the raw rotated matrix fail the test?
- For [linear adapters](../../gptqmodel-regression-test-design/references/linear.md#adapter-application-across-linear-paths),
  trace which helper owns the update on each return. Check that the test
  catches both a repeated empty call and a dropped nonempty result.
- For [embedding dispatch](../../gptqmodel-regression-test-design/references/linear.md#quantized-embedding-lookups),
  ask which operation sees the original token IDs when the output has zero
  columns. Verify that a memory comparison actually reached distinct decoders.
- For [AWQ rounding](../../gptqmodel-regression-test-design/references/arithmetic.md#awq-affine-rounding),
  check that the oracle widens before division and distinguishes a true
  half-step from one created by FP32 division.
- For an affine quantizer-to-packer handoff, verify the saved integer codes
  against the quantizer's selected codes. Use an odd zero point and weights
  exactly half a step from two codes: round-to-even changes if the packer
  moves the integer zero point across the rounding operation.
- When a packer repairs an affine scale, compare the codes the fitter admits
  with those used to justify the repair. Check a [reachable and an excluded
  endpoint](../../gptqmodel-regression-test-design/references/arithmetic.md#asymmetric-gptq-scale-storage).
- Treat an unstable `sort`/`argsort` or a raw `topk` on a quantization path as a
  bug, not a style issue: ties then pick different columns or survivors on CPU
  and CUDA. See the
  [deterministic ordering contract](../../../../contracts/quantization/deterministic-ordering.md).
