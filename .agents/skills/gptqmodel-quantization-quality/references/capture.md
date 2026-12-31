<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Autocast, Hessian resumption and per-device reductions

## Revising a cached prefix

When quantization updates a prefix block's grids, refresh the cached inputs of
every subsequent block in the active window before advancing it. Test with a
window wider than one block and verify the next window's cached anchor against
an independent forward through the updated packed prefix. Checking only the
current block input leaves stale intermediate inputs undetected.

## Replay of packed projections

When later calibration consumes a quantized projection, compare replay output
with the deployed packed forward on the same input and source dtype. Use a
decoded weight that rounds in the source dtype and a bias that cancels most of
the projection, so early rounding changes the next layer's calibration input.
Exercise active activation quantization and a weight-only control. For replay
on replicas, verify the replica supplies the projection and calls its own
capture hook. See the [RPTQ replay test](../../../../tests/test_rptq.py).

## Ambient autocast during capture and solve

Autocast can narrow a matrix product even with FP32 inputs and FP32 storage.
For the column `X = [[1], [1.0625]]`, the raw Gram entry is `2.12890625`.
Widening a BF16 result gives `2.125`. Use a sensitive column alongside
correlated channels and a nonzero teacher residual when testing correction.

- **Capture.** From fresh state, run the same two batches with autocast off,
  then enabled only for the first batch and only for the second. Exercise
  [initial allocation](../../../../tests/test_gptq_hessian_pipeline.py) and
  [later accumulation](../../../../tests/test_gsq_qqq_activation_contract.py).
  Check counts and working dtypes. Compare each Gram or cross moment with
  FP64 products of the actual operands using the method's normalization.
- **Solve.** Repeat identical captures with autocast off. Enable BF16
  autocast only around one solve on a supported device. Hold the seed,
  backend and input dtype fixed. For a deterministic solve compare codes,
  stored scales and replay weights exactly against the disabled run.
  Exercise feedback across a block boundary. If refinement or retry moves
  devices, test the destination's autocast scope too. The
  [native correction tests](../../../../tests/test_gptaq_foem_batch.py) isolate both stages.

## Per-sample gradients for routed projections

For an empirical Fisher averaged over samples with a loss, a sample that
bypasses a projection contributes a zero gradient. Test one routed sample
alone, then add an equally weighted bypassed sample. The second diagonal must
be half of the first. Track whether a projection was ever observed separately
from the denominator so an unexercised projection can still be diagnosed.

For a projection invoked more than once in a sample, sum its gradient
contributions before applying the salience transform. Exercise a shared
projection whose two calls contribute opposing gradients. Its salience must
be zero after the contributions cancel.

When replaying the same batches for projection groups, snapshot token buffers
before advancing an iterator that can reuse them. Start each group from the
same mutable model state. For dynamic RoPE, test two increasing sequence
lengths above the original context and compare with single-pass collection.
After both paths, compare logits on the shorter sequence to catch cache
changes that affect the next forward even when all Fishers match.

## Resuming Hessian capture

A correct row count can accompany a sum containing only the last batch.
For solvers that support continued capture, resume on the original task.
Where adoption is supported, repeat on a follower that adopts A before B.

1. Use unequal batches A and B of small integer rows with distinct nonzero
   off-diagonal Gram entries. Materialize A twice and check both reads
   against A's Gram matrix with the solver's scaling. Keep the first tensor.
2. Append B to the task under test and materialize again. Check the total row
   count and the full matrix. For [MACaQ](../../../../tests/test_macaq.py) and
   [NVFP4](../../../../tests/test_nvfp4_lifecycle.py) expect
   `A.T @ A + B.T @ B`. For normalized sums apply the solver's scaling with
   the combined count. Recheck the first tensor and, for adoption, the
   leader's matrix and count against A alone to catch in-place mutation.
3. Quantize with the same weights and settings as an uninterrupted A then B
   run. For the exact integer-sum fixture compare packed codes, stored scales
   and loss. A second read without B only tests idempotence.

**Failure after releasing a partial.** For [MACaQ and NVFP4](../../../../tests/test_gram_capture.py),
retain A's snapshot and split B across two partials. Let the first merge
and verify its entry was removed before failing the second addition.
The remaining partials can no longer reproduce B. Check A is intact and
that materialization, quantization and another append each reject the
incomplete capture. Adopt a fresh leader with a distinct sum and count
and check that both replace the failed capture. Keep the
[recoverable GPTQ transfer](../../gptqmodel-regression-test-design/references/failure-and-concurrency.md#failure-cancellation-and-retry-after-partial-progress)
as a separate case.

## Per-device calibration reductions

Trace the dimensions each downstream stage reads before allocating a Gram
matrix per projection. When only the diagonal and maximum absolute entry
of a positive semidefinite Gram are consumed, sum squares by channel and
take the maximum of that vector. Compare the compact capture to the diagonal
of a full Gram and exercise both through the solver with the same inputs.

Worker arrival can change floating-point sums even when every worker
contributes exactly once. Hold the device-to-payload mapping fixed and
rebuild fresh state for all six insertion orders of three devices.

- Give devices 0, 1 and 2 the Gram matrices of rows `[1e10, 1e10]`,
  `[1e10, -1e10]` and `[1, 1]`. Check the fixture first. Summing the
  off-diagonals in order 0, 1, 2 gives 1. Order 0, 2, 1 loses it.
- Compare the materialized tensor and counts against an explicit 0, 1, 2
  loop in the same working dtype on the same backend. Check bits and
  preserve where scaling occurs. GPTQ applies `alpha=2/n` inside each
  addition, while QQQ scales the completed Hessian by `2/n`.
- Exercise each independent merge. Pass distinct Hessian and cross-moment
  values through [QQQ GSQ refinement](../../../../tests/test_hessian_device_reduction_order.py)
  and inspect both inputs to the refiner. For [EoRA](../../../../tests/test_eora_merge.py),
  vary segment lengths and divide the sum by total tokens. CPU tensors
  keyed by logical device IDs exercise ordering. Verify placement and
  synchronization separately on real devices.
