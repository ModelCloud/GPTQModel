---
name: gptqmodel-quantization-quality
description: Implement or review paper-backed quantizers against their reference math, packed layout, and stored bits per weight. Audit quantization quality when changing calibration, transforms, Hessian reuse, code selection, scale storage, or reported error.
---

# Verify quantization quality

Start with the layer as inference sees it. State tensor orientation, input and output transforms, and the objective for each selection stage. For a linear layer with weight [out,in] and calibration rows X, let E be the decoded weight minus the source weight. The unregularized output error is the squared Frobenius norm of X Eᵀ. With H = XᵀX it equals tr(E H Eᵀ). Normalizing the score requires the corresponding reference energy. Label weight-space error, calibration output error, damped solver objective, and held-out error separately.

- Derive the metric in the working coordinates. Dividing weight column j by dⱼ changes H to D H D before further rotation or permutation. Normalizing output rows changes their relative contribution to a shared codebook. Follow the metric into initial and residual codebook training, candidate ranking, error feedback, refits and final scoring. A correct final factor can coexist with an incorrect earlier selection.
- Write paired inputs with a known invariant. Hold live channels fixed while adding dead channels or changing their weights. Keep exact zero, tiny live values and an entirely unobserved module distinct. For a scale-invariant objective, multiply X by an exact power of two and compare decoded outputs on the original X. Include concentrated channel energy, correlated/rank-deficient inputs and a healthy dense control. Use H's diagonal for energy shares. RMS is appropriate when the decision actually calls for amplitude.
- Check units of every floor, dead-channel replacement and damping term. Compare live-channel normalization and effective damping before and after the perturbation. Derive bounds from the method's format and objective. Examine actual serialized scales for zero, subnormals and overflow, and exercise replay and reload when a representation changes.
- Compute an independent direct projection in FP64, widening operands before arithmetic. Compare the proxy on the *same* tokens first, then measure generalization on held-out tokens. Decode packed values or run the actual inference path and isolate any final cast. Run a near-nullspace example and total signal loss on a tiny nonzero reference. An undefined or cancellation-dominated ratio needs an explicit status or a separately labeled fallback.
- For shared calibration, run sibling projections in both orders against fresh controls with matched random state. Vary one of scales, permutation, damping, or fallback at a time. Confirm same-policy reuse and changed-policy recomputation. Check the factor, actual decoded outputs and diagnostic metadata. Where concurrency exists, exercise cold private workers and shared captures separately.
- Enumerate methods from the current public registry, then trace optional solvers, weight-only paths and platform-specific implementations. For a weight-only codec, check dead/outlier blocks, stored scales and decoded forward error. For an activation-aware method include the capture and solver. Identify native hardware exercised and distinguish code inspection, controlled interventions and measured regressions.

## Quantizer state transfer

`load_state_dict` writes buffers without calling `find_params`. A successful
copy can leave a host readiness flag or nonpersistent code bounds describing
the previous grid. Probe immediately after load, before fitting again.

- For [QQQ readiness](../../../tests/test_qqq_quantizer.py), transfer a fitted
  grid into an unfitted peer of matching shape with both copy and
  `assign=True`. For the symmetric four-bit affine grid fitted on
  `[[1.0, 0.27]]` with group size 128, require `ready()` and output
  `torch.tensor([[7.0, 2.0]]) * (2 / 15)` on CPU. Load unfitted state into a
  fresh fitted peer and check that readiness clears and the input passes
  through unchanged.
- For [GPTQ and QQQ bounds](../../../tests/test_quantizer_prepared_grid.py),
  fit separate symmetric four-bit groups of 128 at `-61440` and `-61408`
  with the same FP16 fit limits. Warm the destination with a `-61440` probe
  and prove the bounds differ before loading. Transfer in both directions
  using fresh pairs. Require the source bounds, identical probe output and
  finite FP16 storage. Keep derived bounds out of the serialized state.
- For [packed decoders](../gptqmodel-regression-test-design/SKILL.md#packed-checkpoint-validation),
  change the layout while preserving byte count. Check the first decode
  after state transfer and inspect scale bits in their logical floating dtype.

## Scale candidates and checkpoint storage

Exercise both failure boundaries in [A-SINQ](../../../tests/test_sinq.py).
Keep the real fit, scoring and packer in the test.

- **Invalid fold.** A finite positive input scale can overflow a product
  or division. Try FP32 weights of `1e20` with a scale of `1e30`, and a
  tiny divisor such as `1e-40`. Require a representability error and pair
  it with a valid extreme. Cover uniform and NF4 fits and both tiling modes.
- **Invalid storage.** Use the eight-point uniform grid from
  `test_sinq_awq_uniform_search_falls_back_when_candidate_scale_overflows`.
  Compare each fit with plain SINQ by projecting the weight error on the
  same tokens in FP64. Find a lower-error fit whose finite positive row scale becomes
  zero or infinity in FP16. With only that challenger and a packable plain
  fit, require the identity result (`None`). Add a storable improvement and
  require it to win. Quantize with that scale, check finite positive FP16
  row scales and run `SinqLinear.pack` and `post_init`. A codebook-only
  guard can leave uniform search selecting an unpackable winner.

Also pass a non-finite activation through model-level capture with finite
weights. Scale-grid repair can produce finite scales while the projection
loss remains non-finite. Require a calibration error for that loss and a
valid result on the same model with finite activations. Check mixed input
widths in a separate run so capture skips only the incompatible target and
continues calibrating a valid sibling.

## Ambient autocast during capture and solve

Autocast can narrow a matrix product even with FP32 inputs and FP32 storage.
For the column `X = [[1], [1.0625]]`, the raw Gram entry is `2.12890625`.
Widening a BF16 result gives `2.125`. Use a sensitive column alongside
correlated channels and a nonzero teacher residual when testing correction.

- **Capture.** From fresh state, run the same two batches with autocast off,
  then enabled only for the first batch and only for the second. Exercise
  [initial allocation](../../../tests/test_gptq_hessian_pipeline.py) and
  [later accumulation](../../../tests/test_gsq_qqq_activation_contract.py).
  Check counts and working dtypes. Compare each Gram or cross moment with
  FP64 products of the actual operands using the method's normalization.
- **Solve.** Repeat identical captures with autocast off. Enable BF16
  autocast only around one solve on a supported device. Hold the seed,
  backend and input dtype fixed. For a deterministic solve compare codes,
  stored scales and replay weights exactly against the disabled run.
  Exercise feedback across a block boundary. If refinement or retry moves
  devices, test the destination's autocast scope too. The
  [native correction tests](../../../tests/test_gptaq_foem_batch.py) isolate both stages.

## Resuming Hessian capture

A correct row count can accompany a sum containing only the last batch.
For solvers that support continued capture, resume on the original task.
Where adoption is supported, repeat on a follower that adopts A before B.

1. Use unequal batches A and B of small integer rows with distinct nonzero
   off-diagonal Gram entries. Materialize A twice and check both reads
   against A's Gram matrix with the solver's scaling. Keep the first tensor.
2. Append B to the task under test and materialize again. Check the total row
   count and the full matrix. For [MACaQ](../../../tests/test_macaq.py) and
   [NVFP4](../../../tests/test_nvfp4_lifecycle.py) expect
   `A.T @ A + B.T @ B`. For normalized sums apply the solver's scaling with
   the combined count. Recheck the first tensor and, for adoption, the
   leader's matrix and count against A alone to catch in-place mutation.
3. Quantize with the same weights and settings as an uninterrupted A then B
   run. For the exact integer-sum fixture compare packed codes, stored scales
   and loss. A second read without B only tests idempotence.

**Failure after releasing a partial.** For [MACaQ and NVFP4](../../../tests/test_gram_capture.py),
retain A's snapshot and split B across two partials. Let the first merge
and verify its entry was removed before failing the second addition.
The remaining partials can no longer reproduce B. Check A is intact and
that materialization, quantization and another append each reject the
incomplete capture. Adopt a fresh leader with a distinct sum and count
and check that both replace the failed capture. Keep the
[recoverable GPTQ transfer](../gptqmodel-regression-test-design/references/failure-and-concurrency.md#failure-cancellation-and-retry-after-partial-progress)
as a separate case.

## Per-device calibration reductions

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
  values through [QQQ GSQ refinement](../../../tests/test_hessian_device_reduction_order.py)
  and inspect both inputs to the refiner. For [EoRA](../../../tests/test_eora_merge.py),
  vary segment lengths and divide the sum by total tokens. CPU tensors
  keyed by logical device IDs exercise ordering. Verify placement and
  synchronization separately on real devices.

## Row-normalized codebook fitting

Test assignment and centroid updates independently. A scale shared by
all members of a cluster cancels from that component's mean, so varying
scales only within a vector can hide an incorrect update.

- **Assignment.** For `[0, 0]` and centers `[1, 0]` and `[0, 2]`, changing
  component scales from `[1, 1]` to `[3, 1]` changes squared distances
  from `[1, 4]` to `[9, 4]`. Check the winning index and distance.
- **Update.** Force one cluster with equally weighted vectors `[0, 0]`
  and `[2, 2]` and respective scales `[1, 3]` and `[3, 1]`. Each
  component uses its own weights `wᵢ × sᵢⱼ²` in both numerator and
  denominator. Expect `[1.8, 0.2]`. Equal scales give `[1, 1]`.
- **Solver.** In a [VPTQ fit](../../../tests/test_vptq.py), vary scale
  patterns across row blocks. Reconstruct the objective in FP64 from
  stored scales and offsets. For a converged fit, bound the improvement
  from one independent weighted assignment and mean update. Check main
  and residual codebooks against their respective targets.

## Paper and reference fidelity

1. Identify the exact paper version, experiment, reference revision and
   released artifact used as the comparison. Trace normalization and
   transforms, calibration and objective, search and rounding, scale
   selection, packing, and decode order. Record code widths, block or tile
   traversal, bit order, alignment, metadata dtypes and sharing, and excluded
   tensors. Check the code and artifact when the paper is vague. Record
   conflicts and unknowns explicitly, including when the paper specifies only
   an algorithm and leaves the checkpoint layout open.
2. Use the closest reproducible math and storage representation that satisfies
   repository contracts. Check both before choosing a local format. Scale
   precision or granularity, padding, repeated tables, and out-of-stream
   metadata can change the size even when the decoder uses the same equation.
   Explain each intentional difference and its quality or byte cost. Use a
   distinct layout identifier when a change requires a different reader.
   Exercise the read and decode path with reference bytes before claiming
   checkpoint compatibility.
3. Reconcile predicted storage with a saved checkpoint. Calculate stored BPW as
   `8 * stored bytes / source weights covered` and state both numerator and
   denominator. Count physical packed bytes, padding, and all owned scales,
   zero points, signs, permutations, codebooks, coefficients, and outlier
   payloads. Count in-stream fields within the stream once. For whole-model
   rates, include dense tensors and state how shared or tied weights are
   counted. Label the quantized-projection scope when reporting its rate.
   Specify whether the count includes file headers and sidecars. Measure
   persistent runtime bytes separately if loading expands or duplicates the
   saved layout.
4. Compare reconstructed values or independent reference outputs on the same
   inputs, then measure quality and size using the same model, calibration,
   and evaluation data. Report nominal code rate, stored BPW and any
   distortion-derived effective bits separately. For rate–quality claims,
   match stored BPW or show measurements on both sides of the target budget.
   Label nominal-bit comparisons as such. If the reference budget or recipe
   is unavailable, state which parts of the comparison you could verify.

For example, a four-bit stream with one FP32 scale per 256 weights uses
4.125 BPW before other metadata. Storing the scale in the stream can keep the
physical rate at 4 BPW while constraining which codes the encoder may choose.
Measure the distortion cost against an external-scale control with the same
scale encoding. Follow the
[checkpoint serialization skill](../gptqmodel-checkpoint-serialization/SKILL.md#verify-packed-size)
for saved-byte accounting.

## Candidate selection on partly observed inputs

When a scale search or refit promises to minimize observed output error, choose two decoded candidates whose ranking changes if the solver's dead-channel placeholder leaks into scoring. For one token `X = [[1, 0]]` and one output, use candidate weight errors `[0, 2]` and `[1, 0]`. Direct projection gives squared errors 0 and 1. Replacing the dead diagonal of `XᵀX` with 1 gives 4 and 1 and reverses the winner.

For a scale grid, run each candidate alone on the same weights and capture. Score its reconstruction in the original axes by direct FP64 projection on the saved tokens. Run the candidates together in both orders and check the selected scale, decoded output and reported score against that oracle. Both orders matter because a selector that always keeps its first candidate can pass one ordering. The [FITQ observed-channel score test](../../../tests/test_quantizer_quality_invariants.py) exercises the solver-to-score handoff.

Record the smallest failing fixture, commit, target and dtype, direct error before and after, and what the comparison establishes. A matched test of a helper cannot establish checkpoint or model quality. Use the repository's Torch oracle and regression-test procedures for a production fix.
