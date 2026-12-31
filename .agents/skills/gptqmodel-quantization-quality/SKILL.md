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
- For a damped correction about existing weights, solve for the update before
  adding it to the source. Forming the full right-hand side and applying the
  inverse can amplify roundoff in the source term. Give the source energy in
  a nearly null direction and compare the continuous result with an FP64
  direct solve, both with zero drift and a small nonzero drift. Check that a
  spectral damping estimate scales with the Gram matrix across exact powers
  of two, including where squaring an unnormalized iterate would overflow or
  underflow.
  For deterministic power iteration, test a rank-one Gram matrix whose range
  is orthogonal to the seed. Check its estimate against the squared norm of
  the calibration row and keep a zero matrix as the control.
- For shared calibration, run sibling projections in both orders against fresh controls with matched random state. Vary one of scales, permutation, damping, or fallback at a time. Confirm same-policy reuse and changed-policy recomputation. Check the factor, actual decoded outputs and diagnostic metadata. Where concurrency exists, exercise cold private workers and shared captures separately.
- Enumerate methods from the current public registry, then trace optional solvers, weight-only paths and platform-specific implementations. For a weight-only codec, check dead/outlier blocks, stored scales and decoded forward error. For an activation-aware method include the capture and solver. Identify native hardware exercised and distinguish code inspection, controlled interventions and measured regressions.

Read every applicable procedure before working on these paths.

- [State transfer, scale selection and storage](references/storage.md)
- [Token loss before normalization](../gptqmodel-regression-test-design/references/arithmetic.md#token-loss-before-normalization)
- [One-sided affine groups and literal grid fallback](../gptqmodel-regression-test-design/references/arithmetic.md#one-sided-affine-groups)
- [Autocast, Hessian resumption and per-device reductions](references/capture.md)
- [Row-normalized codebook fitting checks](references/codebooks.md)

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
