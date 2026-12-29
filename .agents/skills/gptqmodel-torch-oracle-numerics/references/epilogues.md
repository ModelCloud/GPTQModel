<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Bias, deferred scaling, scale operands, loaded range and mixed precision

## Linear bias

Trace the bias from pack or load to the final epilogue for each affected path,
including dispatch and fallbacks. Select regressions from the
[kernel bias examples](kernel-bias.md).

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

## Linear adapters

Trace a LoRA delta from the activation through both projections and the base
addition. Keep the activation, both projections, and the base output in FP32
or a wider dtype until the final add, then round once to the public output
dtype. An FP16 first projection can overflow even when the scaled delta and
the base-plus-delta result are representable. Likewise, a kernel that rounds
the base before the adapter loses a delta that cancels a base outside the
activation dtype's finite range. Test a zero base whose first projection
overflows, a base cancellation outside the activation range, and a finite
control on every adapter-bearing dispatch path, including fused and streaming
paths.

Carry any wider stored bias through the adapter addition. Test a wide base
plus bias whose low bit would disappear in an FP32 temporary, with an
adapter delta that cancels the other bits and makes the low bit visible in
the final output.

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
subnormal range or to zero. In the same dot, place a small term between two
equal and opposite large terms and require that the small term survives. Even
an FP64 accumulator can lose it before the large terms cancel. Also test a
finite bias that cancels a product outside the accumulator's range. Keep enough
range through magnitude restoration, weight scaling, and bias addition to round
only the final result.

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

For [MXFP8 W8A16](../../../../tests/kernels/test_nvfp4_w4a16.py), separate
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
the wide reference. In [FITQ](../../../../tests/test_qlinear_decode_finite_validation_10630.py),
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
