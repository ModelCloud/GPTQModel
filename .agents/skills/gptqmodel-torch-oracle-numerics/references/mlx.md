<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# MLX kernel verification

## MLX kernels

For MLX weight quantizers, packers, and inference kernels, include every
projection in `tests/qwen38_27b_shapes.py`: full-attention Q/K/V/O, fused
linear-attention QKV/O, and MLP gate/up/down. Use the checkpoint's bfloat16
dtype where the kernel supports it. Compare quantization against the independent
Torch oracle over the complete output, including every packed byte or an
individually adjudicated quantizer tie. Compare
inference outputs using the [acceptance limits](../SKILL.md#acceptance-limits). Benchmark every applicable projection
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
