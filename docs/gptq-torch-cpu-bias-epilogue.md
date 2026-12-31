<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# GPTQ Torch CPU bias epilogue

`TorchLinear._forward_dequantized` reconstructs a temporary weight from packed GPTQ
codes, multiplies the activation, and adds the stored bias. For CPU FP16 and
BF16 input, a separate matmul can round or overflow before a bias cancels the
dot product. The biased CPU path now uses one fused epilogue.

```mermaid
flowchart TD
    A["TorchLinear._forward_dequantized"] --> B["Decode temporary packed weight"]
    B --> C{"CPU FP16/BF16 and bias present?"}
    C -- No --> D["Existing matmul_fp32_reduce path"]
    C -- Yes --> E["Disable CPU autocast for this call"]
    E --> F{"Weight and bias match input dtype?"}
    F -- Yes --> G["torch.addmm with low-precision operands and fused bias"]
    F -- No --> H["Promote operands and bias to FP32, then addmm"]
    G --> I["Return activation dtype"]
    H --> I
    D --> I
    J["Old separate CPU matmul then bias"] --> X["Premature rounding or overflow"]
    classDef failure fill:#fdd,stroke:#c33
    class X failure
```

| Condition | Before | After |
| --- | --- | --- |
| CPU FP16 dot near 65504 | Product rounded to `inf` before a negative bias was added | Fused `addmm` returns the finite 32 result |
| CPU BF16 dot near a rounding boundary | Product could round before a cancelling bias | Fused epilogue retains the one-unit residual |
| FP32 checkpoint bias with low-precision input | Bias was cast to the input dtype, possibly overflowing | The biased operation promotes to FP32 before one final cast |
| CUDA/ROCm or unbiased CPU | Existing reduction and dispatch | Unchanged |

The packed regression uses 512 input channels and 32 outputs. Independent
Torch FP32 references produce 32 for an FP16 65536 dot plus -65504 bias, -1
for a BF16 511 dot plus -512 bias, and zero when an FP32 -65536 bias cancels an
FP16 65536 dot. It covers ordinary and BF16-autocast contexts, repeated calls,
checkpoint-buffer stability, temporary-weight release, and input gradients.
Only packed checkpoint buffers remain after forward.

## Portable GPTQ packing and forward scratch

The standalone `gptqmodel_torch.gptq` path uses the same packed GPTQ grid but
avoids full-tensor transient planes.  `quantize_gptq_weight` keeps its code
plane in `uint8` while rounding and packing, then `_pack_last` copies bounded 8M-element
row tiles to INT32 before its in-place shift and sum, so caller codes are never
mutated.  `quantize_gptq_weight` validates input finiteness in bounded 8M-element
row tiles before allocating codes and checks
the decoded min/max code endpoints instead of materializing the full
`(code - zero) * scale` grid.  `GPTQLinear.forward` decodes one output-column
tile at a time, releases its unpacked codes, zero points, scale staging and
decoded weight before the next tile, and writes the FP32 CUDA matmul result
straight into the preallocated activation-dtype output slice; no tile-sized
cast or staged output list survives the call.  Zero output columns return an
empty activation-dtype tensor before evaluating the weight bound.
`fixed_row_projection` likewise fills one preallocated row-tile result instead
of concatenating a full output list.

The packed and forward paths preserve their checkpoint formats, accumulation
dtypes, bias epilogue and autograd behavior; outputs and gradients are
bitwise-identical to the previous implementation.  Measurements and diagrams
are in [portable Torch helper scratch](kernel-scratch-lifecycle.md#portable-torch-helper-scratch)
and [portable helper wide-plane checks and activation
tiles](kernel-scratch-lifecycle.md#portable-helper-wide-plane-checks-and-activation-tiles),
and [standalone GPTQ forward and packing
scratch](kernel-scratch-lifecycle.md#standalone-gptq-forward-and-packing-scratch),
with tests in `tests/test_torch_helpers_scratch_memory.py`.
