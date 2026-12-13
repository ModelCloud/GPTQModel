<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# AWQ on MPS: host float64 fallback in scale search

AWQ must widen a few per-channel operands to float64 while it searches scales.
The grid divides by `max * min` and the replay MSE squares a difference, so an
FP16 intermediate would overflow for ordinary activations. Apple's MPS backend
has no float64 device type at all, so `tensor.to(torch.float64)` on an MPS
tensor raises `TypeError: Cannot convert a MPS Tensor to float64 dtype`.

The fallback is deliberately narrow: every widened value is a per-channel
vector or a scalar, so it costs a few hundred bytes per module. The replay's
per-chunk sum is reduced on the device in FP32 and only the scalar crosses to
the host, where the running total is kept in a Python float (float64 range).
The winning score returns as a CPU float64 0-d tensor. `device.type == "mps"`
is the only trigger, so CPU, CUDA, ROCm and NPU arithmetic is byte-for-byte
unchanged.

| Path | Before | After |
| --- | --- | --- |
| `candidate_scales` | `x_mean.to(torch.float64)` on the source device | `wide_float64()` widens on the host for MPS, then the scales return to the source device |
| `_awq_symmetric_code_bound` | `limit` and `stored` in float64 on `scales.device` | quotient runs in host float64, bound returns to `scales.device` |
| `replay_mse` | float64 chunk diff and `sq_sum` on the device | MPS: FP32 chunk diff, device reduction, host float64 accumulator |

```mermaid
flowchart TD
    A["candidate_scales an MPS vector"] --> B{"device.type == mps?"}
    B -- no --> C["to(float64) on device"]
    B -- yes --> D["to(cpu).to(float64)"]
    D --> E["grid math in float64"]
    E --> F["to(device=source, dtype=source)"]
```

The two-step `to(device="cpu").to(dtype=torch.float64)` is required: a direct
device-and-dtype change from MPS raises `Undefined type Double`.

## Measured

Qwen3-MoE fixture (hidden 2048, `moe_inter` 768, 4 experts), quantize
wall-clock, three interleaved runs:

| Device | Runs (s) | Mean (s) |
| --- | --- | ---: |
| CPU | 2.649 / 2.683 / 2.643 | 2.658 |
| MPS | 0.777 / 0.787 / 0.776 | **0.780** |

That is a **3.41×** speedup. The CPU checkpoint is bit-identical to the
pre-change baseline (72/72 state-dict tensors). MPS quality is not
bit-identical because the device dtypes differ, the same situation as GPTQ on
MPS; mean relative error against dense weights was 0.33713 on MPS versus
0.34823 on CPU for this fixture.

VPTQ still fails on MPS for the same float64 reason; that path is a separate
follow-up.
