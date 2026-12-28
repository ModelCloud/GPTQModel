<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# TorchLinear streaming decode dtype contract

`TorchLinear._forward_streaming` reconstructs packed GPTQ weights one output
tile at a time in an activation-dtype workspace. Without an input-channel
scale, `_stream_dequantize_tile` now chooses its arithmetic dtype with
`_forward_decode_dtype(dtype)`, the same rule as the dense fallback. The stored
scale dtype no longer forces a half-precision intermediate product when the
decoded weight fits the activation dtype.

## Contract

| Field | Contract |
| --- | --- |
| Operation | Unpack `(code - zero) * scale` for one output tile, optionally fold the input-channel scale, then cast once to the activation dtype before the GEMM and bias epilogue. |
| Regimes | Decode and prefill forwards admitted by `_should_use_streaming`; the tile width is `max(64, min(stream_tile_cols, out_features))`. |
| Dispatch domain | Streaming is enabled, bits are 2/4/8, device is CUDA/HIP, packed operands are on the input device, `num_itr == 1`, no differentiable operand is active, and every decoded weight fits the activation dtype. Otherwise `_forward_eager` runs. |
| Layouts | Packed GPTQ `qweight`, `qzeros`, `scales` and `g_idx` layouts are unchanged. Workspace tiles are `[in_features, tile]` in the activation dtype. |
| Numerics | Without an input-channel scale, decode in the activation dtype when the decoded range fits; otherwise use the range-safe wide dtype from `_decode_dtype`. With an input-channel scale, keep the existing FP32 fold before the single cast. Output dtype equals input dtype. |
| Determinism | Tiles are consumed in fixed output-column order with independent GEMMs; no cross-tile atomic accumulation is introduced. |
| Arch coverage | CUDA and ROCm streaming paths are validated by the same regression; other declared devices use the eager fallback. |
| Resources | Two transient `[in_features, tile]` workspace buffers per call; no dense weight cache is retained after the forward. |
| Runtime contract | Dequant and compute streams exchange events; workspace tensors are released before return. The existing `SUPPORTS_GRAPH_CAPTURE` declaration is unchanged; this change does not add a new capture claim. |
| Selectability | `enable_streaming(True, tile_cols=...)` or `TorchConfig(streaming=True, stream_tile=...)`; `enable_streaming(False)` forces the eager reference path. No environment switch selects the decode dtype. |

## Regression

`tests/kernels/test_torch_streaming_decode_dtype.py` covers a cancelling FP32
bias, a BF16 activation whose FP16 intermediate product would double-round, and
the CUDA public forward against eager and an independent FP64 oracle.
