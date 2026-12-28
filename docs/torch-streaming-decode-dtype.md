<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# TorchLinear streaming decode dtype contract

`TorchLinear._forward_streaming` reconstructs packed weights in output-column
tiles. For an ordinary GPTQ tile, `_forward_decode_dtype` chooses the staging
dtype and `_decode_248_work_dtype` chooses the arithmetic dtype. The dense
2/4/8-bit decoder uses the same arithmetic rule. When a tile stages weights in
a different half dtype from its stored scales, the product is formed in FP32
and rounded to the workspace dtype. This preserves the checkpoint scale in the
multiplication and avoids a rounded half-precision intermediate product.

| Field | Contract |
| --- | --- |
| Operation | Unpack integer codes and zero points, multiply their difference by the stored scale, optionally fold the input-channel scale, then stage in the activation dtype for the GEMM and bias epilogue. |
| Regimes | Decode and prefill forwards admitted by `_should_use_streaming`. Output tiles are `max(64, min(stream_tile_cols, out_features))` columns wide, with a partial final tile as needed. |
| Dispatch | Streaming is opt-in. The accelerator path requires 2/4/8-bit packed operands resident on the input device, `num_itr == 1`, a decoded range within the activation dtype, and no active autograd requirement on the activation, scales or bias. An eligible fused GEMV or GEMM takes priority if its temporary buffers fit the two-tile budget. Otherwise an eligible streaming call runs the tiled decoder. See [dispatch order](triton-dispatch.md). |
| Layouts | Packed `qweight`, `qzeros`, `scales` and `g_idx` are read in their existing layouts. Each workspace tile is `[in_features, tile]` in the activation dtype. |
| Numerics | Mixed half decode multiplies in FP32 and stages the result with one cast. Same-dtype decode uses the chosen activation dtype. The input-channel scale folds in FP32 before staging. An out-of-range weight takes eager dispatch with a wide fallback. Output dtype follows the input. |
| Determinism | The schedule visits output columns in order with independent GEMMs. |
| Devices | Streaming uses the CUDA API on NVIDIA and HIP. Other devices use eager dispatch. |
| Workspace | Two transient weight tiles per forward. Packed weights and indexed decode metadata are the only weight data retained for reuse. |
| Streams | Dequantization and compute streams exchange events before a buffer is read or reused. This path has the TorchLinear eager execution contract. |
| Selection | Use `TorchConfig(streaming=True, stream_tile=...)` or `enable_streaming(True, tile_cols=...)`. `enable_streaming(False)` disables tiling. To exercise the tiled decoder on eligible shapes, set `rocm_gemv=False, rocm_gemm=False` in `TorchConfig` with streaming enabled. |

`tests/kernels/test_torch_streaming_decode_dtype.py` checks exact agreement
with independent FP64 formulas for mixed FP16-scale/BF16-activation decode,
FP32 bias cancellation, and the wide fallback when a weight exceeds FP16
range. The mixed-precision cases exercise decode and prefill across 2/4/8-bit
weights with a partial output tile.
