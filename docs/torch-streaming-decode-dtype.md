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
| Selection | Use `TorchConfig(streaming=True, stream_tile=...)` or `enable_streaming(True, tile_cols=...)`. `enable_streaming(False)` disables streaming. The tuned eager LoRA case below still partitions its output columns. To exercise the tiled decoder on eligible shapes, set `rocm_gemv=False, rocm_gemm=False` in `TorchConfig` with streaming enabled. |

`tests/kernels/test_torch_streaming_decode_dtype.py` checks exact agreement
with independent FP64 formulas for mixed FP16-scale/BF16-activation decode,
FP32 bias cancellation, and the wide fallback when a weight exceeds FP16
range. The mixed-precision cases exercise decode and prefill across 2/4/8-bit
weights with a partial output tile.

## Rank-16 LoRA inference

At `aab27352d`, `torch.py:1419` staged a full wide base across streamed
tiles and `adapter.py:456` allocated another wide result. The eager path
at `torch.py:1094` could also transpose the activation. Eligible forwards
now finish each column tile before decoding the next one.

```mermaid
flowchart TD
    D["_forward_dispatch"] --> F{"_try_forward_fused succeeded?"}
    F -->|yes| A["_apply_adapter"]
    A --> V{"Eligible lora16_decode?"}
    V -->|yes| K["cutlass_lora_project and cutlass_lora_add"]
    V -->|no| O["Existing adapter or identity"]
    K --> R["Return activation dtype"]
    O --> R
    F -->|no| G{"Eligible inference and _lora_prefill_tile > 0?"}
    G -->|no| S["_forward_streaming or _forward_dequantized"] --> A
    G -->|yes| P["_forward_lora_tiles computes X @ A once"]
    P --> T["dequant reads packed columns with parent strides"]
    T --> M["FP32 base GEMM"]
    M --> L["lora16_into adds FP32 projection and stores FP16"]
    L -->|more columns| T
    L -->|complete| R
    T -->|invalid word bounds| E["ValueError before launch"]
    L -->|invalid shape or pitch| E
    style E fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
```

| Property | Contract |
| --- | --- |
| Prefill selection | Plain TorchLinear and folded rank-16 Lora, no gradients or compilation, no bias or input-channel scale. Requires CUDA- or Triton-eligible INT4 in INT32 words, FP16 scales, activations and contiguous B, one group index per input, and range-safe FP16 weights. Tuned targets are SM89, SM120 and gfx1201. |
| Streaming | Measured targets only. At least 2048 rows in multiples of 32. Tile widths from 512 to 2048 in multiples of 64. The final tile may be shorter, with at least 64 columns and no partial block. |
| Eager | The tuned targets split a 4096 by 4096 projection into two 2048-column tiles at 2048 rows. At 512 rows ROCm uses the same split and CUDA uses one full-width launch. The visible output is allocated after releasing the first decoded weight tile. Other eager sizes retain existing dispatch. |
| Arithmetic | Each thread reduces 16 ranks over two or eight rows. Aligned tiles divisible by 256 columns use four-wide vector loads. Other tiles use scalar loads. The first projection and base GEMM produce FP32. The second projection uses IEEE FP32 dot products. Only the final store rounds to FP16. |
| Memory | On the current stream, only one decoded tile and one wide base tile are needed at once. The final output and B share the parent column pitch. The final lane addresses row M−1 and column N−1. The launcher checks alignment, pitch and 32-bit index range. No decoded tensor persists across forwards. |
| Decode | On SM89, SM120, SM121 and gfx1201, a contiguous 4096-element FP16 input with a contiguous FP32 base and folded rank-16 adapter can use two vector reductions with gradients and compilation disabled. A may be contiguous or transposed. B must be contiguous. The first launch covers 16 ranks and exactly 4096 inputs per rank. The second covers 64 blocks of 64 output columns. Other shapes and untuned ROCm architectures use the general adapter. |

The numerical checks in `tests/test_lora_fp16_projection_overflow_10892.py`
cover overflow, changed tile widths, a short last tile, pitched writes,
rank order and both A layouts. The packed-column test in
`tests/kernels/test_gptq_ada_dequant.py` checks nonuniform words and
permuted groups against an independent CPU decoder.

### CUDA and HIP vector decode

The two native CUDA or HIP launches on the current stream use 16 FP64 projection
values (128 bytes). Both reductions accumulate in FP64. Adding the FP32
base before the final FP64-to-FP16 conversion preserves cancellation.
The CUDA helper uses NVRTC and the HIP helper uses HIPRTC with the same
wave32 launch layout on gfx1201. Both helpers fall back to Torch if their
runtime bindings are unavailable.

On NVIDIA GB10, median latency for a 4096-element vector dropped from
81.44 to 56.78 µs with transposed A and from 81.04 to 56.11 µs with
contiguous A. CUDA events measured 50 calls after 10 warmups in alternating
order.

On this host, the native decode kernel measured against the Torch fallback
with contiguous A and 200 calls per round (median of seven rounds):

| GPU | Native | Torch fallback | Speedup |
| --- | ---: | ---: | ---: |
| RTX 4090 (SM89) | 21.60 µs | 38.60 µs | 1.79x |
| RTX 5090 (SM120) | 22.11 µs | 39.60 µs | 1.79x |
| Radeon AI PRO R9700 (gfx1201) | 37.89 µs | 135.91 µs | 3.59x |

### CUDA and HIP prefill epilogue

The CUDA and HIP epilogues use 64 threads per block and handle two rows when
the tile exceeds 2048 columns, eight otherwise. On Ada the native decoder
reads packed INT4 columns directly. ROCm uses Triton for tiled weight
decoding. Missing runtime bindings and row counts beyond the grid limit use
Torch with chunked FP32 addition. Both native paths read the parent pitch
for both B and output.

On GB10 the epilogue took 45.38 µs versus 55.26 µs for Triton at 512 × 4096
and 118.80 versus 121.58 µs at 2048 × 2048 under the same timing protocol.
The larger tile difference is small. These figures exclude weight decoding
and the base GEMM. The two implementations can differ in the last FP16
bit because of FP32 reduction order.

On this host, the native epilogue measured against the chunked Torch
fallback (median of seven rounds, 20 calls per round):

| GPU | Shape | Native | Torch fallback | Speedup |
| --- | --- | ---: | ---: | ---: |
| RTX 4090 (SM89) | 512 × 2048 | 15.21 µs | 24.28 µs | 1.60x |
| RTX 4090 (SM89) | 2048 × 2048 | 14.80 µs | 71.58 µs | 4.84x |
| RTX 5090 (SM120) | 512 × 2048 | 14.77 µs | 25.43 µs | 1.72x |
| RTX 5090 (SM120) | 2048 × 2048 | 15.35 µs | 73.73 µs | 4.80x |
| Radeon AI PRO R9700 (gfx1201) | 512 × 2048 | 26.60 µs | 49.16 µs | 1.85x |
| Radeon AI PRO R9700 (gfx1201) | 2048 × 2048 | 54.38 µs | 160.11 µs | 2.94x |

These timings exclude weight decoding and the base GEMM. The R9700 run had
one scheduler outlier in each prefill shape; the table reports the median.

## Adapter output contract

The previous Torch implementation selected the prefill tile and decode
epilogue in separate methods on the layer. The shared helpers in
`qlinear/_adapter_output.py` now check the live binding, retain the wide base
through the adapter addition and round the result to the input dtype.
Backend code still owns weight decoding and the lifetime of each tile.

| Stage | Dispatch |
| --- | --- |
| Base reduction | For half activations with an adapter, request at least FP32 and preserve wider bias precision. Add bias once in the base path. |
| Prefill | After the normal fused kernel check, only the exact Torch layer and LoRA type can enter tiled rank-16 inference. Both factors must already reside on the input device. Preserve the existing FP16, bias-free, scale, packed-layout, architecture and shape guards. |
| Decode | The exact Torch layer can opt into rank-16 decode on SM89, SM120, SM121 and gfx1201. The CUDA or HIP helper checks tensor layouts and may decline the call. |
| Fallback | For an active binding, call its `apply` once on the input and reduced output. With no binding, return the base result directly. |

The helpers retain no weight or binding state across calls. Changing an
adapter selection cannot reuse an earlier tile decision.
