<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# GPTQ Triton decode and small-M dispatch

For single-iteration evaluation on NVIDIA SM80+, TorchLinear decodes contiguous 2-, 3-, 4- and 8-bit weights and zero points packed into INT32 with CUDA. Each thread handles one output column and unpacks one word for 2, 4 or 8 bits. For continuous INT3 it reads three INT32 words per 32 codes, including the two codes that span words. It respects the range-checked output dtype. Planar layouts, training and scale gradients bypass this kernel. When Triton is enabled, INT3 FP32 outputs above 16,777,216 elements keep the Triton path because the 4096 × 11008 benchmark showed no consistent CUDA gain.

On Intel XPU, backend selection verifies the installed Triton runtime by decoding a 32 × 32 INT4 matrix on the current device. The probe checks every output against the expected value and caches the result per device. It uses fixed inputs so validation leaves the model RNG unchanged.

GPTQ inference has two fused Triton kernels for the shapes where a full
dequantize + matmul is dominated by weight traffic:

- `gptq_gemv` for single-token decode (`M == 1`), and
- `gptq_gemm` for the small-batch band (`M` in 2..64 on Ada/Blackwell).

`TorchLinear` already dispatched to them from `_forward_eager`. The Triton
backend did not: `TritonV2Linear.forward` always called `QuantLinearFunction`,
which materializes the whole `K x N` weight before the matmul. The fused GEMM
also re-fetched every packed int32 word once per 4-bit lane and gathered
`g_idx`/`scales`/`qzeros` per element, so its measured win stopped at
`K <= 2048, N <= 2048, M <= 16`.

This page records the reroute, the packed-load rewrite, and the two contracts
that keep them honest: split-K off is bitwise identical to the old kernel, and
split-K on is never less accurate than the old kernel.

## TritonV2 forward

`TritonV2Linear.forward` reshapes and rotates the activation before using
`TorchLinear._try_forward_fused`. This shared method evaluates the GEMV and
small-M GEMM eligibility checks once against the actual launch operand. A
fused miss reaches `QuantLinearFunction` when the decoded weights fit.
For forward products, `_decode_for_matmul` tries CUDA on SM80+ for contiguous 2-, 4- and 8-bit
weights packed into INT32. The decoder accepts up to 4,194,304 elements for a
whole weight. Column tiles can contain up to 16,777,216 elements when the scale
and output dtypes match, or 8,388,608 when they differ. Larger outputs, input gradients,
other layouts and traced graphs retain the
Triton decoder. The explicit TritonV2 backend still requires Triton. The range-safe Torch decode handles weights that would overflow
that decoder. Training and empty batches use the parent forward.

```mermaid
flowchart TD
    A["TritonV2Linear.forward"] --> B{"Training or empty batch?"}
    B -->|Yes| C["TorchLinear.forward"]
    B -->|No| D["Flatten and rotate"]
    D --> E["TorchLinear._try_forward_fused"]
    E -->|Eligible| G["GPTQ GEMV or small-M GEMM"]
    E -->|Declined| R{"Decoded weight fits activation dtype?"}
    R -->|Yes| H["QuantLinearFunction.apply"]
    H --> I{Eligible packed CUDA weight or tile?}
    I -->|Yes| J[cutlass_gptq_decode]
    I -->|No| K[Triton dequant]
    J --> L[Dense or tiled product]
    K --> L
    J -. Launch failure .-> M[Raise CUDA error]
    style M fill:#fcc,color:#111
    R -->|No| W{"Range-safe prefill<br/>rows >= 2048?"}
    W -->|No| U["Untiled range-safe decode and reduction"]
    W -->|Yes| V{"Tiled plan eligible?"}
    V -->|Yes| T["Bounded column tiles<br/>linear_wide_bias_tiled"]
    V -->|No| U
```

| Fused call | Before | After |
| --- | --- | --- |
| Whole weight up to 4,194,304 elements | CUDA through 1,048,576 elements | CUDA for eligible forward calls |
| Column tile | CUDA through 8,388,608 elements | CUDA through 16,777,216 elements for matching scale and output dtypes |
| M=1 | Outer GEMV check, then executor GEMV check | Executor GEMV check |
| Small M | Outer GEMM check, then executor GEMM check | Executor GEMM check |

## Range-safe decode

`QuantLinearFunction` asks the selected decoder to store its output in the
activation dtype. The kernel accumulates in FP32, but the
store rounds the decoded weight to that dtype first. A checkpoint whose
per-group scale makes `(code - zero) * scale` exceed the activation dtype's
finite range therefore produces an `inf` weight, and a later `0 * inf` in the
GEMM produces `NaN` before any wide reduction can help. `BACKEND.TORCH` does
not have this hole: `TorchLinear` decodes in `decode_dtype_for_scales`' dtype
and keeps the reduction wide (`torch.py:588`).

Before #5738, the TritonV2 eval path had no range gate:

```mermaid
flowchart TD
    A["TritonV2Linear.forward<br/>eval"] --> B["QuantLinearFunction.apply"]
    B --> C["dequant<br/>out_dtype = input.dtype"]
    C --> D{"decoded weight fits<br/>input.dtype"}
    D -->|"yes"| E["finite matmul"]
    D -->|"no"| F["inf weight<br/>then 0 * inf = NaN"]:::failure

    classDef failure fill:#ffdddd,stroke:#cc0000,color:#660000
```

After #5738, the module reuses the #5606 range-safe decode when the Triton
kernel cannot stage the weight:

```mermaid
flowchart TD
    A["TritonV2Linear.forward<br/>eval"] --> B{"fused GEMV/GEMM gate"}
    B -->|"yes"| F["gptq_gemv / gptq_gemm<br/>range-gated by #5606"]
    B -->|"no"| R{"_decoded_weight_fits(x.dtype)"}
    R -->|"yes"| C["QuantLinearFunction.apply<br/>dequant in x.dtype"]
    R -->|"no"| D["TorchLinear.forward<br/>wide decode + linear_wide_bias"]:::fallback
    C --> E["finite matmul"]
    D --> E

    classDef fallback fill:#ffdddd,stroke:#cc0000,color:#660000
```

The gate reads the eager-precomputed answer from `_decoded_weight_fits`
(`torch.py:1229`), the same cache the fused gate already consults, so a
steady-state forward adds no host reduction or device synchronization and the
packed weights are untouched. It also covers the FP64 decode that the Triton
kernel cannot store. AUTO still selects `TritonV2Linear`; only the overflowing
decode falls back, exactly as the fused GEMV/GEMM gate already does
(`torch.py:740`).

| Mechanism | Before (`main`) | After |
| --- | --- | --- |
| `TritonV2Linear.forward` (`tritonv2.py:160-196`) | eval always calls `QuantLinearFunction` | `_decoded_weight_fits(x.dtype)` gate before the whole-weight decode; an overflowing decode takes `TorchLinear.forward` |
| Triton decode `out_dtype` (`dequant.py:352`) | always `input.dtype` | unchanged for a fitting weight; not reached for an overflowing weight |
| Torch wide branch (`torch.py:588`) | only `BACKEND.TORCH` | reused by the TritonV2 range fallback |
| Overflowing prefill fallback (`tritonv2.py`) | full FP32 weight, activation and product | aligned 1024/2048-column tiles reduce bounded row chunks into one activation-dtype output |
| Fused GEMV/GEMM gate (`torch.py:740`) | range-gated by #5606 | unchanged |

The contract is finite-for-finite parity with `BACKEND.TORCH`. The 4-bit
asymmetric fixture (code 15, zero 0, FP16 scale 8192, so the weight is 122880)
returns 32 `NaN` values on the old FP16 path and `30720.0` on both backends
after the gate; BF16 was already finite and is unchanged.

### Range-safe prefill tiling

An overflowing forward with at least 2048 rows and a full FP32 weight of at
least 64 MiB now decodes aligned output-column tiles and reduces bounded row
chunks into one preallocated activation-dtype output. The plan uses 2048-column
tiles up to a 128 MiB full weight and 1024-column tiles above that, halving a
tile wider than 128 MiB, with a 256 MiB activation/product chunk budget. Rows
below 2048, small weights, activation planes above the chunk budget, adapters,
planar layouts, autograd, `torch.compile`, ROCm and FP64 decodes keep the
untiled path. See [TritonV2 range-safe fallback scratch](kernel-scratch-lifecycle.md#tritonv2-range-safe-fallback-scratch).

## Packed-load small-M GEMM

The kernel loads each packed word once as a `[BLOCK_K / pack_factor,
BLOCK_N]` tile, extracts the lanes with shifts, and reshapes to
`[BLOCK_K, BLOCK_N]`. When `g_idx` is the identity mapping and the K-tile lies
inside one quantization group, scales and zero points are one `[BLOCK_N]` row
per K-tile; act-order keeps the per-row `g_idx` gather. The `tl.dot` call and
its FP32 accumulator are unchanged.

```mermaid
flowchart LR
    A["qweight words<br/>K/pack_factor x N"] --> B["load once<br/>BLOCK_K/pack_factor x BLOCK_N"]
    B --> C["shift and mask<br/>reshape to BLOCK_K x BLOCK_N"]
    D{"uniform_group and<br/>group_size >= BLOCK_K"} -->|"yes"| E["one scales row<br/>one qzeros row per K-tile"]
    D -->|"no"| F["g_idx gather<br/>per-row scales and zeros"]
    C --> G["weights = (code - zero) * scale<br/>cast to activation dtype"]
    E --> G
    F --> G
    G --> H["tl.dot with FP32 accumulator"]
    H --> I{"split_k > 1"}
    I -->|"yes"| J["FP32 partials S x M x N<br/>then sum over dim 0"]
    I -->|"no"| K["store in the output dtype"]
```

The gate and the fallback are explicit. Anything the kernel cannot represent
stays on the portable path:

```mermaid
flowchart TD
    A["forward gate"] --> B{"architecture has a launch entry"}
    B -->|"no"| X["dequantize + matmul"]:::fallback
    B -->|"yes"| C{"2 <= M <= small_m_max<br/>and dtype in fused set"}
    C -->|"no"| X
    C -->|"yes"| D{"bits in 2/4/8, int32 pack<br/>v2 qzeros, contiguous, no grad"}
    D -->|"no"| X
    D -->|"yes"| E["fused GEMV or small-M GEMM"]

    classDef fallback fill:#ffdddd,stroke:#cc0000,color:#660000
```

## Launch selection

- Ada and Blackwell retile by `M`: `(BLOCK_M, BLOCK_N)` is `(16, 32)` for
  `M <= 16`, `(32, 64)` for `M <= 32` and `(64, 64)` for `M <= 64`.
  `BLOCK_K=128`, 4 warps, 2 stages.
- `M == 1` stays on `gptq_gemv`; it loses to the GEMV on `11008 x 4096`.
- Deterministic split-K picks the largest `S` in `{2, 4, 8}` with
  `K % (128 * S) == 0` and `K / S >= 512`, capped at 4 when `M > 32`. Partial
  sums are FP32 `[S, M, N]` and are reduced with `.sum(0)`; there are no
  atomics. CDNA4/RDNA4 keep their previously measured single-pass launch.

## Before and after

| Mechanism | Before (`main`) | After |
| --- | --- | --- |
| `TritonV2Linear.forward` (`tritonv2.py:160-186`) | always `QuantLinearFunction` | `TorchLinear._try_forward_fused` before the Triton dequantization path |
| packed words (`gptq_gemm.py:215-275`) | `[BLOCK_K, BLOCK_N]` addresses; each word fetched `32 / bits` times | one `[BLOCK_K / pack_factor, BLOCK_N]` load, unpacked in registers |
| scales / zeros | per-element gather even for identity `g_idx` | one `[BLOCK_N]` row per K-tile when the group is uniform |
| Ada gate (`gptq_gemm.py:144-146`, `arch.py:70-71`) | `M <= 16`, `K <= 2048`, `N <= 2048` | `M <= 64`, no K/N caps |
| Blackwell | no launch entry | `blackwell` entry, same kernel |
| split-K | none | deterministic FP32 partials, `S` in `{2, 4, 8}` |
| overflow decode (`tritonv2.py:185`) | `QuantLinearFunction` stores `inf`, GEMM returns `NaN` | parent wide decode; prefill rows >= 2048 use bounded column tiles |

## Streaming dispatch precedence

`torch_streaming` and `enable_streaming()` bound dequantization scratch to
output-column tiles. Before, an eligible streaming decoder ran before the
fused GEMV and small-M GEMM, even when a fused projection could run with
less scratch. `TorchLinear._forward_dispatch` now checks whether streaming
is available and passes the combined weight-tile buffer size to
`_try_forward_fused` as a workspace limit.

The fused paths decode inside the projection. The workspace check accounts
for the GEMM's FP32 split-K partials and its reduction buffer, as well as
the full-size temporaries used to add bias. The visible output is common to
both paths. A fused projection that would exceed the limit leaves the
streaming path selected. The workspace limit applies when the streaming
decoder is available for that forward.

```mermaid
flowchart TD
    A["TorchLinear._forward"] --> B["_forward_dispatch"]
    B --> C["_should_use_streaming<br/>compute tile buffer size when available"]
    C --> F["_try_forward_fused"]
    F -->|"eligible and within workspace limit"| G["GPTQ GEMV or small-M GEMM"]
    F -->|"declined"| H{"Streaming available?"}
    H -->|"yes"| S["_forward_streaming"]
    H -->|"no"| D["_forward_dequantized"]:::fallback

    classDef fallback fill:#ffdddd,stroke:#cc0000,color:#660000
```

| Input | Before | After |
| --- | --- | --- |
| M=1, fused eligible and within the workspace limit | streamed tiles | fused GEMV |
| Small M, fused eligible and within the workspace limit | streamed tiles | fused GEMM |
| Fused gates reject the input or scratch exceeds the tile buffer size | streamed tiles | streamed tiles |
| Streaming disabled or unavailable | eager fused or dequantized | eager fused or dequantized |

| Contract field | Behavior |
| --- | --- |
| Operation | GPTQ dequantization and projection, with one bias and adapter application when present. Fused kernels decode in-kernel. Streaming decodes bounded output-column tiles. |
| Regimes | GEMV serves M=1. GEMM serves M=2 up to the device, shape and dtype limit, including up to M=64 on Ada/Blackwell. Prefill above these limits streams when eligible. |
| Dispatch domain | Streaming requires `torch_streaming` or `enable_streaming()`, 2/4/8 bits, the CUDA/HIP runtime, colocated weights, scales and zeros, one `g_idx` iteration, no active gradient requirement on the projection operands, and a decoded weight within the activation dtype range. Fused routes also require their existing architecture, packed-layout, shape, dtype and range gates. |
| Layouts | Both paths consume the module's GPTQ `qweight`, `qzeros`, `scales` and `g_idx`. |
| Numerics | Each path keeps its own reduction and bias epilogue. The visible output follows the activation dtype. |
| Determinism | Eligible fused GEMM uses the existing per-architecture split-K policy. |
| Arch coverage | The workspace check runs on supported fused architectures. Streaming remains available where no fused route is registered. |
| Resources | When both paths qualify, the fused projection's estimated temporary output buffers must fit in the streaming weight-tile buffer budget. Both paths keep decoded weights local to the forward. |
| Runtime contract | Streaming is eager on CUDA/HIP. The workspace comparison uses shape and dtype metadata. |
| Selectability | `TorchConfig(streaming=True, rocm_gemv=False, rocm_gemm=False)` selects streaming for eligible inputs. `TorchConfig(streaming=False)` uses eager dispatch. |

## Dense fallback scratch contract

When streaming is not active and the fused GEMV/small-M GEMM declines, the
whole-weight fallback in `quant_matmul` bounds its scratch through
`_dense_tile_columns`, `_tiled_dense_eligible` and `_tiled_quant_matmul`
(`gptqmodel/nn_modules/triton_utils/dequant.py`). The tile policy, old/new
lifecycle diagrams and measurements are in
[kernel scratch lifecycle](kernel-scratch-lifecycle.md#tritonv2-dense-fallback-scratch).
No new kernel, dispatch class or environment switch is involved.

| Contract field | Behavior |
| --- | --- |
| Operation | GPTQ dequantization followed by the linear projection `y = x @ dequant(qweight, scales, qzeros, g_idx) + bias`. The tiled fallback decodes one output-column tile and reduces bounded input-row chunks into the preallocated activation-dtype output. |
| Regimes | Dense fallback after fused GEMV/small-M GEMM and streaming decline. Decode/small batch (`rows <= 64` and `65..1023`), mid batch (`1024..2047`) and prefill (`rows >= 2048`) use the thresholds in the scratch page. Supports bits 2/4/8, pack bits 8/16/32, FP16/BF16, bias absent or 1-D. |
| Dispatch domain | `quant_matmul` when `transpose=False`, grad mode off, CUDA non-ROCm, input dtype FP16/BF16, bits in 2/4/8, `pack_bits` in 8/16/32, packed-word and output-column alignment satisfied, 1-D or absent bias, shapes/devices consistent, and dense offsets fit signed 32-bit. `_dense_tile_columns` returns a plan; otherwise the untiled `dequant` + matmul path runs. No AUTO or backend ranking change. |
| Layouts | Packed `qweight`, `qzeros`, `scales` and 1-D `g_idx` are made contiguous once; each tile is a column view of the full parent with the original row pitch. Output is contiguous activation dtype. Bias is 1-D `out_features` or absent. |
| Numerics | Column-tiled decode is bitwise identical to full decode. GEMM accumulates in FP32 and rounds once to the activation dtype; bias uses the existing `matmul_fp32_reduce` epilogue. Tiling can change last-bit GEMM rounding relative to the untiled call; tiled output passes the FP64 oracle gate `rtol=2*eps`, `atol=2e-3`. Output dtype equals input dtype. |
| Determinism | Output-column and row chunks iterate in ascending order with no atomics or split-K. Repeated calls are bitwise equal; CUDA graph capture and replay with changed input equal eager. |
| Arch coverage | Measured on NVIDIA SM 89 (RTX 4090) only. ROCm is excluded and keeps the untiled path. Other NVIDIA architectures are not measured. |
| Resources | One preallocated output plus one decoded column tile (at most the row-regime column budget) and one FP32 row-chunk product (8 MiB budget for small rows; up to 2048 rows for prefill). Tile and product are released before the next tile; no persistent dense or FP32 cache. The existing Triton dequant kernel and its shared-memory footprint are unchanged. |
| Runtime contract | Host decisions use shapes, dtypes and alignment only; no host sync or data-dependent branch. `SUPPORTS_GRAPH_CAPTURE` remains true and the tiled path is capture-tested. Runs on the current stream with eager compile level. |
| Selectability | No environment switch or new backend. `backend=BACKEND.GPTQ_TRITON` selects the class; the untiled reference is the base revision or the full `dequant` path used by the benchmark's old arm. Tests force the tiled path by overriding the policy constants. |

## Contracts

- **Split-K off is bitwise equal** to the pre-rewrite `gptq_gemm`, for FP32 and
  the visible output, for bits 2/4/8, gs128, act-order on/off, FP16 and BF16.
  `test_ada_split_off_is_bitwise_equal_to_pre_rewrite_kernel` compares against a
  frozen copy of the old kernel with `torch.equal`.
- **Split-K on is no worse** than the single-pass kernel against an FP64 Torch
  oracle, and stays inside `1e-3 + 1e-5 * max|ref|`. On K=14336 the measured
  drift is about 5x-10x lower than the single-pass kernel.
- `M == 1` is never routed through the small-M GEMM.
- **Group-index layout.** The fused GEMV and the GEMM gather interpret a
  one-dimensional `g_idx` in logical row order. The launch passes its element
  stride and uses the tensor data pointer, which includes any storage offset.
  A one-dimensional view is used directly. When the last valid row offset
  exceeds signed 32-bit range, the kernels widen the row index before
  multiplying by the stride. Both kernels mask loads past the input width.
- **Range-safe decode:** a TritonV2 FP16/BF16 eval forward is finite wherever
  `BACKEND.TORCH` is finite. The 4-bit overflowing fixture returns `30720.0` on
  both backends instead of 32 `NaN` values. The gate is selected by
  `_decoded_weight_fits`, not an environment switch, and retains packed
  weights.
- **Range-safe prefill scratch:** overflowing TritonV2 prefill rows >= 2048
  decode aligned output-column tiles and reduce bounded row chunks into one
  activation-dtype output when the full FP32 weight is at least 64 MiB and the
  FP32 activation plane fits the 256 MiB chunk budget. Decode and mid-batch
  rows keep the untiled path unchanged; no dense weight or FP32 product
  survives the call.
- **Dense fallback scratch:** above the measured tile gates, `quant_matmul`
  decodes aligned output-column tiles and reduces bounded row chunks directly
  into one output; each tile is released before the next and no dense weight or
  FP32 product survives the call. Column decode is bitwise identical to the
  full decode, and the tiled GEMM stays inside the FP64 oracle gate.
- Unsupported widths, v1 qzeros, non-contiguous input and autograd keep the
  portable path; no environment switch selects a path.

## Validation

```bash
CUDA_VISIBLE_DEVICES=GPU-... PYTHONPATH=$PWD \
  /opt/venvs/cu130t/bin/python -m pytest -q tests/kernels/test_gptq_ada_gemm.py
CUDA_VISIBLE_DEVICES=GPU-... PYTHONPATH=$PWD \
  /opt/venvs/cu130t/bin/python -m pytest -q tests/kernels/test_tritonv2_dispatch.py
CUDA_VISIBLE_DEVICES=GPU-... PYTHONPATH=$PWD \
  /opt/venvs/cu130t/bin/python -m pytest -q tests/kernels/test_tritonv2_range_safe_decode_5738.py
CUDA_VISIBLE_DEVICES=GPU-... PYTHONPATH=$PWD \
  /opt/venvs/cu130t/bin/python -m pytest -q tests/kernels/test_tritonv2_dense_scratch.py
CUDA_VISIBLE_DEVICES=GPU-... PYTHONPATH=$PWD \
  /opt/venvs/cu130t/bin/python -m pytest -q tests/kernels/test_tritonv2_range_fallback_scratch.py
CUDA_VISIBLE_DEVICES=GPU-... PYTHONPATH=$PWD \
  /opt/venvs/cu130t/bin/python scripts/bench_tritonv2_range_fallback_scratch.py --device cuda:0 --rows 2048,4096
CUDA_VISIBLE_DEVICES=GPU-... PYTHONPATH=$PWD \
  /opt/venvs/cu130t/bin/python scripts/bench_tritonv2_dense_scratch.py --device cuda:0
HIP_VISIBLE_DEVICES=1 PYTHONPATH=$PWD \
  /opt/venvs/rocm101t/bin/python -m pytest -q tests/kernels/test_gptq_rocm_gemm.py
```

Cold-L2 medians from `tests/benchmark/benchmark_gptq_triton_small_m.py` on an
RTX 4090 (SM 8.9), FP16, 4-bit gs=128, `triton.testing.do_bench` (L2 flushed
before every timed iteration), microseconds.

`TritonV2Linear.forward` (old `QuantLinearFunction` path vs new dispatch):

| K x N | M=1 | M=8 | M=64 |
| --- | --- | --- | --- |
| 4096 x 4096 | 78.9 to 20.5 (3.85x) | 53.3 to 18.4 (2.89x) | 63.6 to 25.8 (2.47x) |
| 4096 x 11008 | 204.8 to 45.1 (4.55x) | 232.5 to 39.9 (5.82x) | 244.0 to 64.5 (3.78x) |
| 11008 x 4096 | 231.2 to 48.1 (4.80x) | 201.1 to 53.3 (3.78x) | 204.1 to 74.8 (2.73x) |
| 4096 x 14336 | 267.3 to 54.3 (4.92x) | 321.5 to 50.6 (6.36x) | 323.6 to 82.7 (3.91x) |
| 14336 x 4096 | 322.6 to 59.4 (5.43x) | 282.0 to 54.1 (5.22x) | 299.0 to 68.6 (4.36x) |
| 2048 x 2048 | 31.0 to 12.1 (2.57x) | 28.7 to 11.3 (2.55x) | 27.5 to 16.4 (1.68x) |

`gptq_gemm` ("best today" is the pre-rewrite kernel inside its old gate,
otherwise dequantize + matmul):

| K x N | M=2 | M=8 | M=16 | M=64 |
| --- | --- | --- | --- | --- |
| 4096 x 4096 | 63.5 to 18.1 (3.52x) | 57.3 to 19.5 (2.95x) | 72.7 to 21.5 (3.38x) | 68.4 to 27.3 (2.50x) |
| 4096 x 11008 | 228.4 to 37.9 (6.03x) | 228.4 to 39.9 (5.72x) | 230.4 to 42.9 (5.38x) | 240.6 to 63.5 (3.79x) |
| 11008 x 4096 | 202.1 to 54.3 (3.72x) | 202.8 to 54.4 (3.72x) | 205.8 to 55.3 (3.72x) | 209.9 to 75.8 (2.77x) |
| 4096 x 14336 | 317.4 to 46.9 (6.76x) | 317.4 to 49.2 (6.46x) | 318.6 to 54.3 (5.87x) | 319.5 to 82.6 (3.87x) |
| 14336 x 4096 | 282.6 to 50.2 (5.63x) | 283.7 to 52.2 (5.43x) | 284.7 to 53.9 (5.29x) | 297.0 to 68.6 (4.33x) |
| 2048 x 2048 | 22.5 to 11.3 (2.00x) | 22.5 to 11.3 (2.00x) | 22.5 to 11.3 (2.00x) | 27.7 to 16.4 (1.69x) |

BF16 measured the same 1.4x-6.9x band. The Blackwell entry ships the same
packed-load kernel and gate. This host has no Blackwell GPU to re-measure, so
the entry follows the issue's indicative sm_120 report (1.3x-5.9x); no sm_120
timing was taken here.

Introduced in [PR #3999](https://github.com/ModelCloud/GPTQModel/pull/3999) for
[issue #3982](https://github.com/ModelCloud/GPTQModel/issues/3982). The
range-safe decode gate was added for
[issue #5738](https://github.com/ModelCloud/GPTQModel/issues/5738) in PR #5920.

## Native decode and reduction dispatch

| Operation | Previous path | Current selection |
| --- | --- | --- |
| TorchLinear INT2/3/4/8 | CUDA for eligible INT3, otherwise Triton or Torch | CUDA for eligible packed evaluation, with the original choices for unsupported layouts and wide INT3 FP32 |
| AWQ and Paro weight expansion | Triton | CUDA for supported inputs. Paro prefers Triton for 16-bit outputs above 16,777,216 elements when available. |
| MXFP8 W8A16 | Triton decode | CUDA for small batches and weights, or when Triton is absent |
| NF28 | Triton plane decode and reduction | CUDA for eligible planes and split-K reductions. Flat untagged small prefill keeps its Triton finish. |
| SealKV scale fitting | Triton or Torch | CUDA or Torch |

```mermaid
flowchart TD
    A[TorchLinear.dequantize_weight] --> B{INT2/3/4/8 eval, one iteration, no scale gradient?}
    B -->|No| F{Triton enabled and eligible?}
    B -->|Yes| C{INT3 FP32 above 16M elements and Triton enabled?}
    C -->|Yes| F
    C -->|No| D["_packed_cuda.decode checks SM80+, layout and dtype"]
    D -->|Unsupported| F
    D -->|Supported| E[cutlass_gptq_decode]
    F -->|Yes| G[_dequantize_weight_triton]
    F -->|No| H[Portable Torch decode]
    E --> I[Range-checked output]
    G --> I
    H --> I
    E -. Launch failure .-> J[Raise CUDA error]
    style J fill:#fcc,color:#111
```

### NF28 tile packing and MACaQ rotation

| Operation | Earlier selection | Current selection |
| --- | --- | --- |
| NF28 tiled packing on NVIDIA | Native CUDA or NVIDIA Triton | Native CUDA when supported. Without CUDA bindings, keep the tagged layout. ROCm retains Triton. |
| MACaQ fused rotation and MXFP4 packing | FP32 switched to Triton above 2 MiB | Supported NVIDIA inputs through 16 MiB use CUDA for FP16, BF16 and FP32. Larger inputs prefer Triton when installed. |

```mermaid
flowchart TD
    A[prepare_tiles] --> B{Eligible for tiles?}
    B -->|No| C[Keep tagged layout]
    B -->|Yes| D{ROCm?}
    D -->|Yes| E[AMD Triton pack]
    D -->|No| F{Native CUDA available?}
    F -->|Yes| G[CUDA tile pack]
    F -->|No| C
    H[rot_scale_quantize_mxfp4] --> I{Eligible CUDA and input up to 16 MiB or Triton absent?}
    I -->|Yes| J[macaq_cuda.quantize]
    I -->|No| K[Existing fallback]
```

## Marlin checkpoint scales and SealKV encoding

| Entry | Before | After |
| --- | --- | --- |
| `MarlinLinear._forward_checkpoint_scales` | Triton or Torch unpacking | Native CUDA for eligible INT4 and INT8 full weights and column tiles, with the same FP32 result |
| `MarlinLinear._forward_checkpoint_scales` fallback tiling | Ada `M <= 64`, 32 MiB tile; all other rows full weight | Ada `M <= 64` keeps 32 MiB; Ada `M` 65..128 and Blackwell `M` 1..128 use 48 MiB when the full FP32 weight is at least 128 MiB; otherwise legacy full weight |
| `AwqMarlinLinear.forward` fallback tiling | Ada `M <= 64`, 32 MiB tile; all other rows full weight | Ada `M <= 64` unchanged; Blackwell `M` 1..32 uses 64 MiB when the full FP32 weight is at least 128 MiB; otherwise legacy full weight |
| `sealkv_cuda.encode` | Native through 2,048 rows at width 32 and 128 rows at width 128 | Native through 4,096 and 512 rows respectively |
| `TorchFP8Linear` | Imported the fused block GEMV at module load | Defers the optional import to GPU planning and launch |

```mermaid
flowchart TD
    A[MarlinLinear._forward_checkpoint_scales / AwqMarlinLinear.forward] --> B{_marlin_fallback_tile_budget or _awq_marlin_fallback_tile_budget?}
    B -->|Yes| C[Request a column tile]
    B -->|No| D[Request all columns]
    C --> E[_decode_checkpoint_weight]
    D --> E
    E --> F{Supported CUDA layout and dtype?}
    F -->|Yes| G[cutlass_gptq_decode]
    F -->|No| H{Eligible Triton fallback?}
    H -->|Yes| I[triton_dequant]
    H -->|No| J[_unpack_checkpoint_weight]
    G --> K[FP32 weight for wide reduction]
    I --> K
    J --> K
    G -. Launch failure .-> L[Raise CUDA error]
    style L fill:#fcc,color:#111
    M[sealkv_cuda.encode] --> N{Native available and within row limit or Triton absent?}
    N -->|Yes| O[CUDA trellis encoder]
    N -->|No| P[Existing fallback]
```

## Rank-16 LoRA prefill and standalone encoding

| Operation | Previous selection | Current selection |
| --- | --- | --- |
| Ada LoRA prefill | Required Triton for INT4 weights | CUDA reads full weights or column tiles directly. Unsupported inputs retain the previous fallback. |
| SealKV standalone width 64 | CUDA through 2,048 rows when both backends are available | CUDA through 2,304 rows |
| FTQ automatic selection | Imported the GB10 backend before checking capability | Checks for SM121 before loading the optional backend |

```mermaid
flowchart TD
    A[TorchLinear._lora_prefill_tile] --> B{Tuned shape and range-safe FP16?}
    B -->|No| C[Ordinary streaming or dense path]
    B -->|Yes| D{_packed_cuda.can_decode}
    D -->|Yes| E[CUDA packed decode]
    D -->|No| F{Triton enabled and eligible?}
    F -->|No| C
    F -->|Yes| G[triton_dequant]
    G --> H[FP32 product]
    E --> H
    H --> I[lora16_into]
    E -. Launch failure .-> J[Raise CUDA error]
    style J fill:#fcc,color:#111
```
