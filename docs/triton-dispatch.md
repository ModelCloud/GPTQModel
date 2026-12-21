<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# GPTQ Triton decode and small-M dispatch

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
fused miss uses the original Triton whole-weight decoder when its stored
operand fits. The range-safe Torch decode handles weights that would overflow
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
    R -->|No| W["Torch range-safe decode and reduction"]
```

| Fused call | Before | After |
| --- | --- | --- |
| M=1 | Outer GEMV check, then executor GEMV check | Executor GEMV check |
| Small M | Outer GEMM check, then executor GEMM check | Executor GEMM check |

## Range-safe decode

`QuantLinearFunction` asks the Triton dequant kernel to store its output in the
activation dtype (`dequant.py:352`). The kernel accumulates in FP32, but the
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
| Fused GEMV/GEMM gate (`torch.py:740`) | range-gated by #5606 | unchanged |

The contract is finite-for-finite parity with `BACKEND.TORCH`. The 4-bit
asymmetric fixture (code 15, zero 0, FP16 scale 8192, so the weight is 122880)
returns 32 `NaN` values on the old FP16 path and `30720.0` on both backends
after the gate; BF16 was already finite and is unchanged.

## BF16 cancellation overflow repair

An FP32 reduction can overflow even when the exact dot product fits the output
dtype. For a BF16 row containing `2**126`, `-2**126` and `0.25` with decoded
weight `4`, the two large products are `2**128` and the exact result is
`4 * 0.25 = 1`. The historical GEMV, small-M GEMM and dense CUDA epilogues
produced `inf` or `NaN` because the FP32 accumulator overflowed before the
small residual term was added.

The fused kernels and the dense wide-reduction epilogues now detect a nonfinite
FP32 result on device, recompute only the affected output entries in FP64 with
Neumaier compensated summation, and cast once to the output dtype. Finite
entries keep the exact cast of their FP32 reduction; genuinely nonfinite inputs
remain nonfinite. The repair decision stays on the device, so CUDA Graph
capture/replay and compiled graphs do not synchronize.

The fused GEMV and small-M GEMM kernels accept an optional 1-D bias. Finite dot
entries add the bias in FP32 (or FP64 for an FP64 bias) before the single cast
to the output dtype. When a fused dot entry is nonfinite, the kernel recomputes
the dot and bias together in FP64 before the cast, so a bias that cancels an
overflowing dot does not observe the intermediate nonfinite FP32 value. The
split-K reduce kernel performs the same bias and repair epilogue.

```mermaid
flowchart TD
    A["FP32 result or split-K partials"] --> B{"result finite?"}
    B -- "yes" --> C["cast once and store"]
    B -- "no" --> D["decode operands and recompute affected entries in FP64 with Neumaier compensation"]
    D --> E["cast once and store; genuine nonfinite inputs stay nonfinite"]
```

| Mechanism | Before | After |
| --- | --- | --- |
| `gptq_gemv` (`M == 1`) | Stores the FP32 sum directly | Checks the FP32 result and retries nonfinite entries in FP64; FP16 without `input_scale` keeps the old path |
| `gptq_gemm` (`split_k == 1`) | Casts the FP32 accumulator to the output dtype | Checks the accumulator and retries nonfinite entries in FP64; wide tiles read the blocked store layout back for a cheaper check; FP16 keeps the old path |
| `gptq_gemm` (`split_k > 1`) | Sums FP32 partials with `output.sum(0)` and casts | Fuses the deterministic split sum, cast, bias and repair into one launch for non-FP16; FP16 keeps the Torch split reduction and adds an optional bias before the final cast |
| Fused bias (GEMV / small-M GEMM) | Added the bias after the kernel to an FP32 output | Adds the bias in the kernel before the single output cast; nonfinite dot entries recompute dot and bias in FP64 |
| Dense CUDA `matmul_fp32_reduce`, `linear_wide_bias`, `linear_fp32_reduce` | Casts the FP32 result to the activation dtype | Uses the `gptqmodel_numeric_repair` cast/repair op, with a Triton fallback; matching FP16 operands keep the plain cast |

The dense epilogue is a lazily built torch op (`gptqmodel_ext/numeric_repair`).
When the extension cannot build, or the operand dtype combination is outside
its table, the same operation runs through the Triton fallback in
`qlinear/_numeric_triton_fallback.py` (imported lazily, so CUDA deployments
without Triton still get the native path). `torch.compile` traces an opaque
`gptqmodel::cast_repair_linear_output` custom op with a FakeTensor
implementation when the extension is not loaded yet, and calls the native op
directly once its Meta kernel is registered. The Triton fallback and the
split-K reduce kernel reuse compiled launchers through
`gptqmodel.utils.triton_jit.launch_triton_cached`; profiler hooks and debug
instrumentation fall back to Triton's normal runner. Launcher cache keys
include every operand dtype and pointer alignment, so mixed FP16/BF16 scale or
input-scale payloads never share a compiled launcher.

The repair helpers in `triton_utils/gptq_decode.py` honor the existing `g_idx`
element stride, negative group indices and out-of-range group masks.

### Contract

| Field | Contract |
| --- | --- |
| Operation | Fused GPTQ GEMV/small-M GEMM dequantize packed weights, fold optional `input_scale`, reduce with the existing activation operand cast, add an optional 1-D bias before the single output cast, and repair nonfinite output entries in FP64. A nonfinite dot recomputes the dot and bias together in FP64. Dense helpers keep the product and bias in FP32 before the single output cast and repair nonfinite entries. |
| Regimes | GEMV: `M == 1`. Small-M GEMM: the existing per-architecture `M` band (2..64). Dense: every row count reaching the CUDA wide-reduction epilogues. Supported bits/group sizes and `desc_act` follow the existing kernel gates; `input_scale` and `split_k` 1..8 keep their existing domains. |
| Dispatch domain | Existing `TorchLinear` fused gates (`_can_use_rocm_gemv`, `_can_use_rocm_gemm`) and dense `_wants_fp32_reduce`/`linear_wide_bias` selection are unchanged. The repair is an internal device-side branch, not a new backend, and AUTO ranking is unchanged. |
| Layouts | Packed `qweight`, `qzeros`, `scales` and `g_idx` keep their existing GPTQ layouts and strides, including a non-contiguous `g_idx` view. The fused GEMV/GEMM kernels read the optional 1-D bias with its element stride. Dense repair reads `x`, `weight` and optional `bias` with explicit strides. No persistent tensor or cache is added. |
| Numerics | Hot-path accumulation stays FP32. A nonfinite FP32 output triggers FP64 recomputation of only the affected entries using Neumaier compensation, followed by one cast to the public output dtype. Finite entries keep the exact cast of their FP32 reduction. With a fused bias, finite dot entries keep the existing FP32 bias add (FP64 when the bias is FP64); nonfinite dot entries recompute dot and bias together in FP64. For non-FP16 `split_k > 1`, the reduction is summed sequentially in split order instead of `output.sum(0)`; 2- and 4-way sums match `sum(0)` bitwise and 8-way sums differ only by FP32 reduction order. FP16 split-K keeps the Torch reduction order and adds the bias in FP32/FP64 before the final cast. FP16 weights over FP16 activations cannot overflow FP32 and skip the check; GEMV with `input_scale` keeps the FP32 folded weight instead of narrowing it. |
| Determinism | No atomics. Split-K partials are reduced deterministically in split order, and each repaired entry is computed from the same operands in a fixed `K` order. Repeated runs produce identical results. |
| Arch coverage | Fused repair is enabled on the existing CUDA and ROCm kernel gates. The native dense epilogue runs on CUDA and ROCm; ROCm also keeps its existing HIP dense reduction path. Other architectures were not re-measured and follow the existing gates. |
| Resources | No additional shared memory or global workspace. Repair accumulators are tile-local FP64 registers; measured compiled tiles use no more registers than the baseline and show no spills. |
| Runtime contract | The repair decision is device-side: no host synchronization, data-dependent host branch or new stream. CUDA Graph capture/replay and `torch.compile` are covered. Wide-autograd paths are unchanged. |
| Selectability | No environment switch. The reference path remains `backend=BACKEND.TORCH` for dense comparisons; direct `gptq_gemv`/`gptq_gemm` calls and `split_k=1` provide kernel-level A/B selection. |

### Validation and measured impact

`tests/kernels/test_gptq_bf16_cancel_10440.py` covers same-chunk and
across-chunk cancellation positions, `desc_act`, `split_k` 1/2, optional
`input_scale`, fused bias cancellation and finite-output parity, bias dtype and
alignment in the split-K launcher cache, output-width
tails, strided `g_idx`, FP32 output, CUDA Graph replay, compiled dense
epilogues, the Triton fallback and split-K launcher caches, non-contiguous
dense operands, finite-output bitwise equality, and preservation of genuinely
nonfinite inputs. The analytic fixture
`weight * (2**126 - 2**126 + 0.25)` is independent of the kernel reduction
order.

Interleaved A/B runs against the same commit without the change measured:
auto split-K BF16 GEMM 1.00-1.07x faster on CUDA; forced `split_k=1` BF16
GEMM 0.96-1.00x (the device check adds roughly 1-3us, largest in relative
terms on the narrowest tiles); FP16 GEMM/GEMV 1.00x; and ROCm BF16 GEMM
0.98-0.99x, within the 3% noise floor. Dense CUDA wide-reduction epilogues
measured 0.88-1.00x: the cast/repair op adds about 1-3us at small row counts
and is within 1-2% at larger shapes. No dispatch threshold or AUTO ranking
changed.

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
    I -->|"yes"| J["FP32 partials S x M x N<br/>fused sum, cast and repair"]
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
  sums are FP32 `[S, M, N]`; non-FP16 activations reduce them in a fused
  sum/cast/repair launch while FP16 keeps `.sum(0)`. There are no atomics.
  CDNA4/RDNA4 keep their previously measured single-pass launch.

## Before and after

| Mechanism | Before (`main`) | After |
| --- | --- | --- |
| `TritonV2Linear.forward` (`tritonv2.py:160-186`) | always `QuantLinearFunction` | gates, then `TorchLinear._forward_eager` |
| packed words (`gptq_gemm.py:215-275`) | `[BLOCK_K, BLOCK_N]` addresses; each word fetched `32 / bits` times | one `[BLOCK_K / pack_factor, BLOCK_N]` load, unpacked in registers |
| scales / zeros | per-element gather even for identity `g_idx` | one `[BLOCK_N]` row per K-tile when the group is uniform |
| Ada gate (`gptq_gemm.py:144-146`, `arch.py:70-71`) | `M <= 16`, `K <= 2048`, `N <= 2048` | `M <= 64`, no K/N caps |
| Blackwell | no launch entry | `blackwell` entry, same kernel |
| split-K | none | deterministic FP32 partials, `S` in `{2, 4, 8}` |
| overflow decode (`tritonv2.py:185`) | `QuantLinearFunction` stores `inf`, GEMM returns `NaN` | parent wide decode, finite output |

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
