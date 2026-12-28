<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# AMD RDNA4 (gfx1200 / gfx1201 / gfx1250) support

This page describes GPT-QModel behaviour on AMD RDNA4 consumer/workstation GPUs
(for example the Radeon AI PRO R9700, `gfx1201`). The CDNA baseline is
`gfx950` (MI350X/MI355X) and `gfx942`; its tuned values are unchanged.

> **ROCm requirement.** GPT-QModel supports **ROCm >= 10.1** only. On older
> runtimes `import gptqmodel` and model loading emit a warning asking you to
> upgrade to the latest ROCm release. ROCm 10.1 includes HIP 7.16;
> `torch.version.hip` is the HIP runtime version, not the ROCm release. The
> measurements below use ROCm 10.1.

> **Verification status.** Measured on an AMD Radeon AI PRO R9700 (`gfx1201`,
> HIP 7.16.26385, torch 2.16.0.dev20261029+rocm10.1). Kernel numerics, the
> fused/split crossover, `v_wmma` lowering and quantization stages below are
> **measured on that hardware**; rows without a measurement say so explicitly.
> No `gfx1200` or `gfx1250` SKU was available, so those entries share the
> `gfx1201` table by family and are **not** independently measured.

## Architecture families

Architecture detection lives in `gptqmodel/utils/arch.py`:

| Function | Meaning |
|---|---|
| `normalize_arch(name)` | strip `:sramecc+` / `:xnack-` style suffixes, lower-case |
| `rocm_arch(device)` | cached `gcnArchName` for a device, `None` off ROCm |
| `is_rocm_fused_arch(device)` | `gfx950` and `gfx120*` / `gfx125*` only |
| `arch_class(device)` | `cdna4` / `rdna4` / `rdna3` / `other` |
| `wave_size(device)` | 32 on RDNA, 64 on CDNA |
| `gate_limits(device)` | `(small_m_max, max_in_features)` for the fused GPTQ kernels |
| `gemm_fused_dtypes(device)` | activation dtypes the fused small-M GEMM is a measured win for |

`torch.cuda.get_device_capability()` is never used to classify AMD hardware; on
ROCm it returns an unrelated numeric pair.

RDNA4 is wave32 (the Triton AMD backend uses `warp_size = 32` for
`gfx_major >= 10`), while the historically tuned CDNA kernels assume wave64
scheduling. The fused GPTQ kernels therefore keep a per-architecture launch
table instead of a single module-level constant set.

## Backend support matrix

| Backend | gfx1200 | gfx1201 | gfx1250 | Notes |
|---|---|---|---|---|
| GPTQ Torch (fused GEMV / small-M GEMM / dequant) | ✅ (family table) | ✅ measured | ✅ (family table) | Per-arch launch table: RDNA4 GEMV `block_n=16/num_warps=4`, GEMM `(32, 32)/num_warps=4`, base gate `(16, 17408)` with a [measured extension through M=32](#small-m-gptq-gemm-dispatch); `tl.dot` lowers to `v_wmma_f32_16x16x16_f16`; **fused small-M GEMM is FP16-only** (BF16 goes through dequantize + matmul), GEMV keeps both dtypes |
| GPTQ Triton dequant (`triton_utils/dequant.py`) | ✅ (family table) | ✅ measured | ✅ (family table) | Per-arch launch table: RDNA4 `x_block=2048/num_warps=4/num_stages=1` (74.5 us geomean vs the CDNA tile's 81.7 us on gfx1201). Output is bit-identical to the CDNA tile; the tile only changes the launch shape |
| AWQ Triton GEMM (`FORMAT.GEMM` → `AwqGEMMTritonLinear`) | ✅ | ✅ measured (per-device plan table) | ✅ (family table) | portable Triton; capability-based dispatch removed for ROCm. A HIP host reports a seven-field `device_identity` (the HIP arch is appended, `capability` is `None`), and the scheduler now has an exact-match RDNA4 rule set instead of always falling back to the generic tile. Measured 1.67x-10.01x faster than that generic policy at the 4090 rule shapes (`(M,N,K,G)` in the M<=128 band). The measured rule table is FP16-only; BF16 activations and BF16/FP32 scales are accepted by the kernel and use the generic wide-scale plan. See *AWQ GEMM scheduler on RDNA4* below |
| AWQ `FORMAT.GEMV` / `GEMV_FAST` / `LLM_AWQ` | ❌ native / ✅ `FORMAT.GEMV` via `AWQ_GEMV_TRITON`, `GEMV_FAST`/`LLM_AWQ` via portable Torch | ❌ native / ✅ same split measured | ❌ native / ✅ same split (family table) | The native CUDA extension (`gemv_forward`/`gemmv2_forward`/`gemv_fast_forward_decode`) is still CUDA-only and hipcc rejects it (`cuda_fp16.h`, CUDA inline asm, 64-bit-only warp mask); the native classes keep `SUPPORTS_DEVICES=[DEVICE.CUDA]`. **`FORMAT.GEMV`**: `BACKEND.AWQ_GEMV_TRITON` runs the same packed layout with a portable Triton kernel (`quantization/awq/modules/triton/gemv.py`, FP32 accumulation, weights staying packed, output dtype == input dtype). AUTO quantize resolves it (`awq_gemv_pack_backend`), while the generic AUTO load order keeps its `SUPPORTS_FORMATS` priority `0`, so reload a GEMV checkpoint with `BACKEND.AWQ_GEMV_TRITON`; measured 6.6-30.7x faster than the split dequantize+matmul path, at parity (0.81-1.38x) with the `FORMAT.GEMM` Triton GEMM at M==1. **`FORMAT.GEMV_FAST`/`FORMAT.LLM_AWQ`** have no Triton kernel: `AwqGEMVFastTorchLinear`/`LLMAwqTorchLinear` read the identical interleaved INT16 layout in portable Torch, dequantizing a bounded FP32 tile per forward and retaining only the packed storage. AUTO quantize resolves them through `awq_gemv_fast_pack_backend` -> `BACKEND.AWQ_TORCH` (#5109), and an AUTO load resolves the same reader through `PORTABLE_FALLBACK`, so quantize -> save -> reload completes on ROCm. A CPU-only host resolves `FORMAT.GEMV` to `BACKEND.AWQ_TORCH` (`AwqGEMVTorchLinear`) and the other two to their Torch readers as well |
| QQQ | ✅ `QQQ_TORCH` only | ✅ | ✅ | `QQQLinear` (Marlin-derived W4A8) is CUDA-only and there is **no** Triton port (see *QQQ* below); AUTO selects `QQQTorchLinear` |
| Paro Triton | ✅ AUTO (family table) | ✅ AUTO measured (per-family tiles) | ✅ AUTO (family table) | portable Triton ops; AUTO selects `PARO_TRITON` on ROCm and keeps `ParoLinear` on CUDA. Per-family, row-banded launch table; the RDNA4 tiles are 1.31-1.72x faster than the historical CUDA tile (see *Paro Triton* below) |
| GGUF | ✅ `GGUF_TRITON` (AUTO) or `GGUF_TORCH` | ✅ measured | ✅ (family table) | `GGUF_TRITON` now declares `DEVICE.ROCM` and validates there; on ROCm `_cuda_device_capability()` returns `None`, so only the generic launch configs run (no SM80/SM89 specialization). Measured 5.0-13.1x faster than `GGUF_TORCH` at decode **and** prefill, so AUTO (priority 45) selects it; `GGUF_TORCH` stays available via `BACKEND.GGUF_TORCH` |
| FP8 Torch | ✅ (family table) | ✅ measured | ✅ (family table) | `_scaled_mm` accepts `float8_e4m3fn`/`e5m2` and rejects the `fnuz` encodings on gfx1201; a rejected dtype is logged once and falls back to dequantize + matmul |
| VPTQ | ✅ via `VPTQ_TORCH` (`vptq_cuda` is CUDA-only and rejects ROCm explicitly) | ✅ | ✅ | `VPTQCudaLinear` ranks above `VPTQLinear` (110 vs 100) so AUTO loads the fused kernel on NVIDIA; `validate_once` rejects ROCm before any build, so AUTO still lands on `VPTQ_TORCH` here |
| EXL3 | ✅ `EXL3_EXLLAMA_V3` (AUTO) or `EXL3_TORCH` | ✅ `EXL3_EXLLAMA_V3` (AUTO), measured | ✅ `EXL3_TORCH` only | tensor-core GEMM tables are `nullptr` on ROCm, but the native HIP GEMV and WMMA GEMM cover `gfx1200`/`gfx1201`. AUTO selects `EXL3_EXLLAMA_V3` when every selected ordinal is gfx120x and the extension is loadable or buildable; `gfx1250`, CDNA, other ROCm targets and hosts without the HIP ops keep `EXL3_TORCH`. Parity harness and baseline in *EXL3 on RDNA4* |
| Marlin / Machete / Swordfish / BitBLAS / W4A-NVFP4 | ❌ | ❌ | ❌ | deliberately unsupported: NVIDIA-only kernels (Marlin `mma.sync`/`cp.async` with tile permutes, Hopper/Blackwell CUTLASS for Machete/Swordfish, BitBLAS TensorCore IR, SM12.1 FP4 tensor cores for W4A-NVFP4) with no HIP lowering. None lists `DEVICE.ROCM`, so the AUTO candidate list filters them out before validation; an explicit selection fails with an actionable error naming the portable backend. See *Deliberately unsupported backends* below |

### AWQ GEMV-family AUTO resolution

`FORMAT.GEMV` quantization used to hardcode `BACKEND.AWQ_GEMV`, the native
CUDA-only kernel, so `backend=AUTO` aborted before calibration on ROCm. The
quantize path now asks `awq_gemv_pack_backend(device_type=..., is_rocm=IS_ROCM)`
for the pack kernel; the generic AUTO load order is unchanged. A CPU-only host
resolves to `BACKEND.AWQ_TORCH` (`AwqGEMVTorchLinear`), so `quantize()` ->
`save()` produces the requested GEMV checkpoint and the in-session model still
runs (issue #4554).

`FORMAT.GEMV_FAST`/`FORMAT.LLM_AWQ` have no Triton kernel, so their quantize
path asks `awq_gemv_fast_pack_backend` instead and resolves to
`BACKEND.AWQ_TORCH` on CPU and ROCm (#5109). Their portable readers
(`AwqGEMVFastTorchLinear`, `LLMAwqTorchLinear`) declare `DEVICE.ROCM`, so the
AUTO *load* of a saved checkpoint resolves them through the per-family
`PORTABLE_FALLBACK` in `select_quant_linear`; no explicit backend is needed.

```mermaid
flowchart TD
    A["quantize(format, backend=AUTO)"] --> B{"format"}
    B -- "GEMV" --> C{"device_type"}
    B -- "GEMV_FAST / LLM_AWQ" --> F{"device_type / is_rocm"}
    C -- "cpu" --> J["awq_gemv_pack_backend<br/>BACKEND.AWQ_TORCH"]
    C -- "cuda + IS_ROCM" --> K["awq_gemv_pack_backend<br/>BACKEND.AWQ_GEMV_TRITON"]
    C -- "cuda" --> L["awq_gemv_pack_backend<br/>BACKEND.AWQ_GEMV"]
    F -- "cpu or IS_ROCM" --> M["awq_gemv_fast_pack_backend<br/>BACKEND.AWQ_TORCH"]
    F -- "cuda" --> N["awq_gemv_fast_pack_backend<br/>BACKEND.AWQ_GEMV_FAST"]
    J --> J2["AwqGEMVTorchLinear"]
    K --> K2["AwqGEMVTritonLinear"]
    L --> L2["AwqGEMVLinear"]
    M --> M2["AwqGEMVFastTorchLinear<br/>LLMAwqTorchLinear"]
    N --> N2["AwqGEMVFastLinear<br/>LLMAwqLinear"]
    J2 --> P["quantize -> save -> AUTO reload<br/>on CPU"]
    M2 --> Q["quantize -> save -> AUTO reload<br/>on CPU and ROCm"]
    K2 --> R["quantize -> save -> reload<br/>with BACKEND.AWQ_GEMV_TRITON"]
    L2 --> S["quantize -> save -> reload<br/>with BACKEND.AWQ_GEMV"]
    N2 --> T["quantize -> save -> reload<br/>with BACKEND.AWQ_GEMV_FAST"]
    K2 -. "AUTO load still refuses native GEMV" .-> U["AWQ_GEMV_ROCM_UNSUPPORTED"]
    style U fill:#f8d7da,stroke:#b02a37,stroke-width:2px
```

### hipBLASLt is present but untuned

The ROCm SDK ships Tensile libraries for `gfx1200`, `gfx1201`, and `gfx1250`
(check `hipblaslt/library/`). The claim that "RDNA4 has no hipBLASLt library" is
incorrect; the libraries exist but are not tuned for RDNA4.

They are also not reproducible across processes on this stack: rocBLAS forwards
its GEMMs to hipBLASLt, and hipBLASLt selects a different kernel per process for
the same shape (`MT64x64x16` vs `MT256x128x8`, or a split-K variant). Two
identical GPTQ runs then save different checkpoints — measured on Qwen2.5-0.5B,
334/795 tensors differed, starting at layer 0's `cholesky_inverse`. GPT-QModel
therefore exports `ROCBLAS_USE_HIPBLASLT=0` at import unless the caller already
set it, so rocBLAS runs its own deterministic kernels.

That pin is scoped to methods that build a Hessian or input Gram. #4079 forced
rocBLAS for every calibrated run; on gfx1201 rocBLAS has no fast fp16/bf16
kernels, so AWQ and RTN paid 8-14x on their GEMMs with no determinism gain. A
run plan that contains a Hessian/Gram builder - GPTQ, QQQ, VPTQ, MACaQ, EXL3, or an EoRA adapter (`_needs_deterministic_hessian` in
`gptqmodel/models/base.py`) - now pins rocBLAS, as does Paro (no Hessian, but
hipBLASLt's per-process kernel choice made seeded runs differ, #4460); every
other method pins hipBLASLt for its whole run. An AWQ plan with an EoRA adapter
therefore pins rocBLAS for the whole run as well: EoRA's fp32 input Gram
accumulates from the same calibration forwards, and the guard cannot switch
backends for a nested secondary phase. #4105 gated
this on `ProcessorStep.GPTQ` alone and therefore dropped QQQ, which does build a
Hessian: four QQQ runs then produced three distinct checkpoints differing in
490/627 tensors (issue #4123). The Hessian builders keep the pin for the
calibration forward and replay as well as the fp32 `X^T X` GEMM, because those
forward activations feed the Hessian: pinning only the Hessian regressed
Qwen2.5-0.5B-Instruct to 332/795 differing tensors across processes. Measured
`F.linear` throughput, bf16 4096x4096x14336: 9.5 TFLOPS on rocBLAS vs 139.0
TFLOPS on hipBLASLt, which the methods without a Hessian now keep. With the gate
corrected, cross-process determinism is 0 differing tensors for GPTQ, QQQ, EXL3
and MACaQ; VPTQ still differs 11-12/305 because its k-means `index_add_` is
nondeterministic, independently of BLAS. See
[ROCm default process environment](rocm-default-environment.md#quantization-blas-scope)
for the flow and the full table.

An explicit `ROCBLAS_USE_HIPBLASLT=1` (or
`KernelConfig(rocm_quant_blas="hipblaslt")`, or the opt-out spellings `""`, `0`, `off`
and `default`) opts back into hipBLASLt. It is faster but not reproducible
across processes: `ROCBLAS_USE_HIPBLASLT=1` gave 224/483
differing tensors across two GPTQ runs, and four
`KernelConfig(rocm_quant_blas="hipblaslt")` runs split into two kernel-selection
groups differing in 222/483 (the issue measured 224/482). GPT-QModel warns once
whenever the pin is skipped, including the opt-out spellings.

Cold hipBLASLt library loading also dominates a cold quantize on CDNA.
hipBLASLt remains available as an explicit experiment. Attach it to the
quantization config so each quantization run installs it:

```python
from gptqmodel import CalibrationConfig, GPTQModel
from gptqmodel.backend import RuntimeConfig
from gptqmodel.quantization import GPTQConfig

qcfg = GPTQConfig(bits=4, runtime=RuntimeConfig(rocm_quant_blas="hipblaslt"))
model = GPTQModel.load(src="org/model", quant=qcfg)
model.quantize(CalibrationConfig(dataset=calibration_dataset))
```

A bare `configure_kernel(KernelConfig(rocm_quant_blas="hipblaslt"))` call does
not last: every `GPTQModel.load` and both quantization loopers install the
policy their config resolves to, so a process-wide policy set beforehand is
reset to the default.

`gptqmodel.utils.rocm.quantize_tuning(device)` returns
`{"blas_backend", "amp", "prewarm_ops"}`; `amp` stays disabled on ROCm
(including RDNA4) until autotune overhead is measured on RDNA4.

### Default process environment

ROCm also gets an allocator default without `expandable_segments`: on this
stack, `expandable_segments:True` combined with `torch.cuda.empty_cache()`
corrupts ordinary Torch results (measured 0–294912 bad rows across runs of the
issue's 2097152×16 matmul repro) and GPT-QModel empties the cache throughout
quantization. CUDA keeps `expandable_segments:True`. Both defaults defer to a
caller-provided value. See
[ROCm default process environment](rocm-default-environment.md) for the flow,
the precedence rules and the before/after numbers.

### Paro Triton

`ParoTritonLinear` now declares `DEVICE.ROCM` alongside `DEVICE.CUDA`,
which resolves the contradiction with the HIP `libdevice` branch in
`quantization/paro/modules/triton/sym_ste.py`. The decision is based on
inspection, not hardware: the runtime GEMM/GEMV kernels use only portable
Triton (`tl.load`/`tl.store`, shifts, `tl.interleave`, `tl.dot`) with no
CUDA-only intrinsic, inline PTX, or libdevice call, and the launch path uses
`torch.cuda.device`, which HIP also provides.

`ParoTritonLinear.SUPPORTS_FORMATS = {FORMAT.PARO: 10}` makes it AUTO-eligible,
and `auto_select_priority()` returns that rank on ROCm. It therefore wins AUTO
over `ParoLinear`, whose ROCm rank is demoted to 0 because its AWQ GEMM is
CUDA-only and it would dequantize the whole packed weight on every forward
(#4914). On CUDA `ParoTritonLinear` returns 0 and `ParoLinear` keeps its higher
rank, so an explicit `BACKEND.PARO_TRITON` is still required there. A Paro
checkpoint reloaded with `backend="auto"` resolves to `ParoTritonLinear` on
ROCm; on CPU it resolves to `ParoLinear`.

**Verified on gfx1201.** Both Triton kernels (`decode` and `prefill` launch
configs) were A/B'd against an independent FP64 Torch oracle that unpacks the
4-bit codes and applies `(code - zero) * scale` itself, for `group_size` 32/64/128
in the 256x256 to 4096x4096 shape range, `M` in {1, 2, 8, 16, 32, 64}, and FP16
and BF16 activations:

| Check | Result |
|---|---|
| `paro_dequantize_triton` vs FP64 oracle | max abs err 7.5e-09, max rel err 6.0e-08 (FP32 output = exact) |
| `decode` / `prefill` GEMM, FP16 | arithmetic error 2.8e-04 to 3.1e-04 relative to an FP64 truth; output dtype == input dtype |
| `decode` / `prefill` GEMM, BF16 | arithmetic error 2.2e-03 to 2.4e-03 relative; output dtype == input dtype |

The BF16 relative error is dominated by the BF16 output rounding, not the
kernel: against the output rounded once to BF16 the max absolute error is
4.8e-02 for a value range whose half-ULP is 5.8e-02 (< 1 ULP), and the FP16 case
is 5.4e-03 against a 7.2e-03 half-ULP (0.75 ULP). The fused Paro rotation
(`gptqmodel_ext/paro`) also loads and runs on gfx1201; its error versus an
FP64 no-rounding oracle is smaller than the pure-Torch reference path's
(FP16 3.7e-04 vs 4.4e-04 at K=1024, BF16 3.4e-03 vs 3.6e-03).

### Paro per-family launch table

`quantization/paro/modules/triton/gemm.py` used to hardcode the CUDA tiles
for every GPU: decode `(BLOCK_M=4, BLOCK_N=128, BLOCK_K=32, warps=4, stages=2)`
and prefill `(32, 128, 32, warps=8, stages=4)`. Those are wave64/CDNA shapes;
`num_warps=8` is 256 threads with a wave32 mapping on RDNA4, which is not the
scheduling the tile was tuned for.

It is now a per-`tuning_family` table with row bands (decode `M <= 8`,
medium `M <= 64`, large above):

| family | decode | prefills 9-64 rows | prefill > 64 rows |
|---|---|---|---|
| `rdna4` | `(4, 64, 64, 4, 1)` | `(32, 64, 64, 4, 2)` | `(64, 128, 64, 4, 2)` |
| every other family | `(4, 128, 32, 4, 2)` (historical) | `(32, 128, 32, 8, 4)` (historical) | same |

Only `rdna4` is retuned; `cdna4`/`ada`/`hopper`/`blackwell` keep the historical
tile until each is measured. A latent bug was fixed at the same time:
`block_size_k` is now clamped to `group_size` (`min(block_size_k, group_size)`),
because a K tile that spans more than one quantization group multiplies the
wrong scale into half of the tile (BLOCK_K=64 with group_size=32 gave 0.6-1.0
relative error before the clamp).

Measured on gfx1201, 4-bit, `group_size=128`, FP16, median of 21 iterations
after 5 warm-ups, 256 MiB L2 flush before every iteration and CUDA events
around the launch; new tile vs the historical tile:

| M | K | N | new us | old us | speedup |
|---|---|---|---|---|---|
| 1 | 14336 | 4096 | 181.30 | 269.13 | 1.48x |
| 4 | 4096 | 4096 | 77.72 | 102.18 | 1.31x |
| 16 | 14336 | 4096 | 206.87 | 288.76 | 1.40x |
| 64 | 14336 | 4096 | 222.37 | 325.10 | 1.46x |
| 128 | 5120 | 8192 | 186.06 | 296.69 | 1.59x |
| 1024 | 14336 | 4096 | 1680.99 | 2893.65 | 1.72x |

The new tile is bit-identical to the old one for group sizes 32/64/128 in FP16
and BF16 (the tile only changes which scale each lane loads), and against an
FP64 oracle FP16 stays at 4.99e-04 max relative error.

### QQQ has no Triton port (deliberate)

`QQQLinear` is a Marlin-derived W4A8 kernel (`gptqmodel_ext/qqq/qqq_gemm.cu`,
1122 lines) whose inner loop is CUDA inline PTX: `cp.async.{cg,ca}` pipeline
stages, `mma.sync.aligned.m16n8k16.row.col.satfinite.s32.s8.s8.s32`,
`ldmatrix.sync.aligned.m8n8.x2`, `__cvta_generic_to_shared`, `cvt.rn.f16.f32`
and `ld.global.acquire.gpu` for the split-K workspace lock. hipcc cannot lower
any of that, and a Triton rewrite would first have to reimplement the packed
format itself: the Marlin tile permutation `_perm`/`_perm_i`, the two
`_scale_perm*` permutations, the `(in_features/16, out_features*2)` int32
layout, the per-token INT8 `dynamic_quant` and the FP32 `s_channel`/FP16
`s_group` rescale. That is a new kernel plus a new logistic-quantization
contract, not a port, so it is **not** attempted here.

`AUTO` on ROCm selects the portable `QQQTorchLinear` (the same class the CPU
path uses) and `QQQLinear` rejects a HIP host in `validate_once()` without
attempting the ~18 s JIT build. `QQQ_ROCM_UNSUPPORTED` states this.

### Deliberately unsupported backends

Marlin, Machete, Swordfish, BitBLAS and W4A-NVFP4 are **not** ported:

| Backend | Why not |
|---|---|
| Marlin (`GPTQ Marlin`/`AWQ Marlin`) | CUDA `mma.sync`/`cp.async`/`ldmatrix` with Marlin tile permutes and a split-K workspace protocol; the same reason QQQ is not portable |
| Machete | Hopper-only CUTLASS (SM90) GEMM; no HIP target in the vendored sources |
| Swordfish | Blackwell (SM100/SM110) CUTLASS w4a16/w8a16 GEMM |
| BitBLAS | emits NVIDIA TensorCore IR and compiles CUDA modules; no ROCm backend |
| W4A-NVFP4 | block-scaled FP4 tensor cores, SM12.1 only; gfx1201 has no FP4 MMA |

None of them lists `DEVICE.ROCM`, so `get_auto_backend_kernel_mapping()`'s
candidate list is filtered by `SUPPORTS_DEVICES` before validation and `AUTO`
can never reach them (they are registered at priority 100+ for NVIDIA, which
does not matter on ROCm). An explicit selection fails with a message that names
the portable alternative: `Marlin kernel is not supported on ROCm.`,
`Swordfish (BACKEND.SWORDFISH) is CUDA-only: ... Use BACKEND.GPTQ_TORCH /
AWQ_GEMM_TRITON (or AUTO) on ROCm.`, the equivalent Machete/BitBLAS text, and
for any other CUDA-only kernel
`... is CUDA-only and does not run on ROCm; select a portable *Torch or
*Triton backend for this quantization method instead`.
Kernels that are not CUDA-only name their actual families instead, e.g.
`TorchFusedLinear only supports `cpu, xpu` and does not run on ROCm`.

## Measured RDNA4 numbers (gfx1201, R9700)

Fused (product kernel) vs `dequantize_weight() + matmul`, FP16, 4-bit,
group_size 128, median of 30 iterations after warm-up:

| K | N | M | fused us | split us | speedup |
|---|---|---|---|---|---|
| 2048 | 2048 | 8 | 23.8 | 43.9 | 1.85x |
| 4096 | 4096 | 8 | 69.6 | 94.6 | 1.36x |
| 5120 | 5120 | 8 | 111.0 | 108.8 | 1.01x |
| 6144 | 6144 | 8 | 134.0 | 246.4 | 1.84x |
| 8192 | 2048 | 8 | 84.7 | 146.6 | 1.73x |
| 11008 | 4096 | 8 | 121.1 | 370.5 | 3.06x |
| 14336 | 4096 | 8 | 179.1 | 482.3 | 2.69x |
| 17408 | 5120 | 8 | 331.1 | 686.2 | 2.07x |
| 6144 | 6144 | 128 | 396.6 | 269.2 | 0.68x (split wins) |

These measurements set the RDNA4 base gate to `(16, 17408)`. The
[small-M dispatch table](#small-m-gptq-gemm-dispatch) lists the projections
that also use the fused kernel through M=32.

Launch-table sweep (K=4096, N=4096, M=8, us): `(16,16)` 86.3, `(32,16)` 87.5,
`(16,32)` 85.4, `(32,32)` 69.6, `(16,64)` 146.6, `(32,64)` 186.6. Across all
swept shapes `(32,32)` had the lowest worst-case regret (1.138x) versus
`(16,16)`'s 1.365x. `.amdgcn` for the GEMM kernel contains
`v_wmma_f32_16x16x16_f16`; the GEMV kernel has no `tl.dot` and correctly
contains none.

GEMV tile sweep (us, K=4096/N=4096, M=1): `(bn=8,nw=4)` 43.5,
`(bn=16,nw=4)` 41.8, `(bn=16,nw=8)` 42.2, `(bn=32,nw=4)` 65.4. `(16, 4)` also
won at K=2048/3584/5120; `(16, 8)` was best at K=8192/N=2048 (44.1 vs 45.6).

Quantization stage timings (`scripts/benchmark_rdna4_quant.py`,
Qwen2.5-0.5B-Instruct, 4-bit, group_size 128, 32x128 calibration tokens,
BLAS backend `rocblas` throughout; single process, one R9700):

| Method | model load (s) | quantize (s) | save (s) | total (s) | peak VRAM (MiB) |
|---|---|---|---|---|---|
| GPTQ | 0.47 | 32.39 | 0.31 | 33.62 | 413.8 |
| AWQ | 0.41 | 47.84 | 0.35 | 48.90 | 354.2 |
| QQQ | 0.41 | 17.58 | 0.46 | 18.82 | 88.0 |
| Paro | 0.53 | 194.61 | 0.41 | 195.84 | 298.1 |

Paro's quantize stage includes the JIT build/load of the fused rotation
extension, so it is a cold-cache number. These are wall-clock measurements of a
single run, not a tuned or repeated benchmark.

### Inference numerics (fused GPTQ kernels, gfx1201)

`tests/kernels/test_gptq_rocm_gemv.py` (30 passed, 19 skipped) and
`tests/kernels/test_gptq_rocm_gemm.py` (70 passed, 73 skipped) compare the fused
kernels against an independent FP64 Torch oracle at `rtol=atol=2e-3` for
2/4/8-bit, group sizes 128 and 256, and several K/N shapes; both assert the
output dtype equals the input dtype. The skips are the CDNA4 (`gfx950`)-only
cases on an RDNA4 host. Dense-weight residency is judged from the module's
persistent state after the first *and* repeated forwards (the fused GEMV/GEMM,
the RDNA4 BF16 split path, and the CPU dequantize+matmul fallback at M=1 and
small M): no dense/dequantized copy is installed, `qweight`/`scales`/`qzeros`
remain the only full-size resident tensors, and `KernelConfig.torch_cache_weights` stays
unset.

### Bias epilogue on ROCm (fused before rounding)

`TorchLinear` adds the bias to the FP32 partial sum and rounds the result once.
The visible output is therefore `round(matmul + bias)`, not
`round(matmul) + bias`. Which matmul supplies the partial sum depends on
dispatch:

| Path | Partial sum | Epilogue |
|---|---|---|
| Fused GEMV (M=1) | `gptq_gemv(..., out_dtype=float32)` | `(raw + bias.float()).to(x.dtype)` |
| Fused small-M GEMM | `gptq_gemm(..., out_dtype=float32)` | `(raw + bias.float()).to(x.dtype)` |
| Split `dequantize + matmul` | `torch.addmm(bias, x, weight)` when `_can_fuse_cpu_hip_bias` | one rounding to `x.dtype` |
| Split path, broadcast bias or mismatched dtype | `torch.matmul(x, weight)` | standalone add in the promoted dtype |

`_can_fuse_cpu_hip_bias` (`gptqmodel/nn_modules/qlinear/_numerics.py`) is the
single decision point: it is enabled for low-precision ROCm or CPU activations
with a matching-dtype bias, and only when the bias broadcasts to the flattened
2D output. `matmul_fp32_reduce` disables ambient autocast around the `addmm`
epilogue so the fused reduction keeps its FP32 precision.

Streaming uses the same bias ordering in decode and prefill. On ROCm, a
single output tile uses `torch.addmm(..., out=out_slice)` with a matching-dtype
bias. The explicit output bypasses autocast and the GEMM adds bias before
rounding. Under autocast with multiple tiles, `matmul_fp32_reduce` keeps each
tile's GEMM result contiguous before copying it to the output slice. A wider
stored bias also uses the wide helper. Unbiased ROCm tiles use a zero-beta
product.

```mermaid
flowchart TD
    A["TorchLinear._forward_dispatch"] --> B{"Fused GEMV / GEMM selected?"}
    B -- "yes" --> C["gptq_gemv / gptq_gemm with out_dtype=float32"]
    C --> D["_apply_fused_bias: (out + bias.float()).to(x.dtype)"]
    B -- "no" --> S{"Streaming available?"}
    S -- "yes" --> T["_forward_streaming: per-tile bias epilogue"]
    S -- "no" --> E{"_can_fuse_cpu_hip_bias?"}
    T --> H
    E -- "yes" --> F["torch.addmm(bias, x_flat, weight)"]
    E -- "no" --> G["torch.matmul then add bias"]
    D --> H["visible output"]
    F --> H
    G --> H
```

The oracles in `tests/kernels/test_gptq_rocm_gemm.py` and
`tests/kernels/test_gptq_rocm_gemv.py` apply the same rule: they add the bias to
an independent FP64 accumulation and round once. FP32 arithmetic error is still
compared separately against the FP64 accumulation, and a visible difference from
the rounded FP64 oracle is only accepted when the FP32 and FP64 fused values
straddle the rounding boundary
(`|fp64_midpoint - fp64_fused| <= |fp32_fused - fp64_fused|`).

Representative measurement (4-bit, group size 128, `K=2048`, `N=1024`, one
seeded sample per row):

| Activation | Path | Fused-rule mismatches | Differs from `round(fp64 + bias)` | Unexplained |
|---|---|---|---|---|
| float16 | GEMV (M=1) | 0 | 0 | 0 |
| float16 | fused GEMM (M=2) | 0 | 17 elements | 0 |
| bfloat16 | GEMV (M=1) | 0 | 0 | 0 |
| bfloat16 | split `addmm` (M=2) | 0 | 0 | 0 |

The earlier contract compared the visible value with `round(matmul) + bias` and
rejected the shipped epilogue; it was a stale test rule, not a kernel regression.

### Activation dtype gate for the fused small-M GEMM (gfx1201)

`scripts/benchmark_rdna4_inference.py` (4-bit, group_size 128, median speedup of
fused module forward vs `dequantize + matmul`; the dtype comparison below was
measured at M=2..16). The BF16 column is the
**pre-gate** measurement, i.e. what the fused kernel did when it was still
dispatched; it is the evidence for adding the gate, not the post-gate result
(post-gate BF16 small-M dispatch count is 0 and speedup is ~1.00x):

| K | N | FP16 (median, range) | BF16 (median, range) |
|---|---|---|---|
| 2048 | 2048 | 1.16x (1.11-1.52) | 0.90x (0.72-0.96) |
| 4096 | 4096 | 1.60x (1.43-1.68) | 0.78x (0.43-1.35) |
| 5120 | 8192 | 2.51x (2.10-2.53) | 1.17x (1.03-1.42) |
| 8192 | 2048 | 1.68x (1.52-1.83) | 0.70x (0.61-0.85) |

Band medians (pre-gate): FP16 small-M 1.64x / BF16 0.85x; decode 2.37x vs 3.01x; large-M
(64/128) 0.99x vs 0.98x (no fused dispatch, as designed).

BF16 loses to the split path at the shipped RDNA4 launch tile `(32, 32)` across
the swept shapes, so `torch.py` gates the fused small-M GEMM to the dtypes
returned by `gemm_fused_dtypes()`: `{float16}` on RDNA4, `{float16, bfloat16}`
on CDNA4 (unchanged). GEMV (M=1) is faster in both dtypes on gfx1201 (FP16
1.64x-3.67x, BF16 1.40x-2.84x) and is deliberately not dtype-gated.

The gate is applied in `_can_use_rocm_gemm()`; gated-off shapes take the exact
dequantize + matmul path an unregistered architecture takes, so correctness is
unaffected. `tests/kernels/test_gptq_rocm_gemm.py` asserts this by reproducing
the visible output from an independent decode of the packed weights and
checking dispatch against `gemm_fused_dtypes`.

A per-tile sweep suggests the BF16 loss is a tile-choice effect rather than a
kernel limitation, but that sweep crashed the GPU (`HSA_STATUS_ERROR_MEMORY_FAULT`)
and is not a trustworthy basis for shipping a second launch table; retuning BF16
on RDNA4 is left as future work.

Re-measured on 2026-11-04 at the shipped `(32, 32)` tile, 4-bit gs=128, M in
{2, 8, 16}, median of 21 iterations after 5 warm-ups with a 256 MiB L2 flush and
CUDA events (`scripts/benchmark_rdna4_inference.py` harness, BF16 module vs an
explicit `dequantize_weight() + matmul`), the gate still holds for BF16:

| K | N | FP16 | BF16 |
|---|---|---|---|
| 2048 | 2048 | 0.65x | 0.56-0.58x |
| 4096 | 4096 | 1.31-1.37x | 1.08-1.13x |
| 5120 | 8192 | 1.53-1.63x | 1.19-1.33x |
| 8192 | 2048 | 0.98-1.07x | 0.77-0.79x |

BF16 is never the larger win and loses outright at 2048x2048 and 8192x2048, so
`{float16}` stays the RDNA4 `gemm_fused_dtypes()` value. The GEMM tile is
`(32, 32, 256, 4, 2)` and the GEMV tile is `(512, block_n=16, 4)`.

Note for `(K=8192, N=2048)`: FP16 fused is ~1.0x, i.e. the bottom edge of the
gate's measured range. It is left enabled because it is not a regression, but it
is the shape to re-check if the tile ever changes.

### Small-M GPTQ GEMM dispatch

[TorchLinear](../gptqmodel/nn_modules/qlinear/torch.py) checks the architecture,
dtype, projection shape, and packed operands before dispatching
[gptq_gemm](../gptqmodel/nn_modules/triton_utils/gptq_gemm.py). The kernel
decodes the existing INT32 GPTQ weights and zero points using `g_idx` and the
stored scales, rounds weights to the activation dtype, and accumulates in
FP32. TorchLinear adds any bias in FP32 before returning the activation dtype.
The ROCm tile uses one reduction per output element.

The table applies to eager TorchLinear forwards. With streaming enabled,
eligible fused kernels still take precedence when their workspace fits the
[streaming tile buffer budget](triton-dispatch.md#streaming-dispatch-precedence).

| Input | Previous path | Current path |
|---|---|---|
| M=1 with eligible packed operands | Fused GEMV | Fused GEMV |
| M=2..16 with eligible RDNA4 FP16 packed operands and K ≤ 17408 | Fused GEMM | Fused GEMM |
| M=17..32 on gfx1201, FP16 GPTQ, 4-bit, group size 128, `desc_act=False`, K/N in the table below | Dequantize + matmul | Fused GEMM |
| Other ROCm inputs with M≥17 | Dequantize + matmul | Dequantize + matmul |

The extension uses the same forward mode, alignment, scale range, and
runtime packed-layout checks as the base gate. Fused GEMM requires V2 zeros
and K and N divisible by 32. It holds no expanded weights across forwards.
For a baseline, set the module gate back to M=16 in the same checkout and
replay the same packed projection.

| K | N | Measured replay speedup at M=17 and M=32 |
|---:|---:|---:|
| 4096 | 11008 | about 2.5x |
| 5120 | 12288 | 2.7x–2.8x |
| 11008 | 4096 | 2.7x–2.8x |

The serial K loop can dominate narrow projections. For K=17408 and N=32 it
ran with one output tile, and fused replay at M=32 took about 2.9x as long
as the split path.

### AWQ GEMV Triton (decode, M == 1)

`BACKEND.AWQ_GEMV_TRITON` (`quantization/awq/modules/triton/gemv.py`) consumes the
stored `FORMAT.GEMV` layout unchanged: `qweight [N, K/8]` int32 with nibble `i`
of word `w` addressing input column `w*8+i` (plain order, **not** the
`FORMAT.GEMM` `[0,2,4,6,1,3,5,7]` interleave), `qzeros [N, ceil(groups/8)]`
padded to a word, `scales [N, padded_groups]` FP16. The kernel expands the
nibbles in registers, accumulates in FP32 and writes `output.dtype ==
input.dtype`; `BLOCK_K` is clamped to `group_size` so a tile never spans two
groups.

Numerics, real `AwqGEMVTritonLinear` modules against an independent FP64 oracle
that unpacks `qweight`/`qzeros` itself (not by calling the kernel):

| Check | Result |
|---|---|
| FP16 max relative error vs FP64 truth | <= 4.5e-04 (2e-3 budget) |
| BF16 | within 1.25 ULP of the once-rounded truth |
| output dtype | equals input dtype in both dtypes and all row counts |
| deterministic | first forward bit-identical to repeated forwards |
| storage | `qweight`/`qzeros` stay int32 and byte-identical to the native pack; no dense cache |

Measured on gfx1201, M=1, FP16, 4-bit, `group_size=128`, median of 41
iterations after 20 warm-ups, 256 MiB L2 flush before every timed call and CUDA
events around each launch. Every column is a real module forward
(`AwqGEMVTritonLinear` vs the shipped `AwqGEMMTritonLinear`), so the ~15 us of
Python launch overhead each path pays is included; "split" is this package's own
dequantize-to-dense + `torch.matmul` from the same packed buffers:

| K | N | GEMV us | GEMM us | split us | vs GEMM | vs split |
|---|---|---|---|---|---|---|
| 2048 | 2048 | 68.0 | 93.5 | 448.6 | 1.38x | 6.6x |
| 4096 | 4096 | 111.8 | 117.1 | 2134.0 | 1.05x | 19.1x |
| 5120 | 8192 | 170.2 | 165.1 | 5222.8 | 0.97x | 30.7x |
| 14336 | 4096 | 248.4 | 200.5 | 7286.3 | 0.81x | 29.3x |
| 4096 | 11008 | 186.0 | 175.6 | 5593.1 | 0.94x | 30.1x |

The 6.6-30.7x gain is over the dequantize + matmul floor this fused kernel
replaces. Against the *shipped* `FORMAT.GEMM` Triton kernel at M==1 the two are
at parity (0.81-1.38x, i.e. within run-to-run noise on the large shapes): the
GEMV path is a portability/correctness fix for ROCm, not a decode speedup over
`FORMAT.GEMM`, and the matrix row above is worded that way.

Launch entry: `_AWQ_GEMV_LAUNCH_CONFIGS["rdna4"] = AwqGemvLaunch(block_n=64,
max_block_k=512, num_warps=4, num_stages=1)`; other families use the same
default. `SUPPORTS_FORMATS[FORMAT.GEMV] = 0` keeps it out of AUTO on every
platform.

### AWQ GEMM scheduler on RDNA4

`quantization/awq/modules/triton/scheduler.py` had a measured rule table only
for the RTX 4090. Its `_builtin_plan` also returned early whenever `identity[6]`
was set - which is *always* on ROCm - so every RDNA4 shape fell through to the
generic Triton tile (`BLOCK_M/N/K = 32/32/32`, `split_k_iters=8`), a wave64/CDNA
shape that pays a split-K atomic-reduction pass on wave32.

A HIP host reports a **seven**-field `device_identity`: the six CUDA fields plus
the normalized `gcnArchName` appended last, with `capability = None`
(`torch.cuda.get_device_capability` is unrelated to the GPU on ROCm). On the
reference R9700 the tuple is

```
('cuda', 0, 'AMD Radeon AI PRO R9700', None, 32, 34208743424, 'gfx1201')
```

The new `_VERIFIED_RDNA4_PROFILE` therefore matches `(name, gfx arch, compute
units, total_memory)` from indices 2/6/4/5 exactly - a different gfx arch, board
name, CU count or memory size does not inherit the tiles. The CUDA 4090 branch is
unchanged and is reached only by six-field CUDA identities, so neither profile
can match the other's device.

Measured on gfx1201, 4-bit AWQ `FORMAT.GEMM`, group_size 128, FP16,
`mode="auto"`, median of 41 iterations after 20 warm-ups, 256 MiB L2 flush
before every timed call and CUDA events around each launch. "generic" is the
`legacy_plan` tile the device used before this table:

| (M, N, K, G) | tile (BM, BN, BK, split, warps, stages) | us | generic us | speedup |
|---|---|---|---|---|
| (32, 8192, 2048, 128) | (32, 64, 64, 1, 4, 2) | 89.3 | 348.8 | 3.90x |
| (64, 8192, 2048, 128) | (64, 64, 64, 1, 4, 2) | 107.9 | 654.7 | 6.07x |
| (64, 4096, 4096, 128) | (32, 64, 64, 1, 4, 4) | 105.9 | 366.8 | 3.46x |
| (64, 2048, 8192, 128) | (16, 64, 64, 1, 4, 2) | 141.1 | 235.2 | 1.67x |
| (127, 8192, 2048, 128) | (64, 128, 64, 1, 4, 2) | 121.9 | 1220.7 | 10.01x |
| (128, 2048, 2048, 128) | (32, 64, 64, 1, 4, 4) | 78.0 | 339.6 | 4.35x |
| (128, 8192, 2048, 128) | (64, 128, 64, 1, 4, 2) | 123.4 | 1228.7 | 9.96x |
| (128, 4096, 4096, 128) | (64, 128, 64, 1, 4, 4) | 139.8 | 679.6 | 4.86x |

Every swept shape won, so no shape is left to the generic policy;
`split_k_iters=1` won everywhere and `num_warps=4` is 128 lanes on wave32. The
table is FP16-only because only the FP16 tiles were measured; `_builtin_plan`
enforces the dtype triple, so a BF16 activation or BF16/FP32 scale call keeps
the generic plan. The kernel accepts FP16 and BF16 activations and FP16, BF16
or FP32 scales; a BF16 activation or wide scale widens to FP32 and accumulates
its scaled partials in FP64. Use `BACKEND.AWQ_GEMM_TRITON` to opt in to BF16.
The dense plan uses [temporary row tiles and a range-safe reduction](fp8-dequant-scaling.md#awq-triton-gemm-with-wide-checkpoint-scales). Independently checked
against an FP64 Torch oracle that unpacks the packed
`qweight`/`qzeros` itself: max relative error 3.8e-04..4.6e-04 (budget 2e-3),
output dtype preserved, repeated forwards bit-identical, and no dense
dequantized weight is materialized.

Shapes outside the eight exact rules (most real shapes) used to fall through to
the generic `32/32/32, split_k_iters=8` tile. That reduction is
`tl.atomic_add` over fp32 partials, so its summation order changes between
launches even with `torch.use_deterministic_algorithms(True)`: measured 19/20
distinct results over 20 repeats at each of `(N,K,M)` =
`(2048,2048,64)`, `(4096,4096,32)` and `(8192,2048,16)`. The generic fallback
now uses `split_k_iters=1` on RDNA4 (`_single_split_required`, matched from
`gcnArchName`) and whenever deterministic algorithms are enabled
(`_generic_fused_plan`). That is both reproducible (0/20 distinct) and faster
at those shapes: 229.6 → 106.6 us, 249.3 → 152.4 us, 224.6 → 104.7 us
(1.6-2.2x, median of 20 repeats, FP16). `mode="legacy"` and training keep the
historical split-K=8 contract.

The speedup is shape-specific. Those shapes have `K = 2048/4096`; at
decode-sized `M` with larger `K` the single-split kernel is slower. Measured on
gfx1201 at `(N, K, M)`: (2048, 8192, 1) 152.9 vs 84.5 us, (2048, 8192, 8)
153.2 vs 88.1 us, (4096, 14336, 1) 228.7 vs 155.5 us, (4096, 14336, 16) 210.3
vs 176.3 us - 1.2-1.8x slower than split-K=8. End-to-end greedy decode on
Qwen2.5-0.5B-AWQ is unchanged (37.0 vs 36.6 tok/s over 48 tokens, 4-bit
`FORMAT.GEMM`), so split-K=1 on RDNA4 is a determinism fix, not a decode
speedup; the prefill / `M >= 16` band is where it also wins.

`tests/kernels/test_awq_rdna4_plan.py` pins the guard without a GPU: the exact
profile matches, a wrong arch/name/CU/memory does not, non-FP16 does not match
the measured table and falls back to the generic plan, the CUDA 4090 profile
still matches only a CUDA-shaped identity, and a
cross-shaped lookalike matches neither.


### GGUF Triton on ROCm

`GGUFTritonKernel` declares `DEVICE.ROCM`. `_cuda_device_capability()` returns
`None` on a HIP device, so the SM80/SM89 layout and fixed-launch selectors all
answer "no specialization" and the generic configs are used. The kernels only
use `tl.load`/`tl.dot`/`tl.store`, and the retained cache holds reshaped packed
metadata (sign bytes / `qs` / `qh` / scales / min) keyed by
`qweight.data_ptr()`; no dequantized weight is stored.

Measured on gfx1201, FP16, median of 21 iterations after 5 warm-ups with a
256 MiB L2 flush and CUDA events; `GGUFTorchLinear` and its own
`_forward_fused_k` decode path are the references:

| qtype | K | N | M | Triton us | Torch us | fused-K us | speedup vs Torch |
|---|---|---|---|---|---|---|---|
| Q4_K | 4096 | 4096 | 1 | 119.10 | 891.42 | 901.62 | 7.57x |
| Q4_K | 4096 | 4096 | 16 | 118.34 | 847.14 | 896.25 | 7.57x |
| Q4_K | 4096 | 4096 | 128 | 188.53 | 918.71 | 947.63 | 5.03x |
| Q4_K | 4096 | 11008 | 1 | 155.61 | 2313.50 | 2037.15 | 13.09x |
| Q4_K | 4096 | 11008 | 16 | 161.45 | 2048.70 | 2037.36 | 12.62x |
| Q4_K | 4096 | 11008 | 128 | 379.36 | 2351.67 | 2114.07 | 5.57x |
| Q6_K | 4096 | 4096 | 1 | 163.14 | 1126.65 | 1194.93 | 7.32x |
| Q6_K | 4096 | 4096 | 128 | 232.89 | 1197.67 | 1250.42 | 5.37x |
| Q5_K | 8192 | 2048 | 1 | 164.42 | 1149.65 | 1883.04 | 11.45x |
| Q5_K | 8192 | 2048 | 128 | 247.03 | 1169.68 | 1778.08 | 7.20x |
| Q4_K | 14336 | 4096 | 1 | 256.29 | 3040.09 | 3182.40 | 12.42x |
| Q4_K | 14336 | 4096 | 128 | 504.44 | 3654.16 | 3277.17 | 6.50x |

Smaller projections behave the same way (Q4_K 512x512 M=1 60.61 vs 293.25 us,
Q6_K 512x512 66.43 vs 242.06 us, Q1_0 1024x512 63.13 vs 115.51 us), so the win
is not shape-specific. Triton is faster at decode *and* prefill, which is why
AUTO (priority 45 vs 15) resolves to `GGUFTritonKernel` on ROCm; selecting
`BACKEND.GGUF_TORCH` still works.

Numerics against the independent numpy GGUF block dequantizer
(`_dequantize_gguf_tensor_numpy`): FP16 max relative error 2.3e-04 to 9.0e-04;
BF16 is within 1.25 ULP of the once-rounded truth (the raw relative error is
2.0e-03-3.4e-03 because BF16 output rounding dominates). Output dtype always
equals the input dtype and repeated forwards are bit-identical.

### bitsandbytes 4-bit (NF4/FP4)

bitsandbytes 0.50.2 installs and runs on ROCm 10.1, but its HIP 4-bit GEMM is
tuned for CDNA wave64 and falls off a cliff at `M >= 16` on RDNA4 (a different,
much slower kernel is selected). `BitsAndBytesLinear` routes that row band to
the fused Triton kernel in
`gptqmodel/nn_modules/qlinear/bitsandbytes_triton.py`, which dequantizes the
packed codes inside the matmul (no dense weight buffer). Below `M = 16`
bitsandbytes' own GEMV is faster and is kept.

| shape | M | bnb native | fused Triton | speedup |
|---|---:|---:|---:|---:|
| K=N=2048 | 16 | 109 us | 76 us | 1.44x |
| K=N=2048 | 64 | 133 us | 69 us | 1.93x |
| K=N=4096 | 16 | 378 us | 83 us | 4.55x |
| K=N=4096 | 64 | 327 us | 103 us | 3.17x |
| K=4096 N=11008 | 16 | 1025 us | 183 us | 5.59x |
| K=4096 N=11008 | 64 | 1006 us | 287 us | 3.51x |

Measured end to end through the module (FP16, median of 50 iterations) on
gfx1201. The packed layout was verified against
`bitsandbytes.functional.dequantize_4bit` for NF4/FP4, block sizes 32/64/128,
with and without `compress_statistics`: even element in the high nibble, odd
element in the low nibble, `absmax[(n * K + k) // block_size]`. Oracle error
against an independent FP64 decode: dequantize is exact to FP32; the matmul is
within 3.5e-04 (FP16) and 2.7e-03 (BF16) of the output maximum.

Ada keeps bitsandbytes' cublas-backed kernels, which are measured faster than
the Triton tile on every shape tested; the `ada` launch entry exists for the
parity contract and for forced A/B runs (`KernelConfig(bitsandbytes_triton=True)`).

### EXL3 on RDNA4 (native HIP GEMV, WMMA GEMM and hipBLAS baseline)

EXL3 exposes three forward paths on ROCm:

- `EXL3_TORCH` (`ExllamaV3TorchLinear`, the AUTO fallback on CDNA, other ROCm
  targets and hosts without the HIP extension) decodes the packed trellis in
  portable Torch and runs a hipBLAS matmul. It is the correctness reference
  and the slow path.
- `LinearEXL3.forward` dispatches to the native HIP kernels when they cover
  the shape: the native GEMV for `bsz <= 8` and the native RDNA4 WMMA GEMM for
  up to 512 rows with K and N multiples of 128. AUTO selects this path on
  gfx120x when the extension is loadable or buildable (#5836). Everything else
  runs `ext.reconstruct` (dense FP16 weight), `ext.hgemm` (hipBLAS) and the
  output `ext.had_r_128`. See
  [RDNA4 HIP dispatch](exl3-native-decode.md#rdna4-hip-dispatch).
- The packed tensor-core entry point (`bc_linear_exl3_run` / `exl3_gemm`)
  reports `EXL3_HIP_DISPATCH_NATIVE` (93) or `EXL3_HIP_DISPATCH_FALLBACK` (94);
  the benchmark's `native` backend times it directly.

A public-load regression on gfx1201 (R9700, one 256->512 EXL3 3.0 bpw `mul1`
projection, FP16, median of 100 forwards) measures the selection end to end
through `GPTQModel.load`:

| M | `EXL3_TORCH` ms | AUTO (`EXL3_EXLLAMA_V3`) ms | speedup | max abs drift vs FP64 oracle |
|---:|---:|---:|---:|---:|
| 1 | 0.533 | 0.046 | 11.5x | 3.5e-05 |
| 8 | 0.527 | 0.047 | 11.3x | 4.6e-05 |
| 9 | 0.557 | 0.047 | 11.8x | 5.3e-05 |

The decode batches (M=1/8) call `bc_linear_exl3_run_hip_gemv`; M=9 takes the
fused WMMA GEMM. Peak transient GPU allocation for the M=1 forward is 3.4 KiB
native versus 80.5 MiB for the portable decode, while both retain the same
50,688-byte packed payload (49,152-byte trellis). The native output stays
within 3.7e-04 relative Frobenius error of the independent FP64 oracle.
`tests/kernels/test_exl3_public_load_hip_5836.py` pins the selection, the
GEMV/GEMM split and the numerics.

`tests/kernels/test_exl3_rocm_parity.py` pins both paths against the
independent bitstream oracle in `tests/test_exllamav3_torch_padding.py`
(30 passed, 1 skipped on gfx1201). The skip is `r4nx`, which this tree does
not expose (no marker and no `r4nx` keyword). Integer `mcg` and `mul1` at
2/3/4 bpw quantize through `quantize_exl3` and match the oracle exactly after
decode; `mul1` at 2.5/3.5 bpw and `q4nx` at 2.5/3/3.5 bpw expose their
quantizers as CUDA-only on ROCm (`requires NVIDIA CUDA`) and are exercised
from a synthetic packed trellis instead. The portable and
reconstruct+hgemm forwards match the FP64 oracle at `rtol=atol=2e-3`
(5e-3 for the packed synthetic cases).

`tests/benchmark_exl3_rocm_rdna4.py` measures the same paths on a synthetic
packed projection (inference only; no quantization in the timed region). The
default grid is `m {1, 8, 32, 128} x k {2048, 4096, 8192} x
n {2048, 4096, 8192, 16384} x bpw {2, 3, 4}`; every region is bracketed by
`torch.cuda.synchronize()`, the default is 20 timed reps after 5 warm-ups, and
a row whose block median moves more than 20% is re-measured. The table is the
`k=4096`, 3 bpw slice of one run on an R9700 (gfx1201, one device, no
contention re-measures; maximum block spread 11.2%):

| m | n | `EXL3_TORCH` ms | reconstruct+hgemm ms | `module` ms | speedup |
|---:|---:|---:|---:|---:|---:|
| 1 | 2048 | 6.260 | 0.144 | 0.151 | 43.3x |
| 1 | 4096 | 12.198 | 0.199 | 0.210 | 61.3x |
| 1 | 8192 | 24.354 | 0.380 | 0.394 | 64.0x |
| 1 | 16384 | 48.308 | 0.725 | 0.733 | 66.7x |
| 8 | 2048 | 6.246 | 0.145 | 0.152 | 43.2x |
| 8 | 4096 | 12.152 | 0.202 | 0.212 | 60.2x |
| 8 | 8192 | 24.237 | 0.386 | 0.395 | 62.8x |
| 8 | 16384 | 47.994 | 0.742 | 0.745 | 64.7x |
| 32 | 2048 | 6.247 | 0.147 | 0.155 | 42.5x |
| 32 | 4096 | 12.198 | 0.215 | 0.224 | 56.8x |
| 32 | 8192 | 24.164 | 0.406 | 0.415 | 59.5x |
| 32 | 16384 | 47.833 | 0.625 | 0.649 | 76.6x |
| 128 | 2048 | 6.233 | 0.242 | 0.258 | 25.8x |
| 128 | 4096 | 12.298 | 0.435 | 0.466 | 28.2x |
| 128 | 8192 | 24.014 | 0.854 | 0.870 | 28.1x |
| 128 | 16384 | 48.059 | 1.644 | 1.630 | 29.2x |

`EXL3_TORCH` is almost flat in `m` because it decodes the whole weight per
call (6.2 ms at `n=2048` through 48.3 ms at `n=16384`); reconstruct+hgemm
scales with `m`. Across all 144 shapes and bitrates reconstruct+hgemm is
18.1x-81.2x faster than `EXL3_TORCH` (median 45.1x, geomean 42.4x), and the
`LinearEXL3` wrapper adds no measurable work (module/reconstruct 0.96x-1.11x,
median 1.04x). At `k=n=8192`, 3 bpw, reconstruct+hgemm takes 0.739 ms at
`m=1` (0.2 TFLOP/s) and 1.682 ms at `m=128` (10.2 TFLOP/s). The reconstruct
path materializes a dense FP16 weight, so these numbers are a
memory-bandwidth-bound lower bound for a packed native kernel, not a
packed-kernel measurement.

The native RDNA4 WMMA GEMM now beats that baseline on the GEMM rows: across 60
2.0 bpw shapes (`m` 16-256, `k` 2048-8192, `n` 2048-16384) it is 1.14x-5.48x
faster than reconstruct+hgemm (median 2.88x, geomean 2.66x, no regressions),
and 1.2x-3.9x on a 3.0/4.0 bpw sample. Its maximum relative error against the
reconstruct oracle is 2.6e-05 for an FP32 destination (4.4e-04 for FP16).
Decode-sized batches use the native GEMV instead.

Both the parity result and the table were measured with the local
`#include <cuda_bf16.h>` workaround for the HIP JIT build break tracked in
#5760. On the unpatched tree the extension cannot build, and the parity module
reports the quantizer and reconstruct+hgemm cases as skipped (the portable
synthetic-trellis cases still run).

## Known limitations

- **EXL3:** the CUDA tensor-core tables are still `nullptr` on ROCm. AUTO
  loads `EXL3_EXLLAMA_V3` on RDNA4 (gfx120x) when every selected ordinal is
  covered and the extension is loadable or buildable; CDNA, other ROCm targets
  and hosts without the HIP ops keep `EXL3_TORCH`. On RDNA4 the in-module
  forward (`LinearEXL3.forward`) reaches the native HIP GEMV and WMMA GEMM,
  which reconstruct + hgemm internally when the shape is out of range.
  `tests/kernels/test_exl3_rocm_parity.py` pins the numerics and
  `tests/benchmark_exl3_rocm_rdna4.py` records the baseline.
- **hipBLASLt:** libraries are shipped but not tuned for RDNA4; rocBLAS
  forwarding to hipBLASLt is disabled by default (`ROCBLAS_USE_HIPBLASLT=0`)
  because it picks a different kernel per process.
- **Marlin / Machete / Swordfish / BitBLAS / W4A-NVFP4:** no ROCm support and
  deliberately not ported; see *Deliberately unsupported backends* for the
  per-backend reason. AUTO filters all of them out and an explicit selection
  fails with a message naming the portable backend.
- **QQQ:** `QQQLinear` (W4A8, CUDA inline PTX) has no Triton port; AUTO uses
  `QQQTorchLinear`. See *QQQ has no Triton port*.
- **AWQ GEMV:** the native `FORMAT.GEMV` extension is CUDA-only.
  `FORMAT.GEMV` quantize with `backend=AUTO` now resolves to
  `BACKEND.AWQ_GEMV_TRITON` on ROCm, but an AUTO *load* of the native layout is
  still refused (its `SUPPORTS_FORMATS` priority stays `0`), so reload a GEMV
  checkpoint with `BACKEND.AWQ_GEMV_TRITON`. Decode-shaped M==1; `FORMAT.GEMM`
  remains the portable prefill layout.
- **bitsandbytes:** the fused Triton 4-bit kernel is enabled by default only on
  ROCm families with a measured tile (`rdna4`). CUDA keeps the vendor kernels
  because they are faster there. INT8 bitsandbytes already runs at a usable
  speed on RDNA4 and is not replaced.
- `tl.dot` may silently lower to FMA instead of WMMA on AMD targets
  (`get_min_dot_size()` returns `(1, 1, 1)`), so a fused kernel's speed must be
  proven from its `.amdgcn` (`v_wmma`) and measured timings, never assumed.
- **RDNA4 BF16 small-M GEMM:** the fused kernel is not a uniform win over
  dequantize + matmul in BF16 on gfx1201 (0.43x-1.42x, median 0.85x, at the
  shipped `(32, 32)` tile), so it is disabled for that dtype. BF16 inference
  still works, it just uses the split path; M=1 GEMV and large-M matmul are
  unaffected. Retuning the tile may recover it (see above), but is unmeasured.
- **RDNA4 support is measured on gfx1201 only.** `gfx1200` / `gfx1250` share the
  same family launch table but have not been run on this hardware.
- **Family-wide HIP builds compile.** A `PYTORCH_ROCM_ARCH` that lists
  `gfx1200;gfx1201;gfx1250` builds every RDNA4 kernel. The NF12 fused decode
  drops the `v_dot2_f32_bf16` packed dot on `gfx1250` (no `dot12-insts`) for an
  exact BF16-to-FP32 FMA fallback; AllSpark's gfx12 WMMA path is not implemented
  on `gfx1250`, so it compiles a trap stub and the host still rejects
  `gfx1250` at load time. `extension.load("all")` skips the CUDA-only AWQ, QQQ,
  Marlin, Machete, VPTQ, Swordfish, and ExLlamaV2 extensions on ROCm instead
  of starting a doomed hipcc build. See [Kernel selection and RDNA4 fallbacks](#kernel-selection-and-rdna4-fallbacks) for the flow diagrams and before/after evidence.

## Kernel selection and RDNA4 fallbacks

This section is the reference for how GPT-QModel decides which HIP kernels to
build on ROCm, why `extension.load("all")` no longer starts CUDA-only builds,
and how the RDNA4 targets differ. It covers PR #3686.

### Extension selection

`extension.load("all")` resolves the concrete extension list through
`_resolve_requested_extensions("all")`, which drops every spec whose
`supported` predicate is false. `_load_one` re-checks the same predicate, so an
explicit request cannot bypass it. On ROCm, AWQ, QQQ, Marlin fp16, and Marlin
bf16 use `_native_cuda_extension_supported` and are refused before any
`TorchOpsJitExtension` is resolved or built.

```mermaid
flowchart TD
    A["extension.load(name)"] --> B{"name == all"}
    B -- yes --> C["_resolve_requested_extensions('all')"]
    C --> D{"_spec_supported(spec)"}
    D -- no --> E["skip spec"]
    D -- yes --> F["_load_one(spec)"]
    B -- no --> G["_resolve_single_extension_name(name)"]
    G --> H{"_spec_supported(spec)"}
    H -- no --> I["RuntimeError with actionable ROCm message"]
    H -- yes --> F
    F --> J{"TorchOpsJitExtension.load()"}
    J -- success --> K["result True"]
    J -- failure --> L["RuntimeError with build error"]
    style E fill:#e8f5e9,stroke:#2e7d32
    style I fill:#ffebee,stroke:#c62828
    style L fill:#ffebee,stroke:#c62828
```

`_native_cuda_extension_supported()` is `not _host_is_rocm()`
(`gptqmodel/extension.py:42-54`). The gate is attached to the AWQ, QQQ, and
Marlin specs at `gptqmodel/extension.py` lines 78-96 and 132-147; the filter
runs in `_spec_supported` (line 198) and `_resolve_requested_extensions`
(line 207), and the explicit refusal is in `_load_one` (line 250).

| Area | Before (base `8a701a846`) | After (this PR) |
|---|---|---|
| `load("all")` on ROCm | AWQ/QQQ/Marlin specs had no `supported` predicate, so `all` selected them and started hipcc (`gptqmodel/extension.py` lines 63, 68, 106, 111) | `supported=_native_cuda_extension_supported`; `all` drops them (`gptqmodel/extension.py` lines 78-96, 132-147, 198, 207) |
| Explicit CUDA-only load on ROCm | resolved the extension and hit a raw hipcc failure (`gptqmodel/extension.py` line 216) | raises `_spec_unsupported_error` before resolving (`gptqmodel/extension.py` line 250) |
| Marlin/Machete nvcc flag | added whenever `is_nvcc_compatible()` was true (`gptqmodel/utils/marlin.py` line 239, `gptqmodel/utils/machete.py` line 626) | added only when `not IS_ROCM` (`gptqmodel/utils/marlin.py` line 240, `gptqmodel/utils/machete.py` line 627) |

### HIP JIT source staging

torch's ROCm loader hipifies out-of-tree sources *next to the original* and
rewrites `cuda` to `hip` in the output path. Loading the CUDA-only
`tt_blockfloat_cuda` kernel on ROCm therefore wrote the hipified CUDA kernel
over the tracked `tt_blockfloat_hip/tt_blockfloat_hip.hip` and
`tt_blockfloat_hip_torch.cpp` (the issue measured 3 files changed, 1223
insertions / 1618 deletions including the header; a direct `prewarm()` repro
measured 2 files, 1185 insertions / 1580 deletions), and the next native HIP
build then failed with `tt_blockfloat_cuda.h: file not found`. Machete
additionally hipified every header under its include roots (102 files).

Source staging is now the default for every HIP build
(`TorchOpsJitExtension(..., stage_hip_sources=True)`), not an opt-in used by
five loaders. Tracked sources are copied into the writable build cache, and
include roots that live inside the checkout but outside the staged source root
are staged too. A caller that explicitly opts out is refused when any source or
include root is inside the checkout, instead of mutating it.

```mermaid
flowchart TD
    A["TorchOpsJitExtension.load()"] --> B{"IS_ROCM and sources"}
    B -- "no" --> C["pass the original paths"]
    B -- "yes" --> D{"stage_hip_sources"}
    D -- "false" --> E{"source or include root inside the checkout"}
    E -- "yes" --> F["RuntimeError: refusing to hipify in place"]
    E -- "no" --> C
    D -- "true" --> G{"sources already under build_root/_src"}
    G -- "yes" --> H["use the pre-staged copies"]
    G -- "no" --> I["copytree the tracked source tree into build_root/_src"]
    I --> J["stage checkout include roots under _src/_checkout"]
    J --> K["hipify writes only under build_root"]
    style F fill:#ffebee,stroke:#c62828
```

| Mechanism | Before (#4072) | After |
|---|---|---|
| Default | `stage_hip_sources=False`; only 5 loaders opted in (`gptqmodel/utils/cpp.py:1152`) | `stage_hip_sources=True` (`gptqmodel/utils/cpp.py:1166`) |
| Include roots inside the checkout | left in place; Machete hipified 102 tracked headers | staged under `build_root/_src/_checkout` (`gptqmodel/utils/cpp.py:1236`) |
| Explicit opt-out with a checkout source | wrote into the checkout | `RuntimeError: refusing to hipify ...` before any write |
| `tt_blockfloat_cuda.prewarm()` / `_ops()` on ROCm | hipified the CUDA kernel into the checkout | `supported()` gate returns `False` / raises (`gptqmodel/utils/tt_blockfloat_cuda.py:134,170`) |

Measured on gfx1201: a direct `tt_blockfloat_cuda._EXTENSION.load()` on ROCm
generated `tt_blockfloat_hip.hip` and `tt_blockfloat_hip_torch.cpp` under
`~/.cache/gptqmodel/torch_extensions/tt_blockfloat_cuda/_src/`, and
`git status --porcelain gptqmodel_ext` was empty. Before the change the same
call reported two modified tracked files (1185 insertions, 1580 deletions).

### NF12 fused dot on gfx1250

The fused small-M decode kernel accumulates BF16 dot products in FP32. On
gfx1200/gfx1201 the packed `v_dot2_f32_bf16` instruction is used. gfx1250 has
no `dot12-insts`, so `bf16x2_dot` uses two FP32 FMAs and recomputes the pair in
FP64 when an intermediate is non-finite. The FP64 path is required because
finite BF16 operands can overflow FP32 before they cancel, and the packed dot
preserves that cancellation.

```mermaid
flowchart TD
    A["bf16x2_dot(a, b, acc)"] --> B{"NF12_HIP_HAS_BF16_DOT2"}
    B -- "gfx1200 or gfx1201" --> C["v_dot2_f32_bf16"]
    B -- "gfx1250 or force flag" --> D["inner = fma(a.y, b.y, acc)"]
    D --> E{"__builtin_isfinite(inner)"}
    E -- no --> F["FP64 recompute: acc + a.x*b.x + a.y*b.y"]
    E -- yes --> G["outer = fma(a.x, b.x, inner)"]
    G --> H{"__builtin_isfinite(outer)"}
    H -- no --> F
    H -- yes --> I["return outer"]
    F --> J["return float(sum)"]
    style F fill:#fff3e0,stroke:#ef6c00
```

| Area | Before | After |
|---|---|---|
| gfx1200/gfx1201 fused dot | direct `__builtin_amdgcn_fdot2_f32_bf16` (`gptqmodel_ext/nf12_hip/nf12_decode.hip` lines 203-221) | same builtin behind `bf16x2_dot` (`gptqmodel_ext/nf12_hip/nf12_decode.hip` lines 144-165) |
| gfx1250 fused dot | same builtin; hipcc rejects the target with `needs target feature dot12-insts` | FMA fast path plus FP64 recompute on non-finite (`gptqmodel_ext/nf12_hip/nf12_decode.hip` lines 147-165) |
| Finite-input overflow/cancellation | not reachable on gfx1250; the naive FMA fallback returned `-inf` | FP64 recompute matches the packed dot (`gptqmodel_ext/nf12_hip/nf12_decode.hip` lines 153-160) |

`gptqmodel/utils/nf12_hip.py` line 35 lists `gfx1200`, `gfx1201`, and
`gfx1250`; line 126 adds the `KernelConfig.nf12_hip_force_dot_fallback`
validation switch.

### AllSpark gfx1250: compilation vs runtime support

AllSpark's HIP kernel is built on the 16x16x16 gfx12 WMMA instruction, which
gfx1250 does not provide. The source now compiles a trap stub for gfx1250 so a
family-wide `PYTORCH_ROCM_ARCH` build succeeds, but the host still refuses to
launch it. Compilation and runtime support are separate contracts.

```mermaid
flowchart TD
    A["hipcc --offload-arch=gfx1250"] --> B{"__gfx1200__ or __gfx1201__"}
    B -- yes --> C["wmma_f16 / wmma_bf16: gfx12 WMMA"]
    B -- no --> D["trap stub in wmma_f16 / wmma_bf16"]
    D --> E["shared object builds"]
    E --> F["allspark_hip_supported(device)"]
    F --> G{"arch in gfx1200/gfx1201"}
    G -- yes --> H["launch kernel"]
    G -- no --> I["NotImplementedError; Torch fallback"]
    style I fill:#ffebee,stroke:#c62828
    style D fill:#fff3e0,stroke:#ef6c00
```

| Area | Before | After |
|---|---|---|
| gfx1250 compilation | `#error` in `allspark_utils_hip.cuh` (`gptqmodel_ext/allspark_hip/allspark_utils_hip.cuh` lines 41-44) | compiles a trap stub (lines 44-52, 214-232) |
| gfx1250 runtime | unreachable because compilation failed | `allspark_hip_supported` returns false (`gptqmodel/utils/allspark_hip.py` lines 157-163), `validate_allspark_hip_device` raises (lines 166-180), Torch fallback |
| gfx1200/gfx1201 runtime | gfx12 WMMA path | unchanged (`gptqmodel_ext/allspark_hip/allspark_utils_hip.cuh` lines 214-232) |

The trap stub is never launched: `AllSparkLinear.validate_device` calls
`validate_allspark_hip_device` before the kernel
(`gptqmodel/nn_modules/qlinear/allspark.py` line 84), and `validate_once`
rejects the device when `allspark_hip_available()` is false (lines 87-92).

### Failure contract

| Situation | Before | After |
|---|---|---|
| ROCm `extension.load("all")` | AWQ/QQQ/Marlin started hipcc and failed | they are skipped; only supported specs build |
| ROCm explicit AWQ | raw hipcc error | `RuntimeError` naming `AWQ_GEMM_TRITON` / `AWQ_GEMV_TRITON` |
| ROCm explicit QQQ | raw hipcc error | `RuntimeError` naming `QQQ_TORCH` |
| ROCm explicit Marlin | raw hipcc error or nvcc flag error | `RuntimeError` "not supported on ROCm" |
| gfx1250 NF12 fused dot | compile error | FMA fallback; FP64 on non-finite |
| gfx1250 AllSpark | compile `#error` | compiles; runtime refuses and falls back to Torch |
| Marlin/Machete with nvcc on PATH | hipcc rejects `-static-global-template-stub` | flag is not added on ROCm |

### Tests that pin the contract

| Test | Invariant |
|---|---|
| `tests/test_extension_load_api.py::test_load_all_skips_cuda_only_extensions_on_rocm` | `all` excludes AWQ/QQQ/Marlin on ROCm |
| `tests/test_rocm_backend_gating.py::test_cuda_only_extensions_are_skipped_by_load_all_on_rocm` | explicit loads refuse with actionable, host-independent messages |
| `tests/test_nf12_codec.py::test_hip_linear_preserves_finite_overflow_cancellation` | finite BF16 overflow/cancellation matches the FP64 oracle |
| `tests/test_allspark_hip.py::test_arch_allowlist` | gfx1250 is rejected at runtime |
| `tests/test_marlin_jit.py::test_marlin_extra_cuda_cflags_skip_nvcc_only_flag_on_rocm` | no nvcc-only flag on ROCm |
| `tests/test_machete_jit.py::test_machete_extra_cuda_cflags_skip_nvcc_only_flag_on_rocm` | same for Machete |
| `tests/kernels/test_exl3_rocm_parity.py` | every ROCm EXL3 codebook decodes exactly to the bitstream oracle; portable and reconstruct+hgemm forwards match it; CUDA-only quantizers are reported, not silently skipped |

## Verification commands

Run these on the target hardware; without a GPU they must be treated as
unverified. Use the absolute interpreters from the task environment.

```bash
ROCM_PY=/root/miniconda3/envs/gp_314t_rocm/bin/python
CUDA_PY=/root/miniconda3/envs/gp_314t/bin/python
REPO=/root/projects/GPTQModel

# CPU-only (mock) coverage, safe on any host
cd $REPO && $ROCM_PY -m pytest tests/test_arch.py -p no:cacheprovider

# RDNA4 kernels + numerics (requires gfx120*)
cd $REPO && $ROCM_PY -m pytest tests/kernels/test_gptq_rocm_gemv.py tests/kernels/test_gptq_rocm_gemm.py -p no:cacheprovider

# EXL3 parity and baseline (requires gfx12xx)
cd $REPO && $ROCM_PY -m pytest tests/kernels/test_exl3_rocm_parity.py -p no:cacheprovider
cd $REPO && HIP_VISIBLE_DEVICES=3 $ROCM_PY tests/benchmark_exl3_rocm_rdna4.py --device 0 --reps 20 --json /tmp/exl3_rdna4.json --pivot

# Benchmarks
cd $REPO && $ROCM_PY scripts/benchmark_rdna4_quant.py --model <local-model> --method gptq --bits 4
cd $REPO && $ROCM_PY scripts/benchmark_rdna4_inference.py --device cuda:0
```
