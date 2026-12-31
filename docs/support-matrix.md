# Hardware, formats, and backends

[Documentation index](README.md) · [Project overview](../README.md)

Choose a method, checkpoint format, and runtime together. The tables below are
reference inventories, not a promise that every combination works on every device.

## Runtime integrations

| Feature      | GPT-QModel | Transformers | vLLM | SGLang | Lora Training |
|---------------------------|------------|---|---|---|---------------|
| GPTQ                      | ✅          | ✅ | ✅ | ✅ | ✅             |
| [ADMM-Q](admmq.md)         | ✅          | ✅ | ✅ | ✅ | ✅             |
| [SignRound](signround.md)  | ✅          | ✅ | ✅ | ✅ | ✅             |
| [QuantEase](quantease.md)  | ✅          | ✅ | ✅ | ✅ | ✅             |
| [VQRound](vqround.md)      | ✅          | ✅ | ✅ | ✅ | ✅             |
| [TesseraQ](tesseraq.md)    | ✅          | ✅ | ✅ | ✅ | ✅             |
| [OSTQuant](ostquant.md)    | ✅          | ✅ | ✅ | ✅ | ✅             |
| [TSGO](tsgo.md)            | ✅          | ✅ | ✅ | ✅ | ✅             |
| [OmniQuant](omniquant.md)  | ✅          | ✅ | ✅ | ✅ | ✅             |
| AWQ                       | ✅          | ✅ | ✅ | ✅ | ✅             |
| [AQLM](aqlm.md)           | ✅          | x | x | x | x             |
| Paro                 | ✅          | x | x | x | ✅             |
| GGUF                      | ✅          | x | x | x | x             |
| FP8                       | ✅          | x | x | x | x             |
| Exllama V3 / EXL3         | ✅          | x | x | x | x             |
| [CPTC](cptc.md)            | ✅          | x | x | x | x |
| EoRA                      | ✅          | ✅ | ✅ | ✅ | x             |
| Group Aware Act Reordering | ✅          | ✅ | ✅ | ✅ | ✅             |
| QQQ                       | ✅          | x | x | x | x             |
| VPTQ                      | ✅          | x | x | x | x             |
| [LLVQ](llvq.md)            | ✅          | x | x | x | x             |
| [Tetra](tetra.md)          | ✅          | x | x | x | x             |
| [FITQ](fitq.md)            | ✅          | x | x | x | x             |
| [FTQ](ftq.md)              | ✅          | x | x | x | x             |
| [MDBF](onecompression-ptq.md#mdbf) | ✅ | x | x | x | x             |
| [CDQuant](cdquant.md)      | ✅          | x | x | x | x             |
| [RPTQ](rptq.md)            | ✅          | x | x | x | x             |
| [KronQ](kronq.md)          | ✅          | x | x | x | x             |
| [OWQ](owq.md)              | ✅          | x | x | x | x             |
| [MixLLM](mixllm.md)        | ✅          | x | x | x | x             |
| [QUIK](quik.md)            | ✅          | x | x | x | x             |
| [SqueezeLLM](squeezellm.md) | ✅         | x | x | x | x             |
| [SliM-LLM](slim-llm.md)    | ✅          | x | x | x | x             |
| [ReCast](recast.md)        | ✅          | x | x | x | x             |
| [AffineQuant](affinequant.md) | ✅       | x | x | x | x             |
| [FlatQuant](flatquant.md)  | ✅          | x | x | x | x             |
| [DuQuant](duquant.md)      | ✅          | x | x | x | x             |
| [GPTVQ](gptvq.md)          | ✅          | x | x | x | x             |
| [AAAC](aaac.md)            | ✅          | x | x | x | x             |
| [SpQR](spqr.md)            | ✅          | x | x | x | x             |
| MACaQ (MXFP4 W4A4)        | ✅          | x | x | x | x             |
| NVFP4 (W4A16)             | ✅          | x | x | x | x             |
| NF12                      | ✅          | x | x | x | x             |
| SINQ                      | ✅          | x | x | x | x             |
| TWLA (ternary weights + low-bit activations) | ✅ | x | x | x | x |
| BitsAndBytes              | ✅          | x | x | x | x             |
| Rotation                  | ✅          | x | x | x | x             |
| GPTAQ                     | ✅          | ✅ | ✅ | ✅ | ✅             |
| FOEM                      | ✅          | ✅ | ✅ | ✅ | ✅             |
| [ResComp](rescomp.md)     | ✅          | ✅ | ✅ | ✅ | ✅             |
| JointQ                    | ✅          | ✅ | ✅ | ✅ | ✅             |
| MagR (GPTQ/RTN preprocessing) | ✅      | ✅ | ✅ | ✅ | ✅             |
| Astro (GPTQ/RTN preprocessing) | ✅      | ✅ | ✅ | ✅ | ✅             |
| [OSAQ](osaq.md) (GPTQ/AWQ preprocessing) | ✅ | Existing format† | Existing format† | Existing format† | Existing format† |
| Qronos                    | ✅          | ✅ | ✅ | ✅ | ✅             |
| [DRQ](drq.md) (GPTQ/AWQ post-quantization) | ✅ | Existing format† | Existing format† | Existing format† | Existing format† |
| GSQ (GPTQ, AWQ, RTN, QQQ, Paro) | ✅ | Existing format† | Existing format† | Existing format† | Existing format† |
| [LeapQuant](leapquant.md) (recurrent state) | ✅ | x | x | x | x |
| [TurboQuant](turboquant.md) (KV cache) | ✅ | x | x | x | x |
| MoEQuant (GPTQ/AWQ calibration) | ✅ | ✅ | ✅ | ✅ | x |

`GGUF`, `EXL3`, `Paro`, `VPTQ`, `MACaQ`, `NF12`, `SINQ`, `SliM-LLM`, and `SpQR` are currently native GPT-QModel quantization/runtime paths. SINQ publishes the non-colliding `gptqmodel_sinq` name because Transformers 5.23's `SinqHfQuantizer` owns the plain `sinq` name with a different `W_q`/`meta` layout; load SINQ checkpoints only with `GPTQModel.load`, and treat 2-bit as experimental. FP8 is load-only: GPT-QModel reads production FP8 checkpoints (transformers `FineGrainedFP8`, DeepSeek/Qwen block scales, NVIDIA ModelOpt, MXFP8, NVFP8) and no longer writes its own FP8 layout, so new checkpoints never publish a `gptqmodel_fp8` alias; legacy checkpoints that carry it remain readable and normalize to `fp8`. The MLX backend does not implement FP8: its invented Metal FP8 kernels and loader were removed, so an FP8 load with `backend="mlx"` raises a `ValueError` pointing at the Torch backend. SGLang loading is limited to `METHOD.GPTQ` with `FORMAT.GPTQ`, `FORMAT.GPTQ_V2`, or `FORMAT.MARLIN`, and `METHOD.AWQ` with `FORMAT.GEMM` or `FORMAT.MARLIN`.

AQLM is loaded with `GPTQModel.load`. Official Hugging Face AQLM base-layout
checkpoints are readable, while GPT-QModel-native AQLM checkpoints are not
claimed to load directly in Transformers. See [AQLM](aqlm.md).

† GSQ and DRQ preserve the initializer's checkpoint format; neither adds a runtime format.

ADMM-Q, QuantEase, and SignRound export ordinary GPTQ checkpoints (`quant_method: gptq`)
with their internal method recorded for provenance, so external runtimes consume
them as GPTQ. ADMM-Q accepts 3–8 bits; pure weight-only 2-bit is not supported. See
[bit-width support](admmq.md#bit-width-support).
See [ADMM-Q weight quantization](admmq.md).

OSTQuant also exports an ordinary GPTQ checkpoint (`quant_method: gptq`) with
`method: ostquant` and the transformation schedule recorded for provenance, so
external runtimes consume it as GPTQ. It is a W4A16 calibration-time stage for
Llama/Qwen2 and accepts 3–8 bits; pure weight-only 2-bit is not supported. See
[OSTQuant weight quantization](ostquant.md).

TSGO also exports an ordinary GPTQ checkpoint (`quant_method: gptq`) with
`method: tsgo` and the solver settings recorded under `meta`, so external
runtimes consume it as GPTQ. It supports 2–8 bits; see
[two-stage grid optimization](tsgo.md).

OmniQuant also exports an ordinary GPTQ checkpoint (`quant_method: gptq`) with
`method: omniquant` and its calibration settings recorded under `meta`, so
external runtimes can consume it when they support the selected GPTQ layout.
It supports 2–8 bits for the native Llama and Qwen2 decoder definitions. See
[OmniQuant](omniquant.md).

VQRound exports an ordinary GPTQ checkpoint with `quant_method: gptq` and
`method: vqround`. Its solver settings are stored under `meta`. External runtimes
consume it as GPTQ. See [VQRound weight quantization](vqround.md) for the
supported 2–8 bit settings.

TesseraQ also exports an ordinary GPTQ checkpoint with `quant_method: gptq`
and `method: tesseraq`. Its progressive-rounding and scale-tuning settings are
stored under `meta`. It supports 2, 3, and 4 bits, single-device calibration,
and does not support checkpoint resume, activation quantization, or lm_head
quantization. See [TesseraQ weight quantization](tesseraq.md).

LeapQuant is not a checkpoint format: it quantizes the linear-attention
recurrent state at inference time in supported GPT-QModel ports and leaves
`quant_method` unchanged. See [LeapQuant](leapquant.md).

TurboQuant is not a checkpoint format either: it quantizes the softmax-attention
KV cache at inference time and leaves `quant_method` unchanged. See
[TurboQuant](turboquant.md).

JointQ is not a checkpoint format either: it refines a GPTQ solution in place,
writes the standard GPTQ tensors, and leaves `quant_method` unchanged. See
[JointQ](jointq.md).

MagR is also not a checkpoint format: it preprocesses weights before a GPTQ or
RTN grid fit, writes the standard GPTQ tensors, and leaves `quant_method`
unchanged. See [MagR](magr.md).
Astro follows the same checkpoint contract: it preprocesses weights before a
GPTQ or RTN grid fit, writes the standard GPTQ tensors, and leaves
`quant_method` unchanged. See [Astro](astro.md).

OSAQ is also not a checkpoint format: it preprocesses a working weight copy
before a GPTQ, RTN or AWQ grid fit, writes the selected backend's standard
tensors, and leaves `quant_method` unchanged. Its settings are recorded in
`meta.osaq`. See [OSAQ](osaq.md).

Qronos is not a checkpoint format either: it replaces the GPTQ first-column
rounding with a cross-Gram first-code choice and damped tail solve, then
writes the standard GPTQ tensors with `quant_method: gptq`. It requires paired
native calibration inputs and does not support checkpoint resume or W4A
activation quantization. See [Qronos](qronos.md).

DRQ is also not a checkpoint format: it refines the integer codes of an
existing GPTQ or AWQ solution on the same grid, writes the same packed
tensors, and leaves `quant_method` unchanged. Its settings are recorded in
`meta.drq`. See [DRQ](drq.md).

See [runtime loading](https://github.com/ModelCloud/GPTQModel/wiki/Loading-and-Inference),
[prompt normalization](runtime-prompt-input-normalization.md), and
[external-runtime device mapping](external-runtime-device-mapping.md) for integration constraints.

## Mixed precision and fused modules

Use a [recipe mix](quantize-api.md#different-settings-for-different-parts), or
[`dynamic` rules](https://github.com/ModelCloud/GPTQModel/wiki/QuantizeConfig-Reference#dynamic-per-layer-overrides),
to override individual modules or exclude them from quantization. For vLLM and
SGLang, a merged module and all its shards must have one compatible precision:
routed experts merge into `experts`, gate/up projections into `gate_up_proj`,
and Q/K/V projections into `qkv_proj`.

A rule that excludes only the native `down` projection inside an expert can produce a checkpoint
that loads natively but fails in an external engine. Match the merged expert
module and all its children instead:

```python
from gptqmodel import GPTQConfig, KEEP, RecipeMix

mix = (
    RecipeMix("gptq:int4")
    .layers([18], experts=GPTQConfig(bits=4, group_size=32))
    .layers([20], experts=KEEP)
)
```

For native sibling projections, a quantization rule such as
`r"^model\.layers\.[0-9]+\.mlp\.(gate|up|fused_gate_up)$"` matches split or
fused gate and up modules in this decoder layout. Confirm the names with the
[module targeting guide](module-targets.md). GPT-QModel warns about incompatible rules
before quantization. Keep the default `fallback` enabled for external-engine
checkpoints: with `fallback=None`, unvisited experts retain their source dtype,
which can mix precisions inside a merged module.

## Methods, formats, and backends

| Quant Method | Formats | Backends / Kernels |
| --- | --- | --- |
| [`METHOD.TESSERAQ`](tesseraq.md#supported-scope) | `FORMAT.GPTQ`, `FORMAT.GPTQ_V2` | Use the GPTQ backends below that support the chosen bit width and asymmetric zero points. For 3-bit packing, both linear dimensions must be divisible by 32. |
| `METHOD.GPTQ` CPU | `FORMAT.GPTQ`, `FORMAT.GPTQ_V2` | `BACKEND.GPTQ_TORCH_CPU_AVX512` |
| `METHOD.AWQ` CPU | `FORMAT.GEMM` | `BACKEND.AWQ_TORCH_CPU_AVX512` |
| `METHOD.GPTQ` Tenstorrent | `FORMAT.GPTQ`, `FORMAT.GPTQ_V2` | `BACKEND.GPTQ_TT_XLA`, `BACKEND.GPTQ_TTNN`, `BACKEND.GPTQ_TT_BF8` (opt-in `bf8_b` conversion) |
| `METHOD.GPTQ` | `FORMAT.GPTQ`, `FORMAT.GPTQ_V2`, `FORMAT.GPTQ_P`, `FORMAT.MARLIN`, `FORMAT.BITBLAS` | `FORMAT.GPTQ`: `BACKEND.GPTQ_TORCH_ATEN`, `BACKEND.MACHETE`, `BACKEND.MARLIN`, `BACKEND.GPTQ_EXLLAMA_V2`, `BACKEND.GPTQ_TORCH_FUSED`, `BACKEND.GPTQ_BITBLAS`, `BACKEND.GPTQ_TORCH`, `BACKEND.GPTQ_TORCH_INT8`<br>`FORMAT.GPTQ_V2`: `BACKEND.GPTQ_TORCH_ATEN`, `BACKEND.GPTQ_EXLLAMA_V2`, `BACKEND.GPTQ_TORCH_FUSED`, `BACKEND.GPTQ_BITBLAS`, `BACKEND.GPTQ_TORCH`, `BACKEND.GPTQ_TORCH_INT8`<br>`FORMAT.GPTQ_P`: `BACKEND.GPTQ_TORCH`<br>`FORMAT.MARLIN`: `BACKEND.MARLIN`<br>`FORMAT.BITBLAS`: `BACKEND.GPTQ_BITBLAS` |
| `METHOD.AWQ` | `FORMAT.GEMM`, `FORMAT.GEMV`, `FORMAT.GEMV_FAST`, `FORMAT.LLM_AWQ`, `FORMAT.MARLIN`, `FORMAT.BITBLAS` | `FORMAT.GEMM`: `BACKEND.AWQ_TORCH_ATEN`, `BACKEND.MACHETE`, `BACKEND.MARLIN`, `BACKEND.AWQ_EXLLAMA_V2`, `BACKEND.AWQ_GEMM`, `BACKEND.AWQ_GEMM_TRITON`, `BACKEND.AWQ_TORCH_FUSED`, `BACKEND.AWQ_TORCH`, `BACKEND.AWQ_BITBLAS`<br>`FORMAT.GEMV`: `BACKEND.AWQ_GEMV`, `BACKEND.AWQ_GEMV_TRITON`, `BACKEND.AWQ_TORCH` (CPU in-session reader)<br>`FORMAT.GEMV_FAST`: `BACKEND.AWQ_GEMV_FAST`, `BACKEND.AWQ_TORCH` (CPU in-session reader)<br>`FORMAT.LLM_AWQ`: `BACKEND.AWQ_GEMV_FAST`, `BACKEND.AWQ_TORCH` (CPU in-session reader)<br>`FORMAT.MARLIN`: `BACKEND.MACHETE`, `BACKEND.MARLIN`<br>`FORMAT.BITBLAS`: `BACKEND.AWQ_BITBLAS` |
| `METHOD.GPTQ` / `METHOD.AWQ` Swordfish | `FORMAT.GPTQ` / `FORMAT.GEMM` | `BACKEND.SWORDFISH` |
| `METHOD.GPTQ` / `METHOD.AWQ` / `METHOD.FP8` / `METHOD.MACAQ` Humming | `FORMAT.GPTQ`, `FORMAT.GPTQ_V2` / `FORMAT.GEMM` / `FORMAT.FP8` / `FORMAT.MXFP4` | `BACKEND.HUMMING` (opt-in; SM75+, dense W2/W4/W8 GPTQ, W4 AWQ, E4M3 FP8 and OCP MXFP4, `humming-kernels` package) |
| `METHOD.GPTQ` / `METHOD.AWQ` AllSpark | `FORMAT.GPTQ`, `FORMAT.GPTQ_V2` / `FORMAT.GEMM` | `BACKEND.ALLSPARK` (per-channel 8-bit) |
| `METHOD.PARO` | `FORMAT.PARO` | `BACKEND.PARO_CUDA`, `BACKEND.PARO_TRITON` |
| `METHOD.QQQ` | `FORMAT.QQQ` | `BACKEND.QQQ`, `BACKEND.QQQ_TORCH` |
| `METHOD.VPTQ` | `FORMAT.VPTQ` | `BACKEND.VPTQ_CUDA`, `BACKEND.VPTQ_TORCH`, `BACKEND.MLX` on Apple Silicon |
| `METHOD.TETRA` | `FORMAT.TETRA` | `BACKEND.TETRA_TORCH`, `BACKEND.MLX` |
| `METHOD.AQLM` (`aqlm`) | `FORMAT.AQLM` (`aqlm`) | `BACKEND.AQLM_TORCH` (portable Torch decode; CPU, CUDA, and ROCm; no dedicated CUDA/ROCm lookup-sum kernel in this version) |
| `METHOD.LLVQ` | `FORMAT.LLVQ` | `BACKEND.LLVQ_TORCH`, `BACKEND.MLX` |
| `METHOD.TWLA` | `FORMAT.TWLA` | `BACKEND.TWLA_TORCH`, `BACKEND.MLX` on Apple Silicon |
| `METHOD.MACAQ` | `FORMAT.MXFP4_MACAQ` | `BACKEND.MACAQ_TRITON`, `BACKEND.MACAQ_TORCH` |
| `METHOD.NVFP4` | `FORMAT.NVFP4` | `BACKEND.NVFP4_TORCH`, `BACKEND.MLX` on Apple Silicon |
| `METHOD.NF12` (`nf12`) | `FORMAT.NF12` (`nf12`) | `BACKEND.NF12` (`nf12`) |
| `METHOD.CPTC` (`cptc`) | `FORMAT.CPTC` (`cptc`) | `BACKEND.CPTC` (`cptc`) with a native CPU encoder (AVX2/AVX-512 when available), SM80+ CUDA, gfx1200/gfx1201 ROCm, `BACKEND.MLX` on Apple Silicon (direct and YAQA layouts), and Torch fallback |
| `METHOD.FTQ` (`ftq`) | `FORMAT.FTQ` (`ftq`) | `BACKEND.FTQ` (GB10 CUDA when available; portable Torch fallback on CPU, CUDA, ROCm, and XPU), `BACKEND.FTQ_TORCH` |
| `METHOD.MDBF` (`mdbf`) | `FORMAT.MDBF` (`mdbf_v1`) | `BACKEND.MDBF_NATIVE` (SM89/SM120/gfx1201), `BACKEND.MDBF_TRITON` (CUDA/ROCm with Triton), `BACKEND.MDBF_TORCH` (portable CPU/CUDA/ROCm/MPS) |
| `METHOD.SINQ` (`sinq`) | `FORMAT.SINQ` (`sinq`) | `BACKEND.GPTQ_TORCH` (portable Torch decode; CPU, NVIDIA CUDA, and AMD ROCm), `BACKEND.MLX` for uniform 1D tiling on Apple Silicon |
| `METHOD.CDQUANT` (`cdquant`) | `FORMAT.CDQUANT` (`cdquant`) | `BACKEND.CDQUANT_TORCH` (portable Torch decode; CPU, CUDA, and ROCm) |
| `METHOD.RPTQ` (`rptq`) | `FORMAT.RPTQ` (`rptq`) | `BACKEND.RPTQ_TORCH` (portable Torch decode; CPU, CUDA, and ROCm) |
| `METHOD.KRONQ` (`kronq`) | `FORMAT.KRONQ` (`kronq`) | `BACKEND.KRONQ_TORCH` (portable Torch decode; CPU, CUDA, and ROCm) |
| `METHOD.OWQ` (`owq`) | `FORMAT.OWQ` (`owq`) | `BACKEND.OWQ_TORCH` (portable Torch decode; CPU, CUDA, and ROCm) |
| `METHOD.MIXLLM` (`mixllm`) | `FORMAT.MIXLLM` (`mixllm`) | `BACKEND.MIXLLM_TORCH` (portable Torch decode; CPU, CUDA, and ROCm) |
| `METHOD.QUIK` (`quik`) | `FORMAT.QUIK` (`quik`) | `BACKEND.QUIK_TORCH` (portable Torch decode; CPU, CUDA, and ROCm) |
| `METHOD.SQUEEZELLM` (`squeezellm`) | `FORMAT.SQUEEZELLM` (`squeezellm`) | `BACKEND.SQUEEZELLM_TORCH` (portable Torch decode; CPU, CUDA, and ROCm) |
| `METHOD.SLIM_LLM` (`slim_llm`) | `FORMAT.SLIM_LLM` (`slim_llm`) | `BACKEND.SLIM_LLM_TORCH` (portable Torch decode; CPU, CUDA, and ROCm) |
| `METHOD.RECAST` (`recast`) | `FORMAT.RECAST` (`recast`) | `BACKEND.RECAST_TORCH` (portable Torch decode; CPU, CUDA, and ROCm) |
| `METHOD.AFFINEQUANT` (`affinequant`) | `FORMAT.AFFINEQUANT` (`affinequant`) | `BACKEND.AFFINEQUANT_TORCH` (portable Torch decode; CPU, CUDA, and ROCm) |
| `METHOD.FLATQUANT` (`flatquant`) | `FORMAT.FLATQUANT` (`flatquant`) | `BACKEND.FLATQUANT_TORCH` (portable Torch decode; CPU, CUDA, and ROCm) |
| `METHOD.DUQUANT` (`duquant`) | `FORMAT.DUQUANT` (`duquant`) | `BACKEND.DUQUANT_TORCH` (portable Torch decode; CPU, CUDA, and ROCm) |
| `METHOD.GPTVQ` (`gptvq`) | `FORMAT.GPTVQ` (`gptvq`) | `BACKEND.GPTVQ_TORCH` (portable Torch decode; CPU, CUDA, and ROCm) |
| `METHOD.AAAC` (`aaac`) | `FORMAT.AAAC` (`aaac`) | `BACKEND.AAAC_TORCH` (portable Torch decode; CPU, CUDA, and ROCm) |
| `METHOD.SPQR` (`spqr`) | `FORMAT.SPQR` (`spqr`) | `BACKEND.SPQR_TORCH` (portable Torch decode; CPU, CUDA, and ROCm) |
| `METHOD.GGUF` | `FORMAT.GGUF` | `BACKEND.GGUF_TRITON`, `BACKEND.GGUF_CPP_CUDA`, `BACKEND.GGUF_CPP_CPU`, `BACKEND.GGUF_TORCH` |
| `METHOD.FP8` | `FORMAT.FP8` | `BACKEND.FP8_TORCH` |
| `METHOD.BITSANDBYTES` | `FORMAT.BITSANDBYTES` | `BACKEND.BITSANDBYTES` |
| `METHOD.EXL3` | `FORMAT.EXL3` | Quantization requires CUDA or HIP. Inference supports `BACKEND.EXL3_EXLLAMA_V3`, `BACKEND.EXL3_TORCH`, and `BACKEND.MLX` on Apple Silicon (integer codebooks plus Q4NX/R4NX). |
| `METHOD.TT_BLOCKFLOAT` | `FORMAT.TT_BLOCKFLOAT` | `BACKEND.TT_BLOCKFLOAT` (CPU/CUDA/HIP), `BACKEND.MLX` on Apple Silicon for `bf4_b`/`bf8_b` linears and embedding tables |

### BitBLAS availability

`BACKEND.GPTQ_BITBLAS`, `BACKEND.AWQ_BITBLAS`, and `FORMAT.BITBLAS` are
registered but unavailable on the supported Torch floor. Torch `>=2.15.0`
ships CUDA 13 libraries, and the newest BitBLAS release (`0.1.0.post1`)
bundles a TVM that links `libnvrtc.so.12`, so `import bitblas` fails with
`OSError: libnvrtc.so.12: cannot open shared object file`. The `bitblas`
extra is withdrawn until a BitBLAS release supports CUDA 13; selecting the
backend raises an error that includes the import failure. The kernel code
remains in the package for that future release.

Backend aliases and dispatch rules are covered in the
[backend reference](https://github.com/ModelCloud/GPTQModel/wiki/Kernel-Backends-Reference).
See also [CPU dispatch](kernel-dispatch-cpu.md), [MLX](mlx-runtime.md),
[Tenstorrent](tenstorrent.md), and [packed INT4 transformations](torch_fused_int4_transformations.md).

## Hardware and operating systems

| Platform | Device |  | Optimized Arch | Kernels |
|---|---|---|---|---|
| 🐧 Linux | NVIDIA GPU | ✅ | `Turing+` (`sm_75+`); Marlin, NF12 and block-float CUDA `sm_80+`; backend-specific limits apply | Machete, Marlin, Swordfish, AllSpark, Exllama V3 / EXL3, Exllama V2, AWQ GEMM/GEMV, Paro CUDA/Triton, MACaQ Triton/Torch, GGUF CUDA/Triton, QQQ, VPTQ, NF12, `bf4_b`/`bf8_b` CUDA, Triton, BitsAndBytes, Torch |
| 🐧 Linux | AMD GPU | ✅ | `ROCm 10.1+`, `gfx950` (CDNA4), `gfx1200/1201/1250` (RDNA4); backend-specific limits apply | AWQ Triton GEMM/GEMV, Paro Triton, MACaQ Triton (`gfx1201`) / Torch, GGUF Triton, BitsAndBytes 4-bit Triton, QQQ, NF12 HIP (RDNA4), AllSpark (gfx1200/1201), `bf4_b`/`bf8_b` HIP, FP8 Torch, Torch |
| 🐧 Linux | Tenstorrent | ✅ | `Blackhole p300c`, `DEVICE.XLA` | Packed GPTQ via Torch/XLA/PJRT or native TTNN; opt-in `bf8_b` TTNN; multi-card execution |
| 🐧 Linux | Huawei Ascend NPU | ✅ | `Ascend 910B`, `torch-npu` / `CANN` | Native Torch kernels for GPTQ, AWQ, Paro, GGUF, QQQ, and EXL3 |
| 🐧 Linux | Intel XPU | ✅ | `Arc`, `Datacenter Max` | TorchFused, TorchFusedAWQ, FP8 Torch, Torch |
| 🐧 Linux | Intel/AMD CPU | ✅ | x86-64; AVX2, AVX512-BF16, or AMX for applicable optimized paths | GPTQ/AWQ AVX512-BF16, TorchFused, TorchFusedAWQ, TorchAten int4, GPTQ INT8 (8-bit sources), GGUF C++, BitsAndBytes, VPTQ, NF12 Torch, `ttbfp` block floats, Torch |
| 🍎 macOS | GPU (Metal) / CPU | ✅ | `Apple Silicon`, `M1+` | Native MLX quantization for supported methods. Packed MLX inference includes GPTQ, AWQ, Paro, QQQ, GGUF, MACaQ, NF12, EXL3 incl. Q4NX/R4NX, LLVQ, Tetra, CPTC, NVFP4, SINQ, TWLA, VPTQ, and `bf4_b`/`bf8_b` block-float. MLX/Metal provides SealKV encode and replay, plus SealKV and TurboQuant `mlx_lm` KV caches. Metal also provides exact-FP32 Hessian inverse-Cholesky for GPTQ, QQQ, Tetra, FITQ, NVFP4 and VPTQ. Other paths include MPS/Torch, FP8 Torch and NF12 Torch. |
| 🪟 Windows | GPU (NVIDIA) / CPU | ✅ | `NVIDIA` | Torch |

Availability depends on each backend's architecture, dtype, shape, and runtime
requirements. A platform row does not imply that every listed kernel runs on
every device in that family. Tenstorrent hardware inference and CPU block-float
execution are separate paths; CPU block-float kernels do not require TTNN or PJRT.

ROCm requires version 10.1 or newer and a matching PyTorch build. See
[RDNA4 support](rocm-rdna4.md), [ROCm defaults](rocm-default-environment.md),
and [JIT toolkit discovery](rocm-jit-toolkit-paths.md) for restrictions and setup.

### Native TT block-float checkpoint loading

The portable TT block-float checkpoint route in `GPTQModel.load` accepts
`AUTO` and `TT_BLOCKFLOAT` and builds the CPU reference modules. The
loader rejects other explicit backends before reading packed payloads. This
entry point already requires CPU placement. Execution adapters for other
runtimes have their own admission paths.

```mermaid
flowchart TD
    S["GPTQModel.load detects a TT block-float checkpoint"] --> B{"AUTO or TT_BLOCKFLOAT?"}
    B -->|Yes| P["Validate CPU placement and load TTBlockfloatLinear"]
    B -->|No| E["Report unsupported backend"]
```
