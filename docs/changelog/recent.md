# Recent release notes

[Project overview](../../README.md) · [Older releases](archive.md)

Release highlights from 7.8.0 onward.

## 8.0 development

These changes are on `main`. For a working 7.15 installation, start with the
[upgrade checklist](../upgrading-to-8.md) before changing dependencies.

### Loading and saving

- The main package runs on PyTorch without a runtime Transformers dependency.
  Native model definitions handle loading and generation. Tokenicer handles
  tokenization and chat templates. See [runtime coverage](../standalone-transformers-coverage.md).
- Load with `src=` and save with `dst=`. Pass `quantization=` to prepare dense
  weights. Packed checkpoints carry their own recipe. See the
  [migration table](../loader-quantized-redirect.md) for placement, attention,
  compute dtypes, authentication and sharding.
- The [weight loader](../weight-loader.md) maps published names to runtime
  paths and preserves shared weights. Dtype adaptation preserves hooks and
  resolves rules across aliases of the same module. [Dense export](../native-checkpoint-export.md)
  restores published names and layouts. Pin Hub adapters by commit and digest.

### Choosing and running a recipe

- [Quantize](../quantize-api.md) accepts recipe strings, method configs and
  mixed recipes. Preview target rules with `.explain()`, run with `.Run()`
  and inspect per-module results in `run.log`. The explicit load and quantize
  workflow remains available for processor-dependent calibration.
- For GPTQ checkpoint consumers, compare [SignRound](../signround.md),
  [VQRound](../vqround.md), [TesseraQ](../tesseraq.md), [Qronos](../qronos.md), [QuantEase](../quantease.md)
  and [TSGO](../tsgo.md). [CDQuant](../cdquant.md), [KronQ](../kronq.md), [SqueezeLLM](../squeezellm.md),
  [ReCast](../recast.md) and calibration-free [MDBF](../onecompression-ptq.md)
  have distinct storage requirements. Check the target runtime before quantizing.
- [DRQ](../drq.md) refines integer codes after calibrated GPTQ or AWQ
  while keeping the original scales, zero points and packing format.
  The [CPU replay fix](https://github.com/ModelCloud/GPTQModel/pull/11213)
  combines repeated rows before the small singular-value calculation.
- [MagR](../magr.md), [Astro](../astro.md), [ResComp](../rescomp.md) and [QEP and LPCD](../onecompression-ptq.md)
  add preprocessing or error correction to compatible recipes. See
  [EXL3 solver settings](../exl3-solver-settings.md) for tuning the search.
- [OSAQ](../osaq.md) adds low-curvature outlier self-absorption preprocessing
  to calibrated GPTQ, RTN and AWQ recipes while preserving the selected
  checkpoint layout.

### Calibration and numerical behavior

- [QESC](../qesc.md) calibrates supported MoE routers after attention
  quantization and before GPTQ quantizes the experts. Set `qesc_top_k`
  explicitly to choose how many expert scores to keep per calibration token.
  Saved checkpoints retain dense routers and standard GPTQ packing. Layer
  checkpoint resume is unavailable. [PR #11186](https://github.com/ModelCloud/GPTQModel/pull/11186)
- [Dataset mask classification](../attention-mask-keep-classification.md)
  distinguishes all-padding rows from additive masks. Gemma 4 and Gemma 4
  Unified share visibility logic between native execution and layer replay,
  including image groups and sliding windows. [Mask handling](https://github.com/ModelCloud/GPTQModel/pull/10772)
  · [Gemma replay](https://github.com/ModelCloud/GPTQModel/pull/10765)
- Sensitive calibration and solver operations disable ambient autocast.
  Per-device partials are combined in device order, including QEP residuals.
  These changes reduce sensitivity to the caller's precision context and
  worker completion order. [Autocast](https://github.com/ModelCloud/GPTQModel/pull/10769)
  · [Reduction order](https://github.com/ModelCloud/GPTQModel/pull/10761)
- On Apple MPS, [MACaQ](https://github.com/ModelCloud/GPTQModel/pull/10803)
  computes the Hessian-weighted error on CPU and
  [Paro](https://github.com/ModelCloud/GPTQModel/pull/10804) accumulates epoch
  loss there. Both retain float64 precision. CPU and CUDA keep local arithmetic.
- Plain GPTQ can retry CUDA Hessian allocation with smaller chunks or fall
  back to CPU. See [memory pressure and shared Hessians](../multi_gpu_quantization.md#shared-gptq-hessians-under-cuda-memory-pressure).

### Models and inference

- [Falcon eager attention](https://github.com/ModelCloud/GPTQModel/pull/11206)
  uses the configured scaling factor. [Training dropout](https://github.com/ModelCloud/GPTQModel/pull/11208)
  applies with or without ALiBi and remains disabled in evaluation mode.
- [Audio Flamingo 3](../supported-models.md#audio-flamingo-3) accepts 16 kHz
  audio for text generation. GPTQ and plain AWQ pack its Qwen2 decoder
  while the Whisper encoder and audio projector stay dense.
- [Depth Anything V2 Small](../supported-models.md#depth-anything-v2-small)
  estimates relative monocular depth with native image preprocessing and
  supports 4-bit GPTQ and plain AWQ in its DINOv2 backbone.
- [D-FINE Nano](../supported-models.md#d-fine-nano) detects objects in RGB
  images. GPTQ and plain AWQ pack six hybrid encoder projections and leave
  the backbone and box refinement decoder dense.
- [MMS VITS English](../supported-models.md#mms-vits-speech-synthesis)
  synthesizes speech from text. GPTQ and plain AWQ pack 24 text attention
  projections. The duration model and waveform decoder stay dense.
- [Model coverage](../supported-models.md) now includes encoder-decoder
  translation and summarization (Marian, NLLB, LED), document recognition
  (PaddleOCR-VL, TrOCR), image and video understanding (Molmo2, VideoLLaMA3)
  and speech recognition (Kyutai, Parakeet, VibeVoice ASR, Whisper).
  The [speech guide](../speech-calibration.md) compares sample rates, packed
  components and transcript decoding. Check each entry for
  the components that can be quantized.
- [AllSpark](../allspark-checkpoint-layout.md) uses cuBLAS for eligible large
  prefills. Fused GPTQ supports larger RDNA4 batches. The
  [KV cache tool](../../scripts/calibrate_kv_cache.py) compares retained storage
  for dense, TurboQuant and SealKV caches. [Evaluation](../measurement.md)
  releases logits between batches and improves KL divergence and RMSE calculations.

[Compare all changes since 7.15](https://github.com/ModelCloud/GPTQModel/compare/v7.15.0...main)

## 7.15.0

  * **NF28 and NF57** extend NF12-style packing to FP32 and FP64, with nominal rates of 28 and 57 bits per weight before escapes and metadata. Each format reconstructs the original weight bits, including escaped groups. The standalone linear layers support CPU, CUDA, ROCm and MLX/Metal. Arithmetic mode and reduction order determine output rounding. [Format and kernels](../../gptqmodel_ext/nfx/README.md)

  * **LLVQ** adds native 2-bit Leech-lattice shape–gain checkpoints, attention-sink exclusion during calibration, and accelerated CUDA encoding and inference. On NVIDIA GB10, balanced quantization of Llama 3.2 1B fell from 42m07s to 9m30s with identical checkpoint tensors. [LLVQ](../llvq.md) · [Benchmark](https://github.com/ModelCloud/GPTQModel/pull/6869)
  * **MLX** adds native Metal packed inference for the LLVQ, Tetra, CPTC (including YAQA), NVFP4, SINQ, TWLA and VPTQ codebooks, the EXL3 Q4NX/R4NX trellises, and Tenstorrent `bf4_b`/`bf8_b` block-float linears and embeddings, with fused short-token decode (including a 32-token EXL3 GEMV and a widened VPTQ, TWLA and Tenstorrent block-float window), a shape-aware LLVQ, Tetra and CPTC split that keeps the exact GEMV for the decode step and switches wider batches to the decoded weight, a one-shot prefill decode for the LLVQ, Tetra, CPTC and NVFP4 weights (72 Mi values), a byte-table decode for the EXL3 Q4NX/R4NX trellises that triples wide-layer prefill, a single-pass block-float decode that replaces the multi-pass unpack (2.6x on a 4096x4096 `bf4_b` prefill), wide prefill tiles for the layers above those caps, and FP32 rotation epilogues, plus an MLX/Metal SealKV encode and replay codec, a `SealKVMlxCache`, and a `TurboQuantMlxCache` for `mlx_lm` generation. [MLX runtime](../mlx-runtime.md#macaq-nf12-fitq-llvq-tetra-cptc-nvfp4-sinq-and-twla-metal-kernels)
  * **macOS Accelerate** corrupts the heap on float64 `torch.linalg.cholesky(upper=True)` at roughly 1450+ rows (float32 is unaffected; the lower path is clean). GPT-QModel now computes the lower factor and transposes it for every upper Cholesky — bit-identically — across GPTQ/QQQ, Tetra, FITQ, NVFP4, VPTQ and the Tenstorrent block-float quantizer. Analysis, repro and an upstream ATen fix proposal: [write-up](../macos-accelerate-upper-cholesky.md).
  * **Metal linear algebra** replaces the Hessian inverse-Cholesky tail that GPTQ, QQQ, Tetra, FITQ, NVFP4, VPTQ and the Tenstorrent block-float solve share on Apple Silicon. The kernels are exact FP32 (`simdgroup_matrix` GEMM is bit-identical to torch CPU) and use the reversal identity `chol_upper(H^-1) = P inv(chol_lower(P H P)) P` to collapse three factorizations into one; the exact-FP32 GEMM stages its operands with 16-byte `float4` loads (1.2-1.5x on the product, bit-identically), the triangular inverse stops at 64-wide diagonal blocks and merges every level at or below 512 rows into batched launches, which cuts it from 190 Metal dispatches to 31 at 4096 rows (46 to 13 at 1024) at bit-identical results; its fused block assembly, root-level early evaluation, kernel-side permutation and zero-copy Cholesky hand-off (ATen returns the factor transposed, so the kernels read it that way) cut the factor's peak footprint by 59% at 4096 rows and 60% at 8192, and remove 1 GB of allocator high-water on a 16384-wide factor; and the factor lands ~3.5x closer to the FP64 reference and 1.6-2.2x faster than the torch MPS sequence. A CPU-resident Hessian is staged through unified memory and takes the same path, 3.5x faster than the CPU LAPACK chain at 2048 rows and 6.9x at 4096. [MLX runtime](../mlx-runtime.md#exact-fp32-metal-linear-algebra-for-the-hessian)
  * **EXL3 regularization** exposes every 32-wide block of both blockwise RMS reductions to the GPU instead of one thread per column or one warp per row, and drops the full-matrix finite scan by letting non-finite inputs propagate into the small result. The scales stay bit-identical to the serial block order and run 1.9-2.9x faster on M5 Ultra: a 5120x12288 projection drops from 2.27 to 0.90 ms per axis. [MLX runtime](../mlx-runtime.md#exl3-regularization-reductions)
  * **Warp butterflies** replace the per-step threadgroup barriers in EXL3's order-128 Walsh-Hadamard kernels with register shuffles: the first five strides run as `simd_shuffle_xor`, and the two cross-warp strides share two barriers instead of four. The Hadamard transform gets 1.75-2.21x, the Hessian transform 2.06-2.84x and the regularizer 1.10-1.24x, all bit-identical; the Hadamard wrapper also stops scanning the whole matrix for non-finite values. The GPTQ block kernel gains a barrier-free variant that gives four contiguous columns to each of 32 lanes, taking a 4096x4096 layer from 45.6 to 42.8 ms, bit-identically. The LLVQ input rotation, shared by the SealKV replay and the TurboQuant cache, uses the same shuffle scheme and is 1.06-1.44x faster, and Paro's pairwise rotation stages ping-pong between two buffers to halve their barriers (1.17-1.18x). QQQ's group update moves from one thread per row holding the whole group in registers to one warp per group, 1.19-2.50x faster and bit-identical. [MLX runtime](../mlx-runtime.md#exl3-order-128-butterflies) · [Block update](../gptq-metal-block-update.md#the-barrier-free-variant)
  * **GPTQ solve** reuses the sanitized quantizer grid across the columns of a group instead of rebuilding it per column, which is bit-identical and 1.39x faster on a 4096x4096 layer on M5 Ultra. It applies to every per-column quantize loop — GPTQ, QQQ, G²PTQ, FOEM and GPTAQ. [Grid cache](../gptq-quantizer-grid-cache.md)
  * **Quantization memory** applies the activation-order column permutation in place through a bounded scratch instead of allocating a second full-size copy of the FP32 working weight, which was still resident when the Hessian inverse ran. On M5 Ultra a 16384 -> 8192 `down_proj` drops from 5122 to 3842 MiB of peak allocation and gets 16% faster, bit-identically. [Quantization memory](../quantization-memory.md#7-the-activation-order-permutation-is-not-a-second-weight-copy)
  * **Embedding memory** measures the per-column quantization error in the permuted frame and scatters it back, so a large vocabulary holds two table-sized buffers instead of four: 4118 -> 3094 MiB for a 131072 x 2048 `desc_act` embedding, bit-identically. [Quantization memory](../quantization-memory.md#8-an-embedding-table-keeps-two-copies-not-four)
  * **GPTQ on Metal** replaces the dispatch-bound column loop on Apple silicon with one threadgroup per row and register-resident weights: a 4096x4096 layer drops from 355 ms to 65 ms (5.4x) with bit-identical weights and `avg_loss`. GPTAQ runs the same kernel with its activation-correction term, 559 ms to 84 ms (6.7x) at 4096x4096, also bit-identical. [Metal block update](../gptq-metal-block-update.md)
  * **Grid fitting on Metal** fuses the per-group `(scale, zero, code bounds)` fit into one dispatch: 3.0x on the fit itself and 1.06-1.21x on a whole GPTQ layer, bit-identically, for every quantizer that calls `Quantizer.find_params`. The GPTQ block kernel now fits the group grid itself as a threadgroup reduction over weights it already reads, so the fit costs no dispatch at all: a 4096x4096 layer drops from 65.8 to 47.8 ms (1.38x) and GPTAQ's block pass from 55.3 to 44.0 ms. The trailing error propagation accumulates into the trailing weight with `addmm(out=...)` instead of materializing a full-width product, which is 1.5x faster on that step and bit-identical: 40.4 vs 42.4 ms for a GPTQ layer and 62.1 vs 65.9 ms for GPTAQ at 4096 rows. A config with `mse` set keeps the torch fit, which it previously bypassed together with the shrink. [Grid fit](../gptq-grid-fit-metal.md) · [Block update](../gptq-metal-block-update.md#fitting-the-group-grid-inside-the-block-kernel)
  * **Standalone PyTorch** runs checkpoint conversion, packed inference, calibrated GPTQ, and continuous decoding for 249 model types without installing Transformers. This release adds A.X-K2, Klear, ZAYA1, LongCat Flash, MiMo V2 / V2.5 / V2.5-Pro, HY-V4, Beam, ChatGLM3, GIT, MOSS, OmniASR, GLM-ASR, Voxtral, CPM-Ant, OLMo Hybrid, GLM-4V, RecurrentGemma, JetMoE, XLNet, Zamba2, Nemotron-H Puzzle, MiniCPM5, Ling, Bailing Ling, Solar Open 2, Kimi Linear, GPT-OSS, MiniMax M3, Laguna, AFMoE, Aria, MiniMax M2, X-MOD, LFM3, LongLLaMA, MiniCPM3, K-EXAONE, dots.llm1, InternVL chat, and Ergo MXFP4 routes. Coverage varies by architecture and operation. [Coverage matrix](../standalone-transformers-coverage.md)
  * **Checkpoints** convert released block-FP8 DeepSeek V3, Kimi K2, LongCat Flash and A.X-K2 sources, plus per-channel FP8 Beam, to 4-bit without materializing the FP8 weights. LongCat's index omits its shard-local companion scales, MiMo V2 stores rank-interleaved fused QKV rows, and A.X-K2 keeps its indexer projections unpacked; each layout is validated before dequantization. [FP8 block-scale decode](../fp8-block-scale-decode.md)
  * **Generation** adds continuous batching with native paged KV prefix sharing on supported decoders. [Continuous decoding](../../README.md#continuous-decoding-with-a-native-kv-cache)
  * **Qwen4 MoE** supports separate quantization of tagged n-gram embedding tables through `EngramConfig`. [Implementation and usage](https://github.com/ModelCloud/GPTQModel/pull/6849)
  * **SealKV** adds 2-, 3-, and 4-bit KV-cache compression with fused CUDA decode for native Llama and Qwen3. [Usage](../turboquant.md#sealkv) · [Lijie Yang et al., *SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference*](https://arxiv.org/abs/2612.02036)
  * **Models** gain independent Qwen4 dense, Qwen4 MoE, and Molmo3 ports. Transformers 5.26.0 is the test/parity baseline and the vendored port sources are byte-reproducible from it. [Qwen4](../qwen4.md) · [Model ports](../transformers5-model-ports.md)
  * **FITQ** adds seven trellis formats from 2 to 6 bits, with native CPU encoding and decoding, CUDA and RDNA4 inference, and Apple silicon tuning. [FITQ](../fitq.md)
  * **Kernels** add fused W4A16 NVFP4 inference for FP16/BF16, native CUDA and ROCm EXL3 R4NX encoding, and bounded SINQ and Tetra decode. [NVFP4](../nvfp4.md) · [EXL3](../exl3-native-decode.md)
  * **Dependencies** move dataset and SafeTensors I/O to DataShoal and SentencePiece and tiktoken loading to Tokenicer. Install `gptqmodel[media]` for optional vision and remote media support. [Weight loader](../weight-loader.md)
  * **Checkpoint validation** rejects invalid codes, scales, and packed buffers across several quantizers. FITQ and Tetra now honor the configured fallback threshold for low-coverage modules.
  * **Fusion** fails closed when a parent forward is decorated or otherwise unrecognized, and `remove()` restores the native forward and source operands without raising, so a model is never left with a half-installed fused forward. [Fusion planner](../fusion-planner.md)
  * **Correctness** restores Transformers-compatible initialization for Nemotron-H (Mamba `A_log`/`D`/`dt_bias` and construction RNG), keeps the Cohere2 checkpoint attention parameter layout, declares the fused `phi4_multimodal` gate/up projection, restores Qwen3.5 placement and gated-norm rounding parity, preserves Whisper encoder positional embeddings across reload, exposes `dtype` on online BitNet ternary projections, keeps Tetra width probes boolean, and repairs the `xing4_0`/HY-V4 port imports.

## 7.14.0

Added SINQ, TWLA, Tetra and NVFP4, runtime TurboQuant KV compression and
single-file packaging. Calibration can spill activations to disk and resume
at subset boundaries. The native weight loader replaced Accelerate for
placement. The CLI gained `gptqmodel doctor`.
[Release notes](https://github.com/ModelCloud/GPTQModel/releases/tag/v7.14.0)

## 7.12.2

Improved input-weighted scale fitting and AWQ padding handling, reduced GPTQ
and QQQ temporary memory, and expanded EXL3 fractional rates and asymmetric
GPTQ inference with Marlin.
[Release notes](https://github.com/ModelCloud/GPTQModel/releases/tag/v7.12.2-v2)

## 7.11.4

Updated SmoothMSE weighting, bounded retained activations for AWQ and Paro,
and improved tiled TorchLinear inference and LoRA prefill.
[Release notes](https://github.com/ModelCloud/GPTQModel/releases/tag/v7.11.4)

## 7.11.2

Added SenseNova-Loop and Decision Transformer quantization, NF12 and MACaQ
resume support, and fixes for padded and multimodal calibration positions.
[Release notes](https://github.com/ModelCloud/GPTQModel/releases/tag/v7.11.2)

## 7.11.0

  * **MACaQ:** Added [native MXFP4 W4A4 quantization](../macaq.md) with activation-aware scaling, block-Hadamard rotation, and Hessian-guided refinement. Includes packed checkpoints, CUDA and RDNA4 (`gfx1201`) Triton kernels, native MLX/Metal inference, a W4A16 option, and a portable Torch fallback.
  * **NF12:** Added lossless 12-bit BF16 weight compression, now the default source storage during calibration for eligible weights, with exact restoration before quantization. Packed linear, embedding, and fused inference APIs use optimized NVIDIA CUDA and AMD RDNA4 HIP kernels or a portable Torch fallback. Added native [MLX/Metal inference](../mlx-runtime.md#macaq-nf12-fitq-llvq-tetra-cptc-nvfp4-sinq-and-twla-metal-kernels) on Apple silicon, including fused decode and small-token kernels.
  * **Tenstorrent:** Added packed GPTQ inference through Torch/XLA/PJRT and native TTNN, including multi-card execution and opt-in `bf8_b` weights. Added block-float GPTQ calibration and checkpoint export, plus device-resident Llama decode with paged KV caching and chunked prefill up to 64K context. `bf4_b`/`bf8_b` checkpoints also run on NVIDIA CUDA and AMD ROCm; bit-exact CPU kernels support `bf8_b`/`bf4_b`/`bf2_b` without Tenstorrent hardware.
  * **Quantization and recovery:** Added resumable, distributed EXL3 quantization with mixed-tier allocation, projection-level recovery, and disk-backed calibration replay. Expanded RCO allocation to AWQ, EXL3, and GGUF under packed-weight budgets. Added rule-scoped [SmoothQuant protocol actions](../protocol-actions.md) with calibration-driven scale folding.
  * **Security:** Added startup checks for known-vulnerable PyTorch runtimes, explicit trust requirements for checkpoint-provided code, checkpoint path and index validation, and bounded server requests and remote media downloads.
  * **Calibration and accuracy:** Fixed AWQ scaling across dense and MoE families, variable-length and packed-sample calibration, and per-sample attention masks and positions. Excluded padding from expert Hessians and restored multimodal and recurrent-layer replay. Corrected FP8 scale semantics, QQQ BF16 inference, and low-precision reductions and checkpoint precision.
  * **Inference:** Added opt-in QKV and gate/up projection fusion driven by model-defined module plans, preserving native backend selection and packed-weight storage. Accelerated quantized embedding lookups, AWQ/Triton small-batch inference, and packed zero-point conversion. Fixed split-K coverage, strided activations, large-index arithmetic, and backend selection for GGUF and ROCm AWQ.
  * **Models:** Added OLMo Hybrid, Granite SWA, Granite MoE SWA, and Dots3 Note quantization support. Restored Transformers 5.22 model layouts, remote-code loading and generation, and dense/MoE weight coverage. Fixed routed-expert coverage in Jamba and ERNIE 4.5 VL MoE, and Gemma 3 checkpoint loading.
  * **Multi-GPU and ROCm:** Added GIL-safe peer copies and bounded disk-backed activation staging. Reduced retained calibration activations and fixed worker cleanup, Hessian placement, and concurrent Triton compilation. Fixed ROCm allocator corruption and calibration reproducibility; HIP builds now stage sources safely, and deterministic BLAS selection is scoped to GPTQ calibration.
  * **Compat:** Fixed checkpoint and in-memory state round trips, GPTQ v1 zero points, AWQ mixed-bit handling, FP8 save/reload, EXL3 serialization, and dynamic exclusions in Transformers/MLX exports. Unsupported formats now fail clearly instead of loading uninitialized weights. Repaired CPU-only placement and optimization, requantization, rotation, GSQ, LoRA/EoRA, and vLLM/SGLang/OpenAI-compatible generation. Deferred Torch compilation failures fall back to eager inference; NumPy is optional for the core.

## 7.10.0

  * **Models:** Added Ricursive Ripple (`ricursive`) quantization support for the 65B preview checkpoint, including load-time Transformers 5 generation/masking patches, per-head Q/K norm and gated-attention handling, and `v_proj` Hessian isolation. Fixed pre-lm-head norm resolution across multimodal model definitions.
  * **Performance:** Accelerated Ricursive Ripple decode by up to 10x per row at batch 16 with fused RMSNorm and native GQA attention, and added chunked MLP prefill to bound activation memory. The CUDA expandable-segments allocator is now installed before Torch initializes, so wide-layer multi-GPU runs actually use it.
  * **Checkpointing:** Added `gptqmodel.reshard()` for per-layer safetensors sharding with one global shard, byte-for-byte tensor copies, preserved metadata, and config/tokenizer copying. Added a one-time warning when quantization shards are not layer-wise.
  * **Multi-GPU:** Honored explicit device lists for quantization placement, routed cross-device moves per direction to avoid asymmetric ROCm SIGSEGVs, and documented `cudaMallocAsync` for wide-layer Hessian allocation.
  * **ROCm:** Made AMD device families explicit and enforced kernel support contracts; gated W4A FP8/NVFP4 and ExLlamaV2/VPTQ off unsupported HIP paths with fast failures; fixed QQQ kernel launches to use the tensor's device context.
  * **Quantization:** Added method-specific integer bit-width validation across GPTQ, AWQ, QQQ, Paro, FP8, bitsandbytes, EXL3, GGUF, and VPTQ; EXL3 now rejects fractional trellis widths; MoE routing-bypass batch sizes are validated.
  * **Correctness:** Fixed Ricursive Ripple cached decode, mask alignment, per-row positions, and labeled-loss handling, plus EXL3 tile-scratch bounds and sign-vector precision.

## 7.9.0

  * **Correctness:** Fixed packing/inference overflow, underflow, FP32 reductions, BF16 bias cancellation, 8-bit BitBLAS zero points, and stale fused Torch metadata after checkpoint loads or tensor changes.
  * **MoE:** Fixed skipped routed experts in MiniMax M2, Granite MoE/Hybrid, Bailing Hybrid, and AfMoE; added warnings for unresolved module paths.
  * **Memory:** Removed retained FP8 weight expansion from the experimental NVFP4 path and dense-weight scratch from ExLlamaV2.
  * **Kernels:** Added measured RTX 4090 (Ada, SM 8.9) and RDNA4 (gfx1200/gfx1201/gfx1250) launch tables to every tuned Triton pipeline — GPTQ GEMV/GEMM/dequant, Paro GEMM, AWQ GEMM/GEMV, GGUF Triton, and bitsandbytes 4-bit — enforced by a hardware-free parity contract; the fused bitsandbytes 4-bit GEMM measured 1.4x-6.3x faster than the vendor HIP kernel on RDNA4 for `M >= 16`, while Ada keeps the vendor kernels. Added opt-in AllSpark W8A16 for compatible per-channel 8-bit GPTQ/AWQ on CUDA and RDNA4 (gfx1200/gfx1201). EXL3 2-bit quantization now fits RDNA4's 64 KiB shared memory.
  * **MLX:** Accelerated GPTQ/RTN quantization, GPTQ/AWQ group-16 decode and short prefill, and GGUF K-quant/ternary packing.
  * **GSQ/RCO:** Added teacher-KL optimization, per-projection bit allocation, and native MLX search for dense Llama/Qwen3, with token-based batching and device/disk teacher caches.
  * **Models:** Added LFM3, LFM3-VL, and LFM3-Omni text-decoder quantization, OLMo/Helium support, and Qwen2 quantization resume.
  * **Compat:** Added native Transformers/Optimum load hooks preserving dynamic settings, fused/MoE structure, rotation, and W4A policies. Replaced method-specific Marlin/Machete/Swordfish enums with `BACKEND.MARLIN`, `BACKEND.MACHETE`, and `BACKEND.SWORDFISH`; legacy string aliases remain supported by the `hf_` APIs.

## 7.8.0

  * **GSQ:** Added staged GSQ training with public method adapters, distributed staged training that reuses captured activations, and per-block bit allocation driven by an RCO search verified bit-identical against the IST-DASLab reference (measured results on Llama 3.2 1B). Added a paper-reproduction harness, best-epoch restore, HIPRTC-compiled fused scalar relaxation on ROCm, and segment-sum scale gradients.
  * **ROCm:** Added RDNA4 (gfx1200/gfx1201/gfx1250) kernel and quantization support with per-architecture kernel tuning. MI350/gfx950 behavior is unchanged.
  * **GGUF:** Added CPU coverage for every ggml tensor type (all K-quant and IQ variants plus explicit MXFP4/NVFP4) and a native ggml SIMD inference path with per-shape autotuning, measured 3–100x faster than the torch paths on AVX2. New `gguf` install extra.
  * **Multi-GPU:** Added automatic GPU peer-access enablement on CUDA and ROCm with measured-link validation, so multi-GPU quantization copies stay on the interconnect instead of the driver's staging path.
  * **Experimental W4A:** Revalidated the NVFP4 packed layout at load time, removed the retained E4M3 weight expansion, and relaxed the Triton build requirement on the Gluon FP8 GEMM.
  * **Performance:** Package import now builds the kernel registry lazily and defers optional backend probes (previously ~9s and 6767 modules). Vectorized the GPTQ/QQQ MSE shrink-grid and AWQ clip-grid evaluation; grid workspace budgets moved from environment variables to a new MSE configuration option.
  * **Models:** Added RecursiveSI Flint and Raon-1 mini support, Gemma 3 multimodal checkpoint compatibility, Qwen2.5-Omni thinker lm_head quantization, and the Transformers 5.22 Qwen-Omni layout.
  * **Compat:** Kept the AVX512-BF16 GPTQ/AWQ CPU kernels trainable for PEFT LoRA; fixed OpenAI-server auth, stop handling, and ChatCompletion schema; surfaced compatibility-shim failures instead of failing silently; fixed the Marlin CPU-offload snapshot refresh; fixed the calibration minimum-length setting not reaching the dataset filter; re-checked for an emptied calibration set after min-length filtering; tolerated MoE early-stop in data-parallel forward; bounded remote image fetches; read accelerator memory telemetry from the active device; fixed config serialization mutating dynamic overrides; fixed GPTAQ loss-log capture and evaluation-metadata coercion for fast eval tasks.
