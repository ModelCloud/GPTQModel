<!-- SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai -->
<!-- SPDX-FileCopyrightText: 2024-2026 qubitium@modelcloud.ai -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Contact: qubitium@modelcloud.ai, x.com/qubitium -->

<p align="center">
    <img src="docs/assets/gptqmodel-banner.webp" alt="GPT-QModel — LLM quantization">
</p>

<h1 align="center">GPT-QModel ⚡</h1>
<p align="center"><strong>An extensible platform for LLM quantization.</strong><br>Compress, evaluate, and run models across supported GPUs, accelerators, and CPUs.</p>
<p align="center">
    <a href="https://github.com/ModelCloud/GPTQModel/releases" style="text-decoration:none;"><img alt="GitHub release" src="https://img.shields.io/github/release/ModelCloud/GPTQModel.svg"></a>
    <a href="https://pypi.org/project/gptqmodel/" style="text-decoration:none;"><img alt="PyPI - Version" src="https://img.shields.io/pypi/v/gptqmodel"></a>
    <a href="https://pepy.tech/projects/gptqmodel" style="text-decoration:none;"><img src="https://static.pepy.tech/badge/gptqmodel" alt="PyPI Downloads"></a>
    <a href="https://github.com/ModelCloud/GPTQModel/blob/main/LICENSE"><img src="https://img.shields.io/pypi/l/gptqmodel"></a>
    <a href="https://huggingface.co/modelcloud/"><img src="https://img.shields.io/badge/🤗%20Hugging%20Face-ModelCloud-%23ff8811.svg"></a>
    <a href="https://huggingface.co/models?search=gptq">
        <img alt="Huggingface - Models" src="https://img.shields.io/badge/🤗_6.7K_gptq_models-8A2BE2">
    </a>
    <a href="https://huggingface.co/models?search=awq">
        <img alt="Huggingface - Models" src="https://img.shields.io/badge/🤗_8.2K_awq_models-8A2BE2">
    </a>
</p>

<p align="center">
    <a href="https://github.com/ModelCloud/GPTQModel/wiki">Documentation</a> ·
    <a href="https://github.com/ModelCloud/GPTQModel/blob/main/docs/quantization-guide.md">Quantization guide</a> ·
    <a href="docs/projection-execution.md">Projection execution</a> ·
    <a href="docs/component-execution-traits.md">Component execution traits</a> ·
    <a href="docs/distributed-inference.md">Distributed inference</a> ·
    <a href="https://github.com/ModelCloud/GPTQModel/blob/main/docs/README.md">Reference index</a> ·
    <a href="https://github.com/ModelCloud/GPTQModel/releases">Releases</a>
</p>

## Latest News 🗞️🚀

**8.0.0 (Unreleased)**

[Upgrade from 7.15](docs/upgrading-to-8.md) · [8.0 changelog](docs/changelog/recent.md#80-development) · [Published 7.15 examples](https://github.com/ModelCloud/GPTQModel/blob/v7.15.0/README.md)

- **Preview a quantization recipe.** [Quantize](docs/quantize-api.md) accepts a recipe string or a method config. Use `RecipeMix` to give experts a different precision, keep routers unchanged and inspect the rules with `.explain()` before loading weights.
- **Calibration and replay.** GPTQ and related solvers isolate sensitive math from ambient autocast. [Calibration masks](docs/attention-mask-keep-classification.md) preserve padding across rows, and Gemma 4 replay uses the same per-layer visibility rules as native inference. MACaQ and Paro use CPU float64 for two operations unsupported on Apple MPS.

- **Breaking API change.** Use `src=` for loading and `dst=` for saving. These replace the old path keywords in `GPTQModel.load`, `model.save`, `QuantizeConfig.load` and `config.save`. Positional calls keep their argument order. See the [migration guide](docs/loader-quantized-redirect.md) for `hub=`, `remote=`, disk placement, `attn=SDPAttn()`, `quantization=`, `dtypes=DtypeConfig(...)`, `auth=`, sharding and `ModelConfig.build()`.
- **Standalone PyTorch.** Both packages dropped the [Triton install extra](docs/upgrading-to-8.md#triton-dependency-removal). The standalone wheel also removed its Triton solver. GPT-QModel now installs and runs without Transformers. The [native runtime](docs/standalone-transformers-coverage.md) handles generation, continuous batching, paged KV caches, processors and GGUF conversion for supported architectures. [Tokenicer](docs/standalone-transformers-coverage.md#tokenicer-integration) handles tokenization, chat templates and vocabulary conversion.
- **External integrations.** Install Optimum and PEFT directly for LoRA interoperability and Evalution directly for task benchmarks. This replaces the `hf` and `eval` installation extras. [PEFT setup](docs/peft.md) · [Evaluation guide](docs/measurement.md)
- **New model support.** New and expanded model families cover text and code generation, translation, long-document summarization, image and video understanding, OCR, speech recognition and music generation. See [supported models](docs/supported-models.md) for checkpoint, task and quantization limits.

  <details>
  <summary>Model families added or expanded in 8.0</summary>

  | Task | Models |
  | --- | --- |
  | Language and code | Clover MoE, ERNIE 5.5 Flash Preview, Gemma 4 assistants, GigaChat 3.5 and 4, Intern-S2-Mobius, IQuest Loop Coder and Q1, Jet-Nemotron, MiniCPM-SALA, Mistral Large 4, Phi-3-small, PLaMo 3, SDAR, Step-3.5-Flash, Step-3.7-Flash, Step-5 Preview |
  | Translation and summarization | T5, FLAN-T5, mT5, UMT5, LongT5, LED, Pegasus-X, M2M100, dense NLLB, FSMT, Marian OPUS-MT, mBART and mBART-50, Switch Transformers |
  | Image and video | BLIP, BLIP-2 (OPT and FLAN-T5), DeepSeek-VL Hybrid 7B, InstructBLIP, InstructBLIPVideo, FastVLM, Florence-2, Granite 4.0 3B Vision, HyperCLOVAX Vision V2, IDEFICS 1–3, [Janus-Pro-1B](docs/supported-models.md#janus-pro-1b), Kimi-VL A3B-Instruct, Kosmos-2, LLaVA-NeXT, LLaVA-NeXT-Video, LLaVA-OneVision, MiniCPM-V 4.7 1B, Molmo2, PaliGemma 1 and 2, Phi-3 Vision, Step3-VL-10B, Step-5 VL, VideoLLaMA3, Video-LLaVA, ViP-LLaVA |
  | Image super-resolution | [Swin2SR Lightweight](docs/supported-models.md#swin2sr-lightweight) |
  | Masked image reconstruction | [Hiera Tiny MAE](docs/supported-models.md#hiera-tiny-mae), [ViT-MAE Base](docs/supported-models.md#vit-mae-base), [Swin Base SimMIM](docs/supported-models.md#swin-base-simmim) |
  | Image features | [BEiT Base](docs/supported-models.md#beit-base), [DeiT Tiny Distilled](docs/supported-models.md#deit-tiny-distilled), [SwiftFormer L3](docs/supported-models.md#swiftformer-l3), [ConvNeXt Tiny](docs/supported-models.md#convnext-tiny), [CvT-13](docs/supported-models.md#cvt-13), [Data2Vec Vision Base](docs/supported-models.md#data2vec-vision-base), [DINOv2 Small with and without registers](docs/supported-models.md#dinov2-small), [DINOv3 ViT Small](docs/supported-models.md#dinov3-vit-small), [DINOv3 ConvNeXt Tiny](docs/supported-models.md#dinov3-convnext-tiny), [FocalNet Tiny](docs/supported-models.md#focalnet-tiny), [Hiera Tiny](docs/supported-models.md#hiera-tiny), [I-JEPA ViT-H/14](docs/supported-models.md#i-jepa-vit-h14), [LeViT-128S](docs/supported-models.md#levit-128s), [MobileViT XX-Small](docs/supported-models.md#mobilevit-xx-small), [ViT-MSN Small](docs/supported-models.md#vit-msn-small), [GLPN KITTI](docs/supported-models.md#glpn-kitti), [YOLOS Tiny](docs/supported-models.md#yolos-tiny) |
  | Video features | [V-JEPA 2 ViT-L/16](docs/supported-models.md#v-jepa-2-video-features), [TimeSformer Base](docs/supported-models.md#timesformer-video-features), [VideoMAE Base](docs/supported-models.md#videomae-features), [ViViT B/16x2](docs/supported-models.md#vivit-features) |
  | Masked video reconstruction | [VideoMAE Base](docs/supported-models.md#videomae-reconstruction) |
  | Video classification | [VideoMAE Base](docs/supported-models.md#videomae-video-classification), [ViViT B/16x2](docs/supported-models.md#vivit-video-classification), [TimeSformer Base](docs/supported-models.md#timesformer-video-classification) |
  | Image classification | [DINOv2 Small with and without registers](docs/supported-models.md#dinov2-small), [MiT-B0](docs/supported-models.md#mit-b0), [SwiftFormer L3](docs/supported-models.md#swiftformer-l3), [LeViT-128S single and dual heads](docs/supported-models.md#levit-128s), [BEiT Base](docs/supported-models.md#beit-base), [DiT RVL-CDIP](docs/supported-models.md#dit-rvl-cdip), [ConvNeXt Tiny](docs/supported-models.md#convnext-tiny), [Hiera Tiny](docs/supported-models.md#hiera-tiny), [ConvNeXt V2 Tiny features and classification](docs/supported-models.md#convnext-v2-tiny), [CvT-13](docs/supported-models.md#cvt-13), [Data2Vec Vision Base](docs/supported-models.md#data2vec-vision-base), [DeiT Tiny Distilled](docs/supported-models.md#deit-tiny-distilled), [FocalNet Tiny](docs/supported-models.md#focalnet-tiny), [MobileViT XX-Small](docs/supported-models.md#mobilevit-xx-small), [PVT Tiny](docs/supported-models.md#pvt-tiny), [PVTv2 B0](docs/supported-models.md#pvtv2-b0), [Swin Tiny](docs/supported-models.md#swin-tiny), [SwinV2 Tiny](docs/supported-models.md#swinv2-tiny), [ViT Base](docs/supported-models.md#vit-image-classification), [ViT Hybrid](docs/supported-models.md#vit-hybrid) |
  | Instance segmentation | [RF-DETR Seg Nano](docs/supported-models.md#rf-detr-seg-nano) |
  | Panoptic segmentation | [DETR panoptic](docs/supported-models.md#detr-panoptic) |
  | Semantic segmentation | [BEiT Base ADE20K](docs/supported-models.md#beit-base-ade20k), [DeepLabV3 MobileViT Small](docs/supported-models.md#deeplabv3-mobilevit-small), [DPT Large ADE20K](docs/supported-models.md#dpt-large-ade20k), [Mask2Former Swin Tiny](docs/supported-models.md#mask2former-swin-tiny), [MaskFormer Swin Tiny](docs/supported-models.md#maskformer-swin-tiny), [SegFormer B0](docs/supported-models.md#segformer-b0), [UperNet ConvNeXt Tiny](docs/supported-models.md#upernet-convnext-tiny) |
  | Human pose estimation | [ViTPose Base Simple](docs/supported-models.md#vitpose-base-simple), [ViTPose++ Small](docs/supported-models.md#vitpose-small) |
  | Promptable segmentation | [CLIPSeg RD64 refined](docs/supported-models.md#clipseg-rd64-refined), [SAM ViT-B](docs/supported-models.md#sam-vit-b), [SAM HQ ViT-B](docs/supported-models.md#sam-hq-vit-b), [SAM 2.1 Hiera Tiny](docs/supported-models.md#sam-21-hiera-tiny) |
  | Image matting | [ViTMatte Small](docs/supported-models.md#vitmatte-small) |
  | Keypoint matching | [LightGlue SuperPoint](docs/supported-models.md#lightglue-superpoint), [SuperGlue Outdoor](docs/supported-models.md#superglue-outdoor) |
  | Monocular depth | [Depth Anything V2 Small](docs/supported-models.md#depth-anything-v2-small), [DPT Large](docs/supported-models.md#dpt-large), [GLPN KITTI](docs/supported-models.md#glpn-kitti), [ZoeDepth NYU](docs/supported-models.md#zoedepth-nyu) |
  | Object detection | [PP-DocLayoutV4 detection and features](docs/supported-models.md#pp-doclayoutv4), [PP-DocLayoutV3 detection and features](docs/supported-models.md#pp-doclayoutv3), [PP-DocLayoutV2](docs/supported-models.md#pp-doclayoutv2), [LW-DETR Tiny](docs/supported-models.md#lw-detr-tiny), [RF-DETR Nano](docs/supported-models.md#rf-detr-nano), [Table Transformer](docs/supported-models.md#table-transformer), [Deformable DETR ResNet-50](docs/supported-models.md#deformable-detr-resnet-50), [Conditional DETR ResNet-50](docs/supported-models.md#conditional-detr-resnet-50), [DAB-DETR ResNet-50](docs/supported-models.md#dab-detr-resnet-50), [DETR ResNet-50](docs/supported-models.md#detr-resnet-50), [OWLv2 Base Patch16 Ensemble](docs/supported-models.md#owlv2-base-patch16-ensemble), [OWL-ViT Base Patch32](docs/supported-models.md#owl-vit-base-patch32), [YOLOS Tiny](docs/supported-models.md#yolos-tiny), [D-FINE Nano](docs/supported-models.md#d-fine-nano), [DEIMv2 Nano](docs/supported-models.md#deimv2-nano), [Grounding DINO Tiny](docs/supported-models.md#grounding-dino), [RT-DETR R18](docs/supported-models.md#rt-detr-r18), [RT-DETRv2 R18](docs/supported-models.md#rt-detrv2-r18) |
  | OCR and document understanding | Donut, dots.ocr, Kosmos-2.5, LightOnOCR 1 and 2, MiniCPM-OCR 1.0, Nemotron Parse, Nougat, PaddleOCR-VL, Pix2Struct, PP-Chart2Table, PP-FormulaNet L and Plus L, PP-OCRv5 mobile and server recognition, PP-OCRv6 small and tiny recognition, Qianfan-OCR, TrOCR, UDOP |
  | [Speech recognition and translation](docs/speech-calibration.md) | Audio Flamingo 3, NVIDIA Canary 1B v2, Cohere Transcribe 2 and Nano, Fun-ASR-Nano, Granite Speech and Speech Plus, Kyutai Speech-to-Text, Moonshine and Moonshine Streaming, Nemotron ASR Streaming, Parakeet (CTC, RNN-T and TDT), Qwen3 ASR, SeamlessM4T v1 and v2, Speech2Text, SpeechT5 ASR, VibeVoice ASR, Voxtral Realtime, full Whisper audio-to-text |
  | Audio classification | [Audio Spectrogram Transformer](docs/supported-models.md#audio-spectrogram-transformer), [Wav2Vec2 keyword spotting](docs/supported-models.md#wav2vec2-keyword-spotting), [HuBERT emotion recognition](docs/supported-models.md#hubert-audio-classification), [WavLM emotion recognition](docs/supported-models.md#wavlm-sequence-classification), [Whisper language identification](docs/supported-models.md#whisper) |
  | [Audio understanding](docs/supported-models.md#music-flamingo) | NVIDIA Music Flamingo 2601 |
  | CTC speech encoders | Data2Vec Audio, Granite Speech 5.0 TurboCTC, HuBERT, LASR, OmniASR, [SEW](docs/supported-models.md#sew-ctc), SEW-D, UniSpeech, UniSpeech-SAT, Wav2Vec2, Wav2Vec2-BERT, Wav2Vec2-Conformer, WavLM |
  | Speaker verification | [UniSpeech-SAT Base Plus SV](docs/supported-models.md#unispeech-sat-xvector), [WavLM Base Plus SV](docs/supported-models.md#wavlm-xvector) |
  | Speaker diarization | [UniSpeech-SAT Base Plus SD](docs/supported-models.md#unispeech-sat-diarization), [WavLM Base Plus SD](docs/supported-models.md#wavlm-frame-classification) |
  | Speech synthesis | [MMS VITS English](docs/supported-models.md#mms-vits-speech-synthesis) |
  | Music generation | MusicGen and MusicGen Melody composite checkpoints |

  </details>

- **Quantization methods.** [SignRound](docs/signround.md), [VQRound](docs/vqround.md), [OmniQuant](docs/omniquant.md), [TesseraQ](docs/tesseraq.md), [Qronos](docs/qronos.md), [QuantEase](docs/quantease.md) and [TSGO](docs/tsgo.md) produce GPTQ checkpoints. [QESC](docs/qesc.md) calibrates MoE routers before GPTQ quantizes the experts. [FEED](docs/feed.md) uses router weight differences to generate additional calibration samples for MoE experts. [DRQ](docs/drq.md) refines integer codes after GPTQ or AWQ while preserving the checkpoint format. [SqueezeLLM](docs/squeezellm.md), [SliM-LLM](docs/slim-llm.md), [CDQuant](docs/cdquant.md), [RPTQ](docs/rptq.md), [KronQ](docs/kronq.md), [OWQ](docs/owq.md), [MixLLM](docs/mixllm.md), [QUIK](docs/quik.md), [ReCast](docs/recast.md), [AffineQuant](docs/affinequant.md), [FlatQuant](docs/flatquant.md), [DuQuant](docs/duquant.md), [GPTVQ](docs/gptvq.md) and calibration-free [MDBF](docs/onecompression-ptq.md) use their own formats. [MagR](docs/magr.md), [Astro](docs/astro.md), [OSAQ](docs/osaq.md), [ResComp](docs/rescomp.md), [QEP and LPCD](docs/onecompression-ptq.md) add optional preprocessing and error correction. [MACaQ](docs/macaq.md) adds opt-in MXFP4 rounding to nearest even. [AQLM](docs/aqlm.md) stores additive vector codebooks in the published Hugging Face container layout and runs through a portable Torch decoder.
- **Checkpoint compatibility.** The [loader](docs/weight-loader.md) maps legacy parameter names to [standard runtime paths](MODELING_VOCABULARY.md), preserves saved weights and shared views, and can convert supported PyTorch ZIP weights with `convert_bin=True`. [Dense export](docs/native-checkpoint-export.md) restores published names and layouts. Hub adapters now require [`RemoteAdapter`](docs/weight-loader.md#remote-adapters) with a pinned commit and SHA-256 digest.
- **Calibration and memory.** Plain GPTQ can [recover from CUDA Hessian allocation failures](docs/multi_gpu_quantization.md#shared-gptq-hessians-under-cuda-memory-pressure) with smaller chunks or CPU fallback. Quantization and inference use [less temporary memory](docs/kernel-scratch-lifecycle.md) across FTQ, NVFP4, VPTQ and AQLM; NVFP4's GPTQ solver reuses its FP32 replay plane in place and bounds scale, feedback and code scratch, see [NVFP4 GPTQ solver scratch](docs/kernel-scratch-lifecycle.md#nvfp4-gptq-solver-scratch); AWQ bounds its final symmetric magnitude, quotient and guard planes with [row-tiled staging](docs/kernel-scratch-lifecycle.md#awq-final-symmetric-staging-scratch); AffineQuant bounds its codec, forward and trainer scratch with row chunks, inverse column tiles and checkpointed fake quantization, see [AffineQuant scratch](docs/kernel-scratch-lifecycle.md#affinequant-codec-forward-and-trainer-scratch), and bounds its processor peak scans, replay preparation and diagonal EoRA diff planes, see [AffineQuant processor scratch](docs/kernel-scratch-lifecycle.md#affinequant-processor-capture-and-eora-diff-scratch). FP8 lean W8A16 forwards cast and GEMM [bounded output-column tiles](docs/kernel-scratch-lifecycle.md#fp8-lean-output-column-tiling). The Torch lean fallback bounds its full code cast, FP32 product and FP64 restore planes with [column tiles and row chunks](docs/kernel-scratch-lifecycle.md#fp8-lean-torch-fallback-row-and-column-staging). W8A8 block-scale per-token epilogues and FP64 wide fallbacks bound their FP64 planes with [row slices](docs/kernel-scratch-lifecycle.md#fp8-w8a8-per-token-epilogue-and-wide-fallback-row-tiling). W4A NVFP4 portable decode and group accumulation keep [bounded row chunks](docs/kernel-scratch-lifecycle.md#w4a-nvfp4-portable-fallback-scratch). W4A native activation, GEMM and NVFP4 pack/decode kernels read strided operands directly and keep only bounded column-strided FP8 staging, see [W4A native strided operand scratch](docs/kernel-scratch-lifecycle.md#w4a-native-strided-operand-scratch). W4A stream boundaries consume native packed INT4 weights directly, reuse owned activation planes, and keep [residual stream scratch](docs/kernel-scratch-lifecycle.md#w4a-residual-stream-and-packed-weight-scratch) bounded in 16 MiB row chunks above a 32 MiB single-plane cap. W4A calibration replay stages its FP32 projection weight in [bounded output-column tiles](docs/kernel-scratch-lifecycle.md#w4a-replay-linear-weight-staging), and its rounding, RMSNorm and residual adds reuse owned FP32 planes while the FP8 fallback packer avoids full-plane casts, see [W4A replay and fallback operand scratch](docs/kernel-scratch-lifecycle.md#w4a-replay-and-fallback-operand-scratch). [EXL3 guarded prefill row tiles](docs/kernel-scratch-lifecycle.md#exl3-guarded-prefill-row-tiles), [grouped routed-expert prefill chunks](docs/kernel-scratch-lifecycle.md#exl3-grouped-routed-expert-prefill-chunks) and [routed Q4NX staging chunks](docs/kernel-scratch-lifecycle.md#exl3-routed-q4nx-staging-chunks) bound prefill scratch independently of batch and routed-pair count. VPTQ CUDA bounds its [dense decode FP32 tiles](docs/kernel-scratch-lifecycle.md#vptq-cuda-dense-decode-scratch), rounds widened activations in one pass, chunks [prefill product planes and windowed unpack staging](docs/kernel-scratch-lifecycle.md#vptq-prefill-product-plane-and-windowed-unpack-scratch), and bounds [processor EoRA and portable Torch CUDA scratch](docs/kernel-scratch-lifecycle.md#vptq-processor-staging-and-portable-cuda-scratch). Swordfish biased prefills bound their reconstructed weight and FP32 product to [packed-block column tiles](docs/kernel-scratch-lifecycle.md#swordfish-wide-bias-column-tiling), Swordfish dense-tier prefills dequantize [bounded column panels](docs/kernel-scratch-lifecycle.md#swordfish-dense-tier-column-panels), and Machete post-init staging writes directly into a column-major prepack plane while [releasing the checkpoint plane](docs/kernel-scratch-lifecycle.md#machete-post-init-prepack-staging); see the [Swordfish](docs/swordfish-kernel.md) and [Machete](docs/machete-kernel.md) kernel contracts. A [KV cache comparison tool](scripts/calibrate_kv_cache.py) measures retained storage for dense, TurboQuant and SealKV caches. LeapQuant bounds its compensator Gram decomposition and consumes its boundary state in place, and its native state kernels materialize and replay packed state without full-plane residual or outer-product staging; see [LeapQuant scratch](docs/kernel-scratch-lifecycle.md#leapquant-boundary-fit-and-residual-scratch) and [LeapQuant state replay scratch](docs/kernel-scratch-lifecycle.md#leapquant-state-replay-and-residual-staging). NF57 residue prefills fuse packed-weight decode into the residue encoder and cap activation batches at 256 rows; see [NF57 residue prefill scratch](docs/kernel-scratch-lifecycle.md#nf57-residue-prefill-scratch).
- **Inference and evaluation.** [AllSpark](docs/allspark-checkpoint-layout.md) uses cuBLAS for large prefills with eligible grouped weights, bounds its CUDA dequantized-RHS workspace to [32 MiB output-column tiles](docs/kernel-scratch-lifecycle.md#allspark-cuda-scratch), and drops split-K scratch when the tile grid fills the GPU. Its CUDA GPTQ repack reads the checkpoint's packed int32 words directly instead of materializing a full `(K, N)` byte plane, see [AllSpark CUDA GPTQ repack scratch](docs/kernel-scratch-lifecycle.md#allspark-cuda-gptq-repack-scratch). On RDNA4, HIP prefills bound dense weight tiles to a [48 MiB budget](docs/kernel-scratch-lifecycle.md#allspark-hip-scratch) and route wide FP32 biases through the native fused epilogue. Fused GPTQ supports larger batches on AMD RDNA4, and QQQ W4A8 stays fused under `torch.compile`. [Evaluation](docs/measurement.md) releases logits between batches and improves KL divergence and RMSE calculations.

[Changes since 7.15.0](https://github.com/ModelCloud/GPTQModel/compare/v7.15.0...main)

**7.15.0**

- **Standalone PyTorch** supports checkpoint conversion, packed inference, calibrated GPTQ, and continuous decoding without installing Transformers. Coverage varies by model. New ports include DeepSeek V4.1, Kimi Linear, LongCat Flash, MiMo V2 and V2.5, and MiniMax M3. [Coverage matrix](docs/standalone-transformers-coverage.md)
- **Model support** adds Qwen4 dense and MoE, including 35B-A3B, and Molmo3. `EngramConfig` quantizes Qwen4 MoE’s tagged n-gram embedding tables separately. The integrated package required Transformers 5.26.0 or later. [Qwen4](docs/qwen4.md) · [Engram usage](https://github.com/ModelCloud/GPTQModel/pull/6849) · [Model ports](docs/transformers5-model-ports.md)
- **Generation** adds continuous batching and paged KV prefix sharing for supported native decoders. SealKV compresses keys and values independently to 2, 3, or 4 bits per coordinate, with fused CUDA replay and an MLX cache for Apple silicon. [Continuous decoding](#continuous-decoding-with-a-native-kv-cache) · [SealKV](docs/turboquant.md#sealkv)
- **NF28 and NF57** losslessly compress FP32 and FP64 weights at nominal rates of 28 and 57 bits per weight before escapes and metadata. Packed linear inference runs on CPU, CUDA, ROCm, and MLX/Metal. [Formats and kernels](gptqmodel_ext/nfx/README.md) · [Peak memory measurements](gptqmodel_ext/nfx/README.md#peak-memory-per-projection)
- **LLVQ** adds 2-bit Leech-lattice shape–gain quantization with CUDA and ROCm acceleration. On NVIDIA GB10, balanced quantization of Llama 3.2 1B took 9m30s, down from 42m07s, with identical checkpoint tensors. [LLVQ](docs/llvq.md) · [GB10 benchmark](https://github.com/ModelCloud/GPTQModel/pull/6869)
- **FITQ and FTQ** add two trellis formats. FITQ offers seven rates from 2 to 6 bits per weight, native CPU encoding, and packed inference on CPU, CUDA, ROCm, and MLX. FTQ offers 1 to 8 bits per weight, Safetensors v1 projection interchange, and GB10 kernels for encoding, decode, prefill, and grouped experts; GB10 split partials are bounded by [token slices](docs/kernel-scratch-lifecycle.md#ftq-gb10-split-partials). [FITQ](docs/fitq.md) · [FTQ](docs/ftq.md)
- **Checkpoint loading** adds native dense GGUF loading for 12 architectures, including Llama, Mistral, Gemma 3, and Qwen3. GPT-QModel can also quantize supported block-FP8 sources such as DeepSeek V3, Kimi K2, LongCat Flash, and A.X-K2 to 4 bits without materializing the full source weights in dense form. [Dense GGUF loader](gptqmodel/models/ports/runtime/gguf_quantizer.py) · [FP8 block-scale decode](docs/fp8-block-scale-decode.md)
- **Calibration** uses `CalibrationConfig.attention_sink` for per-token policies. Use `SinkTokenPolicy(exclude=True)` to drop selected rows from calibration statistics or `SinkTokenPolicy(weight=...)` to keep them and adjust their contribution to the GPTQ Hessian. In-place activation-order permutation and fewer embedding-table copies reduce peak memory with bit-identical results. [Attention-sink policy](docs/calibration-attention-sinks.md) · [Quantization memory](docs/quantization-memory.md)
- **Apple silicon** gains Metal packed inference for LLVQ, Tetra, CPTC, NVFP4, SINQ, TWLA, VPTQ, EXL3 Q4NX/R4NX, and Tenstorrent block-float weights. Metal also accelerates the Hessian factorization used by GPTQ and related quantizers. [MLX runtime](docs/mlx-runtime.md) · [Hessian factorization](docs/mlx-runtime.md#exact-fp32-metal-linear-algebra-for-the-hessian)
- **GPU kernels** add fused FP16/BF16 NVFP4 inference, native EXL3 R4NX encoding on CUDA and ROCm, and grouped AllSpark W8A16 inference on CUDA and RDNA4. EXL3’s persistent Viterbi encoder reduces scratch memory at integer bit rates. [NVFP4](docs/nvfp4.md) · [EXL3](docs/exl3-native-decode.md) · [AllSpark](docs/allspark-checkpoint-layout.md)
- **Dependencies** move calibration datasets and SafeTensors I/O to DataShoal. The `media` extra replaces `vision` and enables optional vision and remote media support.

[Detailed 7.15.0 changelog](docs/changelog/recent.md#7150)

**7.14.0**

- **New quantizers:** [SINQ](docs/sinq.md) (calibration-free, or calibrated A-SINQ with `SINQConfig(awq=True)`; NF4/NF3 codebooks and opt-in 2D tiling), [TWLA](docs/twla.md) ternary weights with optional low-bit activations, [Tetra](docs/tetra.md) 2-bit Leech-lattice blocks with [bounded solver rotation and Hessian scratch](docs/kernel-scratch-lifecycle.md#tetra-solver-and-rotation-scratch), [NVFP4](docs/nvfp4.md) weight-only with Schur Replay, an [OSTQuant](docs/ostquant.md) W4A16 stage, [JointQ](docs/jointq.md), [MagR](docs/magr.md) weight preprocessing for GPTQ and RTN, [ADMM-Q](docs/admmq.md), [QuantEase](docs/quantease.md), [MoEQuant](docs/moequant.md) EBSS/AGQ calibration for MoE models, [G2PTQ](docs/g2ptq.md), [LeapQuant](docs/leapquant.md) recurrent-state quantization, and [CPTC](docs/cptc.md) trellis coding with two-sided YAQA calibration.
- **New `package()` API:** `gptqmodel.package(PackageConfig)` converts a quantized checkpoint into a single-file runtime container and is the long-term replacement for export. Its first target, `GGUFPackageConfig`, writes a llama.cpp `.gguf` byte-exactly, with no re-quantization ([GGUF packaging](docs/gguf-package.md)).
- **Calibration accuracy:** `SinkTokenPolicy.exclude` (in `CalibrationConfig.attention_sink`) defaults to `None`, so each model decides. Llama 3 models exclude the BOS attention sink for GPTQ and QQQ by default. On Llama-3.2-1B this takes default QQQ from unusable (perplexity 135) to 10.9 ([attention sinks](docs/calibration-attention-sinks.md)).
- **Calibration memory:** `CalibrationConfig(spill_path=...)` streams the layer-to-layer calibration activations to disk instead of RAM or VRAM, for every quantization method ([spilling layer inputs](docs/calibration-config.md#spilling-layer-inputs-to-disk)).
- **Checkpoints:** Quantization runs can [resume at subset granularity](docs/looper-checkpoint-redesign.md), and resume validates the packed tensor schema. Interrupted and resumed GPTQ/AWQ runs produce bit-identical checkpoints. `model.save(..., config=SaveConfig(shard=ShardConfig(layout="per_layer")))` is re-enabled and writes one directory per decoder layer; SGLang cannot load that layout yet, so save with `config=SaveConfig(shard=None)` for SGLang ([per-layer save](docs/quantization-guide.md)).
- **Inference:** New [TurboQuant](docs/turboquant.md) runtime KV-cache quantization for softmax attention (no checkpoint change). New [Humming](docs/humming.md) CUDA GEMM backend, a native BF16 epilogue for QQQ W4A8, and a retuned portable W4A8 GEMM. Whole-model `cpu>`/`disk>` placement keeps weights off the accelerator, tied embeddings stay with the output head under an explicit placement, and FNUZ FP8 checkpoints load. AWQ GEMV_FAST checkpoints dequantize much faster on ROCm.
- **JIT kernel builds:** If `sccache` is on PATH it must be **0.18.0 or later**: older sccache breaks CUDA 13.3+ kernel builds, so GPT-QModel builds without it. Failed builds are remembered across processes; `RuntimeConfig(compiler_cache=...)` controls the compiler cache ([JIT kernel builds](docs/jit-kernel-builds.md)).
- **GPU linear algebra** uses [shape-gated CUDA/HIP kernels](docs/gpu-linalg.md) on the RTX 4090, RTX 5090, and Radeon AI PRO R9700, including Cholesky factorization and inverse, symmetric eigendecomposition, reduced and complete QR, reduced SVD, pseudoinverse, pivoted LU, vector norms, and rank-2 triangular solves. Large FP64 vector-norm fallbacks for feature, last-axis and global reductions are bounded by [general vector-norm scratch](docs/kernel-scratch-lifecycle.md#general-vector-norm-fallbacks-and-fp64-output), with slower cells kept on Torch; low-precision non-L2 feature norms now take the native path to avoid a full FP32 widening plane, explicit low-precision output dtypes and non-contiguous 2-D views use parent-layout or 4 Mi-element tiled reductions per [non-contiguous vector-norm fallback scratch](docs/kernel-scratch-lifecycle.md#non-contiguous-vector-norm-fallback-scratch), and the LU shared-substitution path stages its solution in the output column instead of local stack, see [native LU and vector-norm scratch](docs/kernel-scratch-lifecycle.md#native-lu-and-vector-norm-scratch). Compact QR reuses its output storage for reflectors instead of a full-plane workspace, see [compact QR reflector workspace](docs/kernel-scratch-lifecycle.md#compact-qr-reflector-workspace). Jacobi SVD fills opt-in shared memory with the work buffer and whole right-vector columns before using its bounded global workspace, see [Jacobi SVD shared-column workspace](docs/kernel-scratch-lifecycle.md#jacobi-svd-shared-column-workspace).
- **Tools and models:** New `gptqmodel` command with a [`doctor`](docs/cli.md) environment check, [quantization drift measurement](docs/measurement.md), and Inkling 2 Mini support.
- **Breaking: Accelerate removed.** Weights load through GPT-QModel's own [`WeightLoader`](docs/weight-loader.md). `GPTQModel.load` takes `placement=` (e.g. `"accel"`, `"cpu>accel:0"`, `Placement.budget({...})`) instead of `device_map=`/`max_memory=`, and refuses pickle-only checkpoints. HF/PEFT usage outside GPT-QModel is unchanged. See [checkpoint resharding](docs/reshard-source-selection.md) for redistributing existing weights.

**7.12.2**

- **Quantization accuracy:** SmoothMSE now weights clipping errors by input importance. In a [3-bit RTN benchmark](https://github.com/ModelCloud/GPTQModel/pull/5294), it cut WikiText-2 perplexity by 30% on Qwen2.5-0.5B-Instruct versus the previous SmoothMSE. GPTQ, GPTAQ, FOEM, and QQQ exclude inactive inputs when fitting per-channel scales, and AWQ scores clipping candidates in FP32 to avoid half-precision rounding errors.
- **Calibration and packing:** AWQ ignores padding when calibrating routed experts, GPTAQ and FOEM fix their native calibration corrections and low-sample fallbacks, and Paro restores its accuracy-tuned optimizer batch size. GSQ exports no longer depend on the search memory budget, asymmetric 8-bit packing preserves the intended codes for BF16 models, and MACaQ selects codes against the same BF16 scales it saves.
- **Quantization memory:** GPTQ and QQQ used [about 4.4 GiB less temporary GPU memory](https://github.com/ModelCloud/GPTQModel/pull/5488#issuecomment-7003801849) in a large output-layer update benchmark. AWQ scale search also uses less memory. Set `CalibrationConfig(batch_size="auto")` to size calibration batches automatically.
- **EXL3:** Native half-bit rates and [Q4NX at 2.5, 3.0, and 3.5 bits per weight](docs/exl3-native-decode.md#q4nx), with faster Q4NX encoding and tuned decode and prefill on NVIDIA Ada. On [AMD RDNA4 (gfx1200/gfx1201)](docs/exl3-native-decode.md#rdna4-hip-dispatch), AUTO can select native HIP GEMV and WMMA GEMM; EXL3 also adds the R4NX codebook and optional INT8-activation GEMV.
- **Models:** Added DeepSeek V4.1 Flash checkpoint support, including packed MX inference on NVIDIA and [fused routed-expert decode for EXL3 Q4NX](docs/exl3-routed-decode.md#deepseek-v41-flash-q4nx).
- **Inference:** Marlin can now run [asymmetric 4- and 8-bit GPTQ checkpoints](docs/gptq-marlin-asymmetric-selection.md) without activation order. Multiple backends preserve checkpoint bias precision and accumulate before rounding to the output dtype. `model.budget()` reports packed weight memory and estimates which context lengths and batch sizes fit within the memory budget and model limits. AllSpark preserves [CUDA FP16 coefficient range](docs/allspark-checkpoint-layout.md#cuda-fp16-reconstructed-coefficients).

**7.11.4**

- **Quantization:** SmoothMSE weights its shrink search by input saliency (the Hessian diagonal for GPTQ/QQQ fallbacks, weight magnitude for calibration-free RTN) and keeps the unclipped range when clipping would increase that weighted error; QQQ's GSQ calibration now uses the same FP32 activation scales as inference. AWQ samples routed-expert activations uniformly across the calibration set instead of favoring later batches. Paro retains mixed-shape batches, and SenseNova-Loop calibrates on every pass through its repeated layers.
- **Quantization memory:** AWQ and Paro limit how many activation rows they retain. AWQ reuses its expert sampling buffers and scales experts in place across GPUs, while EXL3 spreads expert Hessians across the configured GPU pool. AWQ also bounds its [residual quantization scratch](docs/awq-scale-search-memory.md#5-residual-quantization-scratch) for asymmetric staging, fallback intervals, clip range, EoRA/DRQ/GSQ hand-offs and reservoir materialization. [ROCm allocator defaults](docs/rocm-default-environment.md) reduce peak reserved VRAM for wide MACaQ layers.
- **Inference:** [TorchLinear streaming and LoRA prefill](docs/torch-streaming-decode-dtype.md) covers tiled weight decoding and FP32 adapter accumulation. Marlin [speeds up large-batch prefill](docs/marlin-hybrid-schedule.md) and fixes GPTQ/AWQ output errors under GPU contention and MXFP8/MXFP4 execution; BF16 GPTQ models now reach the fused GEMV/small-M kernels with their FP16 scales ([fused decode contract](docs/gptq-bf16-fused-gate.md)). Portable QQQ and VPTQ Torch kernels now support compiled generation. Fixed crashes when loading another model during compiled inference and improved EXL3 BF16 execution and Paro dispatch for long prefills.
- **Compat:** Fixed Transformers `device_map="auto"` when GPTQ, RTN, or AWQ layers spill to CPU or disk. Checkpoint loads preserve required FP32 tensors, and re-saves preserve [quantized embeddings and output heads](docs/embedding-checkpoint-shard-replacement.md). A legacy `gptq_model-*bit-*g` export no longer shadows a freshly saved `model.safetensors` ([checkpoint resolution](docs/checkpoint-compat.md#6-legacy-weight-file-resolution)). Derived wf shift tables are rebuilt after checkpoint assignment ([runtime buffer lifecycle](docs/checkpoint-and-runtime-contracts.md#7-derived-wf-shift-tables-after-checkpoint-assignment)). Marlin now requires [NVIDIA Ampere or newer](docs/support-matrix.md).

**7.11.2**

- **Inference:** `optimize()` now compiles the forward pass used by generation, and deleting compiled models releases VRAM. [Supported CPU kernels](docs/kernel-compile-matrix.md) compile with Inductor without graph breaks. [Torch compile fallback](docs/torch-compile-fallback.md) covers the first-use compile lock and dynamo failure classification, and the [generation compile policy](docs/generation-compile-policy.md) explains when static-cache auto-compile is suppressed. EXL3 uses native kernels for BF16, and [Paro](docs/paro.md) selects Triton on ROCm.
- **Models:** Added quantization for [SenseNova-Loop 9B](docs/supported-models.md) and [Decision Transformer](docs/decision-transformer-calibration.md), which calibrates on trajectories without a tokenizer. Fixed checkpoint round trips for Qwen2.5-Omni, Qwen3-Omni, and InternVL.
- **Quantization:** GPTQ and EXL3 use less GPU memory. NF12 and MACaQ can resume from checkpoints, and models stay runnable after [failed or cancelled runs](docs/cancelled-run-contract.md).
- **Calibration:** Fixed token positions and masks in padded and multimodal batches. Chat datasets retain tool and document context, and AWQ still scales MoE experts that received tokens when others received none.
- **GGUF:** Added ggml 1.0 support, including reading and dequantizing FP8 E4M3 tensors. The `gguf` extra requires `llama-cpp-python>=0.3.37`. [GGUF C++ bias epilogue](docs/gguf-cpp-bias-epilogue.md).
- **Compat:** Fixed GPTQ and AWQ CPU offload in Transformers and added CPU readers for AWQ GEMV_FAST and LLM_AWQ. ParoQuant is now Paro; existing checkpoints still load.

*API note:* Use [`CalibrationConfig`](docs/quantization-guide.md) for calibration options. [`GPTQModel.export()` and public MLX-LM conversion](docs/checkpoint-interop.md#the-gptqmodelexport-and-mlx-conversion-apis-were-removed) were removed.

**7.11.0**

- **[MACaQ](https://github.com/ModelCloud/GPTQModel/blob/main/docs/macaq.md):** Native MXFP4 W4A4 quantization for low-precision weights and activations, with CUDA, ROCm, and Apple silicon inference. Includes packed checkpoints and a portable Torch fallback.
- **[NF12](https://github.com/ModelCloud/GPTQModel/wiki/NF12):** Lossless 12-bit compression of BF16 weights reduces source-weight storage during calibration without changing the restored values. Packed inference now includes native Metal support alongside CUDA, HIP, and Torch paths. [MLX linear dispatch](docs/mlx-runtime.md#nf12-linear-dispatch) · [MLX embedding layouts](docs/mlx-runtime.md#nf12-embedding-layouts-on-mlx-metal) · [MoE capture contract](https://github.com/ModelCloud/GPTQModel/blob/main/docs/nf12-moe-capture-contract.md)
- **Tenstorrent:** Packed GPTQ inference through Torch/XLA and TTNN, multi-card execution, and block-float quantization. Long-context Llama serving adds paged caching and chunked prefill; compatible block-float checkpoints also run on CUDA, ROCm, and CPU. [Guide](https://github.com/ModelCloud/GPTQModel/blob/main/docs/tenstorrent.md) · [Serving](https://github.com/ModelCloud/GPTQModel/blob/main/docs/tt-llama-paged-serving.md) · [Device ownership](https://github.com/ModelCloud/GPTQModel/blob/main/docs/ttnn-device-ownership.md) · [NF12 on Blackhole](docs/nf12-tenstorrent.md)
- **Quantization:** Resumable [EXL3](https://github.com/ModelCloud/GPTQModel/blob/main/docs/exl3-durable-execution.md) jobs ([projection publication recovery](https://github.com/ModelCloud/GPTQModel/blob/main/docs/exl3-projection-publication-recovery.md)), broader mixed-bit allocation across [AWQ](https://github.com/ModelCloud/GPTQModel/wiki/AWQ)/[EXL3](https://github.com/ModelCloud/GPTQModel/wiki/EXL3)/[GGUF](https://github.com/ModelCloud/GPTQModel/wiki/GGUF), and [SmoothQuant](https://github.com/ModelCloud/GPTQModel/blob/main/docs/protocol-actions.md) preprocessing improve large-model workflows and quality control. [Quantizer calibration flows](https://github.com/ModelCloud/GPTQModel/blob/main/docs/quantizer-moe.md#4-hessian-failure-and-zero-sample-fallback-chain) document the shared Hessian-failure and zero-sample fallback contracts. [MoE routing override and bypass](https://github.com/ModelCloud/GPTQModel/blob/main/docs/moe-routing-override.md) defines when each mode is honoured and when it fails closed, and its [AWQ bypass replay kwargs contract](https://github.com/ModelCloud/GPTQModel/blob/main/docs/moe-routing-override.md#8-awq-replay-kwargs-for-bypass-routing) keeps instance-level replay wrappers from widening a standard MoE block's signature. [Shared-input Hessian dedup](https://github.com/ModelCloud/GPTQModel/blob/main/docs/gptq-hessian-accumulation.md#shared-input-dedup-for-calibrated-quantizers) covers QQQ/VPTQ/MACaQ/EXL3 and GPTAQ/FOEM, and the [`desc_act` sink-row cap](https://github.com/ModelCloud/GPTQModel/blob/main/docs/gptq-hessian-accumulation.md#desc_act-sink-row-cap) keeps its row-norm bound on device, and [Hessian release before the block pass](https://github.com/ModelCloud/GPTQModel/blob/main/docs/gptq-hessian-accumulation.md#hessian-release-before-the-block-pass) drops the fp32 Hessian before the column loop. Optional [calibration attention-sink exclusion](https://github.com/ModelCloud/GPTQModel/blob/main/docs/calibration-attention-sinks.md) drops BOS-token rows from the calibration statistics. Embedding-endpoint quantization is [requantize-only on a loaded checkpoint](docs/embed-endpoint-quantize.md); a fresh `quantize()` refuses the unsupported modes before calibration.
- **Inference:** Opt-in attention and MLP projection fusion, faster [quantized embedding lookups](docs/quantized-embedding-row-decode.md), and improved small-batch inference. Native backend selection and packed-weight storage are preserved. [Fusion guide](https://github.com/ModelCloud/GPTQModel/blob/main/docs/fusion-planner.md)
- **Configuration:** Typed [backend configurations](https://github.com/ModelCloud/GPTQModel/blob/main/docs/backend-selection.md) unify backend selection and tuning, with explicit numerical and worker controls instead of environment switches.
- **Calibration:** Broader [dataset input support](https://github.com/ModelCloud/GPTQModel/blob/main/docs/vlm-calibration-input-normalization.md), document-isolated [AWQ replay](https://github.com/ModelCloud/GPTQModel/blob/main/docs/awq-calibration-aggregation.md), and opt-in [attention-sink exclusion](https://github.com/ModelCloud/GPTQModel/blob/main/docs/quantization-guide.md#gptq-w8a16-or-another-integer-weight-width) improve calibration coverage and control. [Calibration layer replay](https://github.com/ModelCloud/GPTQModel/blob/main/docs/calibration-replay.md) documents the per-definition replay contract, including PanGu-α's top-query layer.
- **Memory:** Reduced packed-weight duplication, bounded EXL3 and BitBLAS repack scratch, and shorter-lived [inference workspaces](https://github.com/ModelCloud/GPTQModel/blob/main/docs/kernel-scratch-lifecycle.md) lower memory use. Swordfish prepack writes directly into its block layout without a flat Marlin or GPTQ staging plane; see [Swordfish prepack scratch](docs/kernel-scratch-lifecycle.md#swordfish-prepack-scratch). Compressed-cache merges and offload restores avoid padded staging and intermediate copies, and paged-stream reads bound their stacked rows; see [compressed-cache and offload scratch](docs/kernel-scratch-lifecycle.md#compressed-cache-merge-and-offload-restore-scratch) and [paged-stream and merge scratch](docs/kernel-scratch-lifecycle.md#paged-stream-and-compressed-cache-merge-scratch). The Torch KV codec normalizes its private seal plane in place, packs Viterbi chunks directly into bytes and caps paged-stream row groups at 12 MiB; see [KV codec seal staging and paged-stream row groups](docs/kernel-scratch-lifecycle.md#kv-codec-seal-staging-and-paged-stream-row-groups). BitsAndBytes Triton 4-bit GEMM reads compressed scales and operand strides directly without expanded copies; see [BitsAndBytes Triton 4-bit GEMM scratch](docs/kernel-scratch-lifecycle.md#bitsandbytes-triton-4-bit-gemm-scratch). BitsAndBytes 4-bit wide-bias fallbacks avoid full-weight staging for small decode and measured row-tiled layers; see [BitsAndBytes 4-bit wide-bias fallback scratch](docs/kernel-scratch-lifecycle.md#bitsandbytes-4-bit-wide-bias-fallback-scratch). SpQR bounds its solver variance, packing planes, uint8 decode scratch and [portable forward planes](docs/kernel-scratch-lifecycle.md#spqr-portable-forward-scratch); see [SpQR solver and decode scratch](docs/kernel-scratch-lifecycle.md#spqr-solver-and-decode-scratch). The SpQR processor keeps its solver source and replay weight in the module dtype, bounds the optional EoRA diff plane, and row-chunks large forward output tiles; see [SpQR processor and residual forward scratch](docs/kernel-scratch-lifecycle.md#spqr-processor-and-residual-forward-scratch). Native BitsAndBytes CUDA 4-bit decode also reads compressed block scales and uniformly strided packed bytes directly without a scale vector or packed copy; see [BitsAndBytes CUDA 4-bit decode scratch](docs/kernel-scratch-lifecycle.md#bitsandbytes-cuda-4-bit-decode-scratch). FP8 lean W8A16 forwards bound their code cast and FP32 product with [output-column tiles](docs/kernel-scratch-lifecycle.md#fp8-lean-output-column-tiling). The Torch lean fallback bounds its full code cast, FP32 product and FP64 restore planes with [column tiles and row chunks](docs/kernel-scratch-lifecycle.md#fp8-lean-torch-fallback-row-and-column-staging). The block-scale single-pass decode bounds its decoded weight and FP32 product with [block-aligned output-column panels](docs/kernel-scratch-lifecycle.md#fp8-block-scale-decode-output-column-tiling). The portable block-scale lean branch also bounds its decoded panel and FP32 product with [block-aligned output-column panels](docs/kernel-scratch-lifecycle.md#fp8-portable-block-scale-lean-output-column-tiling). W8A8 per-token epilogues and the FP64 wide fallback bound their FP64 planes with [row slices](docs/kernel-scratch-lifecycle.md#fp8-w8a8-per-token-epilogue-and-wide-fallback-row-tiling). W8A8 block fast-branch activation and FP32 product planes are also tiled with [row chunks and output-column panels](docs/kernel-scratch-lifecycle.md#fp8-w8a8-block-fast-branch-row-and-column-tiling). The block-scale W8A16/W8A8 fallback paths bound their full-plane decode, partial-block scale and per-token epilogue staging with [row chunks and output-column panels](docs/kernel-scratch-lifecycle.md#fp8-block-scale-fallback-staging-scratch). W4A NVFP4 portable decode and group accumulation keep [bounded row chunks](docs/kernel-scratch-lifecycle.md#w4a-nvfp4-portable-fallback-scratch). W4A calibration replay stages its FP32 projection weight in [bounded output-column tiles](docs/kernel-scratch-lifecycle.md#w4a-replay-linear-weight-staging), and its rounding, RMSNorm and residual adds reuse owned FP32 planes while the FP8 fallback packer avoids full-plane casts, see [W4A replay and fallback operand scratch](docs/kernel-scratch-lifecycle.md#w4a-replay-and-fallback-operand-scratch). The portable EXL3 [Q4NX/R4NX codebook helpers](docs/kernel-scratch-lifecycle.md#exl3-python-codebook-scratch) now slice tile rows instead of materializing whole-tensor intermediate planes, the [quantization solver](docs/kernel-scratch-lifecycle.md#exl3-quantization-solver-scratch) bounds residual metrics, Hessian proxy, finiteness and FP64 congruence staging, and the [Python fallback](docs/kernel-scratch-lifecycle.md#exl3-python-fallback-scratch) bounds its eager pre-scale/re-scale and Torch window planes with row chunks. The EXL3 reconstruct path and Torch fallback now tile output columns and bound their activation and result planes; see [EXL3 reconstruct output tiles and Torch forward scratch](docs/kernel-scratch-lifecycle.md#exl3-reconstruct-output-tiles-and-torch-forward-scratch). CPTC native MMA caps its split-K FP32 partial at 8 MiB; see [CPTC native MMA split-K partial](docs/kernel-scratch-lifecycle.md#cptc-native-mma-split-k-partial). CPTC and FITQ CPU/Python paths reuse one beam-step table, chunk reference rings and consume owned rotation planes; see [CPTC and FITQ CPU and Python residual scratch](docs/kernel-scratch-lifecycle.md#cptc-and-fitq-cpu-and-python-residual-scratch). Norm tuning keeps its teacher-target and KL FP32 scratch in bounded row chunks; see [norm-tuning distillation scratch](docs/kernel-scratch-lifecycle.md#norm-tuning-distillation-scratch). Gated-delta prefill now reuses contiguous blocks and only requested solve gradients; see [gated-delta and unit-lower solve scratch](docs/kernel-scratch-lifecycle.md#gated-delta-and-unit-lower-solve-scratch). The fused Tetra CUDA decoder reads row-strided, transposed, small-batch and deep-rank activation layouts in place instead of staging a full copy; see [Tetra CUDA strided-row staging scratch](docs/kernel-scratch-lifecycle.md#tetra-cuda-strided-row-staging-scratch) and [Tetra CUDA deep-rank and small-batch staging scratch](docs/kernel-scratch-lifecycle.md#tetra-cuda-deep-rank-and-small-batch-staging-scratch). Fused-expert MoE loads keep excluded GPUs unclaimed during [expert defusing](docs/multi_gpu_quantization.md#fused-expert-conversion-device-scope). AWQ folds each expert on its own device in a [balanced MoE pool](docs/multi_gpu_quantization.md#awq-scale-groups-on-a-balanced-moe-pool), and [compiled forwards](docs/multi_gpu_quantization.md#compiled-forward-device-scope) stay on the model's device. Native AWQ GEMV and GEMV_FAST forwards fuse the stored bias into the FP32 reduction, dropping the extra FP32 output and cast planes; see [native AWQ GEMV bias epilogue](docs/awq-native-gemv-bias-epilogue.md). AffineQuant codec, forward and trainer scratch is bounded by row chunks, inverse column tiles and checkpointed fake quantization; see [AffineQuant scratch](docs/kernel-scratch-lifecycle.md#affinequant-codec-forward-and-trainer-scratch), and its processor peak scans, replay preparation and diagonal EoRA diff use bounded tiles and preallocated CPU planes; see [AffineQuant processor scratch](docs/kernel-scratch-lifecycle.md#affinequant-processor-capture-and-eora-diff-scratch). EoRA generation bounds its scaling-matrix builds and reuses consumed covariance segments, and LoRA application accumulates into the fresh adapter update in place; see [EoRA and LoRA adapter scratch](docs/kernel-scratch-lifecycle.md#eora-and-lora-adapter-scratch). Host FP64 Cholesky bounds its MLX scratch by walking the trailing submatrix and writing factor blocks directly into the output; see [Host FP64 Cholesky scratch](docs/kernel-scratch-lifecycle.md#host-fp64-cholesky-scratch). Host FP64 triangular solve releases its torch staging operand and MLX operands before exporting directly into the preallocated output; see [Host FP64 triangular solve scratch](docs/kernel-scratch-lifecycle.md#host-fp64-triangular-solve-scratch). FlatQuant codec and forward scratch reuses an owned FP32 activation plane, quantizes bounded activation rows in place and writes one preallocated output from bounded weight tiles; see [FlatQuant scratch](docs/kernel-scratch-lifecycle.md#flatquant-codec-and-forward-scratch). FlatQuant processor and trainer scratch shares prepared replay batches, bounds peak scans and fake quantization by row chunks and checkpoints gradient chunks; see [FlatQuant trainer scratch](docs/kernel-scratch-lifecycle.md#flatquant-trainer-and-processor-scratch). DuQuant bounds its activation transform, affine codec and fit diagnostics with row tiles, streams scaled weight encoding and EoRA weight diffs in bounded chunks, and checks captured batch finiteness in row chunks; see [DuQuant scratch](docs/kernel-scratch-lifecycle.md#duquant-fit-and-forward-scratch) and [DuQuant processor and replay scratch](docs/kernel-scratch-lifecycle.md#duquant-processor-capture-and-effective-weight-scratch). EXL3 router ranking masks and scatters its score plane in place, recovery candidate retention trims higher ranks to the remaining budget, and capture-frontier commits compare gate/up Hessians against the saved payload in bounded chunks; see [EXL3 router candidate and capture frontier scratch](docs/kernel-scratch-lifecycle.md#exl3-router-candidate-and-capture-frontier-scratch). Looper calibration capture hooks reuse the all-kept keep mask as a view and reduce routed padding rows directly; see [Looper capture all-kept scratch](docs/kernel-scratch-lifecycle.md#looper-capture-all-kept-scratch). CPTC YAQA Hessian calibration bounds its weight-gradient accumulation, feature checks and FP64 fallback to fixed-size token and feature chunks; see [CPTC YAQA Hessian sketch scratch](docs/kernel-scratch-lifecycle.md#cptc-yaqa-hessian-sketch-scratch). Astro bounds its spectral-radius solve with a deterministic Lanczos recurrence, keeps projection planes within a fixed batch budget, and builds the normalized working Hessian in bounded row chunks after releasing the FP64 spectral copy; see [Astro preprocessing scratch](docs/kernel-scratch-lifecycle.md#astro-preprocessing-scratch) and [normalized Hessian staging](docs/kernel-scratch-lifecycle.md#normalized-hessian-staging). FITQ's solver bounds its Hessian and weight rotations, row RMS, candidate scoring, refit and final loss planes with bounded row/column chunks; see [FITQ quantization solver scratch](docs/kernel-scratch-lifecycle.md#fitq-quantization-solver-scratch). Dense checkpoint export and model materialization decode into the published tensor through bounded tiles instead of full-plane intermediates; see [dense export tiling](docs/dense-model-export-tiling.md) and [dense export scratch](docs/kernel-scratch-lifecycle.md#dense-model-export-and-materialization-scratch).
- **Memory:** Reduced packed-weight duplication, bounded EXL3 and BitBLAS repack scratch, and shorter-lived [inference workspaces](https://github.com/ModelCloud/GPTQModel/blob/main/docs/kernel-scratch-lifecycle.md) lower memory use. Swordfish prepack writes directly into its block layout without a flat Marlin or GPTQ staging plane; see [Swordfish prepack scratch](docs/kernel-scratch-lifecycle.md#swordfish-prepack-scratch). Compressed-cache merges and offload restores avoid padded staging and intermediate copies, and paged-stream reads bound their stacked rows; see [compressed-cache and offload scratch](docs/kernel-scratch-lifecycle.md#compressed-cache-merge-and-offload-restore-scratch) and [paged-stream and merge scratch](docs/kernel-scratch-lifecycle.md#paged-stream-and-compressed-cache-merge-scratch). The Torch KV codec normalizes its private seal plane in place, packs Viterbi chunks directly into bytes and caps paged-stream row groups at 12 MiB; see [KV codec seal staging and paged-stream row groups](docs/kernel-scratch-lifecycle.md#kv-codec-seal-staging-and-paged-stream-row-groups). BitsAndBytes Triton 4-bit GEMM reads compressed scales and operand strides directly without expanded copies; see [BitsAndBytes Triton 4-bit GEMM scratch](docs/kernel-scratch-lifecycle.md#bitsandbytes-triton-4-bit-gemm-scratch). BitsAndBytes 4-bit wide-bias fallbacks avoid full-weight staging for small decode and measured row-tiled layers; see [BitsAndBytes 4-bit wide-bias fallback scratch](docs/kernel-scratch-lifecycle.md#bitsandbytes-4-bit-wide-bias-fallback-scratch). SpQR bounds its solver variance, packing planes, uint8 decode scratch and [portable forward planes](docs/kernel-scratch-lifecycle.md#spqr-portable-forward-scratch); see [SpQR solver and decode scratch](docs/kernel-scratch-lifecycle.md#spqr-solver-and-decode-scratch). The SpQR processor keeps its solver source and replay weight in the module dtype, bounds the optional EoRA diff plane, and row-chunks large forward output tiles; see [SpQR processor and residual forward scratch](docs/kernel-scratch-lifecycle.md#spqr-processor-and-residual-forward-scratch). FP8 lean W8A16 forwards bound their code cast and FP32 product with [output-column tiles](docs/kernel-scratch-lifecycle.md#fp8-lean-output-column-tiling). The Torch lean fallback bounds its full code cast, FP32 product and FP64 restore planes with [column tiles and row chunks](docs/kernel-scratch-lifecycle.md#fp8-lean-torch-fallback-row-and-column-staging). The block-scale single-pass decode bounds its decoded weight and FP32 product with [block-aligned output-column panels](docs/kernel-scratch-lifecycle.md#fp8-block-scale-decode-output-column-tiling). The portable block-scale lean branch also bounds its decoded panel and FP32 product with [block-aligned output-column panels](docs/kernel-scratch-lifecycle.md#fp8-portable-block-scale-lean-output-column-tiling). W8A8 per-token epilogues and the FP64 wide fallback bound their FP64 planes with [row slices](docs/kernel-scratch-lifecycle.md#fp8-w8a8-per-token-epilogue-and-wide-fallback-row-tiling). W8A8 block fast-branch activation and FP32 product planes are also tiled with [row chunks and output-column panels](docs/kernel-scratch-lifecycle.md#fp8-w8a8-block-fast-branch-row-and-column-tiling). The block-scale W8A16/W8A8 fallback paths bound their full-plane decode, partial-block scale and per-token epilogue staging with [row chunks and output-column panels](docs/kernel-scratch-lifecycle.md#fp8-block-scale-fallback-staging-scratch). W4A NVFP4 portable decode and group accumulation keep [bounded row chunks](docs/kernel-scratch-lifecycle.md#w4a-nvfp4-portable-fallback-scratch). W4A calibration replay stages its FP32 projection weight in [bounded output-column tiles](docs/kernel-scratch-lifecycle.md#w4a-replay-linear-weight-staging), and its rounding, RMSNorm and residual adds reuse owned FP32 planes while the FP8 fallback packer avoids full-plane casts, see [W4A replay and fallback operand scratch](docs/kernel-scratch-lifecycle.md#w4a-replay-and-fallback-operand-scratch). The portable EXL3 [Q4NX/R4NX codebook helpers](docs/kernel-scratch-lifecycle.md#exl3-python-codebook-scratch) now slice tile rows instead of materializing whole-tensor intermediate planes, the [quantization solver](docs/kernel-scratch-lifecycle.md#exl3-quantization-solver-scratch) bounds residual metrics, Hessian proxy, finiteness and FP64 congruence staging, and the [Python fallback](docs/kernel-scratch-lifecycle.md#exl3-python-fallback-scratch) bounds its eager pre-scale/re-scale and Torch window planes with row chunks. CPTC native MMA caps its split-K FP32 partial at 8 MiB; see [CPTC native MMA split-K partial](docs/kernel-scratch-lifecycle.md#cptc-native-mma-split-k-partial). CPTC and FITQ CPU/Python paths reuse one beam-step table, chunk reference rings and consume owned rotation planes; see [CPTC and FITQ CPU and Python residual scratch](docs/kernel-scratch-lifecycle.md#cptc-and-fitq-cpu-and-python-residual-scratch). Norm tuning keeps its teacher-target and KL FP32 scratch in bounded row chunks; see [norm-tuning distillation scratch](docs/kernel-scratch-lifecycle.md#norm-tuning-distillation-scratch). Gated-delta prefill now reuses contiguous blocks and only requested solve gradients; see [gated-delta and unit-lower solve scratch](docs/kernel-scratch-lifecycle.md#gated-delta-and-unit-lower-solve-scratch). The fused Tetra CUDA decoder reads row-strided, transposed, small-batch and deep-rank activation layouts in place instead of staging a full copy; see [Tetra CUDA strided-row staging scratch](docs/kernel-scratch-lifecycle.md#tetra-cuda-strided-row-staging-scratch) and [Tetra CUDA deep-rank and small-batch staging scratch](docs/kernel-scratch-lifecycle.md#tetra-cuda-deep-rank-and-small-batch-staging-scratch). Fused-expert MoE loads keep excluded GPUs unclaimed during [expert defusing](docs/multi_gpu_quantization.md#fused-expert-conversion-device-scope). AWQ folds each expert on its own device in a [balanced MoE pool](docs/multi_gpu_quantization.md#awq-scale-groups-on-a-balanced-moe-pool), and [compiled forwards](docs/multi_gpu_quantization.md#compiled-forward-device-scope) stay on the model's device. Native AWQ GEMV and GEMV_FAST forwards fuse the stored bias into the FP32 reduction, dropping the extra FP32 output and cast planes; see [native AWQ GEMV bias epilogue](docs/awq-native-gemv-bias-epilogue.md). AffineQuant codec, forward and trainer scratch is bounded by row chunks, inverse column tiles and checkpointed fake quantization; see [AffineQuant scratch](docs/kernel-scratch-lifecycle.md#affinequant-codec-forward-and-trainer-scratch), and its processor peak scans, replay preparation and diagonal EoRA diff use bounded tiles and preallocated CPU planes; see [AffineQuant processor scratch](docs/kernel-scratch-lifecycle.md#affinequant-processor-capture-and-eora-diff-scratch). Host FP64 Cholesky bounds its MLX scratch by walking the trailing submatrix and writing factor blocks directly into the output; see [Host FP64 Cholesky scratch](docs/kernel-scratch-lifecycle.md#host-fp64-cholesky-scratch). FlatQuant codec and forward scratch reuses an owned FP32 activation plane, quantizes bounded activation rows in place and writes one preallocated output from bounded weight tiles; see [FlatQuant scratch](docs/kernel-scratch-lifecycle.md#flatquant-codec-and-forward-scratch). FlatQuant processor and trainer scratch shares prepared replay batches, bounds peak scans and fake quantization by row chunks and checkpoints gradient chunks; see [FlatQuant trainer scratch](docs/kernel-scratch-lifecycle.md#flatquant-trainer-and-processor-scratch). DuQuant bounds its activation transform, affine codec and fit diagnostics with row tiles, streams scaled weight encoding and EoRA weight diffs in bounded chunks, and checks captured batch finiteness in row chunks; see [DuQuant scratch](docs/kernel-scratch-lifecycle.md#duquant-fit-and-forward-scratch) and [DuQuant processor and replay scratch](docs/kernel-scratch-lifecycle.md#duquant-processor-capture-and-effective-weight-scratch). EXL3 router ranking masks and scatters its score plane in place, recovery candidate retention trims higher ranks to the remaining budget, and capture-frontier commits compare gate/up Hessians against the saved payload in bounded chunks; see [EXL3 router candidate and capture frontier scratch](docs/kernel-scratch-lifecycle.md#exl3-router-candidate-and-capture-frontier-scratch).
- **Models:** Added OLMo Hybrid, Granite SWA/MoE SWA, and Dots3 Note quantization, plus broader decoder-weight coverage and Transformers 5.22 compatibility. [Model notes](https://github.com/ModelCloud/GPTQModel/blob/main/docs/supported-models.md) · [Decision Transformer calibration](https://github.com/ModelCloud/GPTQModel/blob/main/docs/decision-transformer-calibration.md)
- **Compat:** Major fixes across dense/MoE calibration, multimodal replay, checkpoint round trips, Transformers model loading, multi-GPU memory use, and ROCm execution. Unsupported combinations fail clearly rather than loading incomplete weights. [Full notes](https://github.com/ModelCloud/GPTQModel/blob/main/docs/changelog/recent.md#7110) · [Cancelled-run model state](https://github.com/ModelCloud/GPTQModel/blob/main/docs/cancelled-run-contract.md) · [Forward dtype lock](https://github.com/ModelCloud/GPTQModel/blob/main/docs/forward-dtype-lock.md)
- **Security:** Runtime checks for vulnerable PyTorch versions, explicit checkpoint-code trust, stronger checkpoint validation, and bounded server/media requests. [Model artifact checks](docs/model-artifact-security.md) · [Runtime safety](https://github.com/ModelCloud/GPTQModel/blob/main/docs/torch-runtime-safety-gate.md) · [Serving security](https://github.com/ModelCloud/GPTQModel/blob/main/docs/openai-server-exposure.md)

| Recent release | Highlights |
| --- | --- |
| [7.10.0](https://github.com/ModelCloud/GPTQModel/blob/main/docs/changelog/recent.md#7100) | Ricursive Ripple support, faster decode, checkpoint resharding, and multi-GPU fixes. |
| [7.9.0](https://github.com/ModelCloud/GPTQModel/blob/main/docs/changelog/recent.md#790) | Kernel tuning, MLX improvements, new models, and numerical fixes. |
| [7.8.0](https://github.com/ModelCloud/GPTQModel/blob/main/docs/changelog/recent.md#780) | [GSQ](https://github.com/ModelCloud/GPTQModel/wiki/GSQ)/[RCO](https://github.com/ModelCloud/GPTQModel/wiki/GSQ#non-uniform-bit-allocation-rco) training and allocation, expanded model support, and compatibility fixes. |

[Detailed release notes](https://github.com/ModelCloud/GPTQModel/blob/main/docs/changelog/recent.md) · [Older changelog](https://github.com/ModelCloud/GPTQModel/blob/main/docs/changelog/archive.md)

## A unified quantization platform 🧩

GPT-QModel brings calibration, quantization, evaluation, conversion, and accelerated
inference into one workflow. Start from a pretrained model, choose a compression
recipe, validate its quality, and save a checkpoint for native inference or a
compatible deployment engine.

### Methods and compression 🎛️

| Method | What it provides |
| --- | --- |
| **[GPTQ](https://github.com/ModelCloud/GPTQModel/wiki/GPTQ)** | Calibration-driven, low-bit weight quantization with mixed precision and broad checkpoint/runtime support. |
| **[ADMM-Q](docs/admmq.md)** | Hessian-based weight quantization that replaces GPTQ's one-pass column sweep with an ADMM solve over the whole layer, then refines it with PairSwap. Exports standard GPTQ checkpoints. Supports 3–8 bits; 2-bit is not supported. |
| **[SignRound](docs/signround.md)** | Learned rounding offsets and per-group clipping trained with SignSGD; exports standard GPTQ checkpoints. Supports 2–8 bits. |
| **[QuantEase](docs/quantease.md)** | Cyclic coordinate descent over the GPTQ affine grid with optional relaxed rounds. Exports standard GPTQ checkpoints. Supports 2–8 bits. |
| **[VQRound](docs/vqround.md)** | Hessian-aware residual initialization plus vector-quantized adaptive rounding over the GPTQ affine grid. Exports standard GPTQ checkpoints. Supports 2–8 bits. |
| **[OSTQuant](docs/ostquant.md)** | Calibration-time orthogonal and scaling transformations learned with KL-Top distillation, then fused before the ordinary GPTQ solve. Exports standard GPTQ W4A16 checkpoints for Llama/Qwen2. |
| **[QESC](docs/qesc.md)** | Frozen-teacher Top-K router calibration for MoE models before the ordinary GPTQ expert solve. Routers stay unquantized and saved in their original dtype; experts export standard GPTQ checkpoints. |
| **[TSGO](docs/tsgo.md)** | Two-stage grid optimization: a per-row, per-group affine grid from a coarse beta ladder, frozen-grid GPTQ error feedback, and Hessian/drift scale refinement. Exports standard GPTQ checkpoints for 2–8 bits. |
| **[OmniQuant](docs/omniquant.md)** | Block-wise learnable weight clipping and equivalent transformations trained against the clean block output, then folded into the weights and exported as standard GPTQ W2–W8 A16 checkpoints for Llama/Qwen2. |
| **[SqueezeLLM](docs/squeezellm.md)** | 3- or 4-bit weight-only quantization with Fisher-weighted codebooks per output row, sparse outlier residuals, and packed Torch inference on CPU, CUDA, and ROCm. |
| **[SliM-LLM](docs/slim-llm.md)** | Salience-driven mixed-precision quantization: per-group `N-1`/`N`/`N+1` bit allocation, salience-weighted affine calibration, and GPTQ-style feedback in the native `slim-llm-v1` layout. |
| **[SpQR](docs/spqr.md)** | Calibrated 3-bit weight quantization with two-level affine grids, FP16 sparse outliers, and portable Torch inference. |
| **[TesseraQ](docs/tesseraq.md)** | Block-level reconstruction with progressive adaptive rounding and learned per-group dequantization scales over an asymmetric GPTQ affine grid. Exports standard GPTQ checkpoints for 2, 3, or 4 bits. |
| **[G²PTQ](docs/g2ptq.md)** | GPTQ-family solver with block-refresh first-order gradient compensation and a per-row trust region. Produces ordinary GPTQ checkpoints. |
| **[Iterative-GPTQ](docs/iterative-gptq.md)** | Alternate GPTQ code updates with joint group-scale fitting. Each output row stops independently. Enable with `GPTQConfig(iterative=True)` for W3/W4 G128. |
| **[JointQ](docs/jointq.md)** | Joint scale-and-integer refinement of a GPTQ solution. Keeps the GPTQ checkpoint layout and kernels; opt-in through `GPTQConfig(jointq=...)`. |
| **[MagR](docs/magr.md)** | Calibration-Hessian magnitude preprocessing for GPTQ or RTN. Keeps the existing GPTQ/RTN checkpoint layout and kernels; opt-in through `GPTQConfig(magr=MagRConfig(...))`. |
| **[Astro](docs/astro.md)** | Activation-guided group regularization before GPTQ or RTN. Keeps the existing GPTQ/RTN checkpoint layout and kernels. Enable with `GPTQConfig(astro=AstroConfig(...))`. |
| **[OSAQ](docs/osaq.md)** | Low-curvature outlier self-absorption preprocessing for GPTQ, RTN or AWQ. Keeps the selected checkpoint layout and kernels; opt-in through `GPTQConfig(osaq=...)` or `AWQConfig(osaq=...)`. |
| **[Qronos](docs/qronos.md)** | First-code and damped-tail rounding solver for GPTQ. Keeps the GPTQ checkpoint layout and kernels; opt-in through `GPTQConfig(qronos=...)`. |
| **[DRQ](docs/drq.md)** | Distributionally robust integer-code refinement after GPTQ or AWQ. Keeps the existing checkpoint layout and kernels; opt-in through `GPTQConfig(drq=...)` or `AWQConfig(drq=...)`. |
| **[QEP and LPCD](docs/onecompression-ptq.md)** | Sequential GPTQ refinements for input drift, affine residuals, and alternating Q/K, V/O, and up/down projections across compatible dense, MoE, and hybrid decoders. |
| **[ResComp](docs/rescomp.md)** | GPTQ refinement that corrects for input drift and weight changes during compensation. Keeps the GPTQ checkpoint layout. Enable with `GPTQConfig(rescomp=True)`. |
| **[MDBF](docs/onecompression-ptq.md#mdbf)** | Model-independent affine weight packing with double-binary factors, FP16 envelopes, a per-projection bit budget, native CUDA/HIP kernels for RTX 4090, RTX 5090, and R9700, and Triton CUDA/ROCm fallback inference. |
| **[AWQ](https://github.com/ModelCloud/GPTQModel/wiki/AWQ)** | Activation-aware weight quantization, including dense and MoE workflows. |
| **[MoEQuant](docs/moequant.md)** | Expert-Balanced Self-Sampling (EBSS) and Affinity-Guided Quantization (AGQ) for GPTQ/AWQ MoE calibration. It is not a checkpoint format. [EBSS/AGQ calibration scratch](docs/kernel-scratch-lifecycle.md#ebss-and-agq-calibration-scratch) is bounded. |
| **[FEED](docs/feed.md)** | Router-derived synthetic calibration for MoE GPTQ. Augments under-covered or all routed experts while keeping the GPTQ checkpoint layout and kernels; opt-in through `GPTQConfig(feed=FeedConfig(...))`. |
| **[RTN](https://github.com/ModelCloud/GPTQModel/blob/main/docs/quantization-guide.md#rtn-w4a16-without-calibration)** | Round-to-nearest weight quantization when a calibration-free baseline is useful. [CPU and CUDA group batching](docs/rtn-group-batching.md). |
| **[SINQ](docs/sinq.md)** | Sinkhorn row/column normalization followed by uniform affine weight quantization, with 1D or opt-in 2D tiling. Calibration-free by default; `SINQConfig(awq=True)` enables calibrated A-SINQ with the project's AWQ activation-aware scale search. Native GPTQ-shaped layout plus `sinq_scale`; publishes `gptqmodel_sinq`. Load only with `GPTQModel.load`; plain Transformers random-initializes the linears. 2-bit is experimental. |
| **[TWLA](docs/twla.md)** | Ternary weights with per-group shift and scale, Kronecker tri-modal shaping, and optional 2/4/6/8-bit activation mixed precision. Targets W1.58A16 and W1.58A4. |
| **[Paro](https://github.com/ModelCloud/GPTQModel/wiki/ParoQuant)** | Low-bit weight quantization with learned rotations for accuracy recovery. [Affine fitting and optimization controls](docs/paro-optimization.md). [Fused rotation backward](docs/paro.md#fused-rotation-backward). [Bounded differentiable fallback](docs/kernel-scratch-lifecycle.md#paro-rotation-autograd-fallback-scratch). |
| **[MACaQ](https://github.com/ModelCloud/GPTQModel/blob/main/docs/macaq.md)** | Calibrated MXFP4 weights and activations, with native W4A4 inference and a W4A16 option. |
| **[NVFP4](docs/nvfp4.md)** | NVIDIA FP4 weights (E2M1 codes, E4M3 block-16 scales, per-tensor multiplier) produced by GPTQ with Schur-Replay block-scale selection. [A/B gate](docs/schur-replay-ab.md). |
| **[QQQ](https://github.com/ModelCloud/GPTQModel/wiki/QQQ)** | INT4 weights with dynamic INT8 activation quantization for W4A8 inference. |
| **[GGUF](https://github.com/ModelCloud/GPTQModel/wiki/GGUF)** | Block-quantized checkpoints for GGUF-oriented workflows and native inference. [Host staging during packing](docs/kernel-scratch-lifecycle.md#gguf-host-staging-during-packing). [Bits and subtype resolution](docs/gguf-config-resolution.md). [Single-file llama.cpp packaging](docs/gguf-package.md). [Torch fused dispatch](https://github.com/ModelCloud/GPTQModel/blob/main/docs/gguf-torch-fused-dispatch.md). [CPU zero-copy packed weights](https://github.com/ModelCloud/GPTQModel/blob/main/docs/gguf-kernel-selection.md#cpu-zero-copy-packed-weight). [mmap pages after the aligned copy](https://github.com/ModelCloud/GPTQModel/blob/main/docs/gguf-kernel-selection.md#mmap-pages-after-the-aligned-copy). [Checkpoint load policy](https://github.com/ModelCloud/GPTQModel/blob/main/docs/gguf-load-policy.md). [Q8_1 auxiliary-field range](https://github.com/ModelCloud/GPTQModel/blob/main/docs/gguf-q8-1-auxiliary-field-range.md). [Q4_0/Q8_0 block-scale range](https://github.com/ModelCloud/GPTQModel/blob/main/docs/gguf-simple-block-fp16-scale-range.md). [Simple block FP16 scale underflow](https://github.com/ModelCloud/GPTQModel/blob/main/docs/gguf-simple-block-fp16-scale-underflow.md). |
| **[FP8](https://github.com/ModelCloud/GPTQModel/wiki/FP8-and-NVFP4)** | Load existing scaled E4M3/E5M2 weights. GPT-QModel does not create FP8 checkpoints. Native inference is weight-only W8A16; [W8A8 is an explicit per-token opt-in](docs/fp8-weight-only-dispatch.md). [Packed-weight load and move lifecycle](docs/fp8-packed-weight-lifecycle.md). [Lean decode epilogue](docs/fp8-lean-decode-epilogue.md). [Block-scale decode](docs/fp8-block-scale-decode.md) · [Packed MXFP8 scale range](docs/nvfp4.md#mxfp8-scale-range-in-packed-experts).  NVFP4 decode keeps the [effective-weight range](docs/fp4-effective-weight-range.md) instead of rounding the reconstructed weight to the activation dtype. |
| **[EXL3](https://github.com/ModelCloud/GPTQModel/wiki/EXL3)** | Variable-rate compression with target average bits per weight and mixed-tier allocation. [BF16 activation dispatch, the fused pre-scale, and the folded input-range guard](docs/exl3-wide-activation-dispatch.md). [Output head rate selection](docs/exl3-runtime-weights.md#output-head-rate-selection). |
| **[LeapQuant](docs/leapquant.md)** | Runtime quantization of the linear-attention recurrent state for Gated DeltaNet and Kimi Delta Attention, with per-window quantization and Compensator Tokens. It is not a checkpoint format. |
| **[SealKV](docs/turboquant.md#sealkv)** | Runtime KV-cache compression with independently selectable 2-, 3-, or 4-bit keys and values and CUDA trellis encoding and fused decode. On Qwen4-35B-A3B layers 3 and 7, the MLX per-token and four-token value-scale presets reduced median attention-output error by **23.3%** and **23.2%** versus stock K2V2 in replays through 128K. [Value-scale results](docs/sealkv-k2v2-research.md#value-scale-presets) · [KV-cache sizes](docs/turboquant.md#kv-cache-size-reductions-versus-bf16) |
| **Qwen4 MoE engram compression** | `EngramConfig` provides quantization settings for model-tagged hashed n-gram embedding tables. Pass `engram=EngramConfig(bits=3)` to `GPTQModel.load` to pack the tagged PLE n-gram embedding tables at 2, 3, or 4 bits per coordinate. Import `EngramConfig` from `gptqmodel`. Lookup decodes the requested rows. A 128-coordinate BF16 row takes 34, 50, or 66 bytes respectively including its scale, versus 256 bytes dense, plus a small shared codebook and rotation per table. |
| **[TurboQuant](docs/turboquant.md)** | Runtime quantization of the softmax-attention KV cache with rotated Lloyd-Max codebooks and a one-bit QJL key residual. It is not a checkpoint format. |
| **[CPTC](docs/cptc.md)** | 1–6-bit trellis quantization with direct packing or two-sided YAQA calibration, fused NVIDIA CUDA and AMD RDNA4 kernels, and a native CPU encoder. |
| **[VPTQ](https://github.com/ModelCloud/GPTQModel/wiki/VPTQ)** | Vector-codebook quantization for low-bit model compression. [Runtime kernel selection](docs/vptq.md#inference-and-checkpoint-compatibility). |
| **[AQLM](docs/aqlm.md)** | Calibrated additive vector quantization with shared codebooks at 1, 2, or 3 nominal bits per weight. Packed indices use the published Hugging Face AQLM container layout; inference uses a portable Torch row-tiled decoder. Load native checkpoints with `GPTQModel.load`; official Hugging Face base-layout AQLM checkpoints are also readable by GPT-QModel. |
| **[LLVQ](docs/llvq.md)** | 2-bit Leech lattice shape–gain quantization with shell indexing and a portable Torch decoder. |
| **[Tetra](docs/tetra.md)** | Fixed 2-bit, 24-weight block quantization over the Leech lattice: one 48-bit Golay/trellis word per block with a shared rank table, rotation, two gain levels and a GPTQ-style block pass. |
| **[FITQ](docs/fitq.md)** | Trellis-coded 16x16 tiles at 2, 2.5, 3, 3.5, 4, 5 or 6 bits per weight in a Hadamard-rotated basis ([format](https://github.com/Morrowmake/fitq)); integer-only decode with no lookup table. GPT-QModel's encoder is a tail-biting beam search inside block LDLQ. Native CUDA/RDNA4 kernels with `backend="fitq_cuda"` and a native CPU decoder with `backend="fitq_cpu"`. |
| **[CDQuant](docs/cdquant.md)** | Calibrated affine group-grid quantization at 2, 3, or 4 bits per weight. Optimal weight clipping selects each group's scale and offset, then greedy coordinate descent and randomized block coordinate descent refine the codes against the calibration Hessian. Packed FP16 group parameters and unsigned codes load only through `GPTQModel.load`. |
| **[RPTQ](docs/rptq.md)** | Channel-cluster affine quantization at 2, 3, 4, or 8 bits per weight and optional dynamic or static 3, 4, or 8-bit activation fake-quantization. Calibration activation ranges cluster input channels; each cluster gets FP16 scales and INT16 zero points, with a deterministic input permutation stored in `rptq-cluster-v1`. Load only through `GPTQModel.load`. |
| **[KronQ](docs/kronq.md)** | Calibrated 2- or 4-bit weight quantization with bidirectional incoherence processing on the input and output dimensions, randomized signed Hadamard transforms, and GPTAQ-style drift feedback. Packed codes, FP16 affine grids and folded multipliers load only through `GPTQModel.load`; the portable Torch kernel runs on CPU, CUDA and ROCm. |
| **[OWQ](docs/owq.md)** | Calibrated 3- or 4-bit weight quantization with a high-precision subset of activation-sensitive input columns, GPTQ-style feedback and an `owq-v1` mixed-precision checkpoint layout. Load through `GPTQModel.load`; the portable Torch kernel runs on CPU, CUDA and ROCm. |
| **[MixLLM](docs/mixllm.md)** | Weight-only mixed-precision quantization that ranks output channels globally by calibration salience. Selected rows use 8 bits and the remaining rows use 4 bits in the `mixllm-v1` layout. |
| **[QUIK](docs/quik.md)** | Calibrated 4- or 8-bit weight quantization with a full-precision subset of activation-sensitive input columns, GPTQ-style feedback, optional 4-bit per-token activations and a `quik-v1` mixed-precision checkpoint layout. Load through `GPTQModel.load`; the portable Torch kernel runs on CPU, CUDA and ROCm. |
| **[ReCast](docs/recast.md)** | Block-level weight shaping with fixed-grid rounding and prefix rescaling. Signed and asymmetric modes support 2, 3, or 4 bits per weight. Ternary mode requires `bits=2` and `sym=True`. Load packed `recast-uniform-v1` checkpoints through `GPTQModel.load`. |
| **[AAAC](docs/aaac.md)** | Calibrated 4-bit weight-only quantization. Each group selects the better of two learned codebooks using activation-weighted reconstruction error. |
| **[AffineQuant](docs/affinequant.md)** | Block-wise calibration learns an invertible affine transform for each projection. The `affinequant-v1` format stores 2, 3, 4, or 8-bit weight codes and an FP16 matrix or diagonal inverse transform. Load through `GPTQModel.load` on CPU, CUDA and ROCm. |
| **[FlatQuant](docs/flatquant.md)** | Block-wise calibration learns a Kronecker-factored input transform with channel scaling and learnable weight and activation clipping. The `flatquant-v1` format stores 2, 3, 4, or 8-bit weight codes, FP16 factors, and optional per-token activation quantization. Load through `GPTQModel.load` on CPU, CUDA and ROCm. |
| **[DuQuant](docs/duquant.md)** | Calibrated smoothing, block rotations and zigzag permutation distribute activation outliers before 4-bit weight and activation quantization. The `duquant-v1` format stores nibble-packed codes, FP16 metadata and FP16 rotations. Load through `GPTQModel.load` on CPU, CUDA and ROCm. |
| **[GPTVQ](docs/gptvq.md)** | Hessian-weighted vector quantization with one 4-bit index per pair of weights. Each 8×256 group shares a 16-entry codebook. Load packed `gptvq-d2-v1` checkpoints through `GPTQModel.load` on CPU, CUDA and ROCm. |
| **[BitsAndBytes](https://github.com/ModelCloud/GPTQModel/wiki/BitsAndBytes)** | NF4/FP4 and INT8 quantization options; [4-bit decode and FP16 product-range guard](docs/bitsandbytes-4bit-decode.md). |
| **[NF12](https://github.com/ModelCloud/GPTQModel/wiki/NF12)** | Lossless BF16 weight compression, distinct from lossy low-bit quantization. |
| **[NF28 / NF57](gptqmodel_ext/nfx/README.md)** | Bit-exact FP32 and FP64 weight compression with native CPU, CUDA and ROCm projection kernels. |

SealKV bounds CUDA trellis backtrace and grouped rotation staging with persistent encoder programs, strided grouped rotation and one dense materialization destination. Arena growth resizes one field at a time, beam reorder and batch repeat write packed fields directly, and large unpaired prefills stage one FP32 rotated operand at a time; see [SealKV encode scratch](docs/kernel-scratch-lifecycle.md#sealkv-encode-scratch), [SealKV arena growth and batch transforms](docs/kernel-scratch-lifecycle.md#sealkv-arena-growth-and-batch-transforms), and [SealKV cache](docs/turboquant.md#sealkv).

GPTQ's quantization block pass writes quantized columns back into the working FP32 weight and uses bounded block and permutation scratch; its fallback and embedding passes reuse one working FP32 plane, including a caller-supplied fallback copy, with bounded diagnostic, permutation and column-error chunks; its Hessian solve reuses a column-major factor buffer for the native inverse, runs the Torch upper factorization in place, and normalizes a single on-device partial without a second matrix; see [GPTQ quantization block scratch](docs/kernel-scratch-lifecycle.md#gptq-quantization-block-scratch), [GPTQ fallback and embedding quantization scratch](docs/kernel-scratch-lifecycle.md#gptq-fallback-and-embedding-quantization-scratch), [GPTQ Hessian solve and finalization scratch](docs/kernel-scratch-lifecycle.md#gptq-hessian-solve-and-finalization-scratch), and [residual GPTQ fallback and Iterative-GPTQ row scratch](docs/kernel-scratch-lifecycle.md#residual-gptq-fallback-and-iterative-gptq-row-scratch).

Iterative-GPTQ converts its warm-start replay once to INT8 codes, drops the FP32 replay and CPU-resident Hessian before row batches, projects CUDA group scales in 1024-column windows, bounds eager scale-fit, weight-Gram and row-loss planes to row windows, compacts the NFX escape table to its live rows before returning packed scratch, and re-encodes rows in bounded chunks while releasing the inverse factor before final scoring; see [Iterative-GPTQ refinement scratch](docs/kernel-scratch-lifecycle.md#iterative-gptq-refinement-scratch), [residual GPTQ fallback and Iterative-GPTQ row scratch](docs/kernel-scratch-lifecycle.md#residual-gptq-fallback-and-iterative-gptq-row-scratch), [Iterative-GPTQ NFX escape-table retention](docs/kernel-scratch-lifecycle.md#iterative-gptq-nfx-escape-table-retention), and [Iterative-GPTQ](docs/iterative-gptq.md#bounded-refinement-scratch).

TWLA column feedback stays native for every CUDA/ROCm block width by consuming wide blocks in 1024-column chunks, skips the final block that has no trailing columns, and bounds the Torch fallback's rank-one updates to an 8 MiB row budget; see [TWLA column-feedback scratch](docs/kernel-scratch-lifecycle.md#twla-column-feedback-scratch). TWLA quantization also reuses its mutable weight clone for reconstruction, bounds E2M Stage I to three full planes, tiles INT64 trit packing under 8 MiB, and converts and pads activation quantization into one FP32 buffer; see [TWLA quantization scratch](docs/kernel-scratch-lifecycle.md#twla-quantization-scratch). The ILA-AMP validation search scores on the model's existing device instead of staging a CPU-resident model on CUDA; see [TWLA ILA-AMP validation search scratch](docs/kernel-scratch-lifecycle.md#twla-ila-amp-validation-search-scratch). TWLA inference chunks fused KOTMS rotation and activation-quantization rows, tiles portable per-channel weights, accumulates grouped portable outputs in place, and bounds the standalone FP16-rotation narrowing plane; see [TWLA inference scratch](docs/kernel-scratch-lifecycle.md#twla-inference-scratch).

RTN streams independent output rows through one bounded FP32 tile on CPU and CUDA instead of holding a full FP32 clone and quantized plane; see [RTN row-streamed quantization scratch](docs/kernel-scratch-lifecycle.md#rtn-row-streamed-quantization-scratch).

CDQuant and ReCast quantization reuse bounded candidate, work-matrix and output buffers instead of full per-candidate and concatenation planes; CDQuant also row-chunks its packed-code codec, keeps one residual plane per candidate group without stored codes, batches equal-width group scoring, and shares one damped Hessian per solve, while its processor replay path skips replaced-weight clones, bounds penalty/prefix decoded planes with checkpointing, and builds the EoRA diff in one FP32 plane. ReCast row-chunks its codec pack, unpack, encode and decode, canonicalizes signed mirrors in row chunks, bounds finiteness scans and grid-penalty autograd to row chunks, and reduces forward decode tiles; see [CDQuant codec and candidate scratch](docs/kernel-scratch-lifecycle.md#cdquant-codec-and-candidate-scratch), [CDQuant and ReCast quantization scratch](docs/kernel-scratch-lifecycle.md#cdquant-and-recast-quantization-scratch), [ReCast and CDQuant processor replay scratch](docs/kernel-scratch-lifecycle.md#recast-and-cdquant-processor-replay-scratch) and [ReCast codec, penalty and forward scratch](docs/kernel-scratch-lifecycle.md#recast-codec-penalty-and-forward-scratch).

SqueezeLLM solver and Fisher calibration stream weight, Fisher, code and residual work through bounded row chunks and release single-call calibration captures during backward; see [SqueezeLLM solver and Fisher calibration scratch](docs/kernel-scratch-lifecycle.md#squeezellm-solver-and-fisher-calibration-scratch). OWQ, QQQ and SqueezeLLM processors stage the EoRA FP32 weight diff in bounded row chunks, and SqueezeLLM stages its replay cast/transpose in one buffer and validates Fisher diagonals without full-size masks; see [OWQ, QQQ and SqueezeLLM processor EoRA staging](docs/kernel-scratch-lifecycle.md#owq-qqq-and-squeezellm-processor-eora-staging).

QQQ quantization reuses its working FP32 plane for the quantized output and SINQ bounds its Sinkhorn std, codebook and A-SINQ candidate scratch without changing outputs; see [QQQ and SINQ quantization scratch](docs/kernel-scratch-lifecycle.md#qqq-and-sinq-quantization-scratch). SINQ NF4/NF3 packing streams bounded uint8 code blocks straight into packed words instead of widening full source and code planes; see [SINQ codebook packing scratch](docs/kernel-scratch-lifecycle.md#sinq-codebook-packing-scratch).

AQLM reuses captured FP64 Hessian partials, tiles owned Hessian symmetrization, bounds activation widening, finiteness checks, solver FP64 and greedy-search planes, and writes bounded decode tiles into one output; inference decode keeps the stored codebook dtype on accelerators, releases each selected plane, reuses the first gathered codebook plane as its accumulator and writes large forward outputs directly into one preallocated plane; see [AQLM quantization scratch](docs/kernel-scratch-lifecycle.md#aqlm-quantization-scratch), [AQLM and GPTVQ inference scratch](docs/kernel-scratch-lifecycle.md#aqlm-and-gptvq-inference-scratch) and [AQLM processor and inference scratch](docs/kernel-scratch-lifecycle.md#aqlm-processor-and-inference-scratch).

AAAC calibration, scale encoding, solver and linear forward stream through bounded row chunks and output-row tiles, pack final codes straight into uint8 nibbles, and write the activation-dtype output directly; the processor allocates its temporary replay on the layer device and builds EoRA residual and CPU replay copies only on demand; see [AAAC solver, capture and linear scratch](docs/kernel-scratch-lifecycle.md#aaac-solver-capture-and-linear-scratch) and [AAAC processor replay and normalized solver scratch](docs/kernel-scratch-lifecycle.md#aaac-processor-replay-and-normalized-solver-scratch).

RPTQ packs and unpacks codes, decodes linear weight tiles, fake-quantizes owned activation planes, stages the EoRA FP32 weight diff and replay buffers in bounded row chunks, releases its permuted Hessian before the GPTQ loop, and stages solver permutation, decode and FP64 scoring in bounded row chunks; see [RPTQ scratch lifecycle](docs/kernel-scratch-lifecycle.md#rptq-scratch-lifecycle) and [residual processor, decode and solver scratch](docs/kernel-scratch-lifecycle.md#rptq-processor-decode-and-solver-residual-scratch).

TesseraQ quantization broadcasts per-group scale and zero metadata over bounded group chunks, recomputes backward chunks from saved tensor references, uses CPU order statistics for hardening, and backpropagates processor training one sampled batch at a time; its processor also adopts the fresh soft and finalized FP32 replay planes, converts captured tensors once, and squares residuals in place, while G2PTQ processor replay tiles its FP32 statistics, reuses owned frozen parameter storage and avoids cloning ordinary captured tensors; see [TesseraQ quantization scratch](docs/kernel-scratch-lifecycle.md#tesseraq-quantization-scratch) and [TesseraQ and G2PTQ processor replay scratch](docs/kernel-scratch-lifecycle.md#tesseraq-and-g2ptq-processor-replay-scratch).

GPTVQ quantization reuses an owned Hessian, stores 4-bit indices as `uint8`, chunks selection, packing, decode and FP64 loss scratch; its processor builds `w - wq` in one owned FP32 plane and stages the device replay weight for EoRA before moving it to CPU; `GPTVQLinear` forward chunks large low-precision prefill activations to 8 MiB, adds bias in place, writes tile results directly into one activation-dtype buffer and shares the bounded chunked decode path; see [GPTVQ quantization scratch](docs/kernel-scratch-lifecycle.md#gptvq-quantization-scratch), [AQLM and GPTVQ inference scratch](docs/kernel-scratch-lifecycle.md#aqlm-and-gptvq-inference-scratch) and [GPTVQ processor and prefill scratch](docs/kernel-scratch-lifecycle.md#gptvq-processor-and-prefill-scratch).

FITQ and NVFP4 processors build the EoRA weight difference in bounded row chunks and share the device replay storage until EoRA or finalization moves it to CPU; the NVFP4 processor casts replay chunks directly into the module weight storage (transposing `Conv1D` chunks in place) and releases the solver's FP32 plane before moving the packed payload to host. At 2048 x 2048 FP16 the processor peaks drop from 48.0 to 16.0 MiB (FITQ) and 56.0 to 20.0 MiB (NVFP4); see [FITQ processor scratch](docs/kernel-scratch-lifecycle.md#fitq-processor-replay-and-eora-diff-scratch) and [NVFP4 processor scratch](docs/kernel-scratch-lifecycle.md#nvfp4-processor-replay-and-eora-diff-scratch).

SliM-LLM reuses one FP32 solver plane for the replay weight, keeps one mutable SBA candidate, streams `uint8` group packing, bounds SQC tau candidates and finiteness masks by rows, stages replay casts and the EoRA weight difference in bounded chunks without a second CPU replay copy, computes loss in place, and chunks bit packing; `SlimLLMLinear` keeps the small decode path and chunks large prefill activations and weight tiles while writing the activation dtype directly; see [SliM-LLM solver and inference scratch](docs/kernel-scratch-lifecycle.md#slim-llm-solver-and-inference-scratch), [SliM-LLM processor, replay and codec scratch](docs/kernel-scratch-lifecycle.md#slim-llm-processor-replay-and-codec-scratch) and [SliM-LLM memory and scratch](docs/slim-llm.md#memory-and-scratch).

QUIK codec, A16/A4 forward and solver scratch bound code packing, FP64 decoding, activation quantization, input casts and FP64 loss to row chunks, releasing the original and permuted Hessians, Cholesky factor and working weight before payload scoring; the solver now clones at the storage dtype, reuses the source plane as the decoded replay weight after scoring, releases the working-plane views, rounds `quantize_codes` in one FP64 copy, chunks full-layer `unpack_codes`, and decodes `dequantize_weight` directly into the requested dtype; the processor builds the EoRA difference in one FP32 plane and reuses the live replay weight instead of copying it to host; see [QUIK codec, forward and quantization scratch](docs/kernel-scratch-lifecycle.md#quik-codec-forward-and-quantization-scratch), [QUIK replay-plane reuse, full-layer unpack and in-place rounding scratch](docs/kernel-scratch-lifecycle.md#quik-replay-plane-reuse-full-layer-unpack-and-in-place-rounding-scratch), and [QUIK processor replay and EoRA diff scratch](docs/kernel-scratch-lifecycle.md#quik-processor-replay-and-eora-diff-scratch).

MixLLM quantizer, low-bit delta and salience scoring process bounded FP64 row chunks and fill packed, replay and score outputs directly; the processor builds its FP32 EoRA difference in row chunks, the codec packs and decodes nibbles without full widened or temporary planes, and `MixLLMLinear` decodes FP32 tiles for small decode batches and bounded activation chunks for prefill while writing the activation-dtype output directly; see [MixLLM quantization and inference scratch](docs/kernel-scratch-lifecycle.md#mixllm-quantization-and-inference-scratch), [MixLLM processor, codec and residual scratch](docs/kernel-scratch-lifecycle.md#mixllm-processor-codec-and-residual-scratch) and [MixLLM memory and scratch](docs/mixllm.md#memory-and-scratch).

Vendored Mamba and causal-conv1d reference kernels bound selective-scan history, sequence windows, chunk-scan output staging and FP32 RMSNorm scratch in time chunks; see [hf_kernels scratch](docs/kernel-scratch-lifecycle.md#vendored-mamba-and-causal-conv1d-reference-scratch) and [kernel contracts](docs/hf-kernels.md).

GPTAQ and FOEM reuse bounded block scratch, bound trailing propagation to one reusable product buffer, and keep FOEM's raw-weight plane in the module dtype; ResComp keeps its pre-quantization snapshot in the module dtype for FP16/BF16 modules and promotes it exactly at the per-column use site; see [GPTAQ and FOEM quantization block scratch](docs/kernel-scratch-lifecycle.md#gptaq-and-foem-quantization-block-scratch) and [ResComp original-weight snapshot](docs/kernel-scratch-lifecycle.md#rescomp-original-weight-snapshot).

The native-capture handoff from `NativeProcessor` to `GPTQProcessor` clones only the cache containers and aliases the read-only tensor storage, so GPTAQ/FOEM replay no longer duplicates every captured activation, mask and position tensor; see [looper native-capture handoff scratch](docs/kernel-scratch-lifecycle.md#looper-native-capture-handoff-scratch).

ADMM-Q quantization bounds its solve by filling the FP64 Hessian in row chunks, reusing iteration buffers and double-buffering the discrete iterate, scoring PairSwap in bounded chunks, and building its initial PairSwap residual in row chunks; see [ADMM-Q solve scratch](docs/kernel-scratch-lifecycle.md#admm-q-solve-scratch).

SignRound captures only a per-column input-energy vector and a CPU-resident calibration reservoir, then decodes and backpropagates output rows in bounded chunks without a full FP32 weight copy; see [SignRound calibration and solver scratch](docs/kernel-scratch-lifecycle.md#signround-calibration-and-solver-scratch).

G²PTQ quantization keeps the captured grouped Hessian and its inverse-Cholesky factor in one owned plane and bounds trust-region, permutation and block-compensation scratch; see [G²PTQ quantization scratch](docs/kernel-scratch-lifecycle.md#g2ptq-quantization-scratch).

QEP and LPCD reuse the first per-device residual product, stream output-row Cholesky solves into an owned weight clone, and chunk finiteness checks; alternating LPCD releases optimizer state before candidate projection, streams code planes in row chunks, and bounds masked-loss and softmax scratch; QESC streams token-row calibration, teacher Top-K and projection verification while frozen teacher capture skips masked input copies; see [QEP, LPCD and QESC quantization scratch](docs/kernel-scratch-lifecycle.md#qep-lpcd-and-qesc-quantization-scratch) and [Alternating LPCD scratch](docs/kernel-scratch-lifecycle.md#alternating-lpcd-scratch).

TSGO checks finiteness and integrality in bounded row chunks, reuses two group planes across the beta ladder, releases the damped Hessian before inversion, skips its discarded reconstruction plane, rebuilds the refinement reconstruction after residual-only sweeps, and bounds objective and loss scratch; see [TSGO quantization scratch](docs/kernel-scratch-lifecycle.md#tsgo-quantization-scratch).

RCO reconstruction scoring accumulates FP64 error and reference energies in bounded row and Hessian-column chunks, shares the reference denominator across options, and reuses the stored reference candidate as the interpolation original weight; see [RCO reconstruction scoring and interpolation scratch](docs/kernel-scratch-lifecycle.md#rco-reconstruction-scoring-and-interpolation-scratch).

QuantEase row-chunks its coordinate sweep and objective, reusing the output plane as the working weight and reordering owned columns in place; see [QuantEase solver and objective scratch](docs/kernel-scratch-lifecycle.md#quantease-solver-and-objective-scratch).

OmniQuant tiles fake-quant working planes into 4M-element row tiles with checkpointed backward recomputation, reuses cloned block storage, folds LET channel scales out of place without a cloned full weight plane, and bounds processor peak capture and result construction with chunked reductions, early trainer release and single-copy conversions; see [OmniQuant block-training scratch](docs/kernel-scratch-lifecycle.md#omniquant-quantization-and-block-training-scratch), [OmniQuant LET fold scratch](docs/kernel-scratch-lifecycle.md#omniquant-let-fold-scratch), and [OmniQuant processor capture and result scratch](docs/kernel-scratch-lifecycle.md#omniquant-processor-capture-and-result-scratch).

OSTQuant tiles fake-quant weights and outer embedding/head transforms at 4M elements, tiles each projection transform by rows or head-aligned columns and writes fusion tiles straight into their parameters, fills one preallocated storage plane tile by tile in largest-projection-first order for training, adds the straight-through residual in bounded row chunks, parks pre-fusion verification logits on the host, releases WMI eigensolve inputs as soon as they are consumed, uses guarded Cholesky Stiefel retraction with a Householder fallback, releases full teacher logits before the student forward, and reuses optimizer planes; see [OSTQuant training and fusion scratch](docs/kernel-scratch-lifecycle.md#ostquant-training-and-fusion-scratch), [residual trainer projection and straight-through scratch](docs/kernel-scratch-lifecycle.md#residual-trainer-projection-and-straight-through-scratch), and [OSTQuant memory and scratch](docs/ostquant.md#memory-and-scratch).

Qronos validates its inputs in bounded tiles and reuses output-sized buffers for the first-column tail products, keeping results bitwise identical while removing full weight clones, Hessian casts, lower-triangle copies and boolean masks; its standalone solve also tiles the no-cross-term tail into its working plane and returns that plane instead of allocating a second output; see [Qronos first-column scratch](docs/kernel-scratch-lifecycle.md#qronos-first-column-scratch), [Qronos solve tail tiles and output-plane reuse](docs/kernel-scratch-lifecycle.md#qronos-solve-tail-tiles-and-output-plane-reuse) and [Qronos memory and scratch](docs/qronos.md#memory-and-scratch).

OWQ unpacks packed codes in bounded int32 group chunks, reconstructs and decodes rows in bounded tiles, and tiles quantization grid fits, permutation gathers and final weight reconstruction; see [OWQ codec, forward and quantization scratch](docs/kernel-scratch-lifecycle.md#owq-codec-forward-and-quantization-scratch).

OWQ, GPTVQ, SqueezeLLM, and RPTQ reuse validated metadata across forward tiles. See [Tiled Torch linear decoders](docs/kernel-validation-and-cache-lifecycle.md#tiled-torch-linear-decoders).

VQRound tiles elementwise residual initialization, sigmoid inversion, code assembly, decoding and finiteness checks at a 1M-element work budget, reuses owned residual and base planes for rounding and codes, and releases weight and product planes before returning; see [VQRound solver scratch](docs/kernel-scratch-lifecycle.md#vqround-solver-scratch) and [VQRound memory and scratch](docs/vqround.md#memory-and-scratch).
DRQ refinement keeps scales, zero points, code bounds and offsets at group shape, gathers them only inside 8 MiB row chunks, stores codes in `int8`, factorizes covariance in place, rebuilds `a_mat` per round without retaining a Hessian plane, computes `e_a` in 8 MiB row blocks, and updates one candidate basis incrementally across prefixes in 8 MiB row chunks; see [DRQ refinement scratch](docs/kernel-scratch-lifecycle.md#drq-refinement-scratch) and [DRQ memory and scratch](docs/drq.md#memory-and-scratch).
JointQ bounds its elementwise code recovery, dequantization, storage finalization, relative-error scoring and final dtype cast in 512-row tiles, and releases its warm-start reconstruction and group temporaries as soon as they are consumed; see [JointQ solver scratch](docs/kernel-scratch-lifecycle.md#jointq-solver-scratch) and [JointQ memory and scratch](docs/jointq.md#memory-and-scratch).
EXL3 held-out scoring bounds its FP64 Hessian and weight-difference scratch to 64 MiB tiles on large layers instead of materializing full FP64 copies, without changing `BestOf` selection; see [EXL3 held-out scoring scratch](docs/kernel-scratch-lifecycle.md#exl3-held-out-scoring-scratch) and [EXL3 solver settings](docs/exl3-solver-settings.md).

Quantization helpers bound NVFP4 block search and QDQ, SmoothMSE shrink search, held-out producer measurement, and FEED pair casts in row or block chunks, and reuse the `quantize_prepared` work plane in place; see [quantization helper scratch](docs/kernel-scratch-lifecycle.md#quantization-helper-scratch). NVFP4 search chunks also keep candidate E2M1 assignments as [one-byte E4M3 planes with in-place owned FP32 error planes](docs/kernel-scratch-lifecycle.md#nvfp4-helper-candidate-plane-scratch). Weight smoothers and FP8 token QDQ evaluate [bounded row or column chunks](docs/kernel-scratch-lifecycle.md#quantization-helper-smooth-and-fp8-scratch) so wide blocks do not materialize full FP32 planes.

The GPTQ/QQQ MSE shrink grid resolves an unset workspace budget to 32 MiB on GPU (16 MiB on CPU, unchanged) and folds its per-row normalizer over bounded candidate chunks, cutting a `8192 x 128` group fit from 269.26 MiB to 36.42 MiB and from 8.37 ms to 3.63 ms on an RTX 4090; see [Quantizer shrink-grid workspace](docs/kernel-scratch-lifecycle.md#quantizer-shrink-grid-workspace) and [quantization scale storage](docs/quantization-scale-storage.md#shrink-grid-candidate-workspace).

FEED pair differences and norms run in 2M-element row tiles, and producer calibration's `BoundaryMaximum` computes its amax from scalar `amax`/`amin` reductions without a full-plane `abs` copy; see [calibration capture and producer amax scratch](docs/kernel-scratch-lifecycle.md#calibration-capture-and-producer-amax-scratch).

MagR solver work planes, finiteness masks and proximal projections are bounded by row chunks (8 MiB work plane, 4 MiB finite mask, 8 MiB projection input) while preserving per-row math and the full normalized Hessian; see [MagR solver scratch](docs/kernel-scratch-lifecycle.md#magr-solver-scratch) and [MagR memory and scratch](docs/magr.md#memory-and-scratch).

OSAQ symmetrizes its Hessian in bounded lower-triangle blocks, tiles finiteness checks, reuses one row-chunk plane for the softmax and correction, and lets GPTQ and AWQ hand over disposable working buffers instead of allocating duplicate full planes; see [OSAQ spectral and row scratch](docs/kernel-scratch-lifecycle.md#osaq-spectral-and-row-scratch) and [OSAQ memory and scratch](docs/osaq.md#memory-and-scratch).

Residual quantizer encode and solver planes in MDBF, MACaQ and A-SINQ are bounded by row tiles, Gram eigensolves and chunked sign packing; see [residual quantizer encode and solver scratch](docs/kernel-scratch-lifecycle.md#residual-quantizer-encode-and-solver-scratch), [MACaQ quantization-time scratch](docs/macaq.md#quantization-time-scratch), [A-SINQ search scratch](docs/sinq.md#a-sinq-search-scratch) and [MDBF encoder scratch](docs/onecompression-ptq.md#encoder-scratch). MACaQ's D1 pre-scale, Hessian rotation, scale planes, packed/dequantized outputs and processor replay/diff staging are bounded by column and row tiles; see [MACaQ quantizer and processor staging scratch](docs/kernel-scratch-lifecycle.md#macaq-quantizer-and-processor-staging-scratch).

Quantized kernels keep only packed weights resident; per-call QQQ and EXL3 kernel scratch, bounded EXL3 prefill row tiles and reconstruct scratch release, bounded FP8 W8A8 activation quantization scratch, bounded FP8 decode and wide-fallback scratch ([FP8 decode, wide-fallback and lean-prescale scratch](docs/kernel-scratch-lifecycle.md#fp8-decode-wide-fallback-and-lean-prescale-scratch)), bounded FP4/NVFP4 activation and wide-fallback scratch, bounded NVFP4/MXFP8 reference-decoder row tiles, one quantization stream and one tile-scratch pair per device, per-device plan lifetimes and the single GGUF CUDA weight copy are documented in [kernel scratch lifecycle](docs/kernel-scratch-lifecycle.md). For GPTQ, replace the retired Triton backend with [`BACKEND.GPTQ_TORCH`](docs/triton-dispatch.md#gptq-backend-migration) or use AUTO. AWQ quantization clamps in place and its Triton GEMM writes the requested output dtype directly; see [AWQ quantization scale folding and Triton GEMM scratch](docs/kernel-scratch-lifecycle.md#awq-quantization-scale-folding-and-triton-gemm-scratch). AWQ Triton's dense fallback bounds wide-prefill decoded weight panels and FP32/FP64 product planes with output-column panels and row chunks; see [AWQ Triton dense fallback scratch](docs/kernel-scratch-lifecycle.md#awq-triton-dense-fallback-scratch). AWQ packing, affine rounding and ExLlama repacking bound their code planes by tiling and per-lane INT32 packing; see [AWQ packing, affine rounding and repack scratch](docs/kernel-scratch-lifecycle.md#awq-packing-affine-rounding-and-repack-scratch). The standalone packers and ExLlama repack helpers additionally cap full-plane scratch with direct 2/4-bit lane packing, 4 MiB ExLlama row tiles and a 16 MiB generic repack budget; see [AWQ bounded pack and repack scratch](docs/kernel-scratch-lifecycle.md#awq-bounded-pack-and-repack-scratch). Standalone AWQ quantization stores its full code plane as `uint8` instead of the source float dtype while preserving bitwise-identical packed checkpoints; see [AWQ quantization uint8 code plane](docs/kernel-scratch-lifecycle.md#awq-quantization-uint8-code-plane). AWQ scale search bounds replay scoring, weight statistics and CUDA activation statistics with fixed-size tiles; see [AWQ search replay and statistics scratch](docs/kernel-scratch-lifecycle.md#awq-search-replay-and-statistics-scratch). Symmetric candidate staging and bound precheck also tile their magnitude and quotient planes at 4M elements; see [AWQ symmetric search staging and bound precheck scratch](docs/kernel-scratch-lifecycle.md#awq-symmetric-search-staging-and-bound-precheck-scratch). Portable AWQ GEMV tiles decoded rows and GEMV_FAST bounds its decode and Ada/CPU forward scratch; see [portable AWQ GEMV decode scratch](docs/kernel-scratch-lifecycle.md#portable-awq-gemv-and-gemv_fast-decode-scratch). GEMV_FAST decode also tiles its packed-word nibble and code planes; see [GEMV_FAST decode intermediate-plane tiling](docs/kernel-scratch-lifecycle.md#gemv_fast-decode-intermediate-plane-tiling). AWQ Torch bounds wide-layer forward scratch with output-column tiles; see [AWQ Torch output-column tiles](docs/kernel-scratch-lifecycle.md#awq-torch-output-column-tiles). AWQ Triton GEMV reads packed buffers and allocates only its output, and activation folding divides the activation output in place instead of holding a second full plane; see [AWQ Triton GEMV and scaled activation scratch](docs/kernel-scratch-lifecycle.md#awq-triton-gemv-and-scaled-activation-scratch). Legacy native AWQ GEMM tiles forward output columns on Ada, bounds long-prefill full-weight products with row chunks on Ada and Blackwell, fuses the bias add with the output rounding, releases its reconstructed weight before the output cast, and bounds the wide-scale output-column panels and backward weight tiles; see [legacy AWQ GEMM dequantize-then-GEMM scratch](docs/kernel-scratch-lifecycle.md#legacy-awq-gemm-dequantize-then-gemm-scratch). MACaQ Torch fallback weight decode and activation quantization run in bounded row tiles, the Triton W4A4 path avoids full-activation copies and fuses pre-scale-only packing, and BF16 W4A16 prefill decodes bounded output-column weight tiles; see [MACaQ Torch fallback scratch](docs/kernel-scratch-lifecycle.md#macaq-torch-fallback-scratch), [MACaQ Triton activation scratch](docs/kernel-scratch-lifecycle.md#macaq-triton-activation-scratch), and [MACaQ W4A16 prefill and fallback scratch](docs/kernel-scratch-lifecycle.md#macaq-w4a16-prefill-and-fallback-scratch). KronQ forward reuses owned FP32 activation and output buffers and broadcasts single-group affine grids; see [KronQ forward scratch](docs/kernel-scratch-lifecycle.md#kronq-forward-scratch). The KronQ quantization solver bounds grid fitting, BiIP normalization, block feedback and verification scratch in row and column chunks; see [KronQ solver and gradient scratch](docs/kernel-scratch-lifecycle.md#kronq-quantization-solver-and-gradient-scratch). The KronQ processor bounds its calibration difference, shares replay storage until finalize, copies packed payloads directly and expands grouped affine grids one at a time; see [KronQ processor, replay and codec scratch](docs/kernel-scratch-lifecycle.md#kronq-processor-replay-and-codec-scratch). Marlin and AWQ-Marlin preparation fold zero-point permutation into bounded row chunks and release staging between steps; see [Marlin preparation scratch](docs/kernel-scratch-lifecycle.md#marlin-and-awq-marlin-preparation-scratch). Activation-order Marlin permutes only each GEMM launch's rows (at most 2048, or 1024 when `N > 4096`) into a bounded `a_tmp` reused on the stream, cutting large-batch permutation scratch from `M * K` to `min(M, cap) * K`, and sizes its reduction buffer from the largest instantiated thread tile dividing `N`; see [Marlin activation-order permutation scratch](docs/kernel-scratch-lifecycle.md#marlin-activation-order-permutation-scratch) and [Marlin launch scratch capacity by output width](docs/kernel-scratch-lifecycle.md#marlin-launch-scratch-capacity-by-output-width). Marlin and AWQ-Marlin scale-fallback forwards keep the Ada `M <= 64` 32 MiB tile and extend bounded 48 MiB GPTQ tiles to Ada `M` 65..128 / Blackwell `M` 1..128 and a 64 MiB AWQ Blackwell tile for `M` 1..32 when the full FP32 weight is at least 128 MiB, with GPTQ Marlin CUDA tiles reading parent strides directly and unpack fallbacks row-chunked; see [Marlin forward fallback scratch](docs/kernel-scratch-lifecycle.md#marlin-and-awq-marlin-forward-fallback-scratch). BitBLAS GPTQ/AWQ repack and forward staging allocate only bounded transient scratch; see [BitBLAS repack and forward staging](docs/kernel-scratch-lifecycle.md#bitblas-repack-and-forward-staging). BitBLAS AWQ packing tiles its FP32 code plane and the GPTQ/AWQ weight-transform fallbacks decode bounded rows and materialize transposed scales in one copy; see [BitBLAS affine pack and weight-transform fallback scratch](docs/kernel-scratch-lifecycle.md#bitblas-affine-pack-and-weight-transform-fallback-scratch). AWQ weight-transform fallbacks stream bounded tiles through pinned host planes instead of materializing a full GPU code plane; see [BitBLAS AWQ weight-transform host streaming](docs/kernel-scratch-lifecycle.md#bitblas-awq-weight-transform-host-streaming). BitBLAS conversion releases each source layer before the next replacement and the FP8 lean prescale kernel avoids wide-row register spills; see [BitBLAS conversion module lifetime and FP8 lean-prescale launch scratch](docs/kernel-scratch-lifecycle.md#bitblas-conversion-module-lifetime-and-fp8-lean-prescale-launch-scratch). Humming conversion releases checkpoint sources before padding and repacking, AWQ conversion unpacks and repacks 256-row K tiles instead of full weight planes, and Humming non-viewable ND activations are made contiguous in the compute dtype before flattening so they no longer stage a second full input-dtype plane; see [Humming conversion and wider-activation staging](docs/kernel-scratch-lifecycle.md#humming-conversion-and-wider-activation-staging), [Humming AWQ tiled conversion scratch](docs/kernel-scratch-lifecycle.md#humming-awq-tiled-conversion-scratch), and [Humming non-viewable activation staging](docs/kernel-scratch-lifecycle.md#humming-non-viewable-activation-staging). AWQ split-K partial buffers are bounded per row chunk, documented in [AWQ split-K kernel boundaries](docs/awq-kernel-splitk.md#3-bounded-split-k-partial-buffers). CPU layer packing quantizes and packs each bounded input block in one shift/reduce pass; see [CPU block packing](docs/cpu-block-packing.md). AUTO packer selection resolves the explicit packing target before consulting GPU availability, so an explicit CPU target stays on the CPU block packer; see [packing implementation selection](docs/hf_packing_api.md#packing-implementation-selection). Compiled CPU int4pack and AVX512-BF16 GPTQ dense fallbacks decode the live runtime layout for grad-requiring calls and keep working on FP16; see [compiled CPU int4pack gradient fallback](docs/cpu-int4pack-compiled-grad.md). Portable CPU int4pack biased epilogues, casting temporaries and dense runtime decodes are bounded, and the untransformed checkpoint GPTQ decode and AVX512 unpack run in bounded input-row tiles; see [portable CPU int4pack forward and decode scratch](docs/kernel-scratch-lifecycle.md#portable-cpu-int4pack-forward-and-decode-scratch) and [bounded checkpoint decode and tiled AVX512 unpack](docs/kernel-scratch-lifecycle.md#bounded-checkpoint-decode-and-tiled-avx512-unpack). The remaining CPU int4pack packing, checkpoint rebuild and planar column-unpack planes are tiled too; see [CPU int4pack residual packing and column unpack scratch](docs/kernel-scratch-lifecycle.md#cpu-int4pack-residual-packing-and-column-unpack-scratch). AVX512-BF16 INT4 group-scaled recovery bounds its FP64 activation rows and reuses one decoded column tile; see [AVX512-BF16 INT4 recovery scratch](docs/kernel-scratch-lifecycle.md#avx512-bf16-int4-recovery-scratch). [Inkling eager attention scratch](docs/kernel-scratch-lifecycle.md#inkling-eager-attention) is released at its last use. Portable QQQ activation quantization reuses one bounded FP32 work plane instead of full-size intermediates, and both the native and portable paths read higher-rank strided activations without an input copy; see [QQQ activation quantization scratch](docs/kernel-scratch-lifecycle.md#qqq-activation-quantization-scratch), [QQQ native activation quantization scratch](docs/kernel-scratch-lifecycle.md#qqq-native-activation-quantization-scratch), and [QQQ higher-rank activation quantization scratch](docs/kernel-scratch-lifecycle.md#qqq-higher-rank-activation-quantization-scratch). The QQQ Torch fallback also builds its transient INT8 weight plane in bounded row chunks; see [QQQ Torch fallback weight plane](docs/kernel-scratch-lifecycle.md#qqq-torch-fallback-weight-plane). With `KernelConfig(qqq_chunked_fallback=True)`, the [QQQ non-integer fallback GEMM](docs/kernel-scratch-lifecycle.md#non-integer-fallback-gemm) decodes bounded FP32 weight slices. Portable Tetra and LLVQ forwards let the FP32 sign multiply promote FP16/BF16 activations and release tile outputs before the epilogue; see [Tetra and LLVQ portable forward scratch](docs/kernel-scratch-lifecycle.md#tetra-and-llvq-portable-forward-scratch). Tetra and LLVQ decoding, Tetra encoding, SqueezeLLM packing and LLVQ column equalization bound word-field, coordinate, candidate-path and row/column scratch while keeping outputs bitwise identical; see [Tetra, LLVQ and SqueezeLLM codec scratch](docs/kernel-scratch-lifecycle.md#tetra-llvq-and-squeezellm-codec-scratch). MDBF Torch forward bounds factor-sign scratch in row chunks, and both Torch and Triton accumulate projections in place; see [MDBF forward scratch](docs/kernel-scratch-lifecycle.md#mdbf-forward-scratch). The MDBF Triton split helper computes its FP16-range verdict without a projection-sized abs plane; see [MDBF Triton max-abs scan](docs/kernel-scratch-lifecycle.md#mdbf-triton-max-abs-scan). TorchLinear's non-contiguous 2/4/8-bit decode fills the decoded weight from bounded input-row chunks; see [TorchLinear decode scratch](docs/kernel-scratch-lifecycle.md#torchlinear-non-contiguous-decode-scratch). Portable MXFP4/MXFP8 decoders, E2M1 rounding, BitNet ternary and online activation quantization, and GPTQ packing/forward write bounded row or output tiles into one result; BitNet wide activations tile their FP32 plane and GPTQ packing validates input finiteness in 8M-element tiles before allocating codes, see [portable Torch helper scratch](docs/kernel-scratch-lifecycle.md#portable-torch-helper-scratch) and [portable helper wide-plane checks and activation tiles](docs/kernel-scratch-lifecycle.md#portable-helper-wide-plane-checks-and-activation-tiles); BitNet ternary scale tiling and direct E2M1 output filling are documented in [portable helper ternary scale and E2M1 rounding scratch](docs/kernel-scratch-lifecycle.md#portable-helper-ternary-scale-and-e2m1-rounding-scratch). Standalone GPTQ forward writes each decoded tile straight into the preallocated activation-dtype result instead of staging eight tiles, and its packer stores the code plane as `uint8`; see [standalone GPTQ forward and packing scratch](docs/kernel-scratch-lifecycle.md#standalone-gptq-forward-and-packing-scratch). Planar split-plane packing writes bounded 8 MiB int32 tiles directly into one result instead of widening and transposing full matrices; see [planar packing scratch](docs/kernel-scratch-lifecycle.md#planar-packing-scratch). Paro dense fallbacks dequantize bounded output-column tiles above 64 MiB and stream dtype-mismatch casts; see [Paro dense fallback weight tiles](docs/kernel-scratch-lifecycle.md#paro-dense-fallback-weight-tiles). The Triton dense fallback also tiles 512+ row prefill weights at 32 MiB and decodes FP16 scales directly into BF16 targets; see [Paro Triton dense prefill tiles](docs/kernel-scratch-lifecycle.md#paro-triton-dense-prefill-tiles). Paro and SINQ wide reductions also chunk long prefill rows into bounded FP32 activation and product planes; see [Paro and SINQ wide row-chunked reductions](docs/kernel-scratch-lifecycle.md#paro-and-sinq-wide-row-chunked-reductions). Paro STE calibration forwards save only the input view and per-group qparams and recompute full-size intermediates in bounded row chunks; optimizer snapshots copy only active parameters; grouped `compute_block` and `layer` best-state snapshots reuse one active-prefix buffer instead of allocating a second snapshot per validation improvement; see [Paro STE calibration scratch](docs/kernel-scratch-lifecycle.md#paro-ste-calibration-scratch) and [Paro grouped best-state snapshot scratch](docs/kernel-scratch-lifecycle.md#paro-grouped-best-state-snapshot-scratch). Paro STE backward bounds the CUDA affine partial and upstream gradient to 16 MiB row chunks and reuses the hybrid and symmetric recompute planes in place; see [Paro STE backward scratch](docs/kernel-scratch-lifecycle.md#paro-ste-backward-scratch). Paro calibration pseudo-quantization reuses one fresh plane in place and export releases the transformed weight before the inverse rotation and scales the result in place; see [Paro calibration pseudo-quantize and export scratch](docs/kernel-scratch-lifecycle.md#paro-calibration-pseudo-quantize-and-export-scratch). Paro's fused rotation backward bounds its angle-gradient partials to a 16 MiB budget in launch-plan-independent chunks; see [Paro rotation-gradient partials](docs/kernel-scratch-lifecycle.md#paro-rotation-gradient-partials). Unfused Paro rotations stream activation rows in 8 MiB tiles, reuse two half-width stage planes instead of cloning each tile, and release each tile before the next; see [Paro rotation fallback scratch](docs/kernel-scratch-lifecycle.md#paro-rotation-fallback-scratch). Paro's rotation backward skips the unused inverse-rotated activation plane and reuses the fresh input-gradient buffer for the channel-scale product when the input gradient is not requested; see [Paro rotation backward scratch](docs/kernel-scratch-lifecycle.md#paro-rotation-backward-scratch). Paro's differentiable fallback rotation keeps bounded stage tiles instead of retaining one full plane per Givens stage; see [Paro rotation autograd fallback scratch](docs/kernel-scratch-lifecycle.md#paro-rotation-autograd-fallback-scratch). Paro's processor reuses the live source weight as a detached view for module-scope and grouped optimization, streams non-FP16 EoRA weight differences in 2 MiB slices, transfers packed payloads in 8 MiB host-copy slices, and consumes finalization payloads without cloning; see [Paro processor residual copies](docs/kernel-scratch-lifecycle.md#paro-processor-residual-copies). The optimizer's non-fused rotation rotates 8 MiB row tiles in place and recomputes stage inputs during backward, and an empty Paro dequant column range returns before staging contiguous packed copies; see [Paro optimizer rotation and dequant empty-range scratch](docs/kernel-scratch-lifecycle.md#paro-optimizer-rotation-and-dequant-empty-range-scratch). GGUF Triton biased forwards fold bias into Q5_K, Q4_K BF16/FP32 and Q1_0 BF16 prefill stores, reuse FP32 matmul output in place for Q6_K/Q1_0, and keep the measured-faster two-stage path elsewhere; see [GGUF Triton biased forward scratch](docs/kernel-scratch-lifecycle.md#gguf-triton-biased-forward-scratch). GGUF dense fallbacks decode large layers in bounded output-column tiles and stream row chunks, while the CUDA exact-bias epilogue shares the same FP32 reduction; see [GGUF dense fallback output-column tiling scratch](docs/kernel-scratch-lifecycle.md#gguf-dense-fallback-output-column-tiling). GGUF Torch fused forwards release each decoded K chunk before the next and add bias in place, while pure-NumPy GGUF decoders and the CPU Q8_0 validity scan write one output plane over compact code or bounded row chunks; see [GGUF Torch forward, NumPy decode and CPU scan scratch](docs/kernel-scratch-lifecycle.md#gguf-torch-forward-numpy-decode-and-cpu-scan-scratch). GGUF NumPy packing and scale repair, sign-only NumPy/Torch decoders, the CPU bias epilogue and the FP16-to-FP32 internal load are bounded in row or block chunks; see [GGUF residual decoder, packer, epilogue and FP16 load scratch](docs/kernel-scratch-lifecycle.md#gguf-residual-decoder-packer-epilogue-and-fp16-load-scratch). GSQ fused relaxation keeps its saved FP32 probability and expected tensors but drops the full FP32 `scale_terms` plane, lazy staged training materializes one microbatch at a time, scalar-training initialization/eager relaxation bound candidate planes to 16 MiB row chunks, and local refinement decodes candidates through one owned FP32 work plane with compact uint8 candidate grids; see [GSQ staged-training and fused-relaxation scratch](docs/kernel-scratch-lifecycle.md#gsq-staged-training-and-fused-relaxation-scratch), [GSQ scalar-training initialization and eager-relaxation scratch](docs/kernel-scratch-lifecycle.md#gsq-scalar-training-initialization-and-eager-relaxation-scratch), and [GSQ local-refinement candidate scratch](docs/kernel-scratch-lifecycle.md#gsq-local-refinement-candidate-scratch). GSQ Paro basis transforms, clean/noisy cross and replay-grid scratch, plus affine export and training-adapter candidate adjustment, run in bounded row chunks with in-place reference rotations; see [GSQ Paro basis and affine export scratch](docs/kernel-scratch-lifecycle.md#gsq-paro-basis-and-affine-export-scratch). Distributed GSQ reductions stream 4M-element chunks directly into destination slices, strided gradients and buffers stream bounded tiles, and `primary_call` preserves compact zero-stride W2 candidate banks; see [GSQ distributed collectives scratch](docs/kernel-scratch-lifecycle.md#gsq-distributed-collectives-scratch) and [GSQ distributed collectives](docs/gsq-distributed.md). Residual GSQ validation, producer-weight reconstruction, grouped candidate decode, partial-grid refinement codes, affine hard-code selection and no-mask Llama collation are bounded in row chunks; see [GSQ residual validation, packed-grid and refinement scratch](docs/kernel-scratch-lifecycle.md#gsq-residual-validation-packed-grid-and-refinement-scratch). GSQ refinement step planes and Paro replay codes are bounded in row chunks with released autograd planes and preallocated outputs; see [GSQ refinement step-plane and Paro replay scratch](docs/kernel-scratch-lifecycle.md#gsq-refinement-step-plane-and-paro-replay-scratch). Torch INT8 streams one reusable FP32 group scratch for large batches and folds bias into the FP32 output in place; see [Torch INT8 activation and bias scratch](docs/kernel-scratch-lifecycle.md#torch-int8-activation-and-bias-scratch). The Torch INT8 checkpoint repack decodes packed rows in bounded chunks, and symmetric group products are accumulated in 16 MiB output-column tiles while asymmetric tiles write directly into the accumulator; see [Torch INT8 repack and symmetric group scratch](docs/kernel-scratch-lifecycle.md#torch-int8-repack-and-symmetric-group-scratch).
Staged GSQ also bounds its optimizer direction, hard-weight selection and best-snapshot refresh; see [staged GSQ training orchestration](docs/gsq-staged-training.md) and [GSQ staged optimizer, hard-weight and best-snapshot scratch](docs/kernel-scratch-lifecycle.md#gsq-staged-optimizer-hard-weight-and-best-snapshot-scratch).

NF12's Torch fallback decodes 16-row-aligned output tiles under a 16 MiB budget on CPU and on short-batch CUDA fallbacks, while large-M prefill keeps the full-width GEMM because column splitting measured slower; see [NF12 fallback decode tiles](docs/kernel-scratch-lifecycle.md#nf12-linear-fallback-decode-tiles).

QQQ's native GEMM reduce scratch is sized to the live batch rows rather than the 16-row tile pitch, and prefill launches that never reach `global_reduce` use a one-row placeholder instead of a full `M x N` INT32 buffer; see [QQQ small-batch reduce scratch](docs/kernel-scratch-lifecycle.md#qqq-small-batch-reduce-scratch) and [QQQ unused prefill reduce scratch](docs/kernel-scratch-lifecycle.md#qqq-unused-prefill-reduce-scratch).

Portable fused QQQ prefills bound their transient INT8 activation-code plane with leading-axis row chunks that write directly into the final output; see [QQQ portable prefill activation-code chunks](docs/kernel-scratch-lifecycle.md#qqq-portable-prefill-activation-code-chunks). Native QQQ prefills use the same bounded row chunks, rounded to the `qqq_cuda` launch batch and constrained so their `global_reduce` scratch never exceeds the full-batch call; see [QQQ native prefill activation-code chunks](docs/kernel-scratch-lifecycle.md#qqq-native-prefill-activation-code-chunks).

GPTQ's small-M split-K GEMM now reduces its FP32 partials straight into the visible output dtype instead of materializing a separate FP32 `M x N` sum plane beside the partials and the cast output; see [GPTQ small-M split-K reduction scratch](docs/kernel-scratch-lifecycle.md#gptq-small-m-split-k-reduction-scratch) and [GPTQ CUDA decode and small-M dispatch](docs/triton-dispatch.md).

GPU linear algebra bounds large FP64 vector-norm fallbacks for feature, last-axis and global reductions by reading feature-axis inputs directly, tiling feature columns only when the native kernel is unavailable, and using native or tiled/chunked last-axis and global reductions for measured-faster orders while keeping slower cells on Torch; low-precision non-L2 feature norms also use the native kernel, explicit low-precision output dtypes and non-contiguous 2-D views use parent-layout or 4 Mi-element tiled reductions per [non-contiguous vector-norm fallback scratch](docs/kernel-scratch-lifecycle.md#non-contiguous-vector-norm-fallback-scratch), global `ord=0` counts in INT32 and `ord=1`/`3` release each FP64 plane before the next, and the LU shared-substitution path stages its solution in the output column instead of local stack, see [native LU and vector-norm scratch](docs/kernel-scratch-lifecycle.md#native-lu-and-vector-norm-scratch). It also chunks CPU exceptional-row norms, keeps one blocked-QR panel scratch, and reuses the output buffer as the blocked Cholesky inverse workspace for orders from 2048, including aliased column-major lower factors that move their lower triangle in place first; see [GPU linear algebra scratch](docs/kernel-scratch-lifecycle.md#feature-axis-norm-fallbacks-and-cpu-exceptional-rows), [general vector-norm fallbacks](docs/kernel-scratch-lifecycle.md#general-vector-norm-fallbacks-and-fp64-output), [Cholesky inverse in-place workspace](docs/kernel-scratch-lifecycle.md#cholesky-inverse-in-place-output-workspace), [column-major aliased factors](docs/gpu-linalg.md#column-major-aliased-factors), and [GPU linear algebra](docs/gpu-linalg.md#bounded-norm-fallbacks-and-blocked-qr-scratch).

Rotation and Hadamard transforms use bounded butterfly scratch, row-tiled mixed-width factors, row-streamed portable and mixed-width transforms, streamed norm-fold and dense weight-rotation tiles, and tiled folded-Hadamard exports; see [rotation and Hadamard scratch](docs/kernel-scratch-lifecycle.md#rotation-and-hadamard-scratch), [row-streamed Hadamard transforms](docs/kernel-scratch-lifecycle.md#row-streamed-hadamard-transforms), and [dense rotation and folded-Hadamard weight tiles](docs/kernel-scratch-lifecycle.md#dense-rotation-and-folded-hadamard-weight-tiles).

Mixed-width Hadamard repair runs in place on NVIDIA CUDA and tiles the non-native FP64 recovery while releasing the transformed plane early; see [mixed Hadamard repair scratch](docs/kernel-scratch-lifecycle.md#mixed-hadamard-repair-scratch).

Native fast Hadamard transforms reuse the padded output buffer for unaligned widths and mask the tail inside the kernel; see [native fast Hadamard launcher staging](docs/kernel-scratch-lifecycle.md#native-fast-hadamard-launcher-staging).


ExLlamaV2 GPTQ/AWQ biased forwards fold the bias into the call-local FP32 output instead of allocating a second full plane; see [ExLlamaV2 bias epilogue scratch](docs/kernel-scratch-lifecycle.md#exllamav2-and-exllamav2-awq-bias-epilogue). Dense-fallback reconstruction and activation scratch are bounded by output-column tiles; see [ExLlamaV2 dense fallback column tiles](docs/kernel-scratch-lifecycle.md#exllamav2-dense-fallback-column-tiles). Fused source projections bind their row-major packed slices through native row strides instead of per-forward compact copies, and act-order row staging is capped by 4 MiB column tiles; see [ExLlamaV2 fused-view binding and act-order staging](docs/kernel-scratch-lifecycle.md#exllamav2-fused-view-binding-and-act-order-staging).

EXL3 supports 1.5, 2.5, and 3.5 bits per weight with `mul1` and 2.5, 3.0, and 3.5 with `q4nx`. [Native half-bit EXL3 rates](docs/exl3-runtime-weights.md#native-mul1-half-bit-rates) · [Q4NX layout and CUDA dispatch](docs/exl3-native-decode.md#q4nx) · [Q4NX Ada launch table](docs/exl3-native-decode.md#q4nx-launch-table-on-ada) · [RDNA4 AUTO selection](docs/exl3-native-decode.md#auto-selection-on-rdna4) · [DeepSeek V4.1 Flash Q4NX](docs/deepseek-v41-module-inventory.md#selected-projection-q4nx-exl3)

### Control, scale, and quality ⚙️

- **Choose where to spend precision.** Mix bit widths, keep sensitive modules
  unquantized, and use activation-quantization or preprocessing policies where
  supported. Quantization protocols let you organize multi-stage recipes.
- **Select embedding endpoints explicitly.** `QuantizeEmbedConfig` rejects an
  unknown `embed_quant_mode` or a non-`bool` `embed_only` before any layer
  replay instead of silently quantizing nothing; see
  [embedding quantization config validation](docs/embedding-quantization-config.md).
- **Keep floating activation searches finite.** NVFP4 block-scale ranking
  normalizes candidate error by an exact power of two so large finite
  activations cannot overflow the comparison and silently return zeros; see
  [NVFP4 candidate ranking](https://github.com/ModelCloud/GPTQModel/blob/main/docs/gptq-w4a-gb10.md#candidate-ranking-and-the-finite-scale-contract).
- **Fit larger models.** Multi-GPU calibration, CPU/disk offload, and checkpointed
  execution help manage memory and recover interrupted jobs. [Disk-offload run
  directories](https://github.com/ModelCloud/GPTQModel/blob/main/docs/offload-run-directories.md)
  are per-run scratch space and are removed at teardown or failure, and the
  [in-session model](https://github.com/ModelCloud/GPTQModel/blob/main/docs/in-session-model-after-offload.md)
  is fully materialized when `quantize()` returns;
  [reference offload](https://github.com/ModelCloud/GPTQModel/blob/main/docs/safetensors-reference-offload.md)
  keeps untouched base modules as source-checkpoint references instead of
  second copies, and releases pinned staging memory. See the
  [GB10 host transfer policy](docs/multi_gpu_quantization.md#gb10-device-to-host-transfers). Quantized MoE reloads park
  fused expert projections on `meta` until the packed weights are read
  ([meta fused-expert shell](docs/quantized-moe-reload-meta-shell.md)).
  Distributed EXL3 workflows support durable replay and resume.
- **Recover accuracy.** Use [GSQ](https://github.com/ModelCloud/GPTQModel/wiki/GSQ) refinement, [EoRA](https://github.com/ModelCloud/GPTQModel/wiki/EoRA) low-rank compensation, [rotation](https://github.com/ModelCloud/GPTQModel/wiki/Rotation-Smoothing-and-Norm-Tuning#rotations),
  [smoothing](https://github.com/ModelCloud/GPTQModel/wiki/Rotation-Smoothing-and-Norm-Tuning#weight-smoothing) (see the [smoother applicability contract](docs/smoother-applicability.md)), and [norm tuning](https://github.com/ModelCloud/GPTQModel/wiki/Rotation-Smoothing-and-Norm-Tuning#post-quantization-norm-tuning) for supported recipes. [LoRA](https://github.com/ModelCloud/GPTQModel/blob/main/docs/peft.md) training and adapter
  loading support further task adaptation; exported EoRA `rank_pattern` keys follow the [adapter rank-pattern contract](docs/adapter-rank-pattern-matching.md) so PEFT builds the trained rank per module. [Rotation model support](https://github.com/ModelCloud/GPTQModel/blob/main/docs/rotation-model-support.md) lists the exact definitions that opt in. [Hadamard device dispatch](docs/rotation-device-dispatch.md) describes how the transform selects its implementation. AWQ GSQ uses the
  [packed-code scoring contract](docs/gsq-awq-code-recovery.md) to evaluate exported candidates.
  QQQ inference and GSQ calibration share one [activation INT8 grid contract](docs/qqq-activation-grid.md). The fused relaxation kernel keeps the [eager precision contract](docs/gsq-fused-relaxation-precision.md)
  for BF16 and FP32 logits, and per-linear refinement searches the exported
  codes and refits scales under the [scalar refinement
  contract](docs/gsq-scalar-refinement.md).
- **Trust the fold.** AWQ divides a scale only into the norm that actually feeds
  a quantized block, including multimodal wrappers and hybrid layer shapes; see
  the [AWQ scaling groups](https://github.com/ModelCloud/GPTQModel/blob/main/docs/awq-scaling-groups.md) contract. Scale search keeps
  routing in the original-input coordinates, validates replay coverage, and
  restores temporary weights on failure; see [search safety](https://github.com/ModelCloud/GPTQModel/blob/main/docs/awq-scaling-groups.md#scale-search-safety).
  A per-module `dynamic` fallback threshold is resolved before selection; see
  [per-module fallback policy](https://github.com/ModelCloud/GPTQModel/blob/main/docs/awq-scaling-groups.md#per-module-fallback-policy).
- **Reject unrepresentable AWQ pack scales.** The native GEMM/GEMV packers
  validate the actual FP16 storage cast before replacing module state; see
  [AWQ pack-time scale representability](https://github.com/ModelCloud/GPTQModel/blob/main/docs/awq-pack-scale-representability.md).
- **Decode AWQ weights in range.** The portable Torch AWQ forward picks its
  decode dtype from the stored scale range, so a wide or tiny checkpoint scale
  no longer becomes `inf`/`0` before the product; see
  [AWQ Torch forward decode range](https://github.com/ModelCloud/GPTQModel/blob/main/docs/awq-torch-decode-range.md).
  The [AWQ Triton GEMM contract](docs/fp8-dequant-scaling.md#awq-triton-gemm-with-wide-checkpoint-scales)
  describes wide scales, tiled decoding, and range repair.
- **Keep the AWQ extraction table out of a capture.** A four-bit dequant that
  first runs inside `torch.cuda.graph(...)` records its offset table instead of
  computing it, so the table is published only from eager calls; an abandoned
  capture can no longer leave later eager dequant decoding with zeros. See
  [capture-safe extraction offsets](https://github.com/ModelCloud/GPTQModel/blob/main/docs/awq-dequantize-tiling.md#capture-safe-extraction-offsets).
- **Keep the AWQ bias out of the scale dtype.** A non-quantized bias is added
  after the reduction, so packing keeps its source precision instead of casting
  it to FP16; see
  [AWQ pack-time bias storage](https://github.com/ModelCloud/GPTQModel/blob/main/docs/awq-pack-bias-representability.md).
- **Keep the Marlin bias in the checkpoint.** The native Marlin kernel adds the
  bias to its FP32 accumulator, so the buffer keeps its checkpoint width and
  order and the padded, permuted operand is derived per launch; see
  [Marlin bias epilogue and storage](https://github.com/ModelCloud/GPTQModel/blob/main/docs/marlin-bias-epilogue.md) and
  [GPTQ weight padding](docs/marlin-tile-schedule.md#preparing-gptq-weights-for-tile-alignment).
- **Measure before deploying.** Evaluate perplexity and downstream tasks, compare
  against a non-quantized baseline, and test prompts representative of your users.
  Compression settings trade model size, calibration cost, speed, and quality.
- **Preserve causal replay.** Bloom AWQ keeps captured attention context and
  rejects unsafe residual folds; see [Bloom replay safety](https://github.com/ModelCloud/GPTQModel/blob/main/docs/awq-bloom-replay.md).
- **Capture masks a model passes positionally.** GPT-2 hands its causal mask to
  each block as a positional argument; reading only keyword arguments dropped it
  and replayed every layer without causality. See
  [positional replay mask capture](https://github.com/ModelCloud/GPTQModel/blob/main/docs/positional-replay-mask-capture.md).
- **Classify additive masks before dropping padding.** An all-zero extended mask
  means "no padding", not "all padding"; layer replay, user calibration and AWQ
  share one keep-mask classifier. See
  [attention-mask keep classification](https://github.com/ModelCloud/GPTQModel/blob/main/docs/attention-mask-keep-classification.md).
- **Replay each calibration document separately.** AWQ token-row replay rebuilds
  a block-diagonal per-document mask and keeps each row's original position;
  additive masks treat `0` as attended. See
  [AWQ calibration aggregation](https://github.com/ModelCloud/GPTQModel/blob/main/docs/awq-calibration-aggregation.md).
- **Resolve the rotary label from the attention.** AWQ scale search rebuilds
  `position_embeddings` with the attention's own rope label and keeps a
  per-rope-type mapping intact; see
  [AWQ rotary replay selection](https://github.com/ModelCloud/GPTQModel/blob/main/docs/awq-rotary-replay.md).
- **Trim padding before the position budget.** Over-long calibration rows are
  measured on their real tokens, not their padded width, so a left-padded row
  cannot lose real tokens to its own padding. See
  [calibration row trimming](https://github.com/ModelCloud/GPTQModel/blob/main/docs/calibration-row-trimming.md).
- **Pack before filtering when concatenating.** With `concat_size` set, the
  per-row minimum-length filter and position trim run on the packed windows
  instead, so short documents are combined rather than discarded and a long
  document is not cut before it is windowed. See
  [calibration row trimming](https://github.com/ModelCloud/GPTQModel/blob/main/docs/calibration-row-trimming.md#concat_size-reverses-the-order-pack-then-filter).
- **Keep VLM calibration rows intact.** Pre-tokenized rows (`input_ids`) take the
  base text path instead of a chat template, columnar mappings are unpacked, and
  conversations reject `CalibrationConfig.concat_size`. See
  [VLM calibration input normalization](https://github.com/ModelCloud/GPTQModel/blob/main/docs/vlm-calibration-input-normalization.md)
  and [multimodal calibration replay](docs/multimodal-calibration.md).

### Inference and deployment 🚢

Load GPT-QModel checkpoints with `GPTQModel.load`. GPT-QModel never patches
Transformers, so plain `AutoModelForCausalLM.from_pretrained` reads only what
Transformers itself supports: no per-module `dynamic` configs, per-expert MoE
tensors or GPT-QModel-only formats (see
[Hugging Face interop](https://github.com/ModelCloud/GPTQModel/blob/main/docs/hf-interop.md)).
You can also deploy supported GPTQ/AWQ formats through vLLM and SGLang. Apple silicon has
native MLX quantization and packed inference. Optional projection fusion can
combine supported attention and MLP operations without changing the saved format.

[EoRA](https://github.com/ModelCloud/GPTQModel/wiki/EoRA)/[LoRA](https://github.com/ModelCloud/GPTQModel/blob/main/docs/peft.md) adapters, mixed-precision checkpoints, and external engines have their
own compatibility limits; support for a method does not imply support in every engine.

Start with the [quantization guide](https://github.com/ModelCloud/GPTQModel/blob/main/docs/quantization-guide.md).
External runtimes support only specific method/format combinations; check the
[integration and backend tables](https://github.com/ModelCloud/GPTQModel/blob/main/docs/support-matrix.md) before exporting.

For proposed API changes, see the **[component quantization design](docs/component-quantization-design.md)**,
**[typed configuration proposal](docs/quantization-config-design.md)** and
**[recipe mixes](docs/quantization-recipe-mixes.md)**. These are design documents.
Only the [solver settings](docs/quantization-solver-control.md#7-what-exists-today) listed there are implemented.

## Platform and HW Support 🖥️

| Platform | Hardware | Runtime overview |
| --- | --- | --- |
| Linux | NVIDIA GPUs | CUDA kernels; Turing or newer, with backend-specific minimums |
| Linux | AMD GPUs | ROCm 10.1+; architecture-specific Torch/Triton/HIP paths |
| Linux | Tenstorrent | Torch/XLA/PJRT and native TTNN |
| Linux | Huawei Ascend | Native Torch through `torch-npu` / CANN |
| Linux | Intel XPU | Torch and TorchFused |
| Linux | Intel/AMD CPUs | Torch and optimized x86 kernels |
| macOS | Apple silicon | Native MLX/Metal quantization and inference; MPS/Torch |
| Windows 11 | NVIDIA GPUs / CPU | Torch |

Support depends on the chosen method, backend, dtype, and device architecture.
See the [full hardware and kernel matrix](https://github.com/ModelCloud/GPTQModel/blob/main/docs/support-matrix.md#hardware-and-operating-systems),
[ROCm guide](https://github.com/ModelCloud/GPTQModel/blob/main/docs/rocm-rdna4.md), [Tenstorrent guide](https://github.com/ModelCloud/GPTQModel/blob/main/docs/tenstorrent.md),
and [Apple silicon guide](https://github.com/ModelCloud/GPTQModel/blob/main/docs/mlx-runtime.md).

Tenstorrent-compatible block-float formats also run on CPU without Tenstorrent
hardware. See the [CPU block-float guide](https://github.com/ModelCloud/GPTQModel/blob/main/docs/tt-blockfloat-cpu.md).
The [GPU dispatch guide](https://github.com/ModelCloud/GPTQModel/blob/main/docs/tenstorrent.md#block-float-kernel-dispatch)
describes packed execution for the Tenstorrent weight layouts. CUDA prefill and
portable dense fallbacks keep bounded
[block-float scratch](docs/kernel-scratch-lifecycle.md#tenstorrent-block-float-prefill-and-dense-fallback-scratch).

## Model Support 🤖
Compare [architecture capabilities](docs/model-capabilities.md) and [attention selection](docs/attention-support.md).
See [native inference state](docs/native-runtime.md) for expert dispatch, request state and placement.
Compare [QuantLinear kernels](docs/kernel-capabilities.md) or [check compatibility before loading](docs/kernel-contract.md).
Use [quantization and attention preflight](docs/kernel-contract.md#quantization-and-attention-preflight) to check a recipe before loading weights.

GPT-QModel covers all 204 model types in the Transformers 5.27.1 causal-LM registry. This includes the MusicGen and MusicGen Melody composite checkpoints and both Gemma 4 speculative assistants. See [choosing a decoder checkpoint](docs/supported-models.md#choosing-a-decoder-checkpoint) for architecture and calibration requirements.

<details>
<summary>Browse all registered model families and checkpoint types</summary>

<!-- model-types:start -->
| Model family | Registered Transformers `model_type` values |
|---|---|
| A.X-K1 / K2 | `axk2`, `axk1` |
| AfMoE / Trinity | `afmoe` |
| Agnes 3.0 Flash | `agnes` |
| Apertus 1 / 1.5 | `apertus`, `apertus1p5`, `apertus1p5_text` |
| Arcee | `arcee` |
| Aria / Aria Text | `aria`, `aria_text` |
| Baichuan | `baichuan` |
| Bailing MoE / Hybrid (LING / RING) | `bailing_moe`, `bailing_hybrid` |
| Bamba | `bamba` |
| BART / PLBART | `bart`, `plbart` |
| [mBART and mBART-50 translation, sequence classification, question answering and standalone decoder](docs/supported-models.md#mbart-translation) | `mbart` |
| Beam | `beam` |
| BERT / BERT Generation / Megatron-BERT / [RemBERT](docs/supported-models.md#rembert) / [RoCBert](docs/supported-models.md#rocbert) | `bert`, `bert-generation`, `megatron-bert`, `rembert`, `roc_bert` |
| [BigBird](docs/supported-models.md#bigbird) / BigBird-Pegasus | `big_bird`, `bigbird_pegasus` |
| BioGPT | `biogpt` |
| BitNet | `bitnet` |
| BlenderBot / BlenderBot Small | `blenderbot`, `blenderbot-small` |
| [BLIP captioning, VQA and retrieval](docs/supported-models.md#blip-image-captioning) | `blip` |
| [BLIP text features](docs/supported-models.md#blip-text-features) | `blip_text_model` |
| [BLIP image features](docs/supported-models.md#blip-image-features) | `blip_vision_model` |
| [Kosmos-2 grounded captioning](docs/supported-models.md#kosmos-2-grounded-captioning) | `kosmos-2` |
| [Florence-2](docs/supported-models.md#florence-2) | `florence2` |
| [UDOP](docs/supported-models.md#udop) | `udop` |
| [Kosmos-2.5 OCR and Markdown](docs/supported-models.md#kosmos-25-ocr-and-markdown) | `kosmos-2.5` |
| BLIP-2 [OPT](docs/supported-models.md#blip-2-opt) and [FLAN-T5 XL](docs/supported-models.md#blip-2-flan-t5-xl) | `blip-2` |
| [InstructBLIP FLAN-T5 XL](docs/supported-models.md#instructblip-flan-t5-xl) | `instructblip` |
| [InstructBLIPVideo](docs/supported-models.md#instructblipvideo) | `instructblipvideo` |
| Bloom | `bloom` |
| Brumby | `brumby` |
| Byte Latent Transformer | `blt` |
| CamemBERT | `camembert` |
| ChatGLM | `chatglm` |
| Clover MoE | `clover_moe` |
| Code World Model | `cwm` |
| CodeGen | `codegen` |
| Cohere 1 / 2 / 2 MoE / Compass (North Mini / Micro Vision) | `cohere`, `cohere2`, `cohere2_moe`, `cohere_compass`, `cohere_compass_text` |
| CPM-Ant | `cpmant` |
| [CTRL language modeling and sequence classification](docs/supported-models.md#ctrl-sequence-classification) | `ctrl` |
| [ALBERT encoder, masked LM, classification, question answering and multiple choice](docs/supported-models.md#albert-encoder) | `albert` |
| [ConvBERT](docs/supported-models.md#convbert-encoder) | `convbert` |
| [DeBERTa](docs/supported-models.md#deberta) | `deberta` |
| DeBERTa-v2 encoder, sequence classification and masked language modeling (non-convolutional DeBERTa-v3 checkpoints, eager attention) | `deberta-v2` |
| [DistilBERT encoder, masked language modeling, classification, question answering and multiple choice](docs/supported-models.md#distilbert-encoder) | `distilbert` |
| Data2Vec Text | `data2vec-text` |
| DBRX | `dbrx` |
| DeciLM | `deci` |
| Decision Transformer | `decision_transformer` |
| DeepSeek V2 / V3 / V3.2 / V4 / V4.1 / VL / VL2 / OCR2 | `deepseek_v2`, `deepseek_v3`, `deepseek_v32`, `deepseek_v4`, `deepseek_vl`, `deepseek_vl_v2`, `deepseek_ocr2`, `deepseek_v41` |
| [DeepSeek-VL Hybrid 7B](docs/supported-models.md#deepseek-vl-hybrid) | `deepseek_vl_hybrid` |
| DiffLlama | `diffllama` |
| DiffusionGemma | `diffusion_gemma` |
| Doge | `doge` |
| Dory | `dory` |
| Dots1 / Dots3 Note | `dots1`, `dots3_note`, `dots3_note_text` |
| Dots OCR | `dots_ocr` |
| Dream | `dream` |
| ELECTRA | `electra` |
| Emu3 token decoder | `Emu3`, `emu3_text_model` |
| Ergo | `ergo` |
| SDAR 1.7B Chat | `sdar` |
| ERNIE decoder / 4.5 / [5.5 Flash](docs/supported-models.md#ernie-55-flash) / MoE / VL MoE | `ernie4_5`, `ernie4_5_moe`, `ernie4_5_moe_vl`, `ernie4_5_vl_moe`, `ernie5_5_moe`, `ernie` |
| EXAONE 3 / 4 / 4.5 / MoE | `exaone`, `exaone4`, `exaone4_5`, `exaone4_5_text`, `exaone_moe` |
| Falcon / Falcon H1 / Falcon Mamba | `falcon`, `falcon_h1`, `falcon_mamba` |
| FastVLM / LLaVA-Qwen2 | `llava_qwen2` |
| [FastVLM 0.5B typed checkpoint](docs/supported-models.md#fastvlm-05b) | `fast_vlm` |
| Fuyu | `fuyu` |
| Gemma 1–4 / 3n / Unified / RecurrentGemma / VaultGemma | `gemma`, `gemma2`, `gemma3`, `gemma3_text`, `gemma3n`, `gemma3n_text`, `gemma4`, `gemma4_text`, `gemma4_unified`, `gemma4_unified_text`, `recurrent_gemma`, `vaultgemma` |
| Gemma 4 speculative assistants | `gemma4_assistant`, `gemma4_unified_assistant` |
| GigaChat 3.5 432B-A28B | `gigachat3_5` |
| GigaChat 4 37B-A4B ([noncommercial model license](https://huggingface.co/ai-sage/GigaChat4-37B-A4B/blob/1b4ca599016ae8171b67e288811146219c93eea7/LICENSE.txt)) | `gigachat4` |
| GIT | `git` |
| GLM / GLM4 / GLM4V / GLM5 / OCR / ASR | `glm`, `glm4`, `glm4_moe`, `glm4_moe_lite`, `glm4v`, `glm4v_moe`, `glm4v_moe_text`, `glm5_next`, `glm_moe_dsa`, `glm_ocr`, `glmasr` |
| GOT-OCR 2.0 | `got_ocr2` |
| GPT BigCode | `gpt_bigcode` |
| GPT-J | `gptj` |
| GPT-Neo / GPT-NeoX / GPT-NeoX Japanese | `gpt_neo`, `gpt_neox`, `gpt_neox_japanese` |
| GPT-OSS | `gpt_oss` |
| Granite / SWA / MoE / MoE SWA / MoE Hybrid / MoE Shared | `granite`, `granite_swa`, `granitemoe`, `granitemoe_swa`, `granitemoehybrid`, `granitemoeshared` |
| Granite Docling | `granite_docling` |
| [Granite 4.0 3B Vision](docs/supported-models.md#granite-40-3b-vision) | `granite4_vision` |
| Granite Speech | `granite_speech` |
| Granite Speech Plus | `granite_speech_plus` |
| GRIN-MoE | `grinmoe` |
| Helium | `helium` |
| HRM | `hrm_text` |
| Hunyuan V1 / VL / OCR | `hunyuan_v1_dense`, `hunyuan_v1_moe`, `hunyuan_vl` |
| HY-V3 | `hy_v3` |
| HY-V4 / HY-V4-VL | `hy_v4_vl`, `hy_v4` |
| Hymba | `hymba` |
| HyperCLOVA X | `hyperclovax` |
| [HyperCLOVAX Vision V2](docs/supported-models.md#hyperclovax-vision-v2) | `hyperclovax_vision_v2` |
| Inkling | `inkling_mm_model`, `inkling_text` |
| Inkling 2 Mini | `inkling2_loop`, `inkling2_loop_text` |
| Inkling 2 Small | `inkling2`, `inkling2_text` |
| Instella | `instella` |
| Intern S1 / S2 Preview / S2 Mobius | `interns1`, `intern_s2_preview`, `interns2_mobius` |
| InternLM 1 / 2 / 2.5 / 3 | `internlm`, `internlm2`, `internlm3` |
| InternVL 3 / InternVL Chat | `internvl`, `internvl_chat` |
| IQuest-Coder / Loop | `iquestcoder`, `iquestloopcoder` |
| [IQuest-Q1](docs/transformers5-model-ports.md#iquest-q1-hybrid-attention-and-retained-cache) | `iquest_q1` |
| [Janus-Pro-1B](docs/supported-models.md#janus-pro-1b) | `janus` |
| JAIS 2 | `jais2` |
| Jamba / Jamba2 | `jamba` |
| JetMoE | `jetmoe` |
| Jet-Nemotron 2B | `jet_nemotron` |
| JEV decision models | `jev` |
| K2-Horizon (Dense / MoVA) | `k2_horizon` |
| Kimi K2 / K2.5 | `kimi_k2`, `kimi_k25` |
| Kimi-VL A3B-Instruct | `kimi_vl` |
| Kimi K3 / Linear | `kimi_k3`, `kimi_linear` |
| Klear | `klear` |
| Kolibri 1 / 1.1 | `kolibri1_1`, `kolibri1` |
| KRAFTON Raon-1 mini | `raon1_mini` |
| Laguna | `laguna` |
| Lara Mini | `lara_mini` |
| LFM2 / LFM2 MoE / LFM2-VL | `lfm2`, `lfm2_moe`, `lfm2_vl` |
| LFM3 / LFM3 Omni / LFM3-VL | `lfm3`, `lfm3_omni`, `lfm3_vl` |
| LLaDA2 MoE | `llada2_moe` |
| Llama 1-4 / TinyLlama / Nemotron Ultra | `llama`, `llama4`, `llama4_text` |
| Llama 3.2 VL | `mllama`, `mllama_text_model` |
| LLaVA-1.5 | `llava` |
| LLaVA-NeXT | `llava_next` |
| LightOnOCR 1 and 2 | `lighton_ocr` |
| Qianfan-OCR | `qianfan_ocr` |
| LLaVA-NeXT-Video | `llava_next_video` |
| VideoLLaMA3 | `video_llama_3` |
| Video-LLaVA | `video_llava` |
| ViP-LLaVA | `vipllava` |
| IDEFICS | `idefics` |
| Idefics2 | `idefics2` |
| Idefics3 | `idefics3` |
| LLaVA-OneVision | `llava_onevision` |
| LLaVA-OneVision-1.5 | `llava_onevision1_5` |
| LocateAnything | `locateanything` |
| LongCat Flash | `longcat_flash` |
| LongLLaMA | `longllama` |
| Mage-VL | `mage_vl` |
| Mamba / Mamba 2 | `mamba`, `mamba2` |
| [FSMT translation](docs/supported-models.md#fsmt-translation) | `fsmt` |
| [Marian OPUS-MT and standalone decoder](docs/supported-models.md#marian-opus-mt) | `marian` |
| Marin | `marin` |
| Mellum | `mellum` |
| MiMo / MiMo V2 / MiMo V2 Flash | `mimo`, `mimo_v2`, `mimo_v2_flash` |
| MiniCPM / MiniCPM3 / MiniCPM-O / MiniCPM-V | `minicpm`, `minicpm3`, `minicpmo`, `minicpmv`, `minicpmv4_6` |
| [MiniCPM-V 4.7 1B](docs/supported-models.md#minicpm-v-47-1b) | `minicpmv4_7` |
| [MiniCPM-OCR 1.0](docs/supported-models.md#minicpm-ocr-10) | `minicpm_ocr` |
| MiniCPM5 MoE | `minicpm5_moe` |
| MiniCPM-SALA | `minicpm_sala` |
| MiniMax M2 / M3-VL | `minimax`, `minimax_m2`, `minimax_m3_vl`, `minimax_m3_vl_text` |
| Mistral / Mistral 3 / Mistral Large 4 / Ministral / Ministral 3 | `mistral`, `mistral3`, `mistral_large4`, `ministral3`, `ministral` |
| Mixtral | `mixtral` |
| MobileLLM | `mobilellm` |
| LUKE | `luke` |
| SqueezeBERT | `squeezebert` |
| ModernBERT | `modernbert` |
| ModernBERT Decoder | `modernbert-decoder` |
| [Molmo2 4B / 8B](docs/supported-models.md#molmo2) | `molmo2` |
| Molmo3 vision-language decoder | `molmo3` |
| Moshi temporal decoder | `moshi` |
| MOSS / MOSS Transcribe Diarize | `moss`, `moss_transcribe_diarize` |
| Moonshine Tiny and Base | `moonshine` |
| Moonshine Streaming Tiny, Small, and Medium | `moonshine_streaming` |
| Speech2Text | `speech_to_text` |
| [NVIDIA Canary 1B v2](docs/supported-models.md#nvidia-canary-1b-v2) | `canary` |
| [SeamlessM4T v1 speech-to-text](docs/supported-models.md#seamlessm4t-v1-speech-to-text) | `seamless_m4t` |
| [SeamlessM4T v2 speech-to-text](docs/supported-models.md#seamlessm4t-v2-speech-to-text) | `seamless_m4t_v2` |
| [SpeechT5 ASR](docs/supported-models.md#speecht5-asr) | `speecht5` |
| [Wav2Vec2 and HuBERT CTC](docs/supported-models.md#wav2vec2-and-hubert-ctc), [Wav2Vec2 keyword spotting](docs/supported-models.md#wav2vec2-keyword-spotting), [frame classification](docs/supported-models.md#wav2vec2-frame-classification), [Wav2Vec2 XVector](docs/supported-models.md#wav2vec2-xvector), [HuBERT audio classification](docs/supported-models.md#hubert-audio-classification) | `wav2vec2`, `hubert` |
| [LASR CTC](docs/supported-models.md#lasr-ctc) | `lasr_ctc` |
| [Wav2Vec2-BERT CTC](docs/supported-models.md#wav2vec2-bert-ctc), [classification](docs/supported-models.md#wav2vec2-bert-classification), [frame classification](docs/supported-models.md#wav2vec2-bert-frame-classification), [speaker embeddings](docs/supported-models.md#wav2vec2-bert-speaker-embeddings) | `wav2vec2-bert` |
| [Wav2Vec2-Conformer encoder](docs/supported-models.md#wav2vec2-conformer-encoder), [Wav2Vec2-Conformer CTC](docs/supported-models.md#wav2vec2-conformer-ctc), [Conformer keyword spotting](docs/supported-models.md#conformer-keyword-spotting), [frame classification](docs/supported-models.md#wav2vec2-conformer-frame-classification), [speaker embeddings](docs/supported-models.md#wav2vec2-conformer-speaker-embeddings) | `wav2vec2-conformer` |
| [Data2Vec Audio CTC](docs/supported-models.md#data2vec-audio-ctc), [classification](docs/supported-models.md#data2vec-audio-classification), [frame classification](docs/supported-models.md#data2vec-audio-frame-classification), [speaker embeddings](docs/supported-models.md#data2vec-audio-speaker-embeddings) | `data2vec-audio` |
| [UniSpeech CTC](docs/supported-models.md#unispeech-ctc), [classification](docs/supported-models.md#unispeech-classification) | `unispeech` |
| [UniSpeech-SAT CTC](docs/supported-models.md#unispeech-sat-ctc), [XVector](docs/supported-models.md#unispeech-sat-xvector), [diarization](docs/supported-models.md#unispeech-sat-diarization), [classification](docs/supported-models.md#unispeech-sat-classification) | `unispeech-sat` |
| [Kyutai Speech-to-Text](docs/supported-models.md#kyutai-speech-to-text) | `kyutai_speech_to_text` |
| NVIDIA Nemotron ASR Streaming | `nemotron_asr_streaming` |
| Parakeet CTC, RNN-T, and TDT | `parakeet_ctc`, `parakeet_rnnt`, `parakeet_tdt` |
| [MPNet encoder](docs/supported-models.md#mpnet-encoder) | `mpnet` |
| MPT | `mpt` |
| Muse Glimmer | `muse_glimmer` |
| MusicGen and MusicGen Melody | `musicgen`, `musicgen_melody`, `musicgen_decoder`, `musicgen_melody_decoder` |
| MVP | `mvp` |
| Nanbeige 4.2 | `nanbeige` |
| NanoChat | `nanochat` |
| [Nyströmformer](docs/supported-models.md#nystromformer) | `nystromformer` |
| Nemotron / NAS / H / H Puzzle / Omni / Parse / Labs Diffusion | `nemotron-nas`, `nemotron_h`, `nemotron_parse`, `nemotron_h_puzzle`, `nemotronh_nano_omni_reasoning_v3`, `nemotron_labs_diffusion`, `nemotron` |
| OLMo / OLMo 2 / 3 / Hybrid / OLMoE / FlexOlmo | `olmo`, `olmo2`, `olmo3`, `olmo_hybrid`, `olmoe`, `flex_olmo` |
| OmniASR encoder-decoder | `omniasr` |
| [OmniASR CTC](docs/supported-models.md#omniasr-ctc) | `omniasr_ctc` |
| OpenAI GPT / GPT-2 / GPT-SW3 | `gpt2`, `openai-gpt`, `gpt-sw3` |
| OpenVLA | `openvla` |
| OPT | `opt` |
| Ouro | `ouro` |
| Ovis 1.6 / 2 / 2.5 / 2.6 MoE / 2.6 Next | `ovis`, `ovis2`, `ovis2_5`, `ovis2_6_moe`, `ovis2_6_next` |
| PaddleOCR-VL | `paddleocr_vl` |
| PaliGemma and PaliGemma 2 | `paligemma` |
| [Pix2Struct TextCaps and DocVQA](docs/supported-models.md#pix2struct) | `pix2struct` |
| [Grounding DINO Tiny](docs/supported-models.md#grounding-dino) | `grounding-dino` |
| [Donut CORD and DocVQA](docs/supported-models.md#donut), [Nougat Small and Base](docs/supported-models.md#nougat) | `donut` |
| PanGu-α | `gpt_pangu` |
| PLaMo 3 | `plamo3` |
| Param-2 MoE | `param2moe` |
| Pegasus | `pegasus` |
| Persimmon | `persimmon` |
| Phi 1-4 / Phi MoE | `phi`, `phi3`, `phi3_v`, `phi3small`, `phi4mm`, `phimoe`, `phi4_multimodal` |
| ProphetNet | `prophetnet` |
| Qwen 1-4 / 3.5 / 3.6 / 3.8 / MoE / Next | `qwen`, `qwen2`, `qwen2_moe`, `qwen3`, `qwen3_moe`, `qwen3_next`, `qwen3_5`, `qwen3_5_text`, `qwen3_5_moe`, `qwen3_5_moe_text`, `qwen4`, `qwen4_text`, `qwen4_moe`, `qwen4_moe_text`, `qwen4_dense`, `qwen4_dense_text`, `qwen4moe`, `qwen4dense`, `qwen4_exp`, `qwen4_exp_text` |
| Qwen 2 / 2.5 / 3 VL / 3 VL MoE | `qwen2_vl`, `qwen2_vl_text`, `qwen2_5_vl`, `qwen2_5_vl_text`, `qwen3_vl`, `qwen3_vl_moe` |
| Qwen 2.5 / 3 Omni | `qwen2_5_omni`, `qwen3_omni_moe` |
| Qwen-Drive 1.0 | `qwen_drive` |
| [Audio Spectrogram Transformer (classification and features)](docs/supported-models.md#audio-spectrogram-transformer) | `audio-spectrogram-transformer` |
| [Audio Flamingo 3](docs/supported-models.md#audio-flamingo-3) | `audioflamingo3` |
| [Music Flamingo](docs/supported-models.md#music-flamingo) | `musicflamingo` |
| Qwen2-Audio | `qwen2_audio` |
| RecursiveSI Flint | `flint` |
| RefinedWeb | `refinedWeb`, `refinedWebModel` |
| Reformer | `reformer` |
| [Ricursive Ripple](https://huggingface.co/ricursiveAI/Ripple-65B-Preview) ([cached generation](docs/ricursive-cached-generation.md)) | `ricursive` |
| RoBERTa / PreLayerNorm | `roberta`, `roberta-prelayernorm` |
| RoFormer | `roformer` |
| RWKV | `rwkv` |
| Sarvam MoE / MLA | `sarvam_moe`, `sarvam_mla` |
| Seed-OSS | `seed_oss` |
| [SenseNova-Loop 9B](https://github.com/OpenSenseNova/SenseNova-Loop) | `sensenova_loop` |
| SmolLM3 | `smollm3` |
| SmolVLM | `smolvlm` |
| Solar Open / Open 2 | `solar_open`, `solar_open2` |
| Spark 2.5 | `spark2_5` |
| StableLM | `stablelm`, `stablelm_epoch` |
| StarCoder2 | `starcoder2` |
| Step-3.5-Flash | `step3p5` |
| [Step-3.7-Flash](docs/step3p7.md) | `step3p7` |
| Step-5 Preview / VL | `step5`, `step5_vl` |
| Step3-VL-10B | `step_robotics` |
| TeleChat2 | `telechat` |
| [PP-Chart2Table](docs/supported-models.md#pp-chart2table) | `pp_chart2table` |
| [PP-FormulaNet](docs/supported-models.md#pp-formulanet) | `pp_formulanet` |
| [DINOv2 Small features and ImageNet classification](docs/supported-models.md#dinov2-small) | `dinov2` |
| [DINOv2 Small with registers, features, backbone and ImageNet classification](docs/supported-models.md#dinov2-small) | `dinov2_with_registers` |
| [DINOv3 ViT Small](docs/supported-models.md#dinov3-vit-small) | `dinov3_vit` |
| [DINOv3 ConvNeXt Tiny](docs/supported-models.md#dinov3-convnext-tiny) | `dinov3_convnext` |
| [I-JEPA ViT-H/14](docs/supported-models.md#i-jepa-vit-h14) | `ijepa` |
| [ViT-MSN Small](docs/supported-models.md#vit-msn-small) | `vit_msn` |
| [V-JEPA 2 ViT-L/16](docs/supported-models.md#v-jepa-2-video-features), [TimeSformer Base](docs/supported-models.md#timesformer-video-features) | `vjepa2` |
| [BEiT Base features and classification](docs/supported-models.md#beit-base), [masked BEiT](docs/supported-models.md#masked-beit), [DiT RVL-CDIP](docs/supported-models.md#dit-rvl-cdip) | `beit` |
| [FNet encoder](docs/supported-models.md#fnet-encoder) | `fnet` |
| [FocalNet Tiny classification, features and masked reconstruction](docs/supported-models.md#focalnet-tiny) | `focalnet` |
| [ConvNeXt Tiny classification and features](docs/supported-models.md#convnext-tiny) | `convnext` |
| [Hiera Tiny features and classification](docs/supported-models.md#hiera-tiny), [Hiera Tiny MAE](docs/supported-models.md#hiera-tiny-mae) | `hiera` |
| [SwiftFormer L3](docs/supported-models.md#swiftformer-l3) | `swiftformer` |
| [ConvNeXt V2 Tiny features and classification](docs/supported-models.md#convnext-v2-tiny) | `convnextv2` |
| [Data2Vec Vision Base](docs/supported-models.md#data2vec-vision-base) | `data2vec-vision` |
| [DeiT Tiny Distilled features and classification](docs/supported-models.md#deit-tiny-distilled) | `deit` |
| [VideoMAE Base](docs/supported-models.md#videomae-video-classification), [VideoMAE features](docs/supported-models.md#videomae-features), [VideoMAE reconstruction](docs/supported-models.md#videomae-reconstruction) | `videomae` |
| [ViViT B/16x2](docs/supported-models.md#vivit-video-classification), [video features](docs/supported-models.md#vivit-features) | `vivit` |
| [TimeSformer Base](docs/supported-models.md#timesformer-video-classification), [video features](docs/supported-models.md#timesformer-video-features) | `timesformer` |
| [ViT-MAE Base](docs/supported-models.md#vit-mae-base) | `vit_mae` |
| [CLIP ViT-B/32 and image classification](docs/supported-models.md#clip-vit-b32) | `clip` |
| [CLIP text features and projections](docs/supported-models.md#clip-text-features) | `clip_text_model` |
| [CLIP ViT-H/14 image projection](docs/supported-models.md#clip-vit-h14-image-projection) | `clip_vision_model` |
| [X-CLIP text encoder](docs/supported-models.md#x-clip-text-encoder) | `xclip_text_model` |
| [X-CLIP vision encoder](docs/supported-models.md#x-clip-vision-encoder) | `xclip_vision_model` |
| [X-CLIP Base](docs/supported-models.md#x-clip-base) | `xclip` |
| [SigLIP Base](docs/supported-models.md#siglip-base) | `siglip` |
| [SigLIP text encoder](docs/supported-models.md#siglip-text-encoder) | `siglip_text_model` |
| [SigLIP2 text encoder](docs/supported-models.md#siglip2-text-encoder) | `siglip2_text_model` |
| [SigLIP vision encoder](docs/supported-models.md#siglip-vision-encoder) | `siglip_vision_model` |
| [SigLIP2 vision encoder](docs/supported-models.md#siglip2-vision-encoder) | `siglip2_vision_model` |
| [FLAVA text](docs/supported-models.md#flava-text) | `flava_text_model` |
| [FLAVA multimodal](docs/supported-models.md#flava-multimodal) | `flava_multimodal_model` |
| [FLAVA scoring and multimodal embeddings](docs/supported-models.md#flava) | `flava` |
| [FLAVA image encoder](docs/supported-models.md#flava-image-encoder) | `flava_image_model` |
| [AltCLIP](docs/supported-models.md#altclip) | `altclip` |
| [AltCLIP Text](docs/supported-models.md#altclip-text) | `altclip_text_model` |
| [AltCLIP Vision](docs/supported-models.md#altclip-vision) | `altclip_vision_model` |
| [Chinese CLIP](docs/supported-models.md#chinese-clip) | `chinese_clip` |
| [Chinese CLIP text](docs/supported-models.md#chinese-clip-text) | `chinese_clip_text_model` |
| [Chinese CLIP vision](docs/supported-models.md#chinese-clip-vision) | `chinese_clip_vision_model` |
| [LayoutLM Base, masked language modeling, document QA, token and document classification](docs/supported-models.md#layoutlm-base) | `layoutlm` |
| [LXMERT encoder](docs/supported-models.md#lxmert-encoder), [LXMERT VQA](docs/supported-models.md#lxmert-vqa) | `lxmert` |
| [VisualBERT encoder](docs/supported-models.md#visualbert-encoder), [VisualBERT pretraining](docs/supported-models.md#visualbert-pretraining), [VisualBERT VQA](docs/supported-models.md#visualbert-vqa), [VisualBERT NLVR2](docs/supported-models.md#visualbert-nlvr2), [VisualBERT VCR](docs/supported-models.md#visualbert-vcr) | `visual_bert` |
| [LayoutLMv3 Base](docs/supported-models.md#layoutlmv3-base), [FUNSD token classification](docs/supported-models.md#layoutlmv3-funsd), [document QA](docs/supported-models.md#layoutlmv3-document-qa), [RVL-CDIP](docs/supported-models.md#layoutlmv3-rvl-cdip) | `layoutlmv3` |
| [BridgeTower retrieval, masked tokens and joint features](docs/supported-models.md#bridgetower-retrieval) | `bridgetower` |
| [ViLT encoder](docs/supported-models.md#vilt-encoder), [ViLT VQA](docs/supported-models.md#vilt-vqa), [ViLT NLVR2](docs/supported-models.md#vilt-nlvr2), [ViLT retrieval](docs/supported-models.md#vilt-retrieval) | `vilt` |
| [GroupViT text](docs/supported-models.md#groupvit-text) | `groupvit_text_model` |
| [GroupViT vision](docs/supported-models.md#groupvit-vision) | `groupvit_vision_model` |
| [GroupViT scoring and segmentation](docs/supported-models.md#groupvit-image-text-scoring) | `groupvit` |
| [CLAP fused and unfused](docs/supported-models.md#clap) | `clap` |
| [CLIPSeg text encoder](docs/supported-models.md#clipseg-text-encoder) | `clipseg_text_model` |
| [CLIPSeg vision encoder](docs/supported-models.md#clipseg-vision-encoder) | `clipseg_vision_model` |
| [CLAP Text](docs/supported-models.md#clap-text) | `clap_text_model` |
| [CLAP Audio](docs/supported-models.md#clap-audio) | `clap_audio_model` |
| [CLIPSeg RD64 refined](docs/supported-models.md#clipseg-rd64-refined) | `clipseg` |
| [SigLIP2 Base NaFlex](docs/supported-models.md#siglip2-base-naflex) | `siglip2` |
| [ViT Base](docs/supported-models.md#vit-image-classification), [ViT Base features](docs/supported-models.md#vit-base-features) | `vit` |
| [ViT Hybrid](docs/supported-models.md#vit-hybrid) | `vit-hybrid` |
| [PVT Tiny classification and token features](docs/supported-models.md#pvt-tiny) | `pvt` |
| [PVTv2 B0 classifier and features](docs/supported-models.md#pvtv2-b0) | `pvt_v2` |
| [SegFormer B0](docs/supported-models.md#segformer-b0), [MiT-B0](docs/supported-models.md#mit-b0), [MiT-B0 features](docs/supported-models.md#mit-b0-features) | `segformer` |
| [LightGlue SuperPoint](docs/supported-models.md#lightglue-superpoint) | `lightglue` |
| [MaskFormer Swin Tiny](docs/supported-models.md#maskformer-swin-tiny) | `maskformer` |
| [Mask2Former Swin Tiny and standalone features](docs/supported-models.md#mask2former-swin-tiny) | `mask2former` |
| [UperNet ConvNeXt Tiny](docs/supported-models.md#upernet-convnext-tiny) | `upernet` |
| [SuperGlue Outdoor](docs/supported-models.md#superglue-outdoor) | `superglue` |
| [GLPN KITTI depth and features](docs/supported-models.md#glpn-kitti) | `glpn` |
| [ViTPose Base Simple](docs/supported-models.md#vitpose-base-simple), [ViTPose++ Small](docs/supported-models.md#vitpose-small) | `vitpose` |
| [ViTPose backbone](docs/supported-models.md#vitpose-backbone) | `vitpose_backbone` |
| [SAM ViT-B](docs/supported-models.md#sam-vit-b) | `sam` |
| [SAM vision encoder](docs/supported-models.md#sam-vision-encoder) | `sam_vision_model` |
| [SAM HQ ViT-B](docs/supported-models.md#sam-hq-vit-b) | `sam_hq` |
| [SAM HQ vision encoder](docs/supported-models.md#sam-hq-vision-encoder) | `sam_hq_vision_model` |
| [SAM 2.1 Hiera Tiny](docs/supported-models.md#sam-21-hiera-tiny) | `sam2_video` |
| [SAM 2.1 vision](docs/supported-models.md#sam-21-vision) | `sam2_vision_model` |
| [SegGPT ViT Large](docs/supported-models.md#seggpt-vit-large) | `seggpt` |
| [ViTMatte Small](docs/supported-models.md#vitmatte-small) | `vitmatte` |
| [DPT Large](docs/supported-models.md#dpt-large), [DPT Large ADE20K](docs/supported-models.md#dpt-large-ade20k) | `dpt` |
| [ZoeDepth NYU](docs/supported-models.md#zoedepth-nyu) | `zoedepth` |
| [Depth Anything V2 Small](docs/supported-models.md#depth-anything-v2-small) | `depth_anything` |
| [CvT-13](docs/supported-models.md#cvt-13) | `cvt` |
| [LeViT-128S](docs/supported-models.md#levit-128s) | `levit` |
| [MobileBERT](docs/supported-models.md#mobilebert-encoder) | `mobilebert` |
| [MobileViT XX-Small](docs/supported-models.md#mobilevit-xx-small), [DeepLabV3 MobileViT Small](docs/supported-models.md#deeplabv3-mobilevit-small) | `mobilevit` |
| [Swin Tiny classification and features](docs/supported-models.md#swin-tiny), [Swin Base SimMIM](docs/supported-models.md#swin-base-simmim) | `swin` |
| [Swin2SR Lightweight](docs/supported-models.md#swin2sr-lightweight) | `swin2sr` |
| [SwinV2 Tiny classification and features](docs/supported-models.md#swinv2-tiny) | `swinv2` |
| [OWL-ViT Base Patch32](docs/supported-models.md#owl-vit-base-patch32) | `owlvit` |
| [OWL-ViT text encoder](docs/supported-models.md#owl-vit-text-encoder) | `owlvit_text_model` |
| [OWL-ViT vision encoder](docs/supported-models.md#owl-vit-vision-encoder) | `owlvit_vision_model` |
| [OWLv2 Base Patch16 Ensemble](docs/supported-models.md#owlv2-base-patch16-ensemble) | `owlv2` |
| [OWLv2 text encoder](docs/supported-models.md#owlv2-text-encoder) | `owlv2_text_model` |
| [OWLv2 vision encoder](docs/supported-models.md#owlv2-vision-encoder) | `owlv2_vision_model` |
| [YOLOS Tiny](docs/supported-models.md#yolos-tiny) | `yolos` |
| [D-FINE Nano](docs/supported-models.md#d-fine-nano) | `d_fine` |
| [DEIMv2 Nano](docs/supported-models.md#deimv2-nano) | `deimv2` |
| [Table Transformer](docs/supported-models.md#table-transformer) | `table-transformer` |
| [Deformable DETR ResNet-50](docs/supported-models.md#deformable-detr-resnet-50) | `deformable_detr` |
| [Conditional DETR ResNet-50](docs/supported-models.md#conditional-detr-resnet-50) | `conditional_detr` |
| [RF-DETR Nano](docs/supported-models.md#rf-detr-nano), [RF-DETR Seg Nano](docs/supported-models.md#rf-detr-seg-nano), [features](docs/supported-models.md#rf-detr-features) | `rf_detr` |
| [LW-DETR Tiny](docs/supported-models.md#lw-detr-tiny) | `lw_detr` |
| [DAB-DETR ResNet-50](docs/supported-models.md#dab-detr-resnet-50) | `dab-detr` |
| [DETR ResNet-50](docs/supported-models.md#detr-resnet-50), [DETR panoptic](docs/supported-models.md#detr-panoptic), [DETR features](docs/supported-models.md#detr-features) | `detr` |
| [PP-DocLayoutV2](docs/supported-models.md#pp-doclayoutv2), [features](docs/supported-models.md#pp-doclayoutv2-features) | `pp_doclayout_v2` |
| [PP-DocLayoutV3 detection and features](docs/supported-models.md#pp-doclayoutv3) | `pp_doclayout_v3` |
| [PP-DocLayoutV4 detection and features](docs/supported-models.md#pp-doclayoutv4) | `pp_doclayout_v4` |
| [RT-DETR R18](docs/supported-models.md#rt-detr-r18) | `rt_detr` |
| [RT-DETRv2 R18](docs/supported-models.md#rt-detrv2-r18) | `rt_detr_v2` |
| [PP-OCRv5 mobile recognition](docs/supported-models.md#pp-ocrv5-mobile-recognition) | `pp_ocrv5_mobile_rec` |
| [PP-OCRv5 server recognition](docs/supported-models.md#pp-ocrv5-server-recognition) | `pp_ocrv5_server_rec` |
| [PP-OCRv6 small and tiny recognition](docs/supported-models.md#pp-ocrv6-small-and-tiny-recognition) | `pp_ocrv6_small_rec`, `pp_ocrv6_tiny_rec` |
| [TrOCR line OCR](docs/supported-models.md#trocr-line-ocr) and standalone decoder | `trocr_vision`, `trocr` |
| Unlimited-OCR | `unlimited_ocr`, `unlimited-ocr` |
| Voxtral | `voxtral` |
| [VibeVoice ASR](docs/supported-models.md#vibevoice-asr) | `vibevoice_asr` |
| [Voxtral Realtime](docs/supported-models.md#voxtral-realtime) | `voxtral_realtime` |
| Cohere Transcribe 2 and Nano | `cohere_asr_v2` |
| Qwen3 ASR | `qwen3_asr` |
| [Fun-ASR-Nano](docs/supported-models.md#fun-asr-nano) | `fun_asr_nano` |
| [Granite Speech 5.0 TurboCTC](docs/supported-models.md#granite-speech-50-turboctc) | `granite_speech5_ctc` |
| [SEW CTC, classification and encoder features](docs/supported-models.md#sew-ctc) | `sew` |
| [SEW-D CTC, classification and encoder features](docs/supported-models.md#sew-d-ctc) | `sew-d` |
| [WavLM encoder](docs/supported-models.md#wavlm-encoder), [WavLM CTC](docs/supported-models.md#wavlm-ctc), [WavLM XVector](docs/supported-models.md#wavlm-xvector), [WavLM sequence classification](docs/supported-models.md#wavlm-sequence-classification), [WavLM frame classification](docs/supported-models.md#wavlm-frame-classification) | `wavlm` |
| Whisper audio-to-text, standalone decoder and audio classification | `whisper` |
| T5 and FLAN-T5 | `t5` |
| [mT5](docs/supported-models.md#t5-flan-t5-and-mt5) | `mt5` |
| [UMT5](docs/supported-models.md#umt5) | `umt5` |
| [Switch Transformers](docs/supported-models.md#switch-transformers) | `switch_transformers` |
| [Longformer](docs/supported-models.md#longformer) | `longformer` |
| LongT5 Local and Transient-Global | `longt5` |
| [LED long-document summarization](docs/supported-models.md#led-long-document-summarization) | `led` |
| [Pegasus-X long-document summarization](docs/supported-models.md#pegasus-x-long-document-summarization) | `pegasus_x` |
| [MMS VITS speech synthesis](docs/supported-models.md#mms-vits-speech-synthesis) | `vits` |
| M2M100 and dense NLLB | `m2m_100` |
| [X-MOD](docs/supported-models.md#x-mod-encoder) | `xmod` |
| XGLM | `xglm` |
| [Xing4.0 (29B-A4B)](https://huggingface.co/XingChen-AGI/Xing4.0-29B-A4B) | `xing4_0` |
| XLM / XLM-RoBERTa / [XLM-RoBERTa XL](docs/supported-models.md#xlm-roberta-xl) | `xlm`, `xlm-roberta`, `xlm-roberta-xl` |
| XLNet | `xlnet` |
| xLSTM | `xlstm` |
| XVERSE | `xverse` |
| Yi | `yi` |
| Youtu-LLM | `youtu` |
| Zamba / Zamba2 | `zamba`, `zamba2` |
| ZAYA | `zaya` |
| ZDTaichu 5.0 | `zdtaichu5_0` |
<!-- model-types:end -->

</details>

See the [Qwen4 port notes](docs/qwen4.md) for the released dense and MoE layouts. GPT-QModel also supports the Molmo3 vision-language decoder (`molmo3`).

For release-specific coverage, see the [Transformers 5.23–5.25 model additions](docs/transformers5-model-ports.md#models-introduced-in-transformers-523-through-5251) and the [DeepSeek V4.1 Flash module inventory](docs/deepseek-v41-module-inventory.md).

For multimodal checkpoints, support may target the language decoder rather than
every vision/audio component. Kimi K3 / Linear requires the dedicated native-source
calibration workflow. Check the
[model notes](https://github.com/ModelCloud/GPTQModel/blob/main/docs/supported-models.md) before starting a large run.

[Browse quantized models on Hugging Face](https://huggingface.co/modelcloud/)

## Install 💾

The examples below target **8.0 development**. Start with Python 3.11+ and
a compatible PyTorch build for your hardware, then install from source in a fresh environment.

```bash
git clone https://github.com/ModelCloud/GPTQModel.git
cd GPTQModel
python -m pip install .
gptqmodel doctor
```

For **7.15.0**, run `python -m pip install gptqmodel==7.15.0` and follow the
[7.15 quickstart](https://github.com/ModelCloud/GPTQModel/blob/v7.15.0/README.md).
The [upgrade guide](docs/upgrading-to-8.md) maps existing scripts to the new API.

For image calibration or HTTP(S) image, audio, and video downloads, install
`pip install 'gptqmodel[media]'`. Use a torchvision build compatible with
your PyTorch installation. See the
[optional dependencies](docs/transformers5-model-ports.md#optional-dependencies).

PyTorch **2.15.0 or newer** is required (`torch>=2.15.0`); known-vulnerable
versions are also blocked by the [runtime safety check](https://github.com/ModelCloud/GPTQModel/blob/main/docs/torch-runtime-safety-gate.md).
Compiled package backends build and cache extensions on first use (JIT),
so install the compiler and CUDA/ROCm toolkit required by your backend. If
`sccache` is on PATH it must be **0.18.0 or later**: older sccache breaks CUDA
13.3+ kernel builds, so GPT-QModel builds without it (see
[JIT kernel builds](https://github.com/ModelCloud/GPTQModel/blob/main/docs/jit-kernel-builds.md)). HIP
builds stage their sources under the cache; see
[HIP JIT source staging](https://github.com/ModelCloud/GPTQModel/blob/main/docs/hip-jit-source-staging.md).

See [installation and optional extras](https://github.com/ModelCloud/GPTQModel/wiki/Installation-and-Quickstart)
for source installs and platform setup. Install vLLM or SGLang in a separate
environment aligned with that engine's dependency pins.

The native GGUF C++ backends live in the `gguf` extra
(`llama-cpp-python>=0.3.37`, which vendors ggml 1.0). The extra also installs
the `gguf` package, which loading a `.gguf` file through Transformers' GGUF
integration requires. `GGUF_CPP` reads the
loaded release through `ggml_version()`; ggml 1.0 adds the `F8_E4M3` tensor
type, which the native GGUF reader can dequantize.

## Quick start 🚀

### Inference 💬

Load an existing quantized checkpoint and generate text. GPT-QModel selects a
compatible installed backend for the checkpoint and your device; you can choose
an explicit backend when tuning a deployment.

```python
from gptqmodel import GPTQModel

model = GPTQModel.load(src="ModelCloud/Llama-3.2-1B-Instruct-gptqmodel-4bit-vortex-v2.5")
tokens = model.generate("Uncovering deep insights begins with", max_new_tokens=64)[0]
print(model.tokenizer.decode(tokens))
```

[Loading and inference](https://github.com/ModelCloud/GPTQModel/wiki/Loading-and-Inference)
covers backend selection, generation, and adapters. GPT-QModel requires Python
3.11+ and targets the Transformers 5.26 ABI when Transformers is installed.
Transformers is a test-only dependency (`requirements/test.txt`), not a runtime
requirement. Model definitions use package-owned ports shipped with GPT-QModel;
ports ignore checkpoint `auto_map`. Running unsupported checkpoint Python
requires both `remote=RemoteCodeConfig(model=True)` and `GPTQ_BYPASS_SAFETY_CHECKS=1`. See the
[model loading policy](docs/trust-remote-code-isolation.md) and the
[model port inventory](docs/transformers5-model-ports.md).
The [port generator](docs/transformers5-model-ports.md#vendored-transformers-families)
reads an unpacked source tree without importing Transformers.
Generation settings preserved during quantized checkpoint re-save are described
in [`docs/generation-config-round-trip.md`](docs/generation-config-round-trip.md).
Re-saving a loaded fused-expert MoE defuses the export shell and fails closed on
dropped quantization payloads; see
[`docs/quantized-moe-resave-defuse.md`](docs/quantized-moe-resave-defuse.md).
In-session QQQ kernel rehoming and cache initialization are documented in
[docs/qqq-kernel-selection.md](docs/qqq-kernel-selection.md).
[Runtime KV cache rollback](docs/runtime-cache-rollback.md) covers caller-owned
cache guards and the draft history used by IQuest Loop Coder.
QQQ's shared-memory staging of the per-group scales and the reduction-scratch
ordering are documented in
[docs/qqq-group-scale-staging.md](docs/qqq-group-scale-staging.md).
Quantized modules load their scales and other quantization buffers at the dtype
the checkpoint stores, whatever model dtype you request; see
[checkpoint buffer dtype](docs/checkpoint-and-runtime-contracts.md#4-checkpoint-buffer-dtype).

### Quantization 🗜️

Name a recipe, a model and some representative text. Defaults cover the rest:

```python
from gptqmodel import Quantize

Quantize("gptq:int4", model="Qwen/Qwen3-0.6B", data=texts).Run().save("Qwen3-0.6B-GPTQ-4bit")
```

Write out only what you want to change:

| You want | You write |
| --- | --- |
| Another method or bit width | `"awq:int4"`, `"gptq:int8"`, `"exl3:mcg@4"`, `"gguf:q4_k"` |
| No calibration data | `"rtn:int4"` and no `data=` |
| Other method settings | A config instead of the string: `GPTQConfig(bits=4, group_size=32)` |
| Different settings for parts of the model | `RecipeMix("gptq:int4", experts="gptq:int3", router=KEEP)` |

See [recipe syntax](docs/quantize-api.md) and [how to check module targets](docs/module-targets.md).
For direct control over calibration, use `GPTQModel.load(quantization=...)` followed
by `model.quantize(...)`. Load-only descriptors such as `FP8Config` describe
existing checkpoints. See [configuration formats](docs/config-serialization.md).

This complete example uses 256 streamed C4 samples as calibration text. Use text
representative of your workload; the dataset and precision settings affect the
quality of the resulting model.

```python
from datashoal.hf_compat import load_dataset
from gptqmodel import Quantize

dataset = load_dataset(
    "allenai/c4",
    data_files="en/c4-train.00001-of-01024.json.gz",
    local_only=False,
    split="train",
    streaming=True,
)
texts = [row["text"] for row in dataset.take(256)]

run = Quantize("gptq:int4", model="Qwen/Qwen3-0.6B", data=texts).Run()
run.save("Qwen3-0.6B-GPTQ-4bit")
```

To change how the text is prepared, pass a `CalibrationConfig` as `data`. It holds `dataset`,
`concat_size`, `sort` (`"desc"`), `batch_size` (`1`), `min_length` (`10`),
`concat_separator`, `attention_sink` (`[SinkTokenPolicy()]`: per-model default, on for Llama 3 GPTQ and QQQ; or `[SinkTokenPolicy(weight=...)]` to weight the sink rows in GPTQ), the EoRA
`adapter_dataset` and `spill_path`, which streams layer inputs to disk for every method. See
[the calibration API](https://github.com/ModelCloud/GPTQModel/blob/main/docs/calibration-config.md).

The [end-to-end guide](https://github.com/ModelCloud/GPTQModel/blob/main/docs/quantization-guide.md) covers other methods,
calibration, saving, reloading, and validation.
For Apple silicon, use the [native MLX workflow](https://github.com/ModelCloud/GPTQModel/blob/main/docs/mlx-runtime.md).

### Continuous decoding with a native KV cache

For a supported text decoder on one CPU or GPU, submit requests to a
background worker. Keep the model in evaluation mode without CPU offload hooks. On a multi-GPU host, load on one device such as
`placement=PlacementConfig(device="cuda:0")`. The futures return only the newly generated token IDs.

```python
from gptqmodel import BatchConfig, KVCacheConfig, RadixConfig

kv = KVCacheConfig(backend="paged", tokens_per_page=16, radix=RadixConfig(max_pages=256))
with model.continuous_batcher(batching=BatchConfig(batch=8), kv=kv) as batcher:
    first = batcher.submit([1, 42, 73], max_new_tokens=32, eos_token_ids=[2])
    second = batcher.submit([1, 42, 91], max_new_tokens=16, eos_token_ids=[2])
    first_tokens = first.result()
    second_tokens = second.result()
```

Replace the example IDs with IDs from your tokenizer. These short prompts
illustrate concurrent submission. For a worked example that reuses two
complete pages, see [prefix reuse and manual scheduling](docs/continuous-decoding.md).
The guide also covers multimodal requests and model-specific outputs.

#### KV caching

Paging stores KV in fixed-size blocks. Radix matching lets requests on the
same dispatcher share complete pages and fork matching dense prefixes.
Pass `kv=KVCacheConfig(backend="paged", radix=RadixConfig(), quantization=SealKVConfig())`
to select prefix reuse and SealKV K4V4 on supported text decoders. Omit
`quant` for dense storage or omit `radix` to disable reuse. Use `batcher.cache_stats()` to see hits,
reused tokens, evictions and storage savings.
[KV caching, configuration and examples](docs/continuous-decoding.md#kv-caching)

### Standalone 4-bit conversion and inference

Use the standalone PyTorch API to convert a local dense Llama checkpoint and run it on one CPU or CUDA device. Choose a new destination path for each conversion. The standalone wheel installs PyTorch and DataShoal, with no Transformers requirement. Call `gptqmodel_torch.supported_model_types()` for the current registry and see the standalone coverage report for model variants and verification. [Standalone coverage](docs/standalone-transformers-coverage.md)

```python
from gptqmodel_torch import load_checkpoint
from gptqmodel_torch.checkpoint import quantize_checkpoint

quantize_checkpoint(src="dense-model", dst="model-int4", group_size=128)
model = load_checkpoint(src="model-int4", device="cpu")
with model.continuous_batcher(page_size=16) as batcher:
    first = batcher.submit([1, 42, 17], max_new_tokens=12)
    second = batcher.submit([1, 42, 31], max_new_tokens=8)
    print(first.result(), second.result())
```

Without calibration data, conversion uses asymmetric groupwise round-to-nearest. The default `"gemm"` selects the AWQ storage layout. For calibrated GPTQ, supply `calibration_data` and select `"gptq"` or `"gptq_v2"`. For compatible existing checkpoints, `load_checkpoint()` reads the packed weights directly. The standalone API takes token IDs and, for supported vision models, preprocessed pixel tensors. The checkpoint's tokenizer and processor can run separately.

For the next example, set `representative_token_sequences` to unpadded token ID sequences from the source tokenizer. Supported calibration families include Llama, Mistral, Ministral 3, Qwen2, Qwen3, Gemma 2, and OLMo 3. Calibration runs on CPU, collects each projection group's activations, and replays the quantized groups in order. It accepts an iterable of token sequences or rectangular batches of token IDs.

```python
quantize_checkpoint(
    src="dense-llama",
    dst="llama-gptq",
    checkpoint_format="gptq_v2",
    calibration_data=representative_token_sequences,
    group_size=128,
    desc_act=True,
)
```

### What to tune next 🔧

- **Refine GPTQ or AWQ codes.** Set `drq=True` on a compatible calibrated
  config to try [DRQ](docs/drq.md). Compare against the base recipe on
  held-out data. The saved layout and inference kernels stay the same.
- **Quality versus size:** Start from a supported recipe, then compare bit widths
  and group sizes. Use mixed precision or exclusions for sensitive layers rather
  than assuming one configuration suits the whole model.
- **Scales:** GPTQ, GPTAQ and FOEM choose scales with an
  [input-weighted search](docs/input-weighted-scale-search.md) by default at up to 4 bits.
  Set `mse=0` for faster quantization. EXL3 has its own [solver settings](docs/exl3-solver-settings.md).
- **Calibration:** Choose representative text and enough examples to cover your
  use case. MoE and multimodal models may need specialized data preparation.
- **Memory and recovery:** Configure multi-GPU placement and offload before a
  large run, and use checkpoint/resume where supported. A CPU-offloaded
  placement also changes the autograd context `generate()` uses; see
  [generate on a CPU-offloaded model](docs/generate-cpu-offload-autograd.md).
- **Deployment:** Reload the saved checkpoint, evaluate it, and verify its format
  in the intended engine. A successful native load is not an external-engine
  compatibility guarantee.

See the [configuration reference](https://github.com/ModelCloud/GPTQModel/wiki/QuantizeConfig-Reference)
and [quantization recipes](https://github.com/ModelCloud/GPTQModel/blob/main/docs/quantization-guide.md) for the available controls.

## Guides and reference 🧭

| Task | Documentation |
| --- | --- |
| Choose precision, format, and backend | [Quantization recipes](https://github.com/ModelCloud/GPTQModel/blob/main/docs/quantization-guide.md) · [Support matrix](https://github.com/ModelCloud/GPTQModel/blob/main/docs/support-matrix.md) |
| Tune normalization after quantization | [Norm tuning internals](docs/norm-teacher-loading.md) · [Norm-tuning scratch](docs/kernel-scratch-lifecycle.md#norm-tuning-distillation-scratch) |
| Configure mixed precision and advanced options | [Configuration reference](https://github.com/ModelCloud/GPTQModel/wiki/QuantizeConfig-Reference) · [Protocols](https://github.com/ModelCloud/GPTQModel/blob/main/docs/quantization_protocol.md) |
| Trace GPTQ grid fitting and reuse | [GPTQ quantizer grid cache](docs/gptq-quantizer-grid-cache.md) |
| Quantize large or MoE models | [Multi-GPU and memory](https://github.com/ModelCloud/GPTQModel/blob/main/docs/multi_gpu_quantization.md) · [MoE and multimodal](https://github.com/ModelCloud/GPTQModel/wiki/Multimodal-and-MoE-Models) |
| Select and tune execution backends | [Typed backend configuration](https://github.com/ModelCloud/GPTQModel/blob/main/docs/backend-selection.md), [kernel and thread reference](https://github.com/ModelCloud/GPTQModel/blob/main/docs/kernel-config.md) · [Machete asymmetric zero points](https://github.com/ModelCloud/GPTQModel/blob/main/docs/machete-asymmetric-zero-point.md) · [GPTQ Marlin asymmetric zero points](https://github.com/ModelCloud/GPTQModel/blob/main/docs/gptq-marlin-asymmetric-selection.md) · [GPTQ CUDA decode and small-M dispatch](docs/triton-dispatch.md) · [Gated delta triangular solve](docs/gated-delta-triangular-solve.md) · [Quantization triangular solves](docs/triangular-solve.md) |
| Resume a job | [Checkpoint and resume](https://github.com/ModelCloud/GPTQModel/blob/main/checkpoint.md) · [Resumable EXL3](https://github.com/ModelCloud/GPTQModel/blob/main/docs/exl3-durable-execution.md) |
| Export a dense or MLX checkpoint | [Dense dequantization](https://github.com/ModelCloud/GPTQModel/blob/main/docs/checkpoint-interop.md#7-dense-dequantization-with-dequantize_model) · [MLX conversion](https://github.com/ModelCloud/GPTQModel/blob/main/docs/mlx-runtime.md) |
| Identify packed GPTQ token tables | [Embedding resolution proposal](docs/gptq-embedding-resolution.md) |
| Check a checkpoint's key layout on reload | [Checkpoint key layout](https://github.com/ModelCloud/GPTQModel/blob/main/docs/checkpoint-interop.md#13-checkpoint-key-layout-source-renames-are-idempotent) |
| Recover accuracy or fine-tune | [EoRA](https://github.com/ModelCloud/GPTQModel/blob/main/docs/eora/README.md) · [PEFT/LoRA](https://github.com/ModelCloud/GPTQModel/blob/main/docs/peft.md) · [GSQ](https://github.com/ModelCloud/GPTQModel/wiki/GSQ) · [RCO](https://github.com/ModelCloud/GPTQModel/wiki/GSQ#non-uniform-bit-allocation-rco) |
| Evaluate quality and performance | [Evaluation](https://github.com/ModelCloud/GPTQModel/wiki/Evaluation) · [Benchmark methodology](https://github.com/ModelCloud/GPTQModel/blob/main/docs/benchmark-methodology.md) |
| Serve an OpenAI-compatible API | [Serving guide](https://github.com/ModelCloud/GPTQModel/wiki/Serving) · [Security](https://github.com/ModelCloud/GPTQModel/blob/main/docs/openai-server-exposure.md) |
| Add a model or inspect its plan | [Module-plan guide](https://github.com/ModelCloud/GPTQModel/blob/main/docs/module-plan-guide.md) · [Tree resolution](https://github.com/ModelCloud/GPTQModel/blob/main/docs/model-tree-resolution.md) · [Leaf coverage](https://github.com/ModelCloud/GPTQModel/blob/main/docs/module-tree-leaf-coverage.md) · [Developer guide](https://github.com/ModelCloud/GPTQModel/wiki/Developer-Guide) |
| Inspect tokenizer selection and native routes | [Tokenizer loading](docs/owned-tokenizer-lifecycle.md) |
| Load legacy remote-code models on Transformers 5 | [Transformers 5 compatibility](https://github.com/ModelCloud/GPTQModel/blob/main/docs/transformers-5-compat.md#k-native-loads-run-the-pre-load-hook-one-legacy-generate-adapter-issue-4121-items-2-3) |
| Diagnose runtime issues | [Troubleshooting](https://github.com/ModelCloud/GPTQModel/wiki/Troubleshooting-and-FAQ) · [Concurrency](https://github.com/ModelCloud/GPTQModel/blob/main/docs/concurrency.md) · [Thread caps](https://github.com/ModelCloud/GPTQModel/blob/main/docs/thread-caps.md) · [Device pool intra-op budget](https://github.com/ModelCloud/GPTQModel/blob/main/docs/device-thread-pool-intraop-budget.md) |
| Validate the CUDA CI and source release runtime | [CI runtime and publication gates](docs/ci-runtime.md) |
| Inspect ExLlamaV2 dense prefill | [Packed coefficient range](docs/exllamav2-descriptor-lifecycle.md#cuda-prefill-coefficient-range) |
| Inspect ExLlamaV2 fused operands | [Fused-view binding and act-order staging](docs/kernel-scratch-lifecycle.md#exllamav2-fused-view-binding-and-act-order-staging) |
| Reuse cross-layer KV (Hymba) | [Shared KV cache contract](https://github.com/ModelCloud/GPTQModel/blob/main/docs/looper-shared-kv-cache.md) |

Kernel contracts, implementation flows, and focused technical notes are in the
[documentation index](https://github.com/ModelCloud/GPTQModel/blob/main/docs/README.md), not repeated on this page.

## Quality: GPTQ 4-bit evaluation 🏆

Quantization quality depends on the source model, recipe, and calibration data.
The Vortex collection provides GPTQ examples; the charts below illustrate selected
evaluations, not a guarantee for every supported model or method.

[ModelCloud quantized Vortex models](https://huggingface.co/collections/ModelCloud/vortex-673743382af0a52b2a8b9fe2)

<img src=https://github.com/user-attachments/assets/c1b89394-f8f6-44e5-9949-bef15a124723 width="51%"> <img src=https://github.com/user-attachments/assets/23901236-10c5-4435-ac2f-06cf2e097f1e width="47%">

## Organizations and projects using GPT-QModel 🌐

Selected public references include Hugging Face, Intel, NVIDIA, Alibaba Cloud,
Fujitsu, and IBM Research.
This is not an exhaustive customer list.

## Contributors and sponsors 🤝

### Contributions welcome 🛠️

We welcome all contributors, including people working with human-guided AI
agents. Code, model and hardware support, documentation, bug reports, reviews,
and testing all help move GPT-QModel forward. See the
[developer guide](https://github.com/ModelCloud/GPTQModel/wiki/Developer-Guide)
to get started. AI agents must follow the
[issue-claim security gate](docs/issue-claim-security-screen.md) before claiming work.

### Support ongoing development 💛

Supporting a wide range of hardware and models requires continuous CI testing,
accuracy validation, and compatibility work. That takes substantial compute and
AI-agent tokens. Contributions of compute, model/API credits, or financial
support of any size help sustain project maintenance and future development.

Interested in sponsoring? [Message Qubitium on X](https://x.com/Qubitium).
If you find GPT-QModel useful, sending even a couple of dollars through X is
also appreciated. Ongoing sponsors will be credited on this README page.

## License 📜

GPT-QModel is licensed under [Apache-2.0](https://github.com/ModelCloud/GPTQModel/blob/main/LICENSE). The optional, JIT-loaded
Swordfish kernel is [AGPL-3.0-or-later](https://github.com/ModelCloud/GPTQModel/blob/main/licenses/SWORDFISH).

Model ports keep the copyright headers, notices and licenses of the code they
derive from; see the [model port inventory](docs/transformers5-model-ports.md).

## Attributions and citations 📚

Many of GPT-QModel’s model implementations adapt code from Hugging Face Transformers. We credit the Transformers authors and contributors. See the [upstream model implementations](https://github.com/huggingface/transformers/tree/v5.26.0/src/transformers/models) and Wolf et al. (2020), [*Transformers: State-of-the-Art Natural Language Processing*](https://aclanthology.org/2020.emnlp-demos.6/).

The in-tree tokenizer and expert defusing implementations build on work by the ModelCloud authors and contributors of [Tokenicer](https://github.com/ModelCloud/Tokenicer) and [Defuser](https://github.com/ModelCloud/Defuser).

GPT-QModel builds on the research and open-source projects below. Please cite
GPT-QModel and the methods you use; full author lists, BibTeX, and attribution
details are available in the [citation reference](docs/citations.md).

<details>
<summary>Cite GPT-QModel (BibTeX)</summary>

```bibtex
@misc{qubitium2024gptqmodel,
  author = {ModelCloud.ai and qubitium@modelcloud.ai},
  title = {GPT-QModel},
  year = {2024},
  howpublished = {\url{https://github.com/ModelCloud/GPTQModel}}
}
```

</details>

| Work | Authors / project | Paper or reference |
| --- | --- | --- |
| GPT-QModel | ModelCloud.ai and contributors | [Project](https://github.com/ModelCloud/GPTQModel) |
| [GPTQ](https://github.com/ModelCloud/GPTQModel/wiki/GPTQ) | Elias Frantar et al., IST-DASLab | [Paper](https://arxiv.org/abs/2210.17323) |
| [ADMM-Q](docs/admmq.md) | Ryan Lucas et al., MIT | [Paper](https://arxiv.org/abs/2605.11222) · [Code](https://github.com/mazumder-lab/admm-q) |
| [AQLM](docs/aqlm.md) | Vage Egiazarian, Andrei Panferov, Denis Kuznedelev, Elias Frantar, Artem Babenko, and Dan Alistarh | [Paper](https://arxiv.org/abs/2401.06118v4) · [Code](https://github.com/Vahe1994/AQLM) |
| [SignRound](docs/signround.md) | Wenhua Cheng, Weiwei Zhang, Haihao Shen, Yiyang Cai, Xin He, Kaokao Lv, and Yi Liu | [Paper](https://arxiv.org/abs/2309.05516v5) · [Code](https://github.com/intel/auto-round) |
| [QuantEase](docs/quantease.md) | Kayhan Behdin, Ayan Acharya, Aman Gupta, Qingquan Song, Siyu Zhu, Sathiya Keerthi, and Rahul Mazumder | [Paper](https://arxiv.org/abs/2309.01885v2) · [Code](https://github.com/linkedin/QuantEase) |
| [OSTQuant](docs/ostquant.md) | Xing Hu et al., ICLR 2025 | [Paper](https://arxiv.org/abs/2501.13987) · [Code](https://github.com/BrotherHappy/OSTQuant) |
| [TSGO](docs/tsgo.md) | Junhan Kim, Gukryeol Lee, Seungwoo Son, Jeewook Kim, Yongkweon Jeon | [Paper](https://arxiv.org/abs/2602.02126) · [ICASSP 2026](https://doi.org/10.1109/ICASSP55912.2026.11464464) |
| [OmniQuant](docs/omniquant.md) | Wenqi Shao, Mengzhao Chen, Zhaoyang Zhang, Peng Xu, Lirui Zhao, Zhiqian Li, Kaipeng Zhang, Peng Gao, Yu Qiao, and Ping Luo | [Paper](https://arxiv.org/abs/2308.13137v3) · [Code](https://github.com/OpenGVLab/OmniQuant) |
| [SqueezeLLM](docs/squeezellm.md) | Sehoon Kim, Coleman Hooper, Amir Gholami, Zhen Dong, Xiuyu Li, Sheng Shen, Michael W. Mahoney, and Kurt Keutzer | [Paper](https://arxiv.org/abs/2306.07629v4) · [Code](https://github.com/SqueezeAILab/SqueezeLLM) |
| [SliM-LLM](docs/slim-llm.md) | Wei Huang, Haotong Qin, Yangdong Liu, Yawei Li, Qinshuo Liu, Xianglong Liu, Luca Benini, Michele Magno, Shiming Zhang, and Xiaojuan Qi | [Paper](https://arxiv.org/abs/2405.14917v2) · [Code](https://github.com/Aaronhuang-778/SliM-LLM) |
| [SpQR](docs/spqr.md) | Tim Dettmers, Ruslan Svirschevski, Vage Egiazarian, Denis Kuznedelev, Elias Frantar, Saleh Ashkboos, Alexander Borzunov, Torsten Hoefler, and Dan Alistarh | [Paper](https://arxiv.org/abs/2306.03078) · [Code](https://github.com/Vahe1994/SpQR) |
| [VQRound](docs/vqround.md) | Yuli Zhou, Qingxuan Chen, Luca Benini, Guolei Sun, and Yawei Li | [Paper](https://arxiv.org/abs/2602.02151v1) · [Code](https://github.com/zhoustan/VQRound) |
| [TesseraQ](docs/tesseraq.md) | Yuhang Li and Priyadarshini Panda | [Paper](https://arxiv.org/abs/2410.19103v1) · [Code](https://github.com/Intelligent-Computing-Lab-Panda/TesseraQ) |
| [Iterative-GPTQ](docs/iterative-gptq.md) | Junhao Zhang | [Paper](https://doi.org/10.5281/zenodo.25743846) · [Code](https://github.com/bryanzhang/Iterative-GPTQ) |
| [JointQ](docs/jointq.md) | Keiji Kimura and Yuma Ichikawa, Fujitsu Limited | [Paper](https://arxiv.org/abs/2611.20384) · [Code](https://github.com/FujitsuResearch/OneCompression) |
| [MagR](docs/magr.md) | Aozhong Zhang, Naigang Wang, Yanxia Deng, Xin Li, Zi Yang, and Penghang Yin | [Paper](https://arxiv.org/abs/2406.00800v2) · [NeurIPS 2024](https://doi.org/10.52202/079017-2702) · [Code](https://github.com/AozhongZhang/MagR) |
| [Astro](docs/astro.md) | Xi Chen, Ming Li, Junxi Li, Changsheng Li, Peisong Wang, Lizhong Ding, Ye Yuan, and Guoren Wang | [Paper](https://arxiv.org/abs/2602.07596v1) |
| [OSAQ](docs/osaq.md) | Zhikai Li, Zhen Dong, Xuewen Liu, Jing Zhang, and Qingyi Gu | [Paper](https://arxiv.org/abs/2605.04738v2) · [ICML 2026](https://proceedings.mlr.press/v306/li26aj.html) |
| [Qronos](docs/qronos.md) | Shihao Zhang, Haoyu Zhang, Ian Colbert, and Rayan Saab | [Paper](https://arxiv.org/abs/2505.11695v3) · [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/8d22a09f18d9fc85dcbe6f482e13e1d7-Abstract-Conference.html) · [Code](https://github.com/i-colbert/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/qronos.py) |
| [QESC / EAC-MoE](docs/qesc.md) | Yuanteng Chen, Yuantian Shao, Peisong Wang, and Jian Cheng | [Paper](https://arxiv.org/abs/2508.01625v1) · [ACL 2025](https://aclanthology.org/2025.acl-long.633/) |
| [DRQ](docs/drq.md) | Yanlong Zhao, Xiaoyuan Cheng, Huihang Liu, Baihua He, Xinyu Zhang, Harrison Bo Hua Zhu, Wenlong Chen, Li Zeng, and Zhuo Sun | [Paper](https://arxiv.org/abs/2610.11226v1) |
| [QEP](docs/onecompression-ptq.md#qep-and-residual-lpcd) | Yamato Arai and Yuma Ichikawa, NeurIPS 2025 | [Paper](https://arxiv.org/abs/2504.09629) · [OneCompression](https://github.com/FujitsuResearch/OneCompression) |
| [LPCD](docs/onecompression-ptq.md#alternating-lpcd) | Yuma Ichikawa, Yudai Fujimoto, and Akira Sakai | [Paper](https://arxiv.org/abs/2512.01546) |
| [MDBF](docs/onecompression-ptq.md#mdbf) | Yuma Ichikawa, Yoshihiko Fujisawa, Yudai Fujimoto, Akira Sakai, and Katsuki Fujisawa | [Paper](https://arxiv.org/abs/2512.24545) |
| [AWQ](https://github.com/ModelCloud/GPTQModel/wiki/AWQ) | Ji Lin et al. | [Paper](https://arxiv.org/abs/2306.00978) |
| [Paro](https://github.com/ModelCloud/GPTQModel/wiki/ParoQuant) | Yesheng Liang et al., Z-Lab | [Paper](https://openreview.net/forum?id=1USeVjsKau) · [Code](https://github.com/z-lab/paroquant) |
| [MACaQ](https://github.com/ModelCloud/GPTQModel/blob/main/docs/macaq.md) | Lorenz K. Muller et al., Huawei CSL | [Paper](https://arxiv.org/abs/2611.10649) · [Code](https://github.com/huawei-csl/MACaQ) |
| [SINQ](docs/sinq.md) | Lorenz K. Muller et al., Huawei CSL | [Paper](https://arxiv.org/abs/2509.22944) · [Code](https://github.com/huawei-csl/SINQ) |
| [TWLA](docs/twla.md) | Zhixiong Zhao et al., Houmo AI | [Paper](https://arxiv.org/abs/2606.13054) · [Code](https://github.com/Kishon-zzx/TWLA) |
| [LLVQ](docs/llvq.md) | Tycho F. A. van der Ouderaa, Mart van Baalen, Paul Whatmough, and Markus Nagel | [Leech Lattice Vector Quantization for Efficient LLM Compression](https://arxiv.org/abs/2603.11021) |
| [QQQ](https://github.com/ModelCloud/GPTQModel/wiki/QQQ) | Ying Zhang et al., Meituan | [Paper](https://arxiv.org/abs/2406.09904) |
| [VPTQ](https://github.com/ModelCloud/GPTQModel/wiki/VPTQ) | Yifei Liu et al., Microsoft | [Paper](https://arxiv.org/abs/2409.17066) · [Code](https://github.com/microsoft/VPTQ) |
| [GGUF](https://github.com/ModelCloud/GPTQModel/wiki/GGUF) / llama.cpp | Georgi Gerganov and ggml-org contributors | [Project](https://github.com/ggml-org/llama.cpp) |
| [ExLlama V3 / EXL3](https://github.com/ModelCloud/GPTQModel/wiki/EXL3) | turboderp and contributors, AlexBrandes (original Q4NX), Qubitium (Q4NX 3.5 bpw extension) | [Project](https://github.com/turboderp-org/exllamav3) · [Native CUDA dispatch](docs/exl3-native-decode.md) · [Source credits](gptqmodel/exllamav3/CREDITS.md) |
| [LeapQuant](docs/leapquant.md) | Yi Pan et al., UC Berkeley | [Paper](https://arxiv.org/abs/2609.38166) · [Code](https://github.com/leapquant/LeapQuant) |
| [SealKV](docs/turboquant.md#sealkv) | Lijie Yang, Tri Dao, Ravi Netravali, Rajarshi Saha, and Muhammed Fatih Balın | [SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference](https://arxiv.org/abs/2612.02036) |
| [SealKV QK-Balanced Rate](docs/sealkv-k2v2-research.md#checkpoint-only-balancing-of-rope-pairs), [two-direction fit](docs/sealkv-k2v2-research.md#value-contrast-rate-2) | Qubitium | |
| [TurboQuant](docs/turboquant.md) | Amir Zandieh et al. | [Paper](https://arxiv.org/abs/2504.19874) |
| QTIP (trellis foundation for EXL3 and CPTC) | Albert Tseng, Qingyao Sun, David Hou, and Christopher De Sa | [Paper](https://arxiv.org/abs/2406.11235) · [Code](https://github.com/Cornell-RelaxML/qtip) |
| [CPTC](docs/cptc.md) | Muhammed Fatih Balın | [Paper](https://arxiv.org/abs/2611.22019) |
| [FITQ](docs/fitq.md) | Morrowmake | [Specification](https://github.com/Morrowmake/fitq) |
| [CDQuant](docs/cdquant.md) | Pranav Ajit Nair and Arun Sai Suggala, NeurIPS 2024 Compression Workshop | [Paper](https://arxiv.org/abs/2406.17542) |
| [RPTQ](docs/rptq.md) | Zhihang Yuan, Lin Niu, Jiawei Liu, Wenyu Liu, Xinggang Wang, Yuzhang Shang, Guangyu Sun, Qiang Wu, Jiaxiang Wu, and Bingzhe Wu | [Paper](https://arxiv.org/abs/2304.01089v4) · [Code](https://github.com/hahnyuan/RPTQ4LLM) |
| [KronQ](docs/kronq.md) | Donghyun Lee, Yuhang Li, Ruokai Yin, and Priyadarshini Panda | [Paper](https://arxiv.org/abs/2607.07964) · [Code](https://github.com/Intelligent-Computing-Lab-Panda/KronQ) |
| [OWQ](docs/owq.md) | Changhun Lee, Jungyu Jin, Taesu Kim, Hyungjun Kim, and Eunhyeok Park | [Paper](https://arxiv.org/abs/2306.02272v4) · [Code](https://github.com/xvyaward/owq) |
| [MixLLM](docs/mixllm.md) | Zhen Zheng, Xiaonan Song, and Chuanjie Liu | [Paper](https://arxiv.org/abs/2412.14590v2) · [Code](https://github.com/microsoft/MixLLM) |
| [QUIK](docs/quik.md) | Saleh Ashkboos, Ilia Markov, Elias Frantar, Tingxuan Zhong, Xincheng Wang, Jie Ren, Torsten Hoefler, and Dan Alistarh | [Paper](https://arxiv.org/abs/2310.09259v2) · [Code](https://github.com/IST-DASLab/QUIK) |
| [ReCast](docs/recast.md) | Zi Yang, Naigang Wang, and Penghang Yin | [Paper](https://arxiv.org/abs/2612.19368) |
| [AAAC](docs/aaac.md) | Beshr IslamBouli and David Jin | [Paper](https://arxiv.org/abs/2605.08692v2) |
| [AffineQuant](docs/affinequant.md) | Yuexiao Ma, Huixia Li, Xiawu Zheng, Feng Ling, Xuefeng Xiao, Rui Wang, Shilei Wen, Fei Chao, and Rongrong Ji | [Paper](https://arxiv.org/abs/2403.12544v1) · [Code](https://github.com/bytedance/AffineQuant) |
| [FlatQuant](docs/flatquant.md) | Yuxuan Sun, Ruikang Liu, Haoli Bai, Han Bao, Kang Zhao, Yuening Li, Jiaxin Hu, Xianzhi Yu, Lu Hou, Chun Yuan, Xin Jiang, Wulong Liu, and Jun Yao | [Paper](https://arxiv.org/abs/2410.09426v4) · [Code](https://github.com/ruikangliu/FlatQuant) |
| [DuQuant](docs/duquant.md) | Haokun Lin, Haobo Xu, Yichen Wu, Jingzhi Cui, Yingtao Zhang, Linzhan Mou, Linqi Song, Zhenan Sun, and Ying Wei | [Paper](https://arxiv.org/abs/2406.01721v3) · [Code](https://github.com/Hsu1023/DuQuant) |
| [GPTVQ](docs/gptvq.md) | Mart van Baalen, Andrey Kuzmin, Ivan Koryakovskiy, Markus Nagel, Peter Couperus, Cedric Bastoul, Eric Mahurin, Tijmen Blankevoort, and Paul Whatmough | [Paper](https://arxiv.org/abs/2402.15319v2) · [Code](https://github.com/Qualcomm-AI-research/gptvq) |
| [FTQ](docs/ftq.md) | Feiteng Li | [Project](https://github.com/lifeiteng/FTQ) · [Citation](https://github.com/lifeiteng/FTQ/blob/main/CITATION.cff) |
| [YAQA (CPTC calibration)](docs/cptc.md#yaqa-calibration) | Albert Tseng, Zhaofeng Sun, and Christopher De Sa | [Paper](https://arxiv.org/abs/2505.22988) · [Code](https://github.com/Cornell-RelaxML/yaqa-quantization) |
| [NF28 / NF57](gptqmodel_ext/nfx/README.md) | [@Qubitium](https://github.com/Qubitium) ([X](https://x.com/qubitum)), FP32 and FP64 formats and GPT-QModel inference kernels | [Design and prior work](gptqmodel_ext/nfx/README.md#credits-and-prior-work) |
| [NF12 / NyoomFloat12](https://github.com/ModelCloud/GPTQModel/wiki/NF12) | Liberman, Fang, Zhang, Dao and Fu (Together AI) for NyoomFloat12; AlpinDale and dphnAI contributors for the tiled codec | [NyoomFloat12 paper](https://www.alphaxiv.org/abs/2610.nyoomfloat12.pdf) · [Upstream implementation](https://github.com/dphnAI/nf12) |
| [EoRA](https://github.com/ModelCloud/GPTQModel/wiki/EoRA) | Shih-Yang Liu et al., NVIDIA | [Paper](https://arxiv.org/abs/2410.21271) |
| [GSQ](https://github.com/ModelCloud/GPTQModel/wiki/GSQ) | Alireza Dadgarnia et al., IST-DASLab | [Paper](https://arxiv.org/abs/2604.18556) · [Code](https://github.com/IST-DASLab/GSQ) |
| [RCO](https://github.com/ModelCloud/GPTQModel/wiki/GSQ#non-uniform-bit-allocation-rco) | Michael Helcig and Dan Alistarh, IST-DASLab | [Paper](https://arxiv.org/abs/2605.00649) · [Code](https://github.com/IST-DASLab/RCO) |
| [GPTAQ](https://github.com/ModelCloud/GPTQModel/wiki/GPTQ) | Yuhang Li et al., Yale Intelligent Computing Lab | [Paper](https://arxiv.org/abs/2504.02692) |
| [G²PTQ](docs/g2ptq.md) | Ruikang Liu et al. | [Paper](https://arxiv.org/abs/2609.31009) |
| [GAR](https://github.com/ModelCloud/GPTQModel/wiki/Rotation-Smoothing-and-Norm-Tuning#group-aware-reordering-gar) | T. Gafni, A. Karnieli, and Y. Hanani, Intel | [Paper](https://arxiv.org/abs/2505.14638) |
| [FOEM](https://github.com/ModelCloud/GPTQModel/wiki/Rotation-Smoothing-and-Norm-Tuning#foem-and-gptaq-correction) | Xingyu Zheng et al. | [Paper](https://ojs.aaai.org/index.php/AAAI/article/view/40123) |
| [ResComp](docs/rescomp.md) | Shuaiting Li, Juncan Deng, Kedong Xu, Rongtao Deng, Hong Gu, Minghan Jiang, Haibin Shen, and Kejie Huang | [Paper](https://arxiv.org/abs/2604.07955) · [Code](https://github.com/list0830/ResComp) |
| [MoEQuant](docs/moequant.md) | Zhixuan Chen, Xing Hu, Dawei Yang, Zukang Xu, Xu Chen, Zhihang Yuan, Sifan Zhou, Jiangyong Yu | [Paper](https://arxiv.org/abs/2505.03804) · [PMLR](https://proceedings.mlr.press/v267/chen25aa.html) · [Code](https://github.com/chenzx921020/MoEQuant) |
| [FEED](docs/feed.md) | Houji Wen, Jiangyong Yu, Yuan Cheng, Zukang Xu, Zhixuan Chen, Xing Hu, Jian Yang, Jun Li, and Dawei Yang | [Paper](https://arxiv.org/abs/2612.29854v1) |
| [Norm Tweaking](https://github.com/ModelCloud/GPTQModel/wiki/Rotation-Smoothing-and-Norm-Tuning#post-quantization-norm-tuning) | Liang Li, Qingyuan Li, Bo Zhang, and Xiangxiang Chu | [Paper](https://arxiv.org/abs/2309.02784) |
| [Fast Hadamard Transform](https://github.com/ModelCloud/GPTQModel/wiki/Rotation-Smoothing-and-Norm-Tuning#hadamard-dimensions-and-implementation-selection) | Tri Dao, Dao-AILab | [Code](https://github.com/Dao-AILab/fast-hadamard-transform) |
| [Marlin](https://github.com/ModelCloud/GPTQModel/wiki/Kernel-Backends-Reference#marlin-and-caller-owned-scratch) | Elias Frantar et al. | [Paper](https://arxiv.org/abs/2408.11743) |
| [Machete](https://github.com/ModelCloud/GPTQModel/wiki/Kernel-Backends-Reference#machete) | vLLM contributors | [Code](https://github.com/vllm-project/vllm/tree/main/csrc/quantization/machete) |
| [Swordfish](https://github.com/ModelCloud/GPTQModel/wiki/Kernel-Backends-Reference#swordfish) | AlpinDale | [Article](https://blog.alpindale.net/posts/swordfish/) |
