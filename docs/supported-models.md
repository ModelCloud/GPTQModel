# Supported models

[Project overview](../README.md) · [Hardware and backend support](support-matrix.md)

The table mirrors every explicit registration in `gptqmodel.models.auto.MODEL_MAP`, including text-model and backward-compatibility aliases. GPT-QModel targets the Transformers 5.26 ABI when Transformers is installed; Transformers is a test-only dependency (`requirements/test.txt`), not a runtime requirement. Some model types have both encoder and decoder checkpoints. The checkpoint’s architecture determines which quantization path is available.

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
| mBART and mBART-50 translation, sequence classification, question answering and standalone decoder | `mbart` |
| Beam | `beam` |
| [BERT](#bert-next-sentence-prediction-and-pretraining) / BERT Generation / [Megatron-BERT](#megatron-bert-encoder) / [RemBERT](#rembert) / [RoCBert](#rocbert) | `bert`, `bert-generation`, `megatron-bert`, `rembert`, `roc_bert` |
| [BigBird](#bigbird) / BigBird-Pegasus | `big_bird`, `bigbird_pegasus` |
| [BioGPT](#biogpt) | `biogpt` |
| BitNet | `bitnet` |
| BlenderBot / BlenderBot Small | `blenderbot`, `blenderbot-small` |
| [BLIP captioning, VQA, retrieval and paired features](#blip-image-captioning) | `blip` |
| [BLIP text features](#blip-text-features) | `blip_text_model` |
| [BLIP image features](#blip-image-features) | `blip_vision_model` |
| [Kosmos-2 grounded captioning](#kosmos-2-grounded-captioning) | `kosmos-2` |
| [Florence-2](#florence-2) | `florence2` |
| [UDOP](#udop) | `udop` |
| [Kosmos-2.5 OCR and Markdown](#kosmos-25-ocr-and-markdown) | `kosmos-2.5` |
| BLIP-2 [OPT](#blip-2-opt) and [FLAN-T5 XL](#blip-2-flan-t5-xl) | `blip-2` |
| [InstructBLIP FLAN-T5 XL](#instructblip-flan-t5-xl) | `instructblip` |
| [InstructBLIPVideo](#instructblipvideo) | `instructblipvideo` |
| Bloom | `bloom` |
| Brumby | `brumby` |
| Byte Latent Transformer | `blt` |
| [CamemBERT](#camembert-encoder) | `camembert` |
| ChatGLM | `chatglm` |
| Clover MoE | `clover_moe` |
| Code World Model | `cwm` |
| CodeGen | `codegen` |
| Cohere 1 / 2 / 2 MoE / Compass (North Mini / Micro Vision) | `cohere`, `cohere2`, `cohere2_moe`, `cohere_compass`, `cohere_compass_text` |
| CPM-Ant | `cpmant` |
| [CTRL language modeling and sequence classification](#ctrl-sequence-classification) | `ctrl` |
| [ALBERT encoder, masked LM, classification, question answering and multiple choice](#albert-encoder) | `albert` |
| [ConvBERT](#convbert-encoder) | `convbert` |
| [DeBERTa](#deberta) | `deberta` |
| DeBERTa-v2 encoder, sequence classification and [masked language modeling](#deberta-v2-masked-language-modeling) (non-convolutional DeBERTa-v3 checkpoints, eager attention) | `deberta-v2` |
| [DistilBERT encoder, masked language modeling, classification, question answering and multiple choice](#distilbert-encoder) | `distilbert` |
| [Data2Vec Text](#data2vec-text) | `data2vec-text` |
| DBRX | `dbrx` |
| DeciLM | `deci` |
| Decision Transformer | `decision_transformer` |
| DeepSeek V2 / V3 / V3.2 / V4 / V4.1 / VL / VL2 / OCR2 | `deepseek_v2`, `deepseek_v3`, `deepseek_v32`, `deepseek_v4`, `deepseek_vl`, `deepseek_vl_v2`, `deepseek_ocr2`, `deepseek_v41` |
| [DeepSeek-VL Hybrid 7B](#deepseek-vl-hybrid) | `deepseek_vl_hybrid` |
| DiffLlama | `diffllama` |
| DiffusionGemma | `diffusion_gemma` |
| Doge | `doge` (causal LM and sequence classification) |
| Dory | `dory` |
| Dots1 / Dots3 Note | `dots1`, `dots3_note`, `dots3_note_text` |
| Dots OCR | `dots_ocr` |
| Dream | `dream` |
| [ELECTRA](#electra) | `electra` |
| Emu3 token decoder | `Emu3`, `emu3_text_model` |
| Ergo | `ergo` |
| SDAR 1.7B Chat | `sdar` |
| [ERNIE encoder](#ernie-encoder) / decoder / 4.5 / 5.5 / MoE / VL MoE | `ernie4_5`, `ernie4_5_moe`, `ernie4_5_moe_vl`, `ernie4_5_vl_moe`, `ernie5_5_moe`, `ernie` |
| EXAONE 3 / 4 / 4.5 / MoE | `exaone`, `exaone4`, `exaone4_5`, `exaone4_5_text`, `exaone_moe` |
| Falcon / Falcon H1 / Falcon Mamba | `falcon`, `falcon_h1`, `falcon_mamba` |
| FastVLM / LLaVA-Qwen2 | `llava_qwen2` |
| [FastVLM 0.5B typed checkpoint](#fastvlm-05b) | `fast_vlm` |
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
| [Granite 4.0 3B Vision](#granite-40-3b-vision) | `granite4_vision` |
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
| [HyperCLOVAX Vision V2](#hyperclovax-vision-v2) | `hyperclovax_vision_v2` |
| Inkling | `inkling_mm_model`, `inkling_text` |
| Inkling 2 Mini | `inkling2_loop`, `inkling2_loop_text` |
| Inkling 2 Small | `inkling2`, `inkling2_text` |
| Instella | `instella` |
| Intern S1 / S2 Preview / S2 Mobius | `interns1`, `intern_s2_preview`, `interns2_mobius` |
| InternLM 1 / 2 / 2.5 / 3 | `internlm`, `internlm2`, `internlm3` |
| InternVL 3 / InternVL Chat | `internvl`, `internvl_chat` |
| IQuest-Coder / Loop | `iquestcoder`, `iquestloopcoder` |
| IQuest-Q1 | `iquest_q1` |
| [Janus-Pro-1B](#janus-pro-1b) | `janus` |
| JAIS 2 | `jais2` |
| Jamba / Jamba2 | `jamba` |
| JetMoE (causal LM and sequence classification) | `jetmoe` |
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
| LLaVA-NeXT-Video | `llava_next_video` |
| VideoLLaMA3 | `video_llama_3` |
| Video-LLaVA | `video_llava` |
| ViP-LLaVA | `vipllava` |
| LLaVA-OneVision | `llava_onevision` |
| IDEFICS | `idefics` |
| Idefics2 | `idefics2` |
| Idefics3 | `idefics3` |
| LLaVA-OneVision-1.5 | `llava_onevision1_5` |
| LocateAnything | `locateanything` |
| LongCat Flash | `longcat_flash` |
| LongLLaMA | `longllama` |
| Mage-VL | `mage_vl` |
| Mamba / Mamba 2 | `mamba`, `mamba2` |
| FSMT translation | `fsmt` |
| Marian OPUS-MT and standalone decoder | `marian` |
| Marin | `marin` |
| Mellum | `mellum` |
| MiMo / MiMo V2 / MiMo V2 Flash | `mimo`, `mimo_v2`, `mimo_v2_flash` |
| MiniCPM / MiniCPM3 / MiniCPM-O / MiniCPM-V | `minicpm`, `minicpm3`, `minicpmo`, `minicpmv`, `minicpmv4_6` |
| [MiniCPM-V 4.7 1B](#minicpm-v-47-1b) | `minicpmv4_7` |
| [MiniCPM-OCR 1.0](#minicpm-ocr-10) | `minicpm_ocr` |
| MiniCPM5 MoE | `minicpm5_moe` |
| MiniCPM-SALA | `minicpm_sala` |
| MiniMax M2 / M3-VL | `minimax`, `minimax_m2`, `minimax_m3_vl`, `minimax_m3_vl_text` |
| Mistral / Mistral 3 / Mistral Large 4 / Ministral / Ministral 3 | `mistral`, `mistral3`, `mistral_large4`, `ministral3`, `ministral` |
| Mixtral | `mixtral` |
| MobileLLM | `mobilellm` |
| [LUKE](#luke) | `luke` |
| [SqueezeBERT](#squeezebert) | `squeezebert` |
| [ModernBERT](#modernbert) | `modernbert` |
| [ModernBERT Decoder](#modernbert-decoder) | `modernbert-decoder` |
| Molmo2 4B / 8B | `molmo2` |
| Molmo3 vision-language decoder | `molmo3` |
| Moshi temporal decoder | `moshi` |
| MOSS / MOSS Transcribe Diarize | `moss`, `moss_transcribe_diarize` |
| Moonshine Tiny and Base | `moonshine` |
| Moonshine Streaming Tiny, Small, and Medium | `moonshine_streaming` |
| Speech2Text | `speech_to_text` |
| [NVIDIA Canary 1B v2](#nvidia-canary-1b-v2) | `canary` |
| SeamlessM4T v1 [text-to-text](#seamlessm4t-v1-text-to-text) · [speech-to-text](#seamlessm4t-v1-speech-to-text) | `seamless_m4t` |
| SeamlessM4T v2 [text-to-text](#seamlessm4t-v2-text-to-text) · [speech-to-text](#seamlessm4t-v2-speech-to-text) | `seamless_m4t_v2` |
| [SpeechT5 ASR](#speecht5-asr) | `speecht5` |
| [Wav2Vec2 encoder](#wav2vec2-encoder), Wav2Vec2 and HuBERT CTC, [Wav2Vec2 keyword spotting](#wav2vec2-keyword-spotting), [frame classification](#wav2vec2-frame-classification), [Wav2Vec2 XVector](#wav2vec2-xvector), [HuBERT frame features](#hubert-frame-features), [HuBERT audio classification](#hubert-audio-classification) | `wav2vec2`, `hubert` |
| [LASR CTC](#lasr-ctc) | `lasr_ctc` |
| [Wav2Vec2-BERT encoder](#wav2vec2-bert-encoder), CTC and [frame classification](#wav2vec2-bert-frame-classification), [speaker embeddings](#wav2vec2-bert-speaker-embeddings) | `wav2vec2-bert` |
| Wav2Vec2-Conformer CTC | `wav2vec2-conformer` |
| [Data2Vec Audio encoder and CTC](#data2vec-audio-ctc) | `data2vec-audio` |
| [UniSpeech CTC](#unispeech-ctc), [encoder](#unispeech-encoder), [classification](#unispeech-classification) | `unispeech` |
| [UniSpeech-SAT CTC](#unispeech-sat-ctc), [encoder](#unispeech-sat-encoder), [UniSpeech-SAT XVector](#unispeech-sat-xvector), [diarization](#unispeech-sat-diarization), [classification](#unispeech-sat-classification) | `unispeech-sat` |
| [MobileBERT encoder](#mobilebert-encoder) | `mobilebert` |
| [MPNet encoder](#mpnet-encoder) | `mpnet` |
| MPT | `mpt` |
| Muse Glimmer | `muse_glimmer` |
| MusicGen and MusicGen Melody | `musicgen`, `musicgen_melody`, `musicgen_decoder`, `musicgen_melody_decoder` |
| MVP | `mvp` |
| Nanbeige 4.2 | `nanbeige` |
| NanoChat | `nanochat` |
| [Nyströmformer](#nystromformer) | `nystromformer` |
| Nemotron / NAS / H / H Puzzle / Omni / Parse / Labs Diffusion | `nemotron-nas`, `nemotron_h`, `nemotron_parse`, `nemotron_h_puzzle`, `nemotronh_nano_omni_reasoning_v3`, `nemotron_labs_diffusion`, `nemotron` |
| OLMo / OLMo 2 / 3 / Hybrid / OLMoE / FlexOlmo | `olmo`, `olmo2`, `olmo3`, `olmo_hybrid`, `olmoe`, `flex_olmo` |
| OmniASR encoder-decoder | `omniasr` |
| [OmniASR CTC](#omniasr-ctc) | `omniasr_ctc` |
| OpenAI GPT (including [sequence classification](#openai-gpt-sequence-classification)) / GPT-2 / GPT-SW3 | `gpt2`, `openai-gpt`, `gpt-sw3` |
| OpenVLA | `openvla` |
| OPT | `opt` |
| Ouro | `ouro` |
| Ovis 1.6 / 2 / 2.5 / 2.6 MoE / 2.6 Next | `ovis`, `ovis2`, `ovis2_5`, `ovis2_6_moe`, `ovis2_6_next` |
| PaddleOCR-VL | `paddleocr_vl` |
| [PP-Chart2Table](#pp-chart2table) | `pp_chart2table` |
| [PP-FormulaNet](#pp-formulanet) | `pp_formulanet` |
| [DINOv2 Small features and ImageNet classification](#dinov2-small) | `dinov2` |
| [DINOv2 Small with registers, features, backbone and ImageNet classification](#dinov2-small) | `dinov2_with_registers` |
| [DINOv3 ViT Small](#dinov3-vit-small) | `dinov3_vit` |
| [DINOv3 ConvNeXt Tiny](#dinov3-convnext-tiny) | `dinov3_convnext` |
| [I-JEPA ViT-H/14](#i-jepa-vit-h14) | `ijepa` |
| [ViT-MSN Small](#vit-msn-small) | `vit_msn` |
| [V-JEPA 2 ViT-L/16](#v-jepa-2-video-features) | `vjepa2` |
| [BEiT Base features and classification](#beit-base), [masked BEiT](#masked-beit), [DiT RVL-CDIP](#dit-rvl-cdip) | `beit` |
| [FNet encoder](#fnet-encoder) | `fnet` |
| [FocalNet Tiny classification, features and masked reconstruction](#focalnet-tiny) | `focalnet` |
| [ConvNeXt Tiny classification and features](#convnext-tiny) | `convnext` |
| [Hiera Tiny features and classification](#hiera-tiny), [Hiera Tiny MAE](#hiera-tiny-mae) | `hiera` |
| [SwiftFormer L3 classification and features](#swiftformer-l3) | `swiftformer` |
| [ConvNeXt V2 Tiny features and classification](#convnext-v2-tiny) | `convnextv2` |
| [Data2Vec Vision Base](#data2vec-vision-base) | `data2vec-vision` |
| [DeiT features, classification and masked image modeling](#deit-tiny-distilled) | `deit` |
| [VideoMAE Base](#videomae-video-classification), [VideoMAE features](#videomae-features), [VideoMAE reconstruction](#videomae-reconstruction) | `videomae` |
| [ViViT B/16x2](#vivit-video-classification), [video features](#vivit-features) | `vivit` |
| [TimeSformer Base](#timesformer-video-classification), [video features](#timesformer-video-features) | `timesformer` |
| [ViT-MAE Base](#vit-mae-base) | `vit_mae` |
| [CLIP ViT-B/32 and image classification](#clip-vit-b32) | `clip` |
| [CLIP text features](#clip-text-features) | `clip_text_model` |
| [CLIP image features](#clip-image-features), [CLIP ViT-H/14 image projection](#clip-vit-h14-image-projection) | `clip_vision_model` |
| [X-CLIP text encoder](#x-clip-text-encoder) | `xclip_text_model` |
| [X-CLIP vision encoder](#x-clip-vision-encoder) | `xclip_vision_model` |
| [X-CLIP Base](#x-clip-base) | `xclip` |
| [SigLIP Base](#siglip-base) | `siglip` |
| [SigLIP text encoder](#siglip-text-encoder) | `siglip_text_model` |
| [SigLIP2 text encoder](#siglip2-text-encoder) | `siglip2_text_model` |
| [SigLIP vision encoder](#siglip-vision-encoder) | `siglip_vision_model` |
| [SigLIP2 vision encoder](#siglip2-vision-encoder) | `siglip2_vision_model` |
| [FLAVA text](#flava-text) | `flava_text_model` |
| [FLAVA multimodal](#flava-multimodal) | `flava_multimodal_model` |
| [FLAVA](#flava) | `flava` |
| [FLAVA image encoder](#flava-image-encoder) | `flava_image_model` |
| [AltCLIP](#altclip) | `altclip` |
| [AltCLIP Text](#altclip-text) | `altclip_text_model` |
| [AltCLIP Vision](#altclip-vision) | `altclip_vision_model` |
| [Chinese CLIP text](#chinese-clip-text) | `chinese_clip_text_model` |
| [Chinese CLIP vision](#chinese-clip-vision) | `chinese_clip_vision_model` |
| [Chinese CLIP](#chinese-clip) | `chinese_clip` |
| [LayoutLM Base, masked language modeling, document QA, token and document classification](#layoutlm-base) | `layoutlm` |
| [LXMERT encoder](#lxmert-encoder), [LXMERT pretraining](#lxmert-pretraining), [LXMERT VQA](#lxmert-vqa) | `lxmert` |
| [VisualBERT encoder](#visualbert-encoder), [VisualBERT pretraining](#visualbert-pretraining), [VisualBERT VQA](#visualbert-vqa), [VisualBERT NLVR2](#visualbert-nlvr2), [VisualBERT VCR](#visualbert-vcr) | `visual_bert` |
| [LayoutLMv3 Base](#layoutlmv3-base), [FUNSD token classification](#layoutlmv3-funsd), [document QA](#layoutlmv3-document-qa), [RVL-CDIP](#layoutlmv3-rvl-cdip) | `layoutlmv3` |
| [BridgeTower retrieval, masked tokens and joint features](#bridgetower-retrieval) | `bridgetower` |
| [ViLT encoder](#vilt-encoder), [ViLT VQA](#vilt-vqa), [ViLT NLVR2](#vilt-nlvr2), [ViLT retrieval](#vilt-retrieval) | `vilt` |
| [GroupViT text](#groupvit-text) | `groupvit_text_model` |
| [GroupViT vision](#groupvit-vision) | `groupvit_vision_model` |
| [GroupViT scoring and segmentation](#groupvit-image-text-scoring) | `groupvit` |
| [CLAP fused and unfused](#clap) | `clap` |
| [CLIPSeg text encoder](#clipseg-text-encoder) | `clipseg_text_model` |
| [CLIPSeg vision encoder](#clipseg-vision-encoder) | `clipseg_vision_model` |
| [CLAP Text](#clap-text) | `clap_text_model` |
| [CLAP Audio](#clap-audio) | `clap_audio_model` |
| [CLIPSeg RD64 refined](#clipseg-rd64-refined) | `clipseg` |
| [SigLIP2 Base NaFlex](#siglip2-base-naflex) | `siglip2` |
| [ViT Base](#vit-image-classification), [ViT Base features](#vit-base-features) | `vit` |
| [ViT Hybrid](#vit-hybrid) | `vit-hybrid` |
| [PVT Tiny classification and token features](#pvt-tiny) | `pvt` |
| [PVTv2 B0 classifier and features](#pvtv2-b0) | `pvt_v2` |
| [SegFormer B0](#segformer-b0), [MiT-B0](#mit-b0), [MiT-B0 features](#mit-b0-features) | `segformer` |
| [LightGlue SuperPoint](#lightglue-superpoint) | `lightglue` |
| [MaskFormer Swin Tiny](#maskformer-swin-tiny) | `maskformer` |
| [Mask2Former Swin Tiny and standalone features](#mask2former-swin-tiny) | `mask2former` |
| [UperNet ConvNeXt Tiny](#upernet-convnext-tiny) | `upernet` |
| [SuperGlue Outdoor](#superglue-outdoor) | `superglue` |
| [GLPN KITTI depth and features](#glpn-kitti) | `glpn` |
| [ViTPose Base Simple](#vitpose-base-simple), [ViTPose++ Small](#vitpose-small) | `vitpose` |
| [ViTPose backbone](#vitpose-backbone) | `vitpose_backbone` |
| [SAM ViT-B](#sam-vit-b) | `sam` |
| [SAM vision encoder](#sam-vision-encoder) | `sam_vision_model` |
| [SAM HQ ViT-B](#sam-hq-vit-b) | `sam_hq` |
| [SAM HQ vision encoder](#sam-hq-vision-encoder) | `sam_hq_vision_model` |
| [SAM 2.1 Hiera Tiny](#sam-21-hiera-tiny) | `sam2_video` |
| [SAM 2.1 vision](#sam-21-vision) | `sam2_vision_model` |
| [SegGPT ViT Large](#seggpt-vit-large) | `seggpt` |
| [ViTMatte Small](#vitmatte-small) | `vitmatte` |
| [DPT encoder](#dpt-encoder), [DPT Large](#dpt-large), [DPT Large ADE20K](#dpt-large-ade20k) | `dpt` |
| [ZoeDepth NYU](#zoedepth-nyu) | `zoedepth` |
| [Depth Anything V2 Small](#depth-anything-v2-small) | `depth_anything` |
| [CvT-13](#cvt-13) | `cvt` |
| [LeViT-128S](#levit-128s) | `levit` |
| [MobileViT XX-Small classification and features](#mobilevit-xx-small), [DeepLabV3 MobileViT Small](#deeplabv3-mobilevit-small) | `mobilevit` |
| [Swin Tiny classification and features](#swin-tiny), [Swin Base SimMIM](#swin-base-simmim) | `swin` |
| [Swin2SR Lightweight](#swin2sr-lightweight) | `swin2sr` |
| [SwinV2 Tiny classification and features](#swinv2-tiny) | `swinv2` |
| [OWL-ViT Base Patch32](#owl-vit-base-patch32) | `owlvit` |
| [OWL-ViT text encoder](#owl-vit-text-encoder) | `owlvit_text_model` |
| [OWL-ViT vision encoder](#owl-vit-vision-encoder) | `owlvit_vision_model` |
| [OWLv2 Base Patch16 Ensemble](#owlv2-base-patch16-ensemble) | `owlv2` |
| [OWLv2 text encoder](#owlv2-text-encoder) | `owlv2_text_model` |
| [OWLv2 vision encoder](#owlv2-vision-encoder) | `owlv2_vision_model` |
| [YOLOS Tiny](#yolos-tiny) | `yolos` |
| [D-FINE Nano](#d-fine-nano) | `d_fine` |
| [DEIMv2 Nano](#deimv2-nano) | `deimv2` |
| [Table Transformer](#table-transformer) | `table-transformer` |
| [Deformable DETR ResNet-50](#deformable-detr-resnet-50) | `deformable_detr` |
| [Conditional DETR ResNet-50](#conditional-detr-resnet-50) | `conditional_detr` |
| [RF-DETR Nano](#rf-detr-nano), [RF-DETR Seg Nano](#rf-detr-seg-nano), [features](#rf-detr-features) | `rf_detr` |
| [LW-DETR Tiny](#lw-detr-tiny) | `lw_detr` |
| [DAB-DETR ResNet-50](#dab-detr-resnet-50) | `dab-detr` |
| [DETR ResNet-50](#detr-resnet-50), [DETR panoptic](#detr-panoptic), [DETR features](#detr-features) | `detr` |
| [PP-DocLayoutV2](#pp-doclayoutv2), [features](#pp-doclayoutv2-features) | `pp_doclayout_v2` |
| [PP-DocLayoutV3 detection and features](#pp-doclayoutv3) | `pp_doclayout_v3` |
| [PP-DocLayoutV4 detection and features](#pp-doclayoutv4) | `pp_doclayout_v4` |
| [RT-DETR R18](#rt-detr-r18) | `rt_detr` |
| [RT-DETRv2 R18](#rt-detrv2-r18) | `rt_detr_v2` |
| [PP-OCRv5 mobile recognition](#pp-ocrv5-mobile-recognition) | `pp_ocrv5_mobile_rec` |
| [PP-OCRv5 server recognition](#pp-ocrv5-server-recognition) | `pp_ocrv5_server_rec` |
| [PP-OCRv6 small and tiny recognition](#pp-ocrv6-small-and-tiny-recognition) | `pp_ocrv6_small_rec`, `pp_ocrv6_tiny_rec` |
| PaliGemma and PaliGemma 2 | `paligemma` |
| [Pix2Struct TextCaps and DocVQA](#pix2struct) | `pix2struct` |
| [Grounding DINO Tiny](#grounding-dino) | `grounding-dino` |
| [Donut CORD and DocVQA](#donut), [Nougat Small and Base](#nougat) | `donut` |
| PanGu-α | `gpt_pangu` |
| PLaMo 3 | `plamo3` |
| Param-2 MoE | `param2moe` |
| Pegasus | `pegasus` |
| [Persimmon](#persimmon) | `persimmon` |
| Phi 1-4 / Phi MoE | `phi`, `phi3`, `phi3_v`, `phi3small`, `phi4mm`, `phimoe`, `phi4_multimodal` |
| ProphetNet | `prophetnet` |
| Qianfan-OCR | `qianfan_ocr` |
| Qwen 1-4 / 3.5 / 3.6 / 3.8 / MoE / Next | `qwen`, `qwen2`, `qwen2_moe`, `qwen3`, `qwen3_moe`, `qwen3_next`, `qwen3_5`, `qwen3_5_text`, `qwen3_5_moe`, `qwen3_5_moe_text`, `qwen4`, `qwen4_text`, `qwen4_moe`, `qwen4_moe_text`, `qwen4_dense`, `qwen4_dense_text`, `qwen4moe`, `qwen4dense`, `qwen4_exp`, `qwen4_exp_text` |
| Qwen 2 / 2.5 / 3 VL / 3 VL MoE | `qwen2_vl`, `qwen2_vl_text`, `qwen2_5_vl`, `qwen2_5_vl_text`, `qwen3_vl`, `qwen3_vl_moe` |
| Qwen 2.5 / 3 Omni | `qwen2_5_omni`, `qwen3_omni_moe` |
| Qwen-Drive 1.0 | `qwen_drive` |
| [Audio Spectrogram Transformer (classification and features)](#audio-spectrogram-transformer) | `audio-spectrogram-transformer` |
| [Audio Flamingo 3](#audio-flamingo-3) | `audioflamingo3` |
| [Music Flamingo](#music-flamingo) | `musicflamingo` |
| Qwen2-Audio | `qwen2_audio` |
| RecursiveSI Flint | `flint` |
| RefinedWeb | `refinedWeb`, `refinedWebModel` |
| [Reformer](#reformer-sequence-classification) | `reformer` |
| [Ricursive Ripple](https://huggingface.co/ricursiveAI/Ripple-65B-Preview) ([cached generation](ricursive-cached-generation.md)) | `ricursive` |
| [RoBERTa](#roberta-encoder) / PreLayerNorm | `roberta`, `roberta-prelayernorm` |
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
| Step-3.7-Flash | `step3p7` |
| Step-5 Preview / VL | `step5`, `step5_vl` |
| Step3-VL-10B | `step_robotics` |
| TeleChat2 | `telechat` |
| [TrOCR line OCR](#trocr-line-ocr) and standalone decoder | `trocr_vision`, `trocr` |
| Unlimited-OCR | `unlimited_ocr`, `unlimited-ocr` |
| Voxtral | `voxtral` |
| [VibeVoice ASR](#vibevoice-asr) | `vibevoice_asr` |
| [Voxtral Realtime](#voxtral-realtime) | `voxtral_realtime` |
| Cohere Transcribe 2 and Nano | `cohere_asr_v2` |
| Qwen3 ASR | `qwen3_asr` |
| [Fun-ASR-Nano](#fun-asr-nano) | `fun_asr_nano` |
| [Granite Speech 5.0 TurboCTC](#granite-speech-50-turboctc) | `granite_speech5_ctc` |
| [SEW CTC, classification and encoder features](#sew-ctc) | `sew` |
| [SEW-D CTC, classification and encoder features](#sew-d-ctc) | `sew-d` |
| [WavLM encoder](#wavlm-encoder), [WavLM CTC](#wavlm-ctc), [WavLM XVector](#wavlm-xvector), [WavLM sequence classification](#wavlm-sequence-classification), [WavLM frame classification](#wavlm-frame-classification) | `wavlm` |
| Whisper audio-to-text, standalone decoder and audio classification | `whisper` |
| T5 and FLAN-T5 | `t5` |
| [mT5](#t5-flan-t5-and-mt5) | `mt5` |
| [UMT5](#umt5) | `umt5` |
| [Switch Transformers](#switch-transformers) | `switch_transformers` |
| [Longformer](#longformer) | `longformer` |
| LongT5 Local and Transient-Global | `longt5` |
| [LED long-document summarization](#led-long-document-summarization), [question answering](#led-question-answering) | `led` |
| [Pegasus-X long-document summarization](#pegasus-x-long-document-summarization) | `pegasus_x` |
| [MMS VITS speech synthesis](#mms-vits-speech-synthesis) | `vits` |
| M2M100 and dense NLLB | `m2m_100` |
| [Kyutai Speech-to-Text](#kyutai-speech-to-text) | `kyutai_speech_to_text` |
| [NVIDIA Nemotron ASR Streaming](#nvidia-nemotron-asr-streaming) | `nemotron_asr_streaming` |
| Parakeet CTC, RNN-T, and TDT | `parakeet_ctc`, `parakeet_rnnt`, `parakeet_tdt` |
| [X-MOD](#x-mod-encoder) | `xmod` |
| XGLM | `xglm` |
| [Xing4.0 (29B-A4B)](https://huggingface.co/XingChen-AGI/Xing4.0-29B-A4B) | `xing4_0` |
| XLM / XLM-RoBERTa / [XLM-RoBERTa XL](#xlm-roberta-xl) | `xlm`, `xlm-roberta`, `xlm-roberta-xl` |
| XLNet | `xlnet` |
| xLSTM | `xlstm` |
| XVERSE | `xverse` |
| Yi | `yi` |
| Youtu-LLM | `youtu` |
| Zamba / Zamba2 | `zamba`, `zamba2` |
| ZAYA | `zaya` |
| ZDTaichu 5.0 | `zdtaichu5_0` |
<!-- model-types:end -->

### Gemma 4 speculative assistants

Load the assistant with `GPTQModel.load` and pass its native model as
`assistant_model=assistant.model` when generating with the matching Gemma 4
parent. The draft model consumes the parent's shared keys and values without
updating them. For GPTQ or AWQ calibration, supply examples with
`inputs_embeds` containing the concatenated parent embedding and hidden state,
`position_ids`, and `shared_kv_states`.

### RoCBert

For `RoCBertForQuestionAnswering`, encode the question and passage as a
pair. Select answer spans from `start_logits` and `end_logits` over the
passage tokens. The span classifier stays dense.

For `RoCBertForTokenClassification`, use the attention mask to exclude
padding when reading per-token `logits`. The classifier stays dense.

For `RoCBertForSequenceClassification`, read `logits` for one score per
label and input sequence. The [Dianping checkpoint](https://huggingface.co/BitesBytesLab/roc-bert-base-zh-finetune-dianping)
uses five numbered labels. The pooler and classifier stay dense.

For `RoCBertForMaskedLM`, encode Chinese text containing `[MASK]` and
read `logits` at the masked positions. Supply matching shape and
pronunciation IDs from the same tokenizer call. The prediction head
shares the input token embedding weights by default.

Use a standalone `RoCBertModel` encoder export with the tokenizer assets from
[RoCBert Chinese](https://huggingface.co/weiweishi/roc-bert-base-zh).
Pass `input_shape_ids` and `input_pronunciation_ids` alongside the matching
`input_ids`, masks and segment IDs. Read `last_hidden_state` for token features
and `pooler_output` for the pooled first token. The original checkpoint declares
a pretraining head. Decoder checkpoints retain the causal route.

GPTQ and AWQ pack the four attention and two feed-forward projections per
block. The character embeddings, input mapping and pooler stay dense. AWQ
can fold the value projection into the attention output.

### RoBERTa encoder

Load a standalone `RobertaModel` checkpoint with `model = GPTQModel.load(path)`.
Use `inputs = model.tokenizer(texts, padding=True, return_tensors="pt")` and
`outputs = model(**inputs)` to obtain per-token `last_hidden_state` and
first-token `pooler_output`. Check that the checkpoint includes trained pooler
weights before using the pooled features downstream.

Pass token IDs and attention masks together during calibration. GPTQ and AWQ
pack the four attention projections and two feed-forward projections in each
encoder layer. The embeddings and pooler stay dense.

### RoBERTa PreLayerNorm encoder

Load a standalone `RobertaPreLayerNormModel` checkpoint with `is_decoder: false`.
Pass token IDs and attention masks to obtain `last_hidden_state` after the
final normalization and `pooler_output` from the first token. Use a trained
pooler for predictions. Masked language modeling checkpoints can omit it.

For masked prediction, load a `RobertaPreLayerNormForMaskedLM` checkpoint.
Tokenize a sentence containing `<mask>` and read `logits` at the mask position.
For loss, pass the original token IDs as `labels` at masked positions and
`-100` elsewhere. The prediction head and its tied embeddings stay dense.

For sequence classification, load a `RobertaPreLayerNormForSequenceClassification`
checkpoint and pad on the right. The dense classifier scores the first token
and returns one row of `logits` per example. Read `config.id2label` to map
class indices to the checkpoint's labels.

For per-token labels, use `RobertaPreLayerNormForTokenClassification`.
The dense token classifier returns `logits` shaped `[batch, tokens, labels]`.
Use the attention mask to exclude padding from predictions. Set padding
and other ignored targets to `-100` for loss.

For extractive question answering, load `RobertaPreLayerNormForQuestionAnswering`
and tokenize each question with its context. The dense span head returns
`start_logits` and `end_logits`. Select an ordered span within the context,
excluding padding and special tokens. Supply both `start_positions` and
`end_positions` to compute loss.

For `RobertaPreLayerNormForMultipleChoice`, tokenize each prompt with each
candidate. Group token IDs and masks as `[batch, choices, tokens]` for
calibration and inference. The dense pooler and classifier produce one logit
per choice. For loss, pass one zero-based choice index per example as `labels`.

GPTQ and AWQ pack the query, key, value, attention output and both feed-forward
projections per encoder block. Embeddings, normalization and pooling stay
dense. `RobertaPreLayerNormForCausalLM` uses the existing decoder route.

### RoFormer encoder and prediction heads

Load a standalone `RoFormerModel` checkpoint with `is_decoder: false`.
Pass `input_ids`, an `attention_mask` for padded batches and optional
`token_type_ids` for sentence pairs. Read `last_hidden_state` for a
bidirectional representation of each token.

For masked token prediction, load a `RoFormerForMaskedLM` checkpoint with
its tokenizer. Replace the selected tokens with the tokenizer's mask ID and
read `logits` at those positions. For loss, provide the original token IDs
as `labels` and set every other position to `-100`. The prediction head and
its tied token embeddings stay dense.

For sequence classification, load a trained `RoFormerForSequenceClassification`
checkpoint. Keep the classification token first and pad on the right. The
dense classifier uses the first token's hidden state and returns one row
of `logits` per example. Use `token_type_ids` for sentence pairs.

For token classification, load a trained `RoFormerForTokenClassification`
checkpoint. Its dense classifier returns `logits` with shape
`[batch, sequence, labels]`. Use `attention_mask` to exclude padding from
predictions and set ignored targets to `-100` when computing loss.

For extractive question answering, load a trained `RoFormerForQuestionAnswering`
checkpoint. Tokenize the question and context as a pair and pass the mask
and token type IDs. Select an ordered span in the context using `start_logits`
and `end_logits`. Supply both `start_positions` and `end_positions` for loss.
The two-output span projection stays dense.

For `RoFormerForMultipleChoice`, tokenize each prompt and candidate as a pair.
Group the token IDs, masks and token type IDs as `[batch, choices, tokens]`
for inference and calibration. The default summary scores the final position,
including padding. Follow the checkpoint's padding convention. The dense
classifier returns one logit per choice. Supply one zero-based choice index
per example for loss.

GPTQ and plain AWQ pack the query, key, value, attention output and both
feed-forward projections in each layer. The embeddings, rotary position
table, optional embedding projection and layer norms stay dense.

### MPNet encoder

For [multiple-choice MPNet](https://huggingface.co/daze-unlv/microsoft-mpnet-base),
supply token IDs and attention masks shaped `[batch, choices, tokens]` during
calibration and inference. `MPNetForMultipleChoice` returns one score per choice.

For extractive question answering, load an `MPNetForQuestionAnswering` checkpoint
and pass the question and context as a pair. Select the answer span from the
context using `start_logits` and `end_logits`. GPTQ and AWQ keep the span
projection in floating point.

For punctuation restoration, load the [MPNet token classifier](https://huggingface.co/thenlpresearcher/mpnet_token_cls_model)
as `MPNetForTokenClassification`. The model returns one set of logits per token.
Exclude padding and special tokens when decoding the predictions.

For sentence pairs, load [Symanto MPNet](https://huggingface.co/symanto/mpnet-base-snli-mnli)
as `MPNetForSequenceClassification`. Provide the premise and hypothesis as
a pair during calibration and inference. The classifier remains in floating point.

Load [Microsoft MPNet Base](https://huggingface.co/microsoft/mpnet-base) as
`MPNetForMaskedLM` to score masked tokens. GPTQ and AWQ leave the vocabulary
decoder tied to the input embeddings. If tokenizer metadata omits the padding
token, set it to `<pad>` before batching examples.

Load a standalone `MPNetModel` checkpoint with its pooler. For
[all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2),
set `architectures` to `["MPNetModel"]` in a local copy because the published
configuration names a masked-token head absent from the weights. GPTQ and AWQ
quantize the six projections per layer and retain the shared relative bias.
Apply sentence pooling and normalization separately to the token features.

### ALBERT encoder

Load a standalone `AlbertModel` export with the tokenizer and pooler weights.
For example, the encoder from [ALBERT Base v2](https://huggingface.co/albert/albert-base-v2)
projects 128-dimensional embeddings to 768 dimensions. It runs one shared
block at 12 logical depths. The model returns token features in
`last_hidden_state` and a pooled first-token representation in `pooler_output`.

`AlbertForPreTraining` requires both the masked-token head and the sentence-order
classifier. GPTQ and AWQ pack the shared encoder while retaining both heads in floating point.

Load `AlbertForMaskedLM` directly from the Base v2 checkpoint to predict
masked tokens. Read `logits` at the mask positions or pass `labels` with
`-100` at positions to ignore. The prediction head stays dense and shares
its vocabulary weights with the input embeddings by default.

`AlbertForSequenceClassification` applies a dense classifier to the pooled
first token. For example, [ALBERT Base VitaminC/MNLI](https://huggingface.co/tals/albert-base-vitaminc-mnli)
returns three logits per sentence pair. Use the checkpoint’s `id2label`
mapping to interpret the highest scoring label.

`AlbertForTokenClassification` returns logits for each token, including
subword pieces. For example, [ALBERT OntoNotes NER](https://huggingface.co/djagatiya/ner-albert-base-v2-ontonotesv5-englishv4)
assigns entity tags using a dense classifier. Set labels to `-100` for
special tokens, padding or other positions to exclude from the loss.

`AlbertForQuestionAnswering` returns `start_logits` and `end_logits` for
each token. For [SQuAD ALBERT](https://huggingface.co/shuheng/squad_albert_finetuned),
encode the question first and the passage second. Choose an ordered span
within the passage by maximizing the sum of its start and end scores.

For `AlbertForMultipleChoice`, pair each prompt with each candidate and
reshape token IDs, masks and segment IDs to `[batch, choices, tokens]`
for calibration and inference. [COPA ALBERT](https://huggingface.co/Ariffiq99/COPA_albert_base_finetuned)
scores the pooled representation of each candidate. Take the highest logit
in each row of the `[batch, choices]` result.

GPTQ and AWQ calibrate on the inputs to each invocation of a shared group,
then pack each physical projection once. The embedding projection and pooler
stay dense. For paired sentences, request `return_token_type_ids=True` when
tokenizing and pass the resulting segment IDs with the attention mask.

### ConvBERT encoder

`ConvBertModel` supports bidirectional encoders with ungrouped feed-forward layers.
GPTQ and AWQ pack the four attention and two feed-forward projections per block.
The dynamic span kernels, convolution values and embedding projection stay dense.
CPU validation used all 12 layers of `mrm8488/convbert-small-spanish`.

`ConvBertForMaskedLM` returns token logits with shape `[batch, tokens, vocab]`.
Use the checkpoint tokenizer to insert the mask. For [Korean ConvBERT](https://huggingface.co/mykor/conv-bert-base-ko),
the mask is `<mask>`. The generator projection stays dense and the output
weights follow the checkpoint’s embedding tie setting.

`ConvBertForQuestionAnswering` predicts start and end scores for each token.
For [Turkish extractive QA](https://huggingface.co/incidelen/convbert-base-turkish-cased-qa),
tokenize the question and passage as a pair with segment IDs. Select the
highest-scoring ordered span within the passage.

`ConvBertForMultipleChoice` expects input IDs and masks shaped
`[batch, choices, tokens]` during calibration and inference. Pair each
prompt with each candidate. The default sequence summary uses the final
position, including padding. The model returns one score per choice.

`ConvBertForTokenClassification` returns one label distribution per token.
For [Turkish named entities](https://huggingface.co/akdeniz27/convbert-base-turkish-cased-ner),
select the highest logit per token and use `id2label` to read the BIO tags.
Exclude padding and special tokens when interpreting predictions.

`ConvBertForSequenceClassification` applies a dense classifier to the first
token. For [Turkish hotel sentiment](https://huggingface.co/Apoksk1/dbmdz-convbert-base-turkish-cased-HotelSentiment),
take the highest logit in each row. Regression checkpoints emit one score per example.

### DeBERTa

Load a standalone `DebertaModel` encoder with eager attention. GPTQ and AWQ quantize the fused
query, key and value projection, attention output and both feed-forward projections.
Relative position projections remain dense. Talking-head attention is unsupported.

For masked language modeling, load a `DebertaForMaskedLM` checkpoint and pass inputs containing
the tokenizer’s mask token. Both legacy and newer prediction heads stay dense. Use the logits
at the masked positions to rank vocabulary entries.

For sequence classification, load `DebertaForSequenceClassification` and pass one text or a pair
per example. The pooler and classifier stay dense. Use the checkpoint label map to interpret
the logits. Regression checkpoints return a single score per example.

For token classification, `DebertaForTokenClassification` returns logits shaped
`[batch, tokens, labels]`. The classifier stays dense. Use `-100` in the labels to exclude
padding or special tokens from the loss.

For extractive question answering, pass the question and passage as a tokenized pair to
`DebertaForQuestionAnswering`. The dense head returns `start_logits` and `end_logits`
for each token. Select an ordered span within the passage.

### DeBERTa-v2 multiple choice

Use `DebertaV2ForMultipleChoice` with eager attention and a non-convolutional encoder.
Pass token IDs and attention masks shaped `[batch, choices, tokens]` during calibration and inference.
GPTQ and AWQ preserve the dense pooler and scalar classifier. Each example returns one score per choice.

### DeBERTa-v2 extractive question answering

Use an eager, non-convolutional `DebertaV2ForQuestionAnswering` checkpoint. Pass the question and context as a tokenized pair.
The dense span head returns `start_logits` and `end_logits` after GPTQ or AWQ encoder quantization.

### DeBERTa-v2 token classification

Load a non-convolutional `DebertaV2ForTokenClassification` checkpoint with eager attention.
GPTQ and AWQ pack the encoder projections and retain the dense token classifier.
The output includes one score per label for every input token. Use `-100` to exclude tokens from the loss.

### DeBERTa-v2 masked language modeling

Use a standalone `DebertaV2ForMaskedLM` checkpoint with eager attention and no convolutional block.
For weights under `lm_predictions.lm_head`, set `legacy=false` in the checkpoint configuration.
The default legacy layout uses `cls.predictions`. GPTQ and AWQ pack the encoder projections and keep the prediction head dense.

### DistilBERT encoder

For multiple choice, load a `DistilBertForMultipleChoice` checkpoint such as
[DistilBERT fine-tuned on SWAG](https://huggingface.co/amritpuhan/fine-tuned-distilbert-base-uncased-swag).
Encode the prompt with each candidate as a sentence pair. Pass token IDs and
attention masks shaped `[batch, choices, tokens]` for inference and calibration.
The dense classifier returns one score per choice. Use zero-based choice
indices for labels.

For extractive question answering, load a `DistilBertForQuestionAnswering`
checkpoint such as [DistilBERT SQuAD](https://huggingface.co/distilbert/distilbert-base-cased-distilled-squad).
Encode the question and context as a pair. Select an answer span within the
context by combining `start_logits` and `end_logits`, with the end at or
after the start. The two-score projection stays dense during quantization.

For token classification, load a `DistilBertForTokenClassification` checkpoint
such as [dslim/distilbert-NER](https://huggingface.co/dslim/distilbert-NER).
The dense classifier returns logits for each WordPiece. Exclude padding and
special tokens when decoding predictions. For loss computation, assign
`-100` to every position you want to ignore.

For sequence classification, load a `DistilBertForSequenceClassification`
checkpoint such as the [English SST-2 classifier](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english).
Keep the classification token first by padding on the right. The classifier
reads that token and returns one row of logits per sequence. Use the
checkpoint's `id2label` mapping to interpret the predicted class. Both
classifier projections stay dense during encoder quantization.

Load a `DistilBertForMaskedLM` checkpoint directly for masked token prediction.
Read `logits` at each masked position and set labels to `-100` elsewhere to
exclude those positions from the loss. The vocabulary projection stays dense
and shares the input embedding when `tie_word_embeddings` is enabled.

Load a standalone `DistilBertModel` export with its WordPiece tokenizer.
The [uncased base release](https://huggingface.co/distilbert/distilbert-base-uncased)
includes a masked language head. Use the encoder-only export for feature extraction.
Pass `input_ids` and `attention_mask` to get one `last_hidden_state` vector per
token. Positions start at zero and the encoder has no token-type embeddings.
GPTQ and AWQ pack six attention and feed-forward projections per block.
Token and position embeddings and the layer norms stay dense.

For masked token prediction, load a `RobertaForMaskedLM` checkpoint such as
`FacebookAI/roberta-base`. Include `<mask>` in the text passed to
`model.tokenizer` and read `model(**inputs).logits` at each masked position.
Pass `labels` with `-100` for ignored positions to obtain the masked language
modeling loss. GPTQ and AWQ keep the vocabulary decoder dense and preserve
its weight tie to the token embeddings.

For sequence classification, load a `RobertaForSequenceClassification`
checkpoint and use `model(**inputs).logits` for one set of scores per input.
The dense classifier uses the first token. For single-label tasks, map the
highest-scoring index through the checkpoint's `id2label` mapping. Pass one
integer label per sequence to compute the classification loss.

For token classification, load a `RobertaForTokenClassification` checkpoint.
The dense classifier returns `model(**inputs).logits` with shape
`[batch, tokens, labels]`. Align labels to the tokenized inputs and use
`-100` for padding, special tokens and any subword positions to ignore in the
loss. Decode predicted indices with the checkpoint's `id2label` mapping.

For extractive question answering, load a `RobertaForQuestionAnswering`
checkpoint and encode each pair with
`inputs = model.tokenizer(question, text_pair=context, return_tensors="pt")`.
The dense span head returns `start_logits` and `end_logits` for each token.
Use the same paired tokenization during calibration. For loss, pass
`start_positions` and `end_positions` as indices into the combined sequence.

For `RobertaForMultipleChoice`, pair each question with each of its choices.
For one question, use
`pairs = model.tokenizer([question] * len(choices), text_pair=choices, padding=True, return_tensors="pt")`
and `inputs = {key: value.unsqueeze(0) for key, value in pairs.items()}`.
Pass tensors shaped `[batch, choices, tokens]` for both calibration and inference.
The pooler and classifier stay dense. Use `model(**inputs).logits` for one
score per choice and pass one zero-based choice index per question for loss.

### RemBERT

For `RemBertForMultipleChoice`, pair each prompt with each candidate.
Group the token tensors as `[batch, choices, sequence]` for calibration
and inference. The pooled classifier returns one logit per choice.
Use a checkpoint with a trained multiple-choice head.

For [RemBERT extractive question answering](https://huggingface.co/Sindhu/rembert-squad2/discussions/1),
encode the question and passage as a pair. `RemBertForQuestionAnswering`
returns `start_logits` and `end_logits` for token positions. The span head
stays dense during quantization.

For `RemBertForTokenClassification`, read `logits` with shape
`[batch, sequence, labels]`. Set ignored training labels to `-100`.
The [RemBERT NER checkpoint](https://huggingface.co/malduwais/rembert-finetuned-ner)
uses numbered tags and omits the pooler.

For `RemBertForSequenceClassification`, read `logits` for one score per
label and input sequence. The classifier uses the pooled first token.
The pooler and classifier remain dense after quantization.

For `RemBertForMaskedLM`, use a checkpoint with the masked prediction
head, such as [RemBERT Sindhi extended](https://huggingface.co/Kashif786/rembert-sindhi-extended).
Read `logits` at each `[MASK]` position. The output projection has its
own embedding width and stays dense.

Use a standalone `RemBertModel` safetensors checkpoint for bidirectional
token features (`last_hidden_state`) and first-token summaries (`pooler_output`).
The [Google encoder](https://huggingface.co/google/rembert/discussions/3)
also loads when its config omits `architectures`. An explicit
`RemBertForCausalLM` architecture or decoder flag keeps the causal path.

GPTQ and AWQ pack the four attention projections and both feed-forward
projections per block. The input embedding projection and pooler stay dense.
AWQ can fold the value projection into the attention output.

### Reformer masked language modeling

Load a bidirectional `ReformerForMaskedLM` checkpoint such as
[Nick1899/reformer-biological-papers-finetuned1](https://huggingface.co/Nick1899/reformer-biological-papers-finetuned1).
The model returns vocabulary logits at each input position. Set labels to
`-100` at positions to exclude from the loss. The prediction head reads both
residual streams and stays dense when GPTQ or AWQ packs the encoder.
Older exports can store its decoder bias as `lm_head.bias`.

### Reformer sequence classification

Load a `ReformerForSequenceClassification` checkpoint such as
[nadellaroshni/reformer_model](https://huggingface.co/nadellaroshni/reformer_model).
The classifier reads both residual streams at the first token. Preserve the
checkpoint's `is_decoder` setting. With causal masking the first token cannot
see later tokens. Bidirectional checkpoints can use context from later tokens.
GPTQ and AWQ pack the local and LSH attention projections and feed-forward
layers. The embeddings, normalization layers and classifier stay dense.
For reproducible long-input LSH routing, set `hash_seed` in the checkpoint.

### Reformer question answering

Use `GPTQModel.load` with a `ReformerForQuestionAnswering` checkpoint.
Pass `input_ids` and `attention_mask` to obtain `start_logits` and
`end_logits` for each token. Supply `start_positions` and `end_positions`
together for span loss. The projection reads both reversible streams.
Set `hash_seed` for reproducible routing across LSH chunks.

GPTQ and plain AWQ pack the local and LSH attention projections and the
feed-forward layers. The span projection stays dense. CPU verification
used the six-layer classifier backbone in bidirectional mode with a seeded
span projection. Answer quality requires a trained head.

### Choosing a decoder checkpoint

Of the 200 model types in the Transformers 5.25.1 causal-LM registry, GPT-QModel recognizes 196 directly. MusicGen and MusicGen Melody use the two standalone decoder types listed below. The two Gemma 4 speculative assistants require a parent model's embeddings and KV cache during inference.

The same model type can describe several tasks. Check the checkpoint's `config.json` before calling `GPTQModel.load`.

| Checkpoint family | Quantization scope |
| --- | --- |
| BERT-family decoders, `RoFormerForCausalLM` and `ReformerModelWithLMHead` | The trained checkpoint must declare `is_decoder: true`. BigBird also requires `attention_type: "original_full"`. X-MOD needs a language ID or its configured default language. |
| XLM and XLNet | XLM requires `causal: true`. XLNet requires `attn_type: "uni"`. |
| BART, BigBird-Pegasus, BlenderBot, BlenderBot Small, Marian, mBART, MVP, Pegasus, PLBART, ProphetNet, and TrOCR | Load a standalone causal decoder checkpoint such as `BartForCausalLM`. The quantization plan targets the autoregressive decoder. Encoder cross-attention retains its checkpoint precision for callers that provide encoder states. |
| Whisper | Use `WhisperForAudioClassification` for language identification. Load the full audio-to-text checkpoint for waveform calibration and generation, or load a standalone `WhisperForCausalLM` checkpoint for text calibration and caller-provided encoder states. |
| MusicGen and MusicGen Melody | Load the composite model with its text encoder and codec, or extract a standalone audio decoder. Composite calibration uses text tokens and audio decoder codes. Melody can also take chroma features. |
| Moshi | Extract the temporal decoder and calibrate with text IDs or the temporal decoder's fused embeddings. |
| Aria, Fuyu, GIT and MOSS Transcribe Diarize | Use representative image or audio examples for the composite checkpoint. The processor prepares the conditioning inputs and the quantizer targets the decoder projections. See [multimodal calibration](multimodal-calibration.md). |
| Emu3 | Load the standalone discrete-token decoder. Pass text and visual token IDs produced by the matching tokenizer and image codec. |
| Byte Latent Transformer | Calibrate on byte IDs. GPT-QModel runs the patcher and local encoder to build the input to the global transformer, whose projections are quantized. |
| BitNet | For an online AutoBitLinear checkpoint, use the dense source weights. GPT-QModel fits the quantizer to the ternary weights consumed during inference. |

Masked-language encoders, classifiers, standalone image/audio encoders and speculative assistant heads are outside this decoder inventory. For checkpoints with a separately registered text backbone, use that backbone's model type when quantizing its standalone release.

### CTRL sequence classification

Load a fine-tuned checkpoint declaring `CTRLForSequenceClassification` with
`model = GPTQModel.load(path)`. The base CTRL release supplies the decoder
weights. Classification also requires a trained, bias-free score projection.
Use `inputs = model.tokenizer(text, return_tensors="pt")` and read
`model(**inputs).logits` for one score per label.

With token IDs, the classifier selects the last non-padding token. Batches
larger than one require a configured pad token. Pass tokenized examples
with their attention masks for calibration. GPTQ and plain AWQ pack the
four attention projections and both feed-forward linears in each block.
The token table, normalization layers and score projection stay dense.

### OpenAI GPT sequence classification

Load an `OpenAIGPTForSequenceClassification` checkpoint with `GPTQModel.load`.
Supply `input_ids` and `attention_mask` for inference or calibration. Read
`model.model(**inputs).logits` for scores at the last non-padding token.
Set `pad_token_id` to the ID used in your input rows when batching. Without
a padding ID, use one sequence at a time.

GPTQ and plain AWQ pack the fused QKV, attention output and two MLP
projections per block. The score matrix stays dense. CPU verification
used [OpenAI GPT](https://huggingface.co/openai-community/openai-gpt/tree/1e0d4f3028acbffb47fe933cea64619c5ec1a002)
with a seeded three-class head. Classification quality requires a trained head.

### MusicGen composite checkpoints

Load a MusicGen or MusicGen Melody checkpoint with `GPTQModel.load`. The
processor prepares the text prompt and accepts optional 32 kHz waveforms.
MusicGen uses waveforms as a continuation prompt. Melody converts them to
chroma features for conditioning. Generation returns waveforms. Pass
`return_audio_codes=True` to receive the generated codebooks instead.

For GPTQ or AWQ, pass tensor calibration rows containing `input_ids`,
`attention_mask`, and `decoder_input_ids` with representative audio codes.
Melody rows may include `input_features` containing chroma. The quantizer targets
the audio decoder projections and preserves the text encoder and codec.

#### Calibrating an audio decoder

From the repository root, extract the decoder from a downloaded composite safetensors checkpoint into a new directory. The extractor supports MusicGen, MusicGen Melody and Moshi and verifies the weight names and shapes against the selected decoder. [Audio decoder extraction script](../scripts/extract_audio_decoder.py)

```sh
python -m scripts.extract_audio_decoder ./musicgen-small ./musicgen-small-decoder
```

For MusicGen, prepare one tensor dictionary per calibration batch. Flatten the codebook and batch axes of the codec token IDs to form `[batch * codebooks, frames]`. Keep the encoder hidden states in `[batch, conditioning_length, decoder_width]`. The following example assumes `calibration_batches` yields pairs of codec IDs and conditioning states from representative recordings and prompts.

```python
from gptqmodel import Quantize

samples = [
    {"input_ids": codebook_ids.flatten(0, 1), "encoder_hidden_states": conditioning_states}
    for codebook_ids, conditioning_states in calibration_batches
]
job = Quantize("gptq:int4", model="./musicgen-small-decoder", data=samples)
job.Run().save("./musicgen-small-decoder-4bit")
```

MusicGen uses cross-attention to the encoder states. MusicGen Melody consumes conditioning as a prefix. Both produce audio codes for the release's audio codec to reconstruct. The codec and text encoder can be loaded separately for inference.

### Task-specific ports

| Checkpoint task | GPT-QModel entry point |
| --- | --- |
| Continuous robot actions | `gptqmodel.models.ports.pi05.PI05ForConditionalGeneration` |
| Audio encoding and reconstruction | `gptqmodel.models.ports.wavtokenizer.WavTokenizerModel` |
| Token classification | `gptqmodel.models.ports.beam.BeamForTokenClassification` |
| Speech encoding | `gptqmodel.models.ports.omniasr.OmniASRAudioModel` |
| Decision scores | `gptqmodel.models.ports.jev.JevForDecision` |

These entry points load safetensors locally with `load`. WavTokenizer and PI0.5 have task-specific inference coverage. The OmniASR encoder-decoder quantization definition targets the language decoder. See the [release-by-release model inventory](transformers5-model-ports.md#models-introduced-in-transformers-523-through-5251).

### Megatron-BERT encoder

Load a standalone `MegatronBertModel` checkpoint such as
[KBLab's Swedish WordPiece model](https://huggingface.co/KBLab/megatron.bert-base.wordpiece-32k-pretok.25k-steps/tree/999a74498c2fcb0abd6da53488547829a59cc240).
Use `model.tokenizer(text, text_pair=other, return_tensors="pt")` for
paired text. Read final normalized token vectors from `last_hidden_state`
and the projected first token from `pooler_output`. GPTQ and AWQ pack
six attention and feed-forward projections per layer. The embeddings,
normalization layers and pooler stay dense. For autoregressive generation
use `MegatronBertForCausalLM` with `is_decoder` enabled.

For sequence classification, load a `MegatronBertForSequenceClassification`
checkpoint such as [KBLab Swedish Zero-Shot](https://huggingface.co/KBLab/megatron-bert-large-swedish-cased-165-zero-shot/tree/d30d440976c44a0272db86238c25a0df6b219ba3).
Pair a premise with a hypothesis and use `config.id2label` to map the
highest-scoring index from `logits` to entailment, neutral or contradiction.
GPTQ and AWQ keep the pooler and classifier in floating point.

For token classification, load a `MegatronBertForTokenClassification`
checkpoint such as [KBLab Swedish NER](https://huggingface.co/KBLab/bert-base-swedish-cased-reallysimple-ner/tree/e4470edd74f00b8ce0a5ce1eb370bd2762e973d3)
with `convert_bin=True` for the published PyTorch ZIP. Use
`logits.argmax(-1)` to obtain one label ID per token and map IDs through
`config.id2label`. Optional `labels` use `-100` to exclude positions
from the loss. The token classifier stays dense during GPTQ and AWQ.

For extractive question answering, load a `MegatronBertForQuestionAnswering`
checkpoint such as [GatorTronS QA](https://huggingface.co/longluu/Medical-QA-gatortrons-COVID-QA/tree/70f1ed6af03a477139cdcf3f4ed2024dec912db8).
Encode the question and context with
`model.tokenizer(question, text_pair=context, return_tensors="pt")`.
Choose an ordered span in the context using `start_logits` and `end_logits`.
Supply both `start_positions` and `end_positions` to compute the loss.
The two-output span head stays dense during GPTQ and AWQ.

For multiple choice, load a `MegatronBertForMultipleChoice` checkpoint
such as [GatorTron MedMCQA](https://huggingface.co/RUI525/GatorTron-finetune-MedMCQA-wo-context/tree/dac8bea5c25b33d1f9e20736714152253dfdcbe7)
with `convert_bin=True` for the published PyTorch ZIP. Tokenize each
prompt paired with each candidate and group the padded input tensors
as `[batch, choices, tokens]` for calibration and inference. Read one
score per choice from `logits` and pass one zero-based choice index
per example in `labels` to compute the loss. The pooler and classifier
stay dense during GPTQ and AWQ.

For masked-token prediction, load a `MegatronBertForMaskedLM` checkpoint
such as [KBLab Swedish Cased 600K](https://huggingface.co/KBLab/megatron-bert-base-swedish-cased-600k/tree/f1c26877cc1424c6679096a342f8bb2c9c050e5d).
Read `logits` at each mask position. For loss, supply token-aligned
`labels` with `-100` at positions to ignore. GPTQ and AWQ leave the
prediction head and its shared token embeddings in floating point.
For dense BF16 inference with this FP32 release, set
`dtypes=DtypeConfig(compute=torch.bfloat16, weights=torch.bfloat16)`
to keep the tied prediction biases at the same precision.

### XLM-RoBERTa XL

For multiple choice, load an `XLMRobertaXLForMultipleChoice` checkpoint.
Group candidate sequences as `[batch, choices, tokens]` for calibration and
inference. The dense classifier returns one score per choice.

For extractive question answering, load an `XLMRobertaXLForQuestionAnswering`
checkpoint. Pass paired questions and passages and read `start_logits` and
`end_logits` from the dense span projection.

For token classification, load an `XLMRobertaXLForTokenClassification`
checkpoint. The dense classifier scores each token separately. Use `-100`
to exclude padding or other positions from the loss.

For sequence classification, load an `XLMRobertaXLForSequenceClassification`
checkpoint. Read one row of logits per input. The classifier uses the first
token and remains dense for both GPTQ and AWQ.

For masked language modeling, use `facebook/xlm-roberta-xl` with
`XLMRobertaXLForMaskedLM`. Read the logits at each mask position. GPTQ and
AWQ preserve the shared token embedding and output projection in floating point.

Load a standalone `XLMRobertaXLModel` export with its tokenizer and pooler.
The encoder applies the final normalization after its last block. Use
`last_hidden_state` for token features or `pooler_output` for pooled features.
GPTQ and AWQ pack six projections per block and keep the pooler dense.
The original masked language release lacks pretrained pooling weights.

### X-MOD encoder

`XmodForMaskedLM` scores every vocabulary token at each position.
For SwissBERT, include `<mask>` in the input and choose the corresponding
language adapter. For example, `de_CH` has ID 0 and `fr_CH` has ID 1 in
the original SwissBERT checkpoint. Use `-100` for labels excluded from loss.

`XmodForSequenceClassification` scores the first token using a dense classifier.
For [mono-xm](https://huggingface.co/antoinelouis/mono-xm), tokenize each query
and candidate passage as a pair and compare their single relevance scores.
Use the language IDs from this checkpoint's own `languages` list.

`XmodForTokenClassification` predicts labels at each token position.
For [SwissBERT NER](https://huggingface.co/ZurichNLP/swissbert-ner), map
scores to BIO tags using the checkpoint's `id2label` and exclude padding
and special tokens. This checkpoint has four adapters.

`XmodForQuestionAnswering` returns start and end logits for extractive
questions. Encode each question and passage as a pair, supply the adapter
ID for each pair and select an ordered span within the passage.

`XmodForMultipleChoice` scores candidate sequences with input IDs and masks
shaped `[batch, choices, tokens]`. Pass one language ID per question to reuse
its adapter across candidates. For multilingual candidates, pass `lang_ids`
shaped `[batch, choices]`.

`XmodModel` returns token states and a pooled first-token representation.
Provide one integer `lang_ids` entry per example during calibration and inference,
or configure `default_language`. IDs index `config.languages` in checkpoint order.
GPTQ and AWQ pack six shared projections per layer and keep the language adapters
dense. Validation used all five adapters from [SwissBERT](https://huggingface.co/ZurichNLP/swissbert)
with a newly initialized pooler.

### XLM-RoBERTa encoder

Load an `XLMRobertaModel` checkpoint with `model = GPTQModel.load(path)`.
Use `model.tokenizer(texts, text_pair=pairs, padding=True, return_tensors="pt")`
for multilingual pairs. Pass the resulting token IDs and masks to the model
and use the same input format for calibration. The native encoder returns
`last_hidden_state` and `pooler_output`. GPTQ and AWQ pack six projections
per layer and retain embeddings and the pooler in floating point.
Decoder and cross-attention configurations keep the causal loader.

For `XLMRobertaForSequenceClassification`, use `model(**inputs).logits` to
obtain one score vector per example. For single-label tasks, look up the
highest-scoring index in `model.config.id2label`. GPTQ and AWQ leave both
linear layers of the first-token classifier in floating point.

For `XLMRobertaForTokenClassification`, `model(**inputs).logits` contains
one label vector per subword. Align `labels` with the tokenized input and
use `-100` for positions to ignore in the loss. GPTQ and AWQ leave the
token classifier in floating point.

For `XLMRobertaForQuestionAnswering`, encode questions with their contexts
as `text_pair`. Read `start_logits` and `end_logits` over the combined input.
Provide both `start_positions` and `end_positions` for loss. The two-output
span projection stays in floating point during GPTQ and AWQ quantization.

For `XLMRobertaForMultipleChoice`, tokenize the prompt with each candidate
as `text_pair`, pad the pairs together and reshape each tensor to
`[batch, choices, tokens]` for inference and calibration. Read one score per
candidate from `model(**inputs).logits` and pass one zero-based choice index
per example as `labels` for loss. The pooler and classifier stay dense.

For `XLMRobertaForMaskedLM`, tokenize text containing `<mask>` and read
`model(**inputs).logits` at each masked position for vocabulary scores.
Pass the original token IDs as `labels` at those positions and `-100`
elsewhere for loss. The vocabulary head stays dense and shares weights with
the input embeddings when weight tying is enabled.

### BigBird

For extractive question answering, pass the question and passage as a pair
to `BigBirdForQuestionAnswering`. The first separator ends the question.
Pass `question_lengths` including that separator to override detection.
Position zero remains available for unanswerable questions.

Use `BigBirdForTokenClassification` for per-token labels. The classifier
reads the final hidden states directly. Assign ignored positions the label
`-100` to exclude them from the loss.

For sequence classification, use `BigBirdForSequenceClassification`. The
classifier applies the configured activation to a projection of the first
token. Keep both members of a sentence pair together during calibration.

For masked-token prediction, load a `BigBirdForMaskedLM` export with the
pooler and vocabulary head. Both remain in floating point during quantization.
The classifier scores all input positions after removing sparse block padding.

Load a standalone `BigBirdModel` export with its pooler for bidirectional features.
The [Google BigBird base](https://huggingface.co/google/bigbird-roberta-base)
release includes additional pretraining heads. Export the encoder separately
and preserve its tokenizer. GPTQ and AWQ pack six projections per layer.

For `block_sparse`, evaluation uses full attention on inputs of at most
`(5 + 2 * num_random_blocks) * block_size` tokens. Longer inputs use sparse
blocks with global endpoints. The choice is made for each batch. This path
supports inference only. Causal checkpoints still require `original_full`.

### BERT encoder and task heads

For standalone `BertModel` checkpoints with a pooler, use `model = GPTQModel.load(path)`
and `inputs = model.tokenizer(text, padding=True, return_tensors="pt")`.
The result of `model(**inputs)` includes token vectors in `last_hidden_state`
and the projected first token after tanh in `pooler_output`. GPTQ and AWQ
quantize the six encoder projections per layer and retain the pooler in floating point.

With `BertForSequenceClassification`, pass one text or a sentence pair through
the model tokenizer. Read `model(**inputs).logits` for one row per example.
The classifier applies dropout and a linear projection to the pooled first token.
GPTQ and AWQ keep both the pooler and classifier in floating point.
For single-label classification, map each row’s highest-scoring index through
`model.config.id2label`.

For `BertForTokenClassification`, `model(**inputs).logits` has one score per
token and label. Align training labels with the tokenizer’s subword positions
and use `-100` to exclude positions from the loss. The token classifier skips
pooling and remains in floating point during GPTQ and AWQ quantization.

For extractive QA with `BertForQuestionAnswering`, encode each question with
`model.tokenizer(question, text_pair=context, return_tensors="pt")`.
The result of `model(**inputs)` gives `start_logits` and `end_logits` over the
combined sequence. Supply both `start_positions` and `end_positions` for loss.
GPTQ and AWQ leave the two-output span projection in floating point.

For `BertForMultipleChoice`, tokenize each prompt paired with each candidate
in example order. Pad the pairs together and reshape each tensor to
`[batch, choices, tokens]` for inference and calibration. The encoder processes
each pair independently. The dense classifier scores each pooled first token,
and `model(**inputs).logits` has shape `[batch, choices]`. Pass one zero-based
choice index per example as `labels` for loss.

For `BertForMaskedLM`, encode text containing `[MASK]` with the model tokenizer.
Read `model(**inputs).logits` at the masked positions for vocabulary scores.
To compute loss, pass original token IDs as `labels` at those positions and
`-100` elsewhere. This encoder omits the pooler and uses a dense vocabulary head.

Load a `BertForNextSentencePrediction` checkpoint with `model = GPTQModel.load(path)`.
Encode both sentences together with
`inputs = model.tokenizer(first, text_pair=second, padding=True, return_tensors="pt")`.
The two scores in `model(**inputs).logits` correspond to a continuation and
an unrelated sentence, respectively. Supply the token IDs, segment IDs and
attention masks together for calibration. GPTQ and AWQ pack six projections
per encoder layer and leave the pooler and sentence classifier dense.

For both pretraining heads, load a checkpoint whose configuration declares
`BertForPreTraining` and whose weights include both heads. Use the same sentence
pair inputs and read `prediction_logits` for per-token vocabulary scores and
`seq_relationship_logits` for the two sentence scores. Pass both `labels`
(use `-100` for ignored tokens) and `next_sentence_label` for the combined loss.
The vocabulary decoder stays dense and shares the token embedding weights
when `tie_word_embeddings` is enabled.

### CamemBERT encoder

Load a standalone `CamembertModel` checkpoint with `model = GPTQModel.load(path)`.
Use `inputs = model.tokenizer(texts, padding=True, return_tensors="pt")` to
prepare token IDs and attention masks for inference and calibration.
Read `model(**inputs).last_hidden_state` for token features and
`pooler_output` for one pooled vector per sequence. GPTQ and AWQ pack four
attention and two feed-forward projections per encoder layer. The embedding
tables and pooler stay dense.

For masked language modeling, load a `CamembertForMaskedLM` checkpoint such
as `almanach/camembert-base`. Include `<mask>` in the text and read
`model(**inputs).logits` at the masked positions. Supply token labels with
`-100` at ignored positions to compute loss. GPTQ and AWQ keep the vocabulary
decoder dense and preserve its weight tie to the token embeddings.

For sequence classification, load a `CamembertForSequenceClassification`
checkpoint and read `model(**inputs).logits`. The dense classifier uses the
first token to score each sequence. For single-label tasks, map the highest
scoring index through the checkpoint's `id2label` mapping. Supply one integer
label per input to compute loss.

For token classification, load a `CamembertForTokenClassification`
checkpoint. The dense classifier returns `model(**inputs).logits` with shape
`[batch, tokens, labels]`. Map class indices through `id2label`. For loss,
align labels with the tokenized input and use `-100` for padding, special
tokens and any subword positions you want to ignore.

For extractive question answering, load a `CamembertForQuestionAnswering`
checkpoint. Encode the question and passage together with
`inputs = model.tokenizer(question, text_pair=context, return_tensors="pt")`.
Use the same paired format for calibration. The dense span head returns
`start_logits` and `end_logits` for each token. For loss, pass `start_positions`
and `end_positions` as indices into the combined sequence.

For `CamembertForMultipleChoice`, encode each question with each candidate.
For one question, use
`pairs = model.tokenizer([question] * len(choices), text_pair=choices, padding=True, return_tensors="pt")`
and `inputs = {key: value.unsqueeze(0) for key, value in pairs.items()}`.
Use `[batch, choices, tokens]` tensors for both calibration and inference.
The dense pooler and classifier produce one score per choice in
`model(**inputs).logits`. Pass one zero-based choice index per question for loss.

### BioGPT

Use `GPTQModel.load(path)` with a fine-tuned `BioGptForSequenceClassification`
checkpoint. Install the `moses` extra for Tokenicer to read the legacy
`vocab.json` and `merges.txt` files. For a batch of texts, tokenize with
`inputs = model.tokenizer(texts, padding=True, return_tensors="pt")` and
read `model(**inputs).logits`. Each row uses the last non-padding token.

For token classification, load a fine-tuned `BioGptForTokenClassification`
checkpoint. Its logits have shape `[batch, sequence_length, num_labels]`.
Use `inputs.attention_mask` to exclude padding when interpreting token scores.
When supplying token labels, set ignored positions to `-100`.

For calibration, pass batches with `input_ids` and `attention_mask`. GPTQ and
plain AWQ pack the six attention and feed-forward projections per layer.
The score projection stays dense. The original `microsoft/biogpt` checkpoint
provides a language model and requires a trained head for classification.

### ERNIE encoder

Load a standalone `ErnieModel` checkpoint such as
[Text2Vec Chinese Paraphrase](https://huggingface.co/shibing624/text2vec-base-chinese-paraphrase/tree/e90c150a9c7fb55a67712a766d6820c55fb83cdd).
Pass `input_ids`, `attention_mask` and optional `token_type_ids` for paired
text. Checkpoints with `use_task_id` also accept per-token `task_type_ids`,
which default to zero. Read token vectors from `last_hidden_state` and
the pooled first-token representation from `pooler_output`.

For one prediction per sentence or pair, load an
`ErnieForSequenceClassification` checkpoint such as
[ERNIE Mini for Dianping reviews](https://huggingface.co/BitesBytesLab/ernie-3.0-mini-zh-finetune-dianping/tree/8e027a25a09b2a6b02c461e076b0f85d29e50d27).
Its `logits` contain five scores per review. Optional `labels` support
single-label classification, multi-label classification and regression
according to the checkpoint configuration.

For named entity recognition, load an `ErnieForTokenClassification`
checkpoint such as [ERNIE 3.0 Chinese NER](https://huggingface.co/gyr66/Ernie-3.0-base-chinese-finetuned-ner/tree/3f3c3fa40cf87298586dbbed55fd7ca1988719a8).
Use `logits.argmax(-1)` for one label ID per token and map the IDs through
`config.id2label`. Set optional `labels` to `-100` at padding and special
token positions to exclude them from the loss.

For extractive question answering, load an `ErnieForQuestionAnswering`
checkpoint such as [ERNIE 2.0 RecipeQA](https://huggingface.co/tamhuynh27/ernie-base-2.0en-finetuned-recipeqa-modified/tree/6d348381ef031af5c5113a55887934b3cdc331c1)
with `convert_bin=True` for the published PyTorch ZIP. Pass the question
and context as a pair. Use `start_logits` and `end_logits` to select an
ordered span within the context. Supply both `start_positions` and
`end_positions` for the loss.

For next-sentence prediction, load an `ErnieForNextSentencePrediction` checkpoint.
The dense relationship head scores sentence pairs from the pooled first token.
GPTQ and AWQ pack only the encoder projections.

For multiple choice, load an `ErnieForMultipleChoice` checkpoint such as
[ERNIE 2.0 English](https://huggingface.co/daze-unlv/nghuyong-ernie-2.0-base-en/tree/48fa1854b8acc3ebdc31e10097125d9dcd2c00e0).
Pair each prompt with each candidate, then group the padded token IDs,
masks and segment IDs into `[batch, choices, tokens]` for calibration
and inference. The model returns one score per choice. Pass one
zero-based choice index per example as `labels` to compute the loss.

For masked-token prediction, load an `ErnieForMaskedLM` checkpoint such as
the [ERNIE 3.0 Chinese safetensors conversion](https://huggingface.co/nghuyong/ernie-3.0-base-zh/tree/be1c25ce81315ef12b16b47aee74ab902a63bb93).
Read `logits` at the input mask positions. Optional `labels` align with
the input tokens and use `-100` to exclude positions from the loss.

GPTQ and AWQ pack six attention and feed-forward projections per layer.
The embeddings, layer norms, pooler and task heads stay dense. For autoregressive
generation, load an `ErnieForCausalLM` checkpoint with `is_decoder: true`.

### ERNIE 5.5 Flash

`GPTQModel.load` accepts the indexed FP8/MXFP4 checkpoint and GPTQ_V2 exports
from the `ernie5_5_moe` port, including older per-head MLA GPTQ payloads.
Projection GPTQ uses explicit decoder paths,
for example `layers.1.self_attn.wkv_b`. The bundled DSpark draft runs through
`forward_spec`. Placement rules and budgets can assign each draft layer
independently. AWQ and projection fusion are unavailable.

| Operation | Replacement before review | Current implementation |
| --- | --- | --- |
| MLA `wkv_b` | Expanded the current chunk and projected selected cached latents into per-head keys and values. | Folds the key matrix into each query and applies the value matrix after the weighted sum of latents. |
| GPTQ calibration | Captured inputs at the `wkv_b` linear. | Captures the normalized latents at `kv_norm` and saves the packed projection under the same checkpoint path. |
| Draft placement | Budgeted all draft weights as one unit. | Budgets each draft layer and each auxiliary module independently. |

```mermaid
flowchart TD
    A["ErnieMLAAttention.forward"] --> N["kv_norm"]
    N --> C["Cache normalized latents and rotary/index keys"]
    N --> G["quantize_projections captures latents for wkv_b"]
    G --> P["Pack GPTQ_V2 and replace wkv_b"]
    C --> S["Select past and local tokens"]
    W["wkv_b.decoded_weight"] --> Q["Fold key weight into the query"]
    Q --> D["Score selected latents and rotary keys"]
    S --> D
    D --> R["Sum weighted latents"]
    W --> V["Apply value weight"]
    R --> V
```

The MLA cache owns normalized latents, rotary keys and index keys. The decoded
`wkv_b` weight is local to the current forward. Released and legacy tensor
names are resolved when loading, and exports use canonical tensor paths.

### Data2Vec Text

Load a standalone `Data2VecTextModel` checkpoint with `GPTQModel.load(path)`.
An encoder export contains `embeddings`, `encoder` and `pooler` weights at
the root. Check the tensor names because a release marked `Data2VecTextModel`
can contain masked language model weights and omit the pooler. A newly
initialized pooler needs training before use for a downstream task.

For a checkpoint with `data2vec_text` and `lm_head` weights, use an export
with `architectures` set to `["Data2VecTextForMaskedLM"]`. Include `<mask>`
in the input and read `model(**inputs).logits` at the masked token positions.
Labels align with the input tokens. Use `-100` for unscored positions.
The masked language model keeps its prediction head dense by default.

For `Data2VecTextForSequenceClassification`, pass a second sentence with
`text_pair` for paired tasks. Read `model(**inputs).logits` for one vector
per example. The classifier uses the first token and stays dense by default.
Use class indices for single-label tasks, floating target vectors for
multilabel tasks, or scalar targets for regression.

For `Data2VecTextForTokenClassification`, `model(**inputs).logits` has shape
`[batch, tokens, labels]`. Supply one label per token. Use `-100` for padding
and unscored positions. The token classifier stays dense by default.

For `Data2VecTextForQuestionAnswering`, tokenize questions with passages
as `text_pair`. Read `start_logits` and `end_logits` at passage token
positions. Provide both `start_positions` and `end_positions` relative
to the combined sequence to compute the span loss. The span projection
stays dense by default.

For `Data2VecTextForMultipleChoice`, tokenize each prompt and candidate
as a pair, pad the pairs together and reshape each input tensor to
`[batch, choices, tokens]` for inference and calibration. Logits have shape
`[batch, choices]`. Supply one zero-based choice index per prompt for loss.
The pooler and classifier stay dense by default.

Tokenize with `inputs = model.tokenizer(texts, padding=True, return_tensors="pt")`
and read `model(**inputs).last_hidden_state` for token features or
`pooler_output` for pooled features. Use token IDs and masks for calibration.
GPTQ and AWQ pack six projections in each encoder layer and keep the
embeddings and pooler dense. Causal checkpoints retain the decoder path.

### ELECTRA

Use `model = GPTQModel.load(path)` with a standalone `ElectraModel` checkpoint
for bidirectional token features. The existing `ElectraForCausalLM` route
requires `is_decoder=true`. For an encoder, use
`inputs = model.tokenizer(texts, padding=True, return_tensors="pt")` and
read `model(**inputs).last_hidden_state`. Pass `text_pair` for paired inputs.

For `ElectraForPreTraining`, read `model(**inputs).logits` for one score per
token. A positive score predicts a replacement. Supply binary `labels`
with the token shape to compute loss over positions selected by the
attention mask. GPTQ and AWQ leave the discriminator head dense.

For an `ElectraForMaskedLM` generator, include `[MASK]` in the text and read
`model(**inputs).logits` at the masked positions. Labels align with the input
tokens. Set unscored labels to `-100`. The generator prediction transform
and vocabulary projection remain dense by default.

For `ElectraForSequenceClassification`, read `model(**inputs).logits` for
one prediction vector per sequence or sentence pair. The dense classifier
uses the first token. Pass class indices for single-label tasks, floating
target vectors for multilabel tasks, or scalar targets for regression.

For `ElectraForTokenClassification`, `model(**inputs).logits` has shape
`[batch, tokens, labels]`. The classifier stays dense by default. Provide
one label per token and use `-100` to exclude padding, special tokens or
unscored subtokens from the loss.

For `ElectraForQuestionAnswering`, tokenize questions with the passages
as `text_pair`. Read `start_logits` and `end_logits` at the passage token
positions. Pass both `start_positions` and `end_positions` in the combined
token sequence to compute the span loss. The span projection stays dense.

For `ElectraForMultipleChoice`, tokenize each prompt and candidate as a
pair, pad the pairs together, and reshape each input tensor to
`[batch, choices, tokens]` for inference and calibration. Logits have shape
`[batch, choices]`. Use one zero-based choice index per prompt as the label.
The sequence summary and classifier stay dense by default.

For calibration, provide token IDs, padding masks and any segment IDs. GPTQ
and AWQ pack six linear projections per encoder layer. The input embeddings,
optional embedding projection and layer normalization stay dense. AWQ can
fold value projection scales into the attention output projection.

### Persimmon

Load a `PersimmonForSequenceClassification` checkpoint with `GPTQModel.load`.
Supply `input_ids` and `attention_mask` and read `output.logits` for one
score per label and sequence. Set `pad_token_id` in the checkpoint config
for batched inputs. The classifier selects the last non-padding token
for either left or right padding. Use a trained `score.weight` for prediction.

For per-token predictions, load a `PersimmonForTokenClassification` checkpoint
with a trained score head. The logits have shape `[batch, sequence, labels]`.
Exclude padding positions from predictions using `attention_mask` and set
their labels to `-100` when computing loss.

GPTQ and plain AWQ pack the fused QKV, attention output and two MLP
projections per block. The score head, token embeddings and normalization
layers stay dense. Causal language model checkpoints keep their original route.

### PaddleOCR-VL

The `paddleocr_vl` definition loads the released PaddleOCR-VL configuration and
weights through a package-owned local port. The text decoder is quantized; the
vision tower, patch projector (`modality_projector`) and output head remain dense. The
released checkpoint format includes vision packing-position and head tensors
that are preserved for strict load and round trip even though OCR inference
does not execute them. Exports use canonical tensor paths. AWQ uses plain
packing without scale folding. Projection fusion remains unqualified.

`PaddleOCRVLProcessor` loads tokenizer assets through shared tokenization,
renders the publisher's `User:`/`Assistant:` template without automatic
BOS/EOS additions, and expands each image placeholder to the merged patch
count. Use `apply_chat_template(..., tokenize=True, return_dict=True)` to
return the model inputs together. Pass a PIL image, NumPy array or tensor to `PaddleOCRVLImageProcessor`:
it applies bicubic smart resize, RGB normalization and raster patch packing.
The model accepts `input_ids` with `pixel_values` and `image_grid_thw`; a 2D
mask covers the full prefix and a supplied 4D boolean or additive mask is also
accepted. Images are single-frame only; video, audio, multiple frames per
image, and arbitrary non-default checkpoint variants are not supported.

The clean-room implementation is based on the Apache-2.0
`PaddlePaddle/PaddleOCR-VL-1.5` release at
`c58f4eb0888f3eef2be7a5e9b093476b27f4af51`; see the port `NOTICE` for the
covered files. This release is not a trained-weight quality, GPU, accelerator
or fused-kernel claim.

For Ergo, GPTQModel quantizes the supported linear projections and preserves the checkpoint's stacked expert weights, including MXFP4 experts. Kolibri 1.1 supports plain AWQ on the decoder, including its routed and shared experts. Lara Mini, MiniCPM5 MoE, Granite Docling and LLaVA-OneVision-1.5 also use plain AWQ. The vision-language definitions target decoder projections. JEV quantization takes processor-prepared decision rows and retains the readout head and calibration metadata.

Kimi K3 / Linear AttnRes checkpoints are not quantizable: the ordinary
`GPTQModel.quantize()` looper cannot preserve AttnRes prefix/residual state and
rejects them.

### Step3-VL-10B

`step_robotics` loads the released Step3-VL-10B checkpoint through a package-owned
`LocalModelLoader`; checkpoint `auto_map` values are ignored. The model accepts
text-only prompts, `inputs_embeds`, and single- or multi-image multimodal
prompts through the `processor` attached by `GPTQModel.load()`. The processor
preserves the checkpoint tokenizer, chat template and saved image settings.
With the released settings it prepares a 728-pixel global image and optional
504-pixel crops for each input image. Image placeholders are replaced in order.
Truncation that removes any part of an image expansion raises `ValueError`.
Single-prompt generation preserves image and crop order across beams.

Released tensor names are accepted on load. New dense and GPTQ exports write
safetensors under the canonical runtime names and reload through GPT-QModel.

GPTQ targets the dense Qwen3 decoder attention and MLP projections declared by
the module tree. The vision tower, modality projector, token embeddings, norms
and untied output head remain dense by default. AWQ has no qualified fold or
replay policy for this layout, so it uses plain quantization until that
qualification exists. The vision tower and processor follow the published
behavior; image-embedding precompute, video, batched multimodal generation,
training, production BF16 accuracy and trained-checkpoint quality are not
qualified.

Qwen2.5-Omni supports quantizing its text output head with `lm_head=True`.
The head is `thinker.lm_head`; GPTQ defaults it to 8-bit, group size 32.
To use a 4-bit head, configure an explicit dynamic override:

```python
from gptqmodel import GPTQConfig, RecipeMix

mix = RecipeMix("gptq:int4", lm_head=GPTQConfig(bits=4, group_size=32))
```

This option quantizes the thinker's text head; the talker and audio decoder
retain their original weights. Tied output-head weights must be untied first.

### YuE2 audio codec

The standalone PyTorch codec accepts a local copy of the standard
`m-a-p/YuE2-Vae` release. Its convolutional layers run in floating point
outside the GPTQ and AWQ model registry.

Pass a 48 kHz stereo batch to `round_trip_audio(audio, src=directory)`.

```python
from gptqmodel.models.ports.yue2_vae.modeling import YuE2VAE


def round_trip_audio(audio, src="/models/YuE2-Vae"):
    codec = YuE2VAE.load(src=src)
    latents = codec.encode(audio)  # 48 kHz stereo input with shape [batch, 2, samples]
    reconstructed = codec.decode(latents)
    return reconstructed
```

Strided convolutions can shorten the reconstructed waveform. Check the
returned sample count before aligning it with the input.

### NVIDIA Nemotron Parse 1.2 and 2.0

Use the document processor to calibrate the decoder with a page and its
control tokens. GPTQ and AWQ cover self-attention, cross-attention and the
decoder MLP. The RADIO encoder and page projection stay in floating point.

Call `quantize_parser(pages)` with a list of PIL images.

```python
from gptqmodel import CalibrationConfig, GPTQConfig, GPTQModel


def quantize_parser(pages, src="nvidia/NVIDIA-Nemotron-Parse-2.0"):
    model = GPTQModel.load(src=src, quantization=GPTQConfig(bits=4, group_size=128))
    prompt = "</s><s><predict_bbox><predict_classes><output_markdown><predict_no_text_in_pic>"
    batches = [model.processor(images=page, text=prompt) for page in pages]  # PIL images
    model.quantize(CalibrationConfig(dataset=batches, batch_size=1, min_length=1))
    return model
```

### ZAC-1 speech codec

Load the standard Zyphra/ZAC-1 checkpoint from a local directory. Supply
equal-length, floating-point mono speech with shape `[batch, samples]` at
44.1 kHz. The encoder supports 0.5 to 600 seconds per clip and returns
aligned integer codes with shape `[batch, 10, frames]`.

Pass the batch and checkpoint directory to `round_trip_speech(speech, src=directory)`.

```python
from gptqmodel.models.ports.zac.encoding import ZacEncoder
from gptqmodel.models.ports.zac.modeling import ZacDecoder


def round_trip_speech(speech, src="/models/ZAC-1"):
    encoder = ZacEncoder.load(src=src)
    decoder = ZacDecoder.load(src=src)
    codes = encoder(speech)
    waveforms = decoder(codes)[..., :speech.size(-1)]
    return waveforms
```

Each frame produces 2,940 samples. The slice removes padding from the last
frame. Both components run in floating point outside the GPTQ/AWQ registry.

### ZONOS3-Mini speech-token inference

The standalone floating-point backbone takes one prompt at a time. Write
numbers and abbreviations as spoken words. Load both local checkpoint
directories to synthesize a waveform.

For example, call `synthesize("Hello there.")` with the local directories shown below.

```python
import torch
from gptqmodel.models.ports.zac.modeling import ZacDecoder
from gptqmodel.models.ports.zonos3_mini.modeling import Zonos3Mini


def synthesize(text, src="/models/ZONOS3-Mini", decoder_src="/models/ZAC-1"):
    model = Zonos3Mini.load(src=src)
    prompt = model.prompt(text, model.load_tokenizer(src=src))
    frames = model.generate_frames(prompt, temperature=0.75, repetition_penalty=2.4)
    codes = model.align_frames(frames)
    with torch.no_grad():
        waveform = ZacDecoder.load(src=decoder_src)(codes)
    return waveform
```

The backbone accepts precomputed speaker embeddings. The separate speaker
encoder, automatic text normalization and GPTQ/AWQ packing are unsupported.

### ZONOS3-Small speech and text inference

The standalone loader reads the indexed 95-shard checkpoint. It keeps the
backbone resident in memory. Allow room for approximately 123 GB of weights,
plus the FP32 audio encoder, activations and cache. This path supports one
prompt at a time and uses floating-point weights.

Call `speech_and_text(waveform)` with mono audio to get the transcript and example speech codes.

```python
from gptqmodel.models.ports.zonos3_small.modeling import Zonos3Small


def speech_and_text(waveform, src="/models/ZONOS3-Small"):
    model = Zonos3Small.load(src=src)
    tokenizer = model.load_tokenizer(src=src)

    # Transcribe one mono 44.1 kHz waveform shaped [1, samples].
    prompt = model.audio_prompt(waveform, tokenizer, task="asr")
    tokens = model.generate_text(prompt, audio_values=waveform)
    transcript = tokenizer.decode(tokens[0].tolist(), skip_special_tokens=True)

    # Generate aligned codes for the standalone ZAC-1 decoder.
    prompt = model.prompt("Hello there.", tokenizer, task="tts")
    frames = model.generate_frames(prompt, temperature=0.75, repetition_penalty=2.4)
    codes = model.align_frames(frames)
    return transcript, codes
```

The text and audio heads were compared with a reduced reference model.
The waveform encoder and audio tower were also checked with released weights.
Full-checkpoint generation and GPTQ/AWQ packing remain unverified.

### Cohere Transcribe 2 and Nano

Use the native processor with 16 kHz mono clips up to 35 seconds. Pass its
output to `model.generate` for transcription. Use
`return_alignment_logits=True` for CTC and word-boundary logits, or
`return_word_timestamp_logits=True` for CTC logits alone.

For GPTQ or AWQ, calibrate with one representative audio clip and its decoder
prompt and transcript tokens per row. Quantization targets the decoder
attention and feed-forward projections. The encoder, alignment heads, and
tied embedding and output weights retain floating-point precision.

### Qwen3 ASR

Load a Qwen3-ASR 0.6B or 1.7B transcription checkpoint with `GPTQModel.load`.
Use `processor.apply_transcription_request` with 16 kHz mono audio, pass the
result to `model.generate`, and decode only the newly generated token IDs.
Use `return_format="transcription_only"` to remove the language prefix.

For GPTQ or AWQ, use processor batches with representative speech and
decoder prompts. GPT-QModel quantizes the Qwen3 decoder projections and
keeps the audio tower in floating point.

### Kosmos-2 grounded captioning

Load the released 224-pixel Kosmos-2 checkpoint with `GPTQModel.load`.
Supply one image per prompt and start the prompt with `<grounding>` to ask
for phrase-level image grounding. Keep the vocabulary's grounding tags in
the decoded text until the processor extracts character spans and normalized
boxes. [Microsoft checkpoint](https://huggingface.co/microsoft/kosmos-2-patch14-224)

```python
from gptqmodel import GPTQModel

model = GPTQModel.load("microsoft/kosmos-2-patch14-224")
inputs = model.processor(images=image, text="<grounding>An image of", return_tensors="pt")
ids = model.generate(**inputs.to(model.model.device), max_new_tokens=48)
text = model.processor.batch_decode(ids, skip_special_tokens=True)[0]
caption, regions = model.processor.post_process_generation(text)
```

GPTQ and plain AWQ pack six text decoder linears per block, including both
feed-forward projections. The CLIP weights, image projector and layer norms
stay in floating point. Supply one processor batch per calibration row.

```mermaid
flowchart LR
    I[Image] --> P["Kosmos2Processor"]
    T[Text and optional boxes] --> P
    P --> V["CLIPVisionModel"]
    V --> Q["Kosmos2ImageProjection"]
    P --> S["Tokenicer IDs and image slot mask"]
    Q --> M["Kosmos2TextModel image conditioning"]
    S --> M
    M --> H["Text decoder and cache"]
    H --> O["Kosmos2Processor post_process_generation"]
```

### Florence-2

Load the Florence Community Base or Base FT safetensors checkpoint. The
processor assembles image slots and task prompts and uses Tokenicer for
encoding and decoding. GPTQ and plain AWQ quantize ten BART decoder
projections per layer. The image tower and BART encoder retain floating-point
weights. The original Microsoft release uses a separate DaViT tensor layout.
[Base](https://huggingface.co/florence-community/Florence-2-base) · [Base FT](https://huggingface.co/florence-community/Florence-2-base-ft)

For encoder and decoder features, load a `Florence2Model` checkpoint with
`GPTQModel.load(path)`. Pass the processed image and prompt to the model
with `decoder_input_ids` for the target sequence. The result contains
`encoder_last_hidden_state` for the source and `last_hidden_state` for the
decoder. Omitting decoder IDs starts the decoder with one token. For text
generation, use the conditional generation checkpoint as shown below.

```python
from gptqmodel import PlacementConfig, GPTQModel
from PIL import Image

model = GPTQModel.load("florence-community/Florence-2-base-ft", placement=PlacementConfig(device="cuda:0"))
image = Image.open("photo.png").convert("RGB")
task = "<OD>"
batch = model.processor(images=image, text=task).to("cuda:0")
ids = model.generate(**batch, max_new_tokens=64)
text = model.processor.decode(ids[0], skip_special_tokens=False)
print(model.processor.post_process_generation(text=text, task=task, image_size=image.size))
```

For quantization, pass processor-prepared rows with `decoder_input_ids`
or `labels` containing target token IDs. Decode caption and OCR output as
text. Object detection returns image coordinates using the original image
dimensions.

### UDOP

For document features, load a standalone `UdopModel` checkpoint. Supply
`decoder_input_ids` with the document inputs and read `last_hidden_state`
for the decoder or `encoder_last_hidden_state` for the fused document.
This architecture stores separate sequence bias tables and has no generation
head. GPTQ and plain AWQ quantize ten projections per decoder block.

UDOP reads page images with word-level bounding boxes and generates answers
to document questions. Large uses a 224-pixel canvas and Large-512 uses a
512-pixel canvas. Tokenicer aligns OCR words and boxes to input tokens and
decodes generated tokens. GPTQ and AWQ quantize ten T5 decoder projections
per layer while the document encoder runs in floating point.
[UDOP Large](https://huggingface.co/microsoft/udop-large) · [UDOP Large-512](https://huggingface.co/microsoft/udop-large-512)

```python
from gptqmodel import PlacementConfig, GPTQModel
from PIL import Image

model = GPTQModel.load("microsoft/udop-large", placement=PlacementConfig(device="cuda:0"))
image = Image.open("invoice.png").convert("RGB")
batch = model.processor(
    images=image,
    text="Question answering. What is the total due?",
    text_pair=words,
    boxes=boxes,
    apply_ocr=False,
).to(model.model.device)
ids = model.generate(**batch, max_new_tokens=32)
print(model.processor.batch_decode(ids, skip_special_tokens=True))
```

Provide one `[left, top, right, bottom]` box per OCR word, with each
coordinate normalized to 0–1000 against the original page dimensions.
With the optional `pytesseract` package and Tesseract executable installed,
omit `text_pair`, `boxes` and `apply_ocr` to recognize words from the image.
For calibration, pass processor-prepared rows with `decoder_input_ids` or
`labels` containing target token IDs.

### Kosmos-2.5 OCR and Markdown

Load the official sharded safetensors checkpoint with `GPTQModel.load`. Use
`<ocr>` for text blocks with bounding coordinates and `<md>` for Markdown.
The processor returns the resized `width` and `height` for interpreting OCR
coordinates in the patch grid. [Microsoft Kosmos-2.5 checkpoint](https://huggingface.co/microsoft/kosmos-2.5/tree/ec3c8051b697166514a31d646cfa36d6ef4c93d7)

```python
from gptqmodel import GPTQModel

model = GPTQModel.load("microsoft/kosmos-2.5")
batch = model.processor(images=image, text="<ocr>", return_tensors="pt").to(model.model.device)
sequences = model.generate(**batch, max_new_tokens=256)
print(model.processor.batch_decode(sequences[:, batch.input_ids.shape[-1]:], skip_special_tokens=True))
```

```mermaid
flowchart LR
    A[Document image] --> B[Positioned image patches]
    B --> C[Vision encoder and latent resampler]
    C --> D[Image slots in the task prompt]
    D --> E[Cached decoder]
    E --> F[Tokenicer OCR or Markdown text]
```

GPTQ and plain AWQ quantize six projections per decoder block. The vision
encoder, image resampler, segment embeddings, and tied token weights stay
dense. For calibration, provide processor output for each image and task prompt.

### BLIP text features

Load a standalone bidirectional `BlipTextModel` with
`model = GPTQModel.load(path, placement=PlacementConfig(device="cpu"))`.
For [BLIP ITM Base COCO](https://huggingface.co/Salesforce/blip-itm-base-coco/tree/bed8ad38cb2d04a5a4bdf2d071b3c3c0a4aa724c),
save `text_config` as `config.json` with `"model_type": "blip_text_model"`,
`"architectures": ["BlipTextModel"]` and `"add_pooling_layer": false` because
this checkpoint has no pooler. Save the `text_encoder.` tensors alongside
the config, with or without that prefix.

Calibrate with `input_ids` and `attention_mask` rows. GPTQ and plain AWQ pack
the self-attention and MLP projections. Image cross-attention and the optional
pooler stay dense. For image-conditioned token features, also pass
`encoder_hidden_states` and `encoder_attention_mask` to `model.model`.

### BLIP image features

Load standalone `BlipVisionModel` checkpoints with
`model = GPTQModel.load(path, placement=PlacementConfig(device="cpu"))`.
For the [BLIP retrieval encoder](https://huggingface.co/Salesforce/blip-itm-base-coco),
save the nested `vision_config` as `config.json` with
`"model_type": "blip_vision_model"` and `"architectures": ["BlipVisionModel"]`.
Keep the image processor configuration and vision weights in the same directory.
Both bare and `vision_model.`-prefixed encoder tensors are supported.

Use `model.processor(image)` to prepare image-only calibration rows.
GPTQ and plain AWQ pack fused QKV, attention output and both MLP projections.
For a 384-pixel square image, `model.model(**model.processor(image))` returns
577 tokens in `last_hidden_state` and a 768-dimensional `pooler_output`.
The text encoder and retrieval heads are unnecessary.

### BLIP image captioning

Load either Salesforce captioning checkpoint with `GPTQModel.load`. The
original Base release uses PyTorch ZIP weights. Set
`convert_bin=True` on its first load to convert and cache the
safetensors through DataShoal. [Base checkpoint](https://huggingface.co/Salesforce/blip-image-captioning-base) · [Large checkpoint](https://huggingface.co/Salesforce/blip-image-captioning-large)

```python
from PIL import Image
from gptqmodel import PlacementConfig, GPTQModel

model = GPTQModel.load("Salesforce/blip-image-captioning-large", placement=PlacementConfig(device="cuda:0"))
with Image.open("photo.jpg") as image:
    inputs = model.processor(images=image, text="a photograph of", return_tensors="pt")
ids = model.generate(**inputs.to("cuda:0"), max_new_tokens=24)
caption = model.processor.batch_decode(ids, skip_special_tokens=True)[0]
```

Omit `text` for image-only captioning. For quantization, pass processor-prepared
image and caption batches to `CalibrationConfig(dataset=...)`. GPTQ and
plain AWQ quantize the text decoder's attention and MLP projections. The
image encoder and caption output head remain dense.

#### BLIP paired features

Load a checkpoint with `"architectures": ["BlipModel"]` and `"model_type": "blip"`
using `model = GPTQModel.load(path, placement=PlacementConfig(device="cpu"))`.
This architecture requires a text pooler, bias-free text and image projections
and a learned logit scale. Keep the original architecture for ITM releases,
which use a different scoring head.

Call `model.model(input_ids=ids, attention_mask=mask, pixel_values=pixels)`
for normalized features and similarities between every text and image.
The two batches can differ in size for inference. Use matching pairs for
`return_loss=True`. Calibrate with pixel batches as for retrieval. GPTQ and
plain AWQ pack the vision encoder. The text tower and both projections stay dense.

#### BLIP image-text retrieval

Load [BLIP ITM Base COCO](https://huggingface.co/Salesforce/blip-itm-base-coco/tree/bed8ad38cb2d04a5a4bdf2d071b3c3c0a4aa724c)
with `model = GPTQModel.load("Salesforce/blip-itm-base-coco", placement=PlacementConfig(device="cpu"), convert_bin=True)`.
DataShoal caches the converted weights. Prepare paired images and captions with
`inputs = model.processor(images=images, text=captions, padding=True, return_tensors="pt")`.
Use `model.model(**inputs).itm_score` for two logits per pair, with the match
score in column 1. Pass `use_itm_head=False` to score every image against
every caption using cosine similarity. The two batch sizes can then differ.

For this checkpoint, calibrate with image batches. GPTQ and plain AWQ pack
48 vision projections across 12 blocks. Text attention, both feature
projections and the matching head remain dense.

#### BLIP visual question answering

Load [BLIP VQA Base](https://huggingface.co/Salesforce/blip-vqa-base/tree/787b3d35d57e49572baabd22884b3d5a05acf072)
with `model = GPTQModel.load("Salesforce/blip-vqa-base", placement=PlacementConfig(device="cpu"))`.
Pair each image with a question using
`inputs = model.processor(images=images, text=questions, padding=True, return_tensors="pt")`.
Generate answers with `ids = model.model.generate(**inputs, max_new_tokens=12)`
and decode with `model.tokenizer.batch_decode(ids, skip_special_tokens=True)`.
Calibrate with image batches. GPTQ and plain AWQ pack 48 vision projections
across 12 blocks and keep the question encoder and answer decoder dense.

### DeepSeek-VL Hybrid

The [typed DeepSeek-VL 7B chat release](https://huggingface.co/deepseek-community/deepseek-vl-7b-chat/tree/4d6f7f4aad464b5426a5321d176a11da6191ba60)
combines a 384-pixel SigLIP view and a 1024-pixel SAM view into 576 visual tokens
per image. Tokenicer handles the published tokenizer and chat template. GPTQ and
AWQ quantize the 210 Llama decoder projections. The two vision towers and the
image aligner use their dense weights.

```python
from PIL import Image
from gptqmodel import PlacementConfig, GPTQModel

model = GPTQModel.load("deepseek-community/deepseek-vl-7b-chat", placement=PlacementConfig(device="cuda:0"))
conversation = [{"role": "user", "content": [
    {"type": "image", "image": Image.open("photo.jpg").convert("RGB")},
    {"type": "text", "text": "What is shown in this image?"},
]}]
inputs = model.processor.apply_chat_template(
    conversation, add_generation_prompt=True, tokenize=True,
    return_dict=True, return_tensors="pt",
).to("cuda:0")
output = model.generate(**inputs, max_new_tokens=64, do_sample=False)
print(model.processor.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0])
```

### Janus-Pro-1B

GPT-QModel supports image understanding and text generation with the [typed
Janus-Pro-1B safetensors checkpoint](https://huggingface.co/deepseek-community/Janus-Pro-1B).
Four-bit GPTQ and plain AWQ pack the Llama decoder projections. The vision
tower, image alignment layers, token embedding, and language head stay dense.
Tokenicer supplies the tokenizer and chat template.

```python
from PIL import Image
from gptqmodel import PlacementConfig, GPTQModel

model = GPTQModel.load("deepseek-community/Janus-Pro-1B", placement=PlacementConfig(device="cuda:0"))
messages = [{"role": "user", "content": [
    {"type": "image", "image": Image.open("photo.jpg").convert("RGB")},
    {"type": "text", "text": "What is shown?"},
]}]
inputs = model.processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
).to("cuda:0")
tokens = model.generate(**inputs, max_new_tokens=32)
print(model.processor.batch_decode(tokens[:, inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

The image synthesis mode raises a clear error. Packed checkpoints omit the
source's VQ and image synthesis weights.

### FastVLM 0.5B

Load the [published FastVLM 0.5B conversion](https://huggingface.co/KamilaMila/FastVLM-0.5B)
with the `fast_vlm` checkpoint type. The existing `gptqmodel[media]` extra provides
the `timm` FastViT backbone. The original Apple checkpoint uses the
`llava_qwen2` type. [Apple release and weight license](https://huggingface.co/apple/FastVLM-0.5B)

```python
from PIL import Image
from gptqmodel import PlacementConfig, GPTQModel

model = GPTQModel.load("KamilaMila/FastVLM-0.5B", placement=PlacementConfig(device="cuda:0"))
with Image.open("scene.jpg") as image:
    prompt = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": "Describe this image."},
    ]}]
    batch = model.processor.apply_chat_template(
        prompt, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
    )
ids = model.generate(**batch.to("cuda:0"), max_new_tokens=32, do_sample=False)
answer = model.processor.batch_decode(ids[:, batch.input_ids.size(1):], skip_special_tokens=True)
```

Tokenicer renders the checkpoint template and tokenizes the prompt. The released
processor emits 256 image placeholders for each 1024×1024 image. Set
`model.processor.tokenizer.padding_side = "left"` and pass
`processor_kwargs={"padding": True}` for batched generation. GPTQ and plain AWQ
pack the 168 Qwen2 decoder projections. Calibration accepts processor rows with
`input_ids`, `attention_mask` and `pixel_values`. The vision tower, projector,
and tied embedding and output weight stay dense.

### MiniCPM-V 4.7 1B

The `minicpmv4_7` port covers text, image, and video understanding with the
[dense OpenBMB 1B checkpoint](https://huggingface.co/openbmb/MiniCPM-V-4.7-1B/tree/ad9bf379feb71204c888b22923d63322452407f9).
The processor uses Tokenicer for chat templates, tokenization, and decoding.
Image thumbnails, detail slices, and video frames receive spatial canvas
positions for the Qwen3.5 decoder. For 4× merging, pass `downsample_mode="4x"`
to both the processor and generation. The release defaults to 16× merging.

```python
from PIL import Image
from gptqmodel import PlacementConfig, GPTQModel, SDPAttn

model = GPTQModel.load("openbmb/MiniCPM-V-4.7-1B", placement=PlacementConfig(device="cuda:0"), attn=SDPAttn())
with Image.open("photo.png") as image:
    prompt = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": "Describe the image in one sentence."},
    ]}]
    batch = model.processor.apply_chat_template(
        prompt, tokenize=True, add_generation_prompt=True, enable_thinking=False,
        return_dict=True, return_tensors="pt",
    )
ids = model.generate(**batch.to("cuda:0"), do_sample=False, max_new_tokens=64)
text = model.processor.batch_decode(ids[:, batch.input_ids.size(1):], skip_special_tokens=True)
```

GPTQ and plain AWQ pack the 150 eligible decoder projections. Calibration
accepts conversations or processor rows with token ids, modality labels, and
packed visual tensors. The vision tower, spatial mergers, separate input and
output weights, and DeltaNet recurrence controls stay dense. The 35B MoE
checkpoint requires a separate model plan.

```mermaid
flowchart LR
    A["MiniCPMV4_7Processor"] --> B["Token ids, modality labels and patch grids"]
    A --> C["Packed pixels"]
    B --> D["get_rope_index places thumbnails, slices and frames"]
    D --> E["Qwen3.5 decoder prefill"]
    D -->|"Grid and token count disagree"| G["ValueError"]
    C --> F["MiniCPM-V vision tower and merger"]
    F --> E
    E --> H["Cache holds each row's rotary offset"]
    H --> I["Subsequent text tokens"]
    classDef error fill:#fce8e6,stroke:#b42318,color:#7a271a
    class G error
```

### MiniCPM-OCR 1.0

Load the [published OpenBMB MiniCPM-OCR checkpoint](https://huggingface.co/openbmb/MiniCPM-OCR-1.0/tree/883ca368d17335b9ce5aa6fef4d000ef0684fcaa)
to recognize text from document images or crops. The model uses the
`minicpm_ocr` checkpoint type. Tokenicer renders the chat template, tokenizes the
prompt, and decodes the output. The image processor uses torchvision, available
in the existing `gptqmodel[media]` and `gptqmodel[video]` extras.

```python
from PIL import Image
from gptqmodel import PlacementConfig, GPTQModel

model = GPTQModel.load("openbmb/MiniCPM-OCR-1.0", placement=PlacementConfig(device="cuda:0"))
with Image.open("document.png") as image:
    prompt = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": "Read the text in this image."},
    ]}]
    batch = model.processor.apply_chat_template(
        prompt, tokenize=True, add_generation_prompt=True, enable_thinking=False,
        return_dict=True, return_tensors="pt",
    )
ids = model.generate(**batch.to("cuda:0"), do_sample=False, max_new_tokens=128)
text = model.processor.batch_decode(ids[:, batch.input_ids.size(1):], skip_special_tokens=True)
```

The published processor uses 4× spatial merging and a 448-pixel resize target.
Pass `processor_kwargs={"small_image_upsize": "never"}` to keep small images
near their original resolution, or select `"adaptive"` for glyph-sensitive
resizing with the OpenCV dependency in `gptqmodel[video]`. Use the same
`downsample_mode="16x"` for the processor and `generate` to select 16× merging.
The port covers image recognition. OpenBMB ships page layout detection and
aggregation in its separate OCR SDK.

GPTQ and AWQ pack the 150 quantizable Qwen3.5 decoder projections.
Calibration accepts image conversations or processor batches with `input_ids`,
`attention_mask`, `pixel_values`, and `target_sizes`. The vision tower, spatial
mergers, tied embedding and output weight, and DeltaNet recurrence controls stay
dense.

```mermaid
flowchart LR
    A["MiniCPMOcrProcessor"] --> B["_overview_size and _refine_slices"]
    B -->|"always or never"| C["Packed patches and target sizes"]
    B -->|"adaptive"| D["_glyph_resolution"]
    D --> C
    D -. "OpenCV missing" .-> E["ImportError"]
    C --> F["MiniCPMOcrForConditionalGeneration"]
    F --> G["Native mixed decoder and cache"]
    G --> H["Tokenicer decode"]
    classDef error fill:#fce8e6,stroke:#b42318,color:#7a271a
    class E error
```

### PP-Chart2Table

Load the published [PaddlePaddle PP-Chart2Table safetensors](https://huggingface.co/PaddlePaddle/PP-Chart2Table_safetensors)
to extract table text from Chinese and English charts. The checkpoint's template supplies
the chart instruction and image placeholders. Tokenicer renders the template and decodes
the generated text.

```python
from PIL import Image
from gptqmodel import PlacementConfig, GPTQModel

model = GPTQModel.load("PaddlePaddle/PP-Chart2Table_safetensors", placement=PlacementConfig(device="cuda:0"))
with Image.open("chart.png") as image:
    prompt = [{"role": "user", "content": [{"type": "image", "image": image}]}]
    batch = model.processor.apply_chat_template(
        prompt, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
    )
ids = model.generate(**batch.to("cuda:0"), max_new_tokens=256, do_sample=False)
tables = model.processor.batch_decode(ids[:, batch.input_ids.size(1):], skip_special_tokens=True)
```

Pass a list of prompts with `processor_kwargs={"padding": True}` to batch charts. Use processor-shaped
rows containing `input_ids`, `attention_mask` and `pixel_values` for calibration.
GPTQ and plain AWQ pack the language decoder's seven attention and MLP projections
per layer. The image tower, projector, and tied embedding and output weights stay dense.

### PP-FormulaNet

The PaddlePaddle PP-FormulaNet L and Plus L safetensors checkpoints recognize
LaTeX formulas from images. Load the released checkpoints through `GPTQModel.load`.
[L](https://huggingface.co/PaddlePaddle/PP-FormulaNet-L_safetensors) · [Plus L](https://huggingface.co/PaddlePaddle/PP-FormulaNet_plus-L_safetensors)

```python
from PIL import Image
from gptqmodel import PlacementConfig, GPTQModel

model = GPTQModel.load("PaddlePaddle/PP-FormulaNet_plus-L_safetensors", placement=PlacementConfig(device="cuda:0"))
with Image.open("equation.png") as image:
    batch = model.processor(images=image)
ids = model.generate(**batch.to("cuda:0"), max_new_tokens=128)
latex = model.processor.batch_decode(ids, skip_special_tokens=True)
```

`batch_decode` returns the original Tokenicer-decoded LaTeX, including its
spacing. Build calibration rows from processor `pixel_values` and Tokenicer
`labels` or `decoder_input_ids`. GPTQ and plain AWQ pack ten attention and
feed-forward projections per decoder layer. The image encoder, token
embedding and language-model head use dense weights.

### DINOv3 ConvNeXt Tiny

[DINOv3 ConvNeXt Tiny](https://huggingface.co/facebook/dinov3-convnext-tiny-pretrain-lvd1689m)
extracts image features with four convolutional stages. The official checkpoint
requires access approval. Validation used a [public snapshot](https://huggingface.co/dflorea/dinov3-convnext-tiny-pretrain-lvd1689m-andina/tree/4eaeaffcdd7e21c1f51b8d5136f21dcab1561dd5)
with the same safetensors SHA-256. The DINOv3 license applies to the weights.

Load a local snapshot with `model = GPTQModel.load(path)` and run
`features = model(**model.processor(images=image))`. For a 224 × 224 RGB
image, `features.last_hidden_state` contains 50 vectors of width 768. The
first is `features.pooler_output`, computed by averaging the final spatial
grid before normalization. The remaining 49 vectors represent a 7 × 7 grid
in row-major order.

For multiscale features, load a Tiny `DINOv3ConvNextBackbone` checkpoint.
Select stages with `out_indices` or `out_features`. Index 0 (`stem`) returns
the input pixels. Stages 1 through 4 return unnormalized grids with strides
4, 8, 16 and 32. By default, `features.feature_maps` contains only stage 4.
Pass `output_hidden_states=True` to retain all five grids.

GPTQ and plain AWQ pack the two pointwise MLP projections in each of the
18 blocks. Convolutions, layer scales and normalization stay dense.

### DINOv3 ViT Small

[DINOv3 ViT-S/16](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m)
is a standalone image encoder. The official release requires access approval.
Validation used the [public snapshot](https://huggingface.co/Tooony133/dinov3-vits16-pretrain-lvd1689m/tree/fc6921f7a0b44d5b33ab4482cfed5443db6ccd81)
with the same safetensors SHA-256. Follow the DINOv3 license for use of the weights.

Load a local snapshot with `model = GPTQModel.load(path)` and run
`features = model(**model.processor(images=image))`. For a 224 × 224 image,
`features.pooler_output` contains the 384-dimensional class vector.
`features.last_hidden_state[:, 5:]` holds the 14 × 14 patch grid in row-major
order after one class token and four registers. Only patches receive 2D rotary
positions.

For intermediate features, set `architectures` to `["DINOv3ViTBackbone"]`
and `out_indices` to the desired stages in a local configuration. Index 0
selects the stem and 1 through 12 select encoder layers. The default returns
only the last layer. By default each entry in `features.feature_maps` contains normalized
patches without class or register tokens. For 224 × 224 inputs, the shape is
`[batch, 384, 14, 14]` or `[batch, 196, 384]` with `reshape_hidden_states=false`.
Setting `apply_layernorm=false` skips normalization for intermediate stages.
The final encoder layer always uses the learned normalization.

GPTQ and plain AWQ quantize 72 attention and MLP projections across 12 blocks.
The patch convolution, learned tokens, layer scales and normalization stay
dense. This port covers the ungated ViT Small architecture.

### DINOv2 Small

Standalone `Dinov2Backbone` checkpoints return `model.model(pixel_values=pixels).feature_maps`.
Select stages with `out_features` (for example, `["stem", "stage6", "stage12"]`)
or ordered `out_indices`. The default selects the final stage. With
`reshape_hidden_states=true`, each map contains only patches in channels-first
order. Set it to false to retain the class token. `apply_layernorm` controls
normalization of each selected stage. The same vision projections and plain
AWQ policy apply as for the feature encoder.

The native [DINOv2 Small checkpoint](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056)
returns a pooled class token and the full sequence of normalized image features.
The released processor resizes the short edge to 256 pixels and crops a 224-pixel square.

```python
from gptqmodel import PlacementConfig, GPTQModel

encoder = GPTQModel.load("facebook/dinov2-small", placement=PlacementConfig(device="cpu"))
features = encoder(**encoder.processor(images=image)).pooler_output
```

For [DINOv2 Small with registers](https://huggingface.co/facebook/dinov2-with-registers-small/tree/0d9846e56b43a21fa46d7f3f5070f0506a5795a9),
load `facebook/dinov2-with-registers-small` with the same API. This model
adds four dense register tokens after the class token. The default crop yields
261 tokens. Use `last_hidden_state[:, 5:]` for the 256 patch features.

For calibration, pass processor batches containing `pixel_values`. GPTQ and plain
AWQ pack the four attention and two MLP projections per layer. Embeddings, layer
scales and normalization weights stay dense. The [ImageNet-1k classifier](https://huggingface.co/facebook/dinov2-small-imagenet1k-1-layer/tree/03e870f2220b7147526b10290eadbf2341c6c30b)
uses the same encoder plan. Load `facebook/dinov2-small-imagenet1k-1-layer` and
read `logits` for 1,000 class scores. The dense linear head receives the class
token followed by the mean of the patch tokens. The [classifier with registers](https://huggingface.co/facebook/dinov2-with-registers-small-imagenet1k-1-layer/tree/4dfbe7a8e719958cff6973d803b42e1a00374cf6)
uses the same recipe. Load `facebook/dinov2-with-registers-small-imagenet1k-1-layer`.
Its four registers participate in self-attention and stay out of the patch mean.

For multistage features, load a checkpoint declaring `Dinov2WithRegistersBackbone`.
Select stages with `out_indices` or `out_features`. For example, `[0, 6, 12]` selects
the stem, sixth block and final block on Small. Read `model(**inputs).feature_maps`.
Spatial outputs omit the class token and all registers. Set `reshape_hidden_states`
to false for token sequences including those prefixes. GPTQ and plain AWQ share
the same 72 targets as the feature model and leave register embeddings dense.

| `dinov2_with_registers` architecture | Previous result | Current result |
| --- | --- | --- |
| `Dinov2WithRegistersModel` | Features | Features |
| `Dinov2WithRegistersForImageClassification` | Configuration error | ImageNet logits |
| `Dinov2WithRegistersBackbone` | Configuration error | Selected feature maps |
| Unknown architecture | Configuration error | Configuration error |

```mermaid
flowchart LR
    A[dinov2_definition] --> B{Architecture}
    B -->|Feature model| C[Dinov2WithRegistersModel]
    B -->|Backbone| H[Dinov2WithRegistersBackbone] --> I[Selected stages]
    B -->|Classifier| D[Dinov2WithRegistersForImageClassification]
    B -->|Unknown| E[Configuration error]
    D --> F[Class token and patch mean] --> G[Dense classifier]
```

### Swin2SR Lightweight

[Swin2SR Lightweight ×2](https://huggingface.co/caidas/swin2SR-lightweight-x2-64/tree/07e8e61492ce6daf4f34c651622960faf110c17f)
doubles both dimensions of an RGB image. Load it with
`model = GPTQModel.load("caidas/swin2SR-lightweight-x2-64", placement=PlacementConfig(device="cpu"))`.
For a PIL image, use `model(**model.processor(image)).reconstruction` and
crop the result to `[..., :2 * image.height, :2 * image.width]`. The processor
rescales pixels and pads the bottom and right symmetrically to the next
multiple of eight, including one extra window for aligned dimensions.

Calibrate with processor output dictionaries. CPU GPTQ and plain AWQ with
`bits=4, group_size=-1` pack all 24 MLP expansion projections. The 60-channel
attention and contraction outputs stay dense because the 4-bit AWQ format
packs eight output channels per word. No scales are folded across residual
additions. The convolutional paths, position bias networks and normalization
also stay dense. The supported head uses direct pixel shuffle.

For full-resolution features, set `"architectures": ["Swin2SRModel"]` in
a local copy of the release configuration and load that directory. The
loader omits the two upsampler tensors. Use
`model(**model.processor(image)).last_hidden_state` for a 60-channel
feature map at the padded input size. With `output_hidden_states=True`,
the intermediate states retain their token layout. The same 24 MLP
expansions are eligible for GPTQ and AWQ.

```mermaid
flowchart LR
    A[Lightweight checkpoint] --> B[Residual stages and convolution]
    B --> C[Swin2SRModel feature map]
    B --> D[Super-resolution decoder]
    D --> E[Upscaled RGB image]
```

### SwinV2 Tiny

[Microsoft SwinV2 Tiny](https://huggingface.co/microsoft/swinv2-tiny-patch4-window8-256/tree/40213dad8563a5a916d434a1291443c0fa6358f0)
classifies 256 × 256 images using 8 × 8 windows. Use
`GPTQModel.load("microsoft/swinv2-tiny-patch4-window8-256", convert_bin=True)`
on first load so DataShoal converts the published PyTorch ZIP file to safetensors.
Use `model(**model.processor(image)).logits.argmax(-1)` to predict a class.

Pass processor output dictionaries for calibration. CPU GPTQ and plain AWQ
pack the 12 attention and feed-forward projections in the final stage at
4 bits with group size 64. The continuous position bias networks, learned
attention scales, earlier stages, patch merging, norms and classifier stay dense.
This port supports the native training window size and eager attention.

To extract features, set `"architectures": ["Swinv2Model"]` in the
`config.json` of a local copy of this release. Keep the weights and
`preprocessor_config.json` in that directory. Load it with
`model = GPTQModel.load(directory, convert_bin=True)` and run
`output = model(**model.processor(image))`. Each 256 × 256 image yields
64 normalized 768-dimensional tokens in `output.last_hidden_state`.
Their mean is `output.pooler_output`. The same final-stage quantization
policy applies. The standalone export omits the classifier.

For multiscale features, load a checkpoint declaring `Swinv2Backbone`.
Select stages with `out_indices` or `out_features`. For example, indices
`[1, 2, 3, 4]` return four channel-first tensors in `output.feature_maps`
with spatial sizes 64 × 64, 32 × 32, 16 × 16 and 8 × 8. Index 0 selects
the patch stem. Each stage emits its features before patch merging.
Only the final stage contains quantized projections.

For masked image modeling, use a checkpoint declaring
`Swinv2ForMaskedImageModeling` with a mask token and reconstruction decoder.
The Tiny classifier above lacks these weights. Pass a boolean
`bool_masked_pos` tensor with one flag per patch in raster order. For
256 × 256 inputs and 4 × 4 patches its shape is `(batch, 4096)`.
The mask token and decoder stay dense under the same final-stage policy.

| Architecture | Previous behavior | Current behavior |
| --- | --- | --- |
| `Swinv2Backbone` | Rejected at load | Returns selected spatial maps and optional token states and attention weights |
| `Swinv2ForMaskedImageModeling` | Rejected at load | Returns reconstructed pixels and, when masked, mean absolute error over masked pixels |

```mermaid
flowchart LR
    A[swinv2_definition] --> G[Swinv2BackboneQModel]
    G --> H[Swinv2Backbone]
    H --> I[Patch stem and encoder stages]
    I --> J[Selected maps before patch merging]
    A --> B[Swinv2MaskedQModel]
    B --> C[Swinv2ForMaskedImageModeling]
    C --> D[Swinv2Encoder]
    D --> E[PixelShuffle decoder]
    E --> F[reconstruction and optional loss]
```

### V-JEPA 2 video features

For action classification, load [V-JEPA 2 SSV2](https://huggingface.co/facebook/vjepa2-vitl-fpc16-256-ssv2)
and pass a batch of 16-frame clips to `model(**inputs).logits`. Each clip yields
174 scores. The attention pooler and classifier stay dense. Classification skips
the target predictor.

[V-JEPA 2 ViT-L/16](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256/tree/b3c1679b7c34d3255ef3547f27c7b226aefab26f)
encodes sampled RGB clips. Use an even number of frames. Each token
represents two frames and a 16 × 16 patch at 256 × 256 resolution.
A 64-frame clip produces 8,192 tokens of width 1,024.

Load with `model = GPTQModel.load("facebook/vjepa2-vitl-fpc64-256", placement=PlacementConfig(device="cpu"))`
and prepare `inputs = model.processor(videos=frames, return_tensors="pt")`.
Use `model(**inputs, skip_predictor=True).last_hidden_state` for features.
The default forward also computes `predictor_output.last_hidden_state`.
To select visible and predicted positions, supply `context_mask` and
`target_mask` as lists containing one index tensor each, with a row per clip.

For calibration pass one processor output dictionary per clip. GPTQ
and plain AWQ target the 144 attention and MLP projections in the 24
encoder blocks. The tubelet projection, layer norms and 12-block
predictor remain dense.

On two synthetic motion clips, plain 4-bit AWQ with BF16 compute and group
size 32 yielded encoder cosine similarities of 0.80–0.81 against FP32.
Using FP16 compute and limiting AWQ to blocks 20–23 raised both to about
0.98 while packing 24 projections. To try this scope, set
`dynamic={r"-:^encoder[.]layers[.]([0-9]|1[0-9])[.]": {}}` in `AWQConfig`
and pass `dtypes=DtypeConfig(compute=torch.float16)` at load time.
Check downstream quality on representative clips.

### I-JEPA ViT-H/14

[The released feature encoder](https://huggingface.co/facebook/ijepa_vith14_1k/tree/f157467ea509bc356ff9f61fd3c0d840eec5e04e)
returns 256 patch vectors of width 1280 for each 224 × 224 RGB image.
Load it with `encoder = GPTQModel.load("facebook/ijepa_vith14_1k", placement=PlacementConfig(device="cpu"))`.
Use `encoder(**encoder.processor(images=image)).last_hidden_state` for the
full grid. The first token represents the top-left patch. There is no class token.

For classification, load a fine-tuned directory declaring `IJepaForImageClassification`
with its classifier weight and bias. Read `model(**model.processor(images=image)).logits`.
The classifier averages all normalized patch vectors before applying its dense linear
head. The linked feature checkpoint provides only the encoder.

Pass a list of processor outputs containing `pixel_values` for calibration.
GPTQ and plain AWQ quantize all 192 attention and feed-forward projections
across the 32 encoder layers. Patch and position embeddings and normalization
layers remain dense.

### ViT-MSN Small

For image classification, load a fine-tuned checkpoint whose `architectures`
contains `ViTMSNForImageClassification` and whose weights include the linear
classifier. Read `model(**model.processor(images=image)).logits` for class scores.
GPTQ and plain AWQ quantize six projections per encoder block and keep the
classification head dense. The original Small release supplies only the encoder.

[ViT-MSN Small](https://huggingface.co/facebook/vit-msn-small/tree/a50267de5e56f5b66a7fec6d2d8a8c60db24a704)
returns a class token and 196 patch tokens per image, each with 384 features.
The original release uses PyTorch ZIP weights. Set `convert_bin=True` to let
DataShoal convert them to safetensors once and reuse the cached file.

```python
from gptqmodel import PlacementConfig, GPTQModel

encoder = GPTQModel.load("facebook/vit-msn-small", placement=PlacementConfig(device="cpu"), convert_bin=True)
tokens = encoder(**encoder.processor(images=image)).last_hidden_state
image_features = tokens[:, 0]
patch_features = tokens[:, 1:]
```

For calibration, pass a list of processor outputs containing `pixel_values`.
GPTQ and plain AWQ pack all 72 attention and MLP projections. Embeddings and
normalization stay dense. This release extracts features without a classification head.

### LeViT-128S

[LeViT-128S](https://huggingface.co/facebook/levit-128S/tree/46576b0c1bead4e89d89eb42e0a1ad4cb236fb20)
uses a fixed 224-pixel crop. Pass RGB images through the loaded processor and use the resulting
`pixel_values` batches for calibration. GPTQ and plain AWQ (4 bits, group size 32) pack the
16 final-stage attention and MLP projections. Batch normalization, both earlier stages, the
convolutional stem and the two classifier heads stay dense. Inference averages both logits.

For a single classifier, use `"architectures": ["LevitForImageClassification"]`.
To reproduce the tested checkpoint, copy the release locally, set this field in
`config.json` and omit the seven `classifier_distill.*` tensors from the weights.
The remaining dense `classifier` maps the pooled features to `logits` of shape
`[batch, 1000]`. GPTQ and AWQ pack the same 16 projections.

For standalone features, set `"architectures": ["LevitModel"]` in a local
copy of the release's `config.json` before calling `GPTQModel.load(local_path)`.
This omits both classifier heads and keeps the same 16 quantization targets.
The result exposes `last_hidden_state` with shape `[batch, 16, 384]` and
`pooler_output` with shape `[batch, 384]`, the mean over tokens.
Pass `output_hidden_states=True` for each stage input and the final tokens.

### CvT-13

[Microsoft CvT-13](https://huggingface.co/microsoft/cvt-13/tree/84e365a5f6a5ca987486abb25f3d8e5265cdc44d)
classifies RGB images with three convolutional transformer stages.
Load it with `model = GPTQModel.load("microsoft/cvt-13", placement=PlacementConfig(device="cpu"))`.
The processor resizes the short edge to 256 pixels, center-crops a 224 × 224
square and applies ImageNet normalization. Get the predicted classes with
`model(**model.processor(images=image)).logits.argmax(-1)`.

Pass processor outputs containing `pixel_values` as calibration rows.
GPTQ and plain AWQ pack the 60 linear attention and MLP projections across
the final ten blocks. The first two stages, depthwise convolutions, normalization
layers and classifier stay dense. CPU validation used 4 bits and group size 64.

For standalone features, set `architectures` to `["CvtModel"]` in a local
copy of the checkpoint's `config.json` before loading that directory. At
224 × 224, `output = model(**model.processor(images=image), output_hidden_states=True)`
returns `output.last_hidden_state` of shape `[B, 384, 14, 14]`,
`output.cls_token_value` of shape `[B, 1, 384]` and the three stage maps
in `output.hidden_states`. The encoder omits the classifier and its final
normalization. GPTQ and plain AWQ retain the same 60 projection targets.

### DeepLabV3 MobileViT Small

[Apple DeepLabV3 MobileViT Small](https://huggingface.co/apple/deeplabv3-mobilevit-small/tree/1f330734924c70a8db845ae2e5be805c10041fd4)
predicts 21 semantic classes. Load with
`model = GPTQModel.load("apple/deeplabv3-mobilevit-small", convert_bin=True)`.
DataShoal converts and caches the released PyTorch ZIP weights. The processor
resizes the shorter edge to 544 and extracts a 512 × 512 BGR center crop.
Run `output = model(**model.processor(image))` and use
`mask, = model.processor.post_process_semantic_segmentation(output, [(512, 512)])`
to obtain class IDs aligned to the crop.

The checkpoint architecture selects the stride-16 backbone and DeepLabV3
segmentation head. For GPTQ and plain AWQ use single-image processor outputs
as calibration rows and group size 16. Only the 18 projections of the last
transformer stage are packed. The atrous pyramid and pixel classifier stay dense.

### MobileBERT encoder

For multiple choice, load `daze-unlv/google-mobilebert-uncased` as `MobileBertForMultipleChoice`.
Supply a batch of candidate sequences for each example. The dense classifier
returns one score per candidate.

For extractive question answering, load a `MobileBertForQuestionAnswering` checkpoint
such as `csarron/mobilebert-uncased-squad-v2`. The dense head scores the start and
end of an answer span for each question and passage pair.

For token classification, load a `MobileBertForTokenClassification` checkpoint such as
`mrm8488/mobilebert-finetuned-pos`. The dense classifier scores every token without pooling.

Load `typeform/mobilebert-uncased-mnli` as `MobileBertForSequenceClassification`
to score premise and hypothesis pairs. The first-token pooler and classifier stay dense.

For masked language modeling, load a `MobileBertForMaskedLM` export with the prediction head.
Only the first part of the vocabulary projection shares the input embedding table.
Both that table and the additional prediction weights stay dense.

Use a standalone `MobileBertModel` export of `google/mobilebert-uncased` with its tokenizer.
The shared query and key bottleneck operates on narrower features than the value projection.
GPTQ and AWQ pack all 15 projections per layer with the default four feed-forward networks.
AWQ folds the value projection into the attention output. The embedding projection stays dense.

### MobileViT XX-Small

[Apple MobileViT XX-Small](https://huggingface.co/apple/mobilevit-xx-small/tree/6703997f9e940e312a04b8b7c26463d631c0d1f8)
classifies RGB images. The processor resizes the short edge to 288 pixels,
takes a 256 × 256 center crop, rescales values to [0, 1] and switches to BGR.
Load the released PyTorch ZIP through DataShoal with
`model = GPTQModel.load("apple/mobilevit-xx-small", placement=PlacementConfig(device="cpu"), convert_bin=True)`.
The conversion is cached. Get the predicted classes with
`model(**model.processor(images=image)).logits.argmax(-1)`.

To extract features, set `"architectures": ["MobileViTModel"]` in the
`config.json` of a local copy of the release. Load the directory with
`model = GPTQModel.load(path, placement=PlacementConfig(device="cpu"), convert_bin=True)` and call
`features = model(**model.processor(images=image), output_hidden_states=True)`.
For a 256 × 256 crop, `features.last_hidden_state` has shape
`[batch, 320, 8, 8]`, `features.pooler_output` is its spatial mean with
shape `[batch, 320]`, and `features.hidden_states` contains five stage maps
before the final channel expansion. The feature model omits the two
classifier tensors from its export.

For calibration, supply a list of processor outputs containing `pixel_values`.
GPTQ and plain AWQ pack the 18 attention and MLP projections in the final
three transformer blocks. Earlier stages, convolutions, normalization layers
and the classification head, when present, stay dense. CPU validation used 4 bits and group size 32.

### Swin Tiny

[Swin Tiny](https://huggingface.co/microsoft/swin-tiny-patch4-window7-224/tree/d00d478bfaf1f417d34a1186673ad4b4be264c51)
classifies RGB images using a 224 × 224 bicubic resize and ImageNet normalization.
Load with `GPTQModel.load` and pass `model.processor(image)` as keyword arguments.
The predicted class index is `model(**model.processor(image)).logits.argmax(-1)`.

For calibration, supply a list of processor output dictionaries. GPTQ and plain
AWQ pack the 12 attention and MLP projections in the two final-stage blocks.
The patch embedding, earlier stages, relative position tables, norms and
classification head use dense weights. CPU validation used 4 bits and group size 64.

For standalone features, set `"architectures": ["SwinModel"]` in the
`config.json` of a local copy of Swin Tiny. Keep the processor and weights
alongside it. Load the directory with `GPTQModel.load` and run
`output = model(**model.processor(image))`. For a 224 × 224 image,
`output.last_hidden_state` contains the 49 normalized 768-dimensional tokens
in raster order. Their mean is `output.pooler_output`. The same calibration
and packing policy applies. The standalone export omits the classifier.

### Swin Base SimMIM

[Swin Base SimMIM](https://huggingface.co/microsoft/swin-base-simmim-window6-192/tree/d5c0bac35edfdcf83e0c9ffe063435970651990a)
reconstructs normalized RGB pixels. Load with `GPTQModel.load`, then use
`batch = model.processor(image)` for a 192 × 192 input. Supply one boolean
per patch in row-major order. For example, `mask = torch.rand(1, 2304) < 0.6`
hides about 60% of the patches. On CPU, `model(**batch, bool_masked_pos=mask)`
returns `reconstruction` and the mean absolute error `loss` over masked pixels.
Omitting the mask reconstructs the whole image without evaluating loss.

For calibration, include `bool_masked_pos` alongside `pixel_values` in each
sample. GPTQ and plain AWQ pack 12 projections in the last Swin stage at
4 bits and group size 32. The patch embedding, mask token, first three
stages, norms, relative positions and pixel shuffle decoder remain dense.

### Data2Vec Vision Base

[Data2Vec Vision Base](https://huggingface.co/facebook/data2vec-vision-base/tree/72a7bdadab41d0e9a2c8d6887b9f8a50eebb8e0f)
extracts features from 224 × 224 RGB images. Load the encoder with
`model = GPTQModel.load("facebook/data2vec-vision-base", placement=PlacementConfig(device="cpu"), convert_bin=True)`.
Call `model(**model.processor(image, return_tensors="pt")).last_hidden_state`
for 197 normalized tokens of width 768. The class token comes first, followed
by a 14 × 14 patch grid. All 12 blocks share one relative position bias table.

[Data2Vec Vision Base FT1K](https://huggingface.co/facebook/data2vec-vision-base-ft1k/tree/9c7678bab4dcde1342510d62f201db7f8e98e6ff)
classifies 224 × 224 RGB images into 1,000 ImageNet classes. The release
provides legacy PyTorch ZIP weights. Use
`GPTQModel.load("facebook/data2vec-vision-base-ft1k", placement=PlacementConfig(device="cpu"), convert_bin=True)`
to opt into DataShoal conversion. Later loads reuse the local safetensors.

Call `inputs = model.processor(image, return_tensors="pt")` and
`model(**inputs).logits.argmax(-1)` for class IDs. Use dictionaries of
`pixel_values` for calibration. GPTQ and AWQ pack 72 attention and MLP
projections in 12 encoder blocks. Patch embeddings, relative position biases,
residual scales, normalization and the FT1K classifier stay dense. Both
releases use the same calibration inputs and support plain AWQ without folding.

### BEiT Base

[Microsoft BEiT Base Patch16 224](https://huggingface.co/microsoft/beit-base-patch16-224/tree/f02e8f77db4703e3fbd3766e3375a4619c5a4863)
classifies 224 × 224 RGB images by averaging the 196 patch tokens before
normalization. The classifier uses one relative position bias table per
encoder block and requires the checkpoint's original patch grid.

Load with `model = GPTQModel.load("microsoft/beit-base-patch16-224", placement=PlacementConfig(device="cpu"))`.
For a PIL image, use `inputs = model.processor(image.convert("RGB"))` and
read the top label ID with `model(**inputs).logits.argmax(dim=-1).item()`.

For GPTQ or plain AWQ, pass processed pixel batches as calibration rows.
Both methods pack the four attention and two MLP projections in all 12
blocks. Patch projection, relative position tables, residual scales,
normalization and the classifier stay dense.

To extract features, copy the release to a local directory and set
`"architectures": ["BeitModel"]` in its `config.json`. Load the directory
with `GPTQModel.load` and process images as above. For each image,
`last_hidden_state` contains 197 tokens of width 768, starting with the
class token. The 768 values in `pooler_output` come from applying layer
normalization to the mean of the 196 patch tokens. The same calibration
recipe packs all 72 projections and omits the classifier from the export.

For higher feature agreement, add
`dynamic={r"-:^beit\.encoder\.layers\.[0-9]\.": {}}` to the four-bit
configuration. This packs only the last two blocks. On one held-out
synthetic invoice image, cosine similarity to the flattened FP32 token sequence rose
from 0.792 to 0.970 for GPTQ and from 0.778 to 0.976 for plain AWQ.
This CPU check used group size 32, two calibration photos and their
horizontal flips. Check the tradeoff on your images.

### Masked BEiT

[BEiT Base Patch16 224 PT22K](https://huggingface.co/microsoft/beit-base-patch16-224-pt22k/tree/49128b46539bd7dfad519b5e1014b050edabd9f6)
predicts 8,192 visual vocabulary scores for each of 196 patches. Load with
`model = GPTQModel.load("microsoft/beit-base-patch16-224-pt22k", placement=PlacementConfig(device="cpu"))`.
For one RGB PIL image, use `batch = model.processor(image)` and
`mask = (torch.arange(196) % 4 == 0).unsqueeze(0)`. Read the masked scores
with `model(**batch, bool_masked_pos=mask).logits[mask]`. Each mask row
follows the 14 × 14 patch grid in row-major order. Omit the mask to use
every patch as input.

GPTQ and plain AWQ pack 72 attention and feed-forward projections.
Calibration rows can include both `pixel_values` and `bool_masked_pos`.
The patch embedder, mask token, shared relative bias, residual scales,
normalization and vocabulary head stay dense. AWQ uses no scale folding.
For higher patch agreement on this release, try `group_size=16` and
`dynamic={r"-:^beit\.encoder\.layers\.[0-9]\.": {}}` in the four-bit recipe.
This keeps the first ten blocks dense. On three held-out photos and a
screenshot, the final-two-block recipe preserved 166 of 196 FP32 masked
patch winners with GPTQ and 167 with AWQ. Quantizing all blocks at group
size 32 preserved 107 and 113 respectively. These are small CPU probes
with two calibration photos and their horizontal flips.

### DiT RVL-CDIP

[Microsoft DiT Base RVL-CDIP](https://huggingface.co/microsoft/dit-base-finetuned-rvlcdip/tree/87fb1d94bf7aad1469a1aabe19a4666da28c4947)
classifies a page into 16 document types using the BEiT architecture.
Load it with `model = GPTQModel.load("microsoft/dit-base-finetuned-rvlcdip", placement=PlacementConfig(device="cpu"), convert_bin=True)`.
DataShoal converts the legacy checkpoint once. Pass an RGB PIL page through
`inputs = model.processor(page.convert("RGB"), return_tensors="pt")` and read
`model(**inputs).logits.argmax(-1)`. The processor resizes the entire page
to 224 × 224 pixels. The encoder adds learned absolute positions to the
class token and 196 patches. GPTQ and AWQ pack the 72 encoder projections
and keep the position table, patch stem, normalization and classifier dense.

### BEiT Base ADE20K

The [Microsoft BEiT segmentation release](https://huggingface.co/microsoft/beit-base-finetuned-ade-640-640/tree/a8b6f5ef4acb2ea55d882989deaa02d39401e2b2)
uses the same `beit` type as the classifier. Its `BeitForSemanticSegmentation`
architecture selects a pyramid decoder and the segmentation processor.
Load with `model = GPTQModel.load("microsoft/beit-base-finetuned-ade-640-640", convert_bin=True)`
to convert the legacy checkpoint once through DataShoal.

For an RGB PIL image, run `output = model(**model.processor(image))`.
The model predicts 150 class scores at each position in a 160 × 160 grid.
Restore the label map with
`model.processor.post_process_semantic_segmentation(output, [(image.height, image.width)])[0]`.

Use processed 640 × 640 pixel batches for calibration. GPTQ and plain AWQ
pack the 72 attention and MLP projections across all 12 BEiT blocks. Relative
position biases, residual scales, the feature pyramid, segmentation decoder
and auxiliary training head stay dense.

### Hiera Tiny MAE

[Hiera Tiny MAE](https://huggingface.co/facebook/hiera-tiny-224-mae-hf/tree/69fe13599be39d20119ed5e03a7ba7f2d83a0830)
reconstructs masked regions of 224 × 224 RGB images. Load it with
`model = GPTQModel.load("facebook/hiera-tiny-224-mae-hf", placement=PlacementConfig(device="cpu"))`
and prepare `inputs = model.processor(image, return_tensors="pt")`.
For repeatable masking, pass the same random scores to
`model(**inputs, noise=noise)`, where `noise = torch.rand(1, 49)` for one image.
The lowest 19 scores select visible 32 × 32 regions. The returned
`bool_masked_pos` marks visible patches with true. Each of the 196 rows
of `logits` predicts a normalized 16 × 16 patch in channel-first order.

Calibrate with batches of `pixel_values`. GPTQ and plain AWQ at 4 bits
with group size 32 pack the 48 encoder projections. The multiscale
fusion convolutions and eight decoder blocks stay dense.

### Hiera Tiny

[Hiera Tiny 224 IN1K](https://huggingface.co/facebook/hiera-tiny-224-in1k-hf/tree/338416869b968d22be84f4f70c3bc8a118df9fa7)
classifies 224 × 224 RGB images into 1,000 ImageNet classes. Load with
`model = GPTQModel.load("facebook/hiera-tiny-224-in1k-hf", placement=PlacementConfig(device="cpu"))`.
Use `inputs = model.processor(image, return_tensors="pt")` and
`model(**inputs).logits.argmax(-1)` for class IDs.

For standalone features, set `architectures` to `["HieraModel"]` in a local
copy of the release's `config.json` and load that directory. The loader
omits the two classifier tensors and keeps the learned pooling normalization.
With `features = model(**inputs, output_hidden_states=True)`, each image
yields 49 tokens of width 768 in `features.last_hidden_state` and a
768-element `features.pooler_output`. The five channel-last maps in
`features.reshaped_hidden_states` cover the patch stem and four stage outputs.

For a checkpoint saved with `architectures=["HieraBackbone"]`, use
`model(**inputs).feature_maps` for channel-first maps. Choose stages through
`out_features` or `out_indices` when preparing the checkpoint. Each selected
stage needs its own normalization weights. The backbone passes raster-order
patches to the encoder and reconstructs spatial maps after each selected stage.

All three variants use the Tiny stage depths 1, 2, 7 and 2.
Calibrate on dictionaries of `pixel_values`. Use 4-bit GPTQ or AWQ groups
of 32 to accommodate the 96-channel first stage. Both methods pack 48
projections across all 12 blocks, including the combined query, key and
value projection in each block. Patch embeddings, residual projections,
normalization and the classifier, when present, stay dense.

For higher feature fidelity, try quantizing only the final two blocks with
`dynamic={r"-:^encoder[.]layers[.][0-9][.]": {}}`. This packs eight
projections. Compare against dense features on your own images before
choosing between the two plans.

### FNet encoder

For [FNet multiple choice](https://huggingface.co/BenjaminTT/NLPGroupProject-Finetune-FNet),
pair each prompt with each candidate and group token tensors as
`[batch, choices, sequence]` for both calibration and inference. The
`FNetForMultipleChoice` classifier produces one logit per candidate.

For `FNetForQuestionAnswering`, tokenize a question and passage as a pair.
Read `start_logits` and `end_logits` at passage positions to select an answer
span. Use a checkpoint with a trained `qa_outputs` head. GPTQ and AWQ
keep this head dense.

For `FNetForTokenClassification`, read `logits` with shape
`[batch, sequence, labels]`. Use `-100` to exclude positions from the loss.
The [FNet NER checkpoint](https://huggingface.co/kizunasunhy/fnet-base-finetuned-ner)
uses numbered labels. Consult the training label order before assigning entity names.

For `FNetForSequenceClassification`, read `logits` for one score per class
and sequence. The [SST-2 checkpoint](https://huggingface.co/gchhablani/fnet-base-finetuned-sst2)
orders its scores as negative then positive. Quantization keeps the pooler
and classifier dense.

For a standalone `FNetForMaskedLM` export, include `[MASK]` in the input
and inspect `logits` at the masked positions. Use `-100` for labels to
exclude from the loss. The masked prediction head stays dense and shares
the input embedding weights by default.

Use a standalone `FNetModel` export of [Google FNet Base](https://huggingface.co/google/fnet-base),
including the pooler and tokenizer assets. The original pretraining checkpoint
has a separate task head. Read `last_hidden_state` for token features and
`pooler_output` for the first-token summary. The two-dimensional Fourier
transform mixes every token including padding. Keep sequence lengths consistent
with the target workload and omit attention backend selection. GPTQ and AWQ
pack both feed-forward projections per block without folding across residuals
or the activation. Embeddings and pooling stay dense.

### FocalNet Tiny

[Microsoft FocalNet Tiny](https://huggingface.co/microsoft/focalnet-tiny/tree/20d638e48e9b0f915874420a937b55f0a104f85c)
classifies RGB images with short-range focal modulation. Load the PyTorch ZIP
weights with `model = GPTQModel.load("microsoft/focalnet-tiny", placement=PlacementConfig(device="cpu"), convert_bin=True)`.
DataShoal caches the converted safetensors. The processor resizes the short edge
to 256 pixels and takes a 224 × 224 center crop. Get the predicted classes with
`model(**model.processor(images=image)).logits.argmax(-1)`.

For calibration, pass processor outputs containing `pixel_values`. GPTQ and
plain AWQ pack the modulation output and both MLP projections in each of
the 12 blocks. The joint modulation input stays dense because its three gate
outputs make its width unaligned. Convolutions, norms and the classifier also
stay dense. CPU validation used 4 bits and group size 32.

For standalone features, set `"architectures": ["FocalNetModel"]` in a local
copy of the release's `config.json` before loading or quantizing the directory.
Use `convert_bin=True` for the original weights. The loader omits the classifier.
For a 224 × 224 crop, `output = model(**model.processor(images=image))` returns
49 normalized tokens of width 768 in `output.last_hidden_state` and their mean
in `output.pooler_output`. Pass `output_hidden_states=True` to also get the patch
and stage features as tokens and channel-first grids.

For a `FocalNetBackbone` checkpoint, select grids with `out_features` (names
from `stem` through `stage4`) or `out_indices` (0 through 4). By default,
`feature_maps` contains the final grid. Pass `output_hidden_states=True`
for token sequences from all five levels. GPTQ and AWQ use the same 36
encoder projections as the classifier.

For masked reconstruction, load a Tiny checkpoint with
`FocalNetForMaskedImageModeling`, a learned mask token and a pixel decoder.
Pass `bool_masked_pos` with one boolean per patch in row-major order (3,136
per 224 × 224 image). The output contains the reconstructed image and the
mean absolute error over masked pixels. Both image dimensions must be multiples
of 32. The mask token and decoder stay dense. CPU checks used the pretrained
encoder with a seeded mask token and decoder.

### ConvNeXt Tiny

[ConvNeXt Tiny 224](https://huggingface.co/facebook/convnext-tiny-224/tree/6166b7613034066690a621d8bf25ffdf181a34f0)
ships a PyTorch ZIP checkpoint. Load it with
`model = GPTQModel.load("facebook/convnext-tiny-224", convert_bin=True, placement=PlacementConfig(device="cpu"))`
to let DataShoal create a reusable safetensors copy.

For a PIL image, `inputs = model.processor(image.convert("RGB"))` resizes
the short edge to 256 pixels and takes a 224 × 224 center crop.
Read the label ID with `model(**inputs).logits.argmax(dim=-1).item()`.

To extract features, use a local copy of the same release and set
`"architectures": ["ConvNextModel"]` in its `config.json`. Load the directory
with `GPTQModel.load(path, convert_bin=True, placement=PlacementConfig(device="cpu"))` and call
`output = model(**model.processor(image.convert("RGB")))`. This selects the
encoder alone. The two classifier tensors are unused and stay out of the
packed checkpoint. The original `ConvNextForImageClassification` setting
continues to select the classifier.

For a batch of 224 × 224 crops, `output.last_hidden_state` has shape
`[batch, 768, 7, 7]`. The encoder averages the grid over its two spatial axes
and applies the final layer normalization to give `output.pooler_output`
with shape `[batch, 768]`. Pass `output_hidden_states=True` for the stem
and four stage outputs.

For multiscale features, load a Tiny `ConvNextBackbone` checkpoint that
includes the normalization weights for each selected stage. Set
`out_indices` to select the stem (0) and stages (1 through 4), or use
`out_features` with names such as `["stage2", "stage4"]`. By default,
`output.feature_maps` contains only the normalized final grid. The optional
`output.hidden_states` contains all five grids before output normalization.

Use processed image batches for calibration. GPTQ and plain AWQ pack
both linear MLP projections in each of the 18 blocks. A group size of
32 divides every stage width. Convolutions, normalization, residual
scales and the classifier, when present, stay dense.

### SwiftFormer L3

[SwiftFormer L3](https://huggingface.co/MBZUAI/swiftformer-l3/tree/3f51f84092c610d62a17d5948d66530669c7bfca)
uses a legacy PyTorch ZIP checkpoint. Load with
`model = GPTQModel.load("MBZUAI/swiftformer-l3", placement=PlacementConfig(device="cpu"), convert_bin=True)`
to convert it once through DataShoal. For a PIL image run
`logits = model.model(**model.processor(image)).logits`. The classifier
averages both heads after spatial pooling.

On the two release smoke-test images, FP16 compute kept logits closer to FP32
than BF16. Set `dtypes=DtypeConfig(compute=torch.float16)` on load to use FP16.
For 4-bit GPTQ or plain AWQ use group size 32 and image batches from
`model.processor`. Each of the four stages packs query, key, interaction
and output projections. Convolutions, batch norms, learned layer scales,
the global weighting vector and classification heads stay dense.
No AWQ scales are folded across the normalized query and key paths.

For spatial features, set `"architectures": ["SwiftFormerModel"]` in a local
copy of the release's `config.json` and pass that directory to
`GPTQModel.load` with `convert_bin=True`. The encoder omits the final
classification batch norm and both heads. For 224 × 224 inputs,
`model(**inputs).last_hidden_state` has shape `[batch, 512, 7, 7]`.
Set `output_hidden_states=True` to return the input and output grids of
all four stages after any downsampling. Both GPTQ and plain AWQ can pack
the same 16 projections as the classifier.

### ConvNeXt V2 Tiny

[ConvNeXt V2 Tiny 1K 224](https://huggingface.co/facebook/convnextv2-tiny-1k-224/tree/f4db009e63145e02b3c075aa64d90ce41bcca4b1)
uses global response normalization between the two MLP projections.
Load the published safetensors with
`model = GPTQModel.load("facebook/convnextv2-tiny-1k-224", placement=PlacementConfig(device="cpu"))`.
For a PIL image, use `inputs = model.processor(image.convert("RGB"))`
and `model(**inputs).logits.argmax(dim=-1).item()` for its label ID.

GPTQ and plain AWQ pack all 36 MLP projections with a group size of 32.
Use processed image batches for calibration. Global response normalization,
convolutions, layer normalization and the classifier stay dense.

For multiscale features, load a `ConvNextV2Backbone` checkpoint with output
normalization weights for the selected stages. With `out_indices=[2, 4]`,
`model(**inputs).feature_maps` returns normalized 28 × 28 and 7 × 7 grids
for a 224 × 224 input. The default selects only the final grid.

For features, set `"architectures": ["ConvNextV2Model"]` in a local copy of
the release's `config.json` and pass the directory to `GPTQModel.load`.
The V2 encoder keeps its global response normalization and omits the
classifier. For 224 × 224 images, `model(**inputs).last_hidden_state`
has shape `[batch, 768, 7, 7]` and `model(**inputs).pooler_output`
contains 768 normalized features per image. The same 36 projections are
eligible for quantization. Reloading a packed encoder preserves both outputs.

To limit packing to the six MLP projections in the final stage, pass
`dynamic={r"-:^encoder[.]layers[.]([0-9]|1[0-4])[.]": {}}` to `GPTQConfig`
or `AWQConfig`. This leaves blocks 0 through 14 dense.

### DeiT Tiny Distilled

[DeiT Tiny Distilled Patch16 224](https://huggingface.co/facebook/deit-tiny-distilled-patch16-224/tree/488ad407f8f6bcfc79829ece3507658c46d15563)
returns separate class and distillation scores. Its ImageNet prediction
averages both heads. Pass `convert_bin=True` on the first load so DataShoal
can convert the published PyTorch ZIP checkpoint into local safetensors.

```python
from PIL import Image
from gptqmodel import PlacementConfig, GPTQModel

model = GPTQModel.load("facebook/deit-tiny-distilled-patch16-224", convert_bin=True, placement=PlacementConfig(device="cpu"))
pixels = model.processor(Image.open("photo.jpg").convert("RGB"))
outputs = model(**pixels)
print(outputs.logits.argmax(-1).item())
```

For GPTQ or plain AWQ, calibrate with one processor output per image. Use
group size 64 for the 192-wide encoder. Both methods pack 72 attention and
MLP projections. The embeddings, norms and both classifiers stay dense.

Single-head checkpoints with `architectures` set to
`["DeiTForImageClassification"]` use `classifier.weight` and `classifier.bias`.
The encoder keeps the distillation token, but only the class token feeds the
dense classifier. Use the same image calibration and read `outputs.logits`.

For image features, make a local copy of the release and set `architectures`
in its `config.json` to `["DeiTModel"]`. Load that directory with the same
arguments. The encoder skips both classifiers and returns `last_hidden_state`
with shape `[batch, 198, 192]`. The first two tokens represent the class and
distillation features, followed by 196 patch tokens. The checkpoint has no
trained pooler. Keep the original `DeiTForImageClassificationWithTeacher`
configuration to obtain ImageNet predictions.

For higher feature fidelity on Tiny Distilled, try
`dynamic={r"-:^encoder\.layers\.[0-9]\.": {}}` in `GPTQConfig` or `AWQConfig`
for `DeiTModel`. This packs 12 projections in the final two blocks and keeps
the first ten blocks dense. On one held-out photo, cosine similarity to FP32
features rose from 0.9075 to 0.9964 for GPTQ and from 0.7891 to 0.9952 for
plain AWQ. Check this tradeoff on your own images.

[DiT Base Manuscripts](https://huggingface.co/davanstrien/dit-base-manuscripts/tree/955fd885fe5ef3d6ffd67824cd1eb48437a53c9c)
uses `DeiTForMaskedImageModeling`. Load it with `convert_bin=True` and pass
the processor output with a boolean `bool_masked_pos` of shape `[batch, 196]`.
Mark hidden patches true in row-major order on the 14 by 14 grid. The model
returns `reconstruction` with shape `[batch, 3, 224, 224]` and the mean
absolute error over hidden pixels as `loss`. Omit the mask to reconstruct
all visible patches without computing a loss.

Include masks with calibration images when targeting masked reconstruction.
GPTQ and plain AWQ pack all 72 encoder projections. The mask embedding and
pixel reconstruction decoder stay dense.

### VideoMAE reconstruction

[VideoMAE Base](https://huggingface.co/MCG-NJU/videomae-base/tree/dc740ceda42fce44faed2ea03c6d447db72f6af9)
uses the checkpoint architecture `VideoMAEForPreTraining` to reconstruct
hidden video patches. Supply 16 RGB frames per clip. The processor returns
`pixel_values` with shape `[batch, 16, 3, 224, 224]`. Add `bool_masked_pos`
to each calibration and inference batch. Its shape is `[batch, 1568]` for
eight temporal slices of 14 by 14 patches. Mark hidden patches true in
temporal, row, column order. Hide the same number in each clip and keep at
least one patch visible and one hidden.

The logits contain 1,536 values per hidden patch, in original patch order.
Each vector covers two frames of 16 by 16 RGB pixels. The released model
uses channel-wise normalized reconstruction targets. GPTQ and plain AWQ
pack the 72 encoder projections. The tubelet embedder, final layer norm,
mask embedding and four-layer decoder stay dense.

### VideoMAE features

In a local copy of the [Kinetics classifier](#videomae-video-classification),
set `"architectures": ["VideoMAEModel"]` in `config.json`. Keep
`use_mean_pooling` enabled. The loader skips the pooling norm and
classification head. The original architecture still returns class logits.

Follow the classification example below with the local directory as
the first argument to `GPTQModel.load`. Read `model(**inputs).last_hidden_state`.
Each 16-frame clip yields 1,568 vectors of width 768. An optional boolean
`bool_masked_pos` of shape `[batch, 1568]` removes marked tubelets before
attention. Leave the same positive number of visible tubelets in each clip.

With two synthetic panning clips for calibration and one held out,
4-bit GPTQ and plain AWQ each reached 0.9972 cosine similarity to FP32
features on the held-out clip. Both runs used group size 32 and the
blocks 8–11 filter below. This checks feature fidelity on one example.

### VideoMAE video classification

[VideoMAE Base fine-tuned on Kinetics](https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics/tree/488eb9a0565f257b32866000305c8178965eb9f6)
classifies clips across 400 action categories. Sample 16 RGB frames per
clip before calling the processor. It resizes, center crops and normalizes
each frame. The mean-pooled classifier consumes batches shaped
`[batch, 16, 3, 224, 224]`.

```python
from gptqmodel import PlacementConfig, GPTQModel

model = GPTQModel.load("MCG-NJU/videomae-base-finetuned-kinetics", placement=PlacementConfig(device="cpu"))
inputs = model.processor(videos=frames, return_tensors="pt")
scores = model(**inputs).logits.softmax(dim=-1)
```

Pass processor output dictionaries for individual clips to calibration.
GPTQ and plain AWQ pack 72 encoder attention and feed-forward projections.
The 3D tubelet projection, layer norms and classifier stay dense.

On two synthetic motion clips, 4-bit GPTQ with group size 64 retained both
dense top predictions. Plain AWQ with group sizes 32 and 64 changed both.
Restricting group-size-32 AWQ to blocks 8–11 retained both predictions
and packed 24 projections. Set
`dynamic={r"-:^videomae[.]encoder[.]layers[.][0-7][.]": {}}` in
`AWQConfig` to use that scope. Measure accuracy on representative clips
before choosing a configuration.

### TimeSformer video classification

[TimeSformer Base Kinetics-400](https://huggingface.co/facebook/timesformer-base-finetuned-k400/tree/8aaf40ea7d3d282dcb0a5dea01a198320d15d6c0)
classifies clips of eight sampled RGB frames. The native processor resizes,
center crops and normalizes each frame using the checkpoint settings.
Each block attends across frames at each patch location, then across
patches within each frame. Frame updates to the class token are averaged.

Load the published PyTorch ZIP checkpoint with
`GPTQModel.load("facebook/timesformer-base-finetuned-k400", placement=PlacementConfig(device="cpu"), convert_bin=True)`
to enable one-time DataShoal conversion. Prepare a clip with
`inputs = model.processor(videos=frames, return_tensors="pt")`.
Use `model(**inputs).logits` for 400 class scores, or provide a list of
individual processor output dictionaries for calibration.

GPTQ and plain AWQ pack 84 linear projections across 12 blocks, including
the fused QKV and output projections in both attention paths, the temporal
residual projection and both feed-forward projections. The patch embedder,
learned positions, normalizations and classifier stay dense. Only the
divided space-time layout is supported.

### TimeSformer video features

In a local copy of the Kinetics-400 release above, set
`"architectures": ["TimesformerModel"]` in `config.json` and load the
directory with `GPTQModel.load(path, placement=PlacementConfig(device="cpu"), convert_bin=True)`.
This selects the encoder and omits the classifier. The published
`TimesformerForVideoClassification` setting keeps the 400-way head.

Pass eight sampled RGB frames through the same processor and read
`model(**inputs).last_hidden_state`. The normalized output has shape
`[batch, 1569, 768]`. The first token summarizes the clip. The remaining
196 patch locations each contribute eight consecutive frame tokens.
GPTQ and plain AWQ pack the same 84 projections under `encoder.layers`.
The standalone export reloads directly with `GPTQModel.load(path, placement=PlacementConfig(device="cpu"))`.

### ViViT features

In a local copy of the [Kinetics-400 checkpoint](#vivit-video-classification),
set `"architectures": ["VivitModel"]` in `config.json`. Load the directory
with `GPTQModel.load(path, placement=PlacementConfig(device="cpu"), convert_bin=True)`. This omits
the action classifier. The release has no trained pooler.

Process 32 sampled RGB frames with `model.processor(videos=frames, return_tensors="pt")`.
Read `model(**inputs).last_hidden_state` for the normalized class token
followed by 3,136 tubelet tokens, with shape `[batch, 3137, 768]`.
For 4-bit GPTQ or plain AWQ with group size 32, use
`dynamic={r"-:^vivit[.]encoder[.]layers[.][0-7][.]": {}}` to pack the
24 projections in blocks 8–11. Reload the saved features model with
`GPTQModel.load(path, placement=PlacementConfig(device="cpu"))`.

### ViViT video classification

[ViViT B/16x2 Kinetics-400](https://huggingface.co/google/vivit-b-16x2-kinetics400/tree/8a7171a57f79b9aaa58bc8d977c002a0ea0f0d42)
uses 32 sampled RGB frames per clip. The processor resizes and crops to
224 × 224, rescales channels to [−1, 1] and applies the checkpoint's
normalization. The encoder attends to a class token and 3,136 video tokens
with learned positions. The classifier returns 400 action scores.

Load the PyTorch ZIP release with
`GPTQModel.load("google/vivit-b-16x2-kinetics400", placement=PlacementConfig(device="cpu"), convert_bin=True)`.
DataShoal converts the checkpoint to safetensors for reuse on later loads.
Call `model.processor(videos=frames, return_tensors="pt")` on your clip
and pass the resulting dictionary to `model(**inputs).logits`.

For calibration, provide a list of processor output dictionaries with one
clip per entry. GPTQ and plain AWQ target all 72 linear projections in the
12 encoder blocks. The tubelet projection, class token, positions, layer
norms and action classifier stay dense.

On two synthetic motion clips, 4-bit GPTQ with group size 32 retained
both top predictions. Plain AWQ with the same settings changed one.
Limiting AWQ to blocks 8–11 with
`dynamic={r"-:^vivit[.]encoder[.]layers[.][0-7][.]": {}}` retained both
predictions and packed 24 projections. Evaluate accuracy on representative
videos before choosing a recipe.

### ViT-MAE Base

[ViT-MAE Base](https://huggingface.co/facebook/vit-mae-base/tree/25b184bea5538bf5c4c852c79d221195fdd2778d)
reconstructs masked patches of 224 × 224 images. Pass one noise value per
patch to repeat a particular mask. Omitting `noise` draws a new mask each time.

Load the checkpoint with `GPTQModel.load("facebook/vit-mae-base", placement=PlacementConfig(device="cpu"))`
and use `model.processor(image, return_tensors="pt")` on an RGB image. Call
`output = model(**inputs, noise=noise)` with a tensor shaped `[batch_size, 196]`.
Use `model.model.unpatchify(output.logits)` to arrange the predicted patches
in channel-first image order.

The mask marks reconstructed positions with ones. The loss averages patch
prediction errors over those positions. Use dictionaries containing
`pixel_values` and optional `noise` for calibration. GPTQ and AWQ pack the
72 attention and MLP projections in the 12 encoder blocks. The patch
embedding, normalization layers and complete reconstruction decoder stay dense.

For standalone features, use a local copy of Base and set
`"architectures": ["ViTMAEModel"]` in `config.json`. Keep the processor
configuration with the weights. Load the directory with
`model = GPTQModel.load(path, placement=PlacementConfig(device="cpu"))` and pass the same pixels and
noise as above. At the default masking ratio, `output.last_hidden_state`
contains the class token followed by 49 visible patches in noise order. Set
`"mask_ratio": 0.0` in the encoder configuration and pass ascending noise
values to retain all 196 patches in image order.
`output.ids_restore` maps each original patch position to its shuffled rank.
`output.mask` is one for each hidden patch. Encoder-only exports omit the
reconstruction decoder. Use explicit noise for reproducible comparisons
before and after quantization.

### X-CLIP text encoder

For text features before projection or video conditioning, load a standalone
`XCLIPTextModel` directory with `GPTQModel.load(path)`. A local copy of
X-CLIP Base can use its nested `text_config` as `config.json` with
`model_type` set to `xclip_text_model` and `architectures` set to
`["XCLIPTextModel"]`. The loader accepts bare and `text_model.` weights.

Supply `input_ids` and optional `attention_mask` from Tokenicer for calibration
and inference. The outputs are `last_hidden_state` and `pooler_output`.
GPTQ and plain AWQ pack six projections per block and leave the embeddings
and normalization weights dense.

### X-CLIP vision encoder

For per-frame features, load a standalone `XCLIPVisionModel` directory with
`GPTQModel.load(path)`. A local copy of X-CLIP Base can use its nested
`vision_config` as `config.json` with `model_type` set to `xclip_vision_model`
and `architectures` set to `["XCLIPVisionModel"]`. Retain the video processor.
The loader accepts bare and `vision_model.`-prefixed vision weights.

Provide `pixel_values` as complete clips in batch, frame, channel, height,
width order or flatten the first two dimensions. Base expects eight frames
per clip. Each frame yields 50 tokens and one pooled vector. GPTQ and plain
AWQ pack the spatial attention and MLP projections. Temporal messages stay
dense. The text tower and video classification projections are omitted.

### X-CLIP Base

Load [Microsoft X-CLIP Base](https://huggingface.co/microsoft/xclip-base-patch32/tree/a2e27a78a2b5d802e894b8a1ef14f3a8ce490963) with `model = GPTQModel.load("microsoft/xclip-base-patch32", placement=PlacementConfig(device="cpu"))`.
Pass eight decoded RGB frames per video to `model.processor(videos=frames, return_tensors="pt")` and prompts to `model.tokenizer(prompts, padding=True, return_tensors="pt")`.
Call `model.model(**video_inputs, **text_inputs).logits_per_video` with pixels cast to the model dtype.
Use video inputs alone for calibration. GPTQ and plain AWQ pack 72 spatial projections. Temporal messages, video pooling, prompt adaptation and the text encoder stay dense.

### CLIP text features

Load an unprojected `CLIPTextModel` with `model_type="clip_text_model"`.
To extract the [OpenAI ViT-B/32 text encoder](https://huggingface.co/openai/clip-vit-base-patch32),
save its nested `text_config` in a local `config.json` with
`"architectures": ["CLIPTextModel"]` and the text model type above.
Keep only the text encoder weights. Both bare and `text_model.`-prefixed keys work.

Load with `model = GPTQModel.load(path, placement=PlacementConfig(device="cpu"))`.
Supply pretokenized `input_ids` and `attention_mask` to calibration and inference.
When CLIP tokenizer assets are available, use Tokenicer through
`model.loader.load_tokenizer(path)`. For ViT-B/32 use at most 77 tokens per
sequence. `model.model(**inputs)` returns token states in `last_hidden_state`
and the end-of-text representation in `pooler_output`. GPTQ and plain AWQ
pack the four attention and two MLP projections in each block.

For projected embeddings, set `"architectures": ["CLIPTextModelWithProjection"]`
and keep both `text_model.*` and `text_projection.weight` in the checkpoint.
Set `projection_dim` to the number of projection rows. The encoder packs the
same six projections per block and retains the final text projection in dense
precision. Read `text_embeds` for the unnormalized projected end-of-text states
or `last_hidden_state` for per-token features.

### CLIP image features

Load a standalone `CLIPVisionModel` with `model_type="clip_vision_model"`.
For [OpenAI ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32),
copy the nested `vision_config` to a local `config.json`, set
`"architectures": ["CLIPVisionModel"]`, and keep the `vision_model.*`
weights and image processor in that directory. Encoder-only weights
without the prefix also work.

Load with `model = GPTQModel.load(path, placement=PlacementConfig(device="cpu"))`.
Pass `pixel_values` to `model.model` for patch and class tokens in
`last_hidden_state` and the normalized class token in `pooler_output`.
GPTQ and plain AWQ target six projections per block. The embedding and
normalization layers stay dense. No text tokenizer or image projection is required.

### CLIP ViT-H/14 image projection

Download the [IP-Adapter image encoder](https://huggingface.co/h94/IP-Adapter/tree/018e402774aeeddd60609b4ecdb7e298259dc729/models/image_encoder)
configuration and safetensors into a local directory. Load it with
`model = GPTQModel.load("models/image_encoder", placement=PlacementConfig(device="cpu"))`. For a PIL image,
`model.model(**model.processor(image)).image_embeds` returns the unnormalized
1,024-dimensional projection. The default CLIP processor crops to 224 pixels.
This encoder runs independently of the diffusion pipeline.

Calibrate with dictionaries containing `pixel_values`. GPTQ and plain AWQ
quantize six projections per block across 32 vision layers. The patch
embedding, norms and final visual projection stay dense. AWQ folds no scales.

### CLIP ViT-B/32

Use the [OpenAI CLIP ViT-B/32 safetensors conversion](https://huggingface.co/openai/clip-vit-base-patch32/tree/c237dc49a33fc61debc9276459120b7eac67e7ef)
with the release tokenizer and image processing assets. The original PyTorch
archive has noncontiguous weights that DataShoal rejects. Load the local
snapshot with `model = GPTQModel.load(snapshot, placement=PlacementConfig(device="cpu"))`.

Prepare an RGB image with `pixels = model.processor(image).pixel_values` and
prompts with `tokens = model.tokenizer(["a cat", "a dog"], padding=True, return_tensors="pt")`.
Pass `pixel_values=pixels`, `input_ids=tokens["input_ids"]` and
`attention_mask=tokens["attention_mask"]` to `model.model` on the same device.
Each row of `logits_per_image` scores the prompts in input order.

Calibrate with image-only rows such as `dict(model.processor(image))`.
GPTQ and plain AWQ pack the four attention and two MLP projections in each
of 12 vision blocks. The text tower, embedding layers, norms, both output
projections and logit scale stay dense. No AWQ scales are folded.

For [CLIP image classification](https://huggingface.co/habibi26/clip-vit-base-patch32-finetuned-eurosat/tree/9c263d9503e6ee9276324db0c59d48c62689958e),
load the snapshot with `architectures` set to `["CLIPForImageClassification"]`.
Use the same image calibration rows and encoder targets. This variant requires
only the image processor. The dense classifier averages patch states without
the class token and returns one score per label in
`model.model(pixel_values=pixels).logits`.

### SigLIP text encoder

Extract the `text_config` object from [SigLIP Base](#siglip-base) into a local
`config.json` and set `architectures` to `["SiglipTextModel"]`. Keep the
text weights with or without the `text_model.` prefix. Supply pretokenized
`input_ids` and `attention_mask` tensors from Tokenicer. The projection
reads the final position, so preserve the original padding length. GPTQ
and plain AWQ pack six encoder linears per block and keep the projection dense.

### SigLIP vision encoder

For image-only patch states and pooled features, use a local copy of the
[SigLIP Base release](https://huggingface.co/google/siglip-base-patch16-224/tree/7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed).
Replace the copy’s `config.json` with its `vision_config` object and set
`architectures` to `["SiglipVisionModel"]`. Keep `preprocessor_config.json`
and the vision weights. The loader accepts both `vision_model.` prefixes and
bare encoder keys. GPTQ and plain AWQ pack six projections per block while
keeping the pooling head dense. No tokenizer is needed.

### SigLIP Base

[Google SigLIP Base patch 16](https://huggingface.co/google/siglip-base-patch16-224/tree/7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed)
pairs a 224 by 224 image with text prompts. Load the paired checkpoint with
`model = GPTQModel.load("google/siglip-base-patch16-224", placement=PlacementConfig(device="cpu"))`.
For a PIL image, prepare `inputs = model.processor(images=image, text=["a photo of a dog", "a photo of a cat"], padding="max_length", return_tensors="pt")`.
The text encoder pools the final position, so keep the released 64-token
padding length. Use `model.model(**inputs).logits_per_image.sigmoid()`
for independent scores per prompt. Tokenicer handles the text.

Use image-only rows such as `dict(model.processor(images=image, return_tensors="pt"))`
for calibration. Four-bit GPTQ and plain AWQ with group size 32 pack six
projections in each of the 12 vision blocks. The pooling attention, text tower,
patch and position embeddings, norms, and similarity parameters remain dense.

For [Open Scene Detection](https://huggingface.co/prithivMLmods/open-scene-detection/tree/9aa3c3dc474a18a3067601655fc9c13de6983867),
the same `siglip` model type declares `SiglipForImageClassification`.
Use `inputs = model.processor(images=image, return_tensors="pt")` and
`model(**inputs).logits` for six scene scores. The classifier reads the mean
of the final patch features and stays dense. The same image-only calibration
rows work without text or a tokenizer.

| Architecture | Previous loader | Current loader |
| --- | --- | --- |
| `SiglipForImageClassification` | Requested text assets | Image processor and classifier |
| Paired `SiglipModel` | Image and text processor | Unchanged |

```mermaid
flowchart LR
    A["select_model_definition for siglip"] -->|SiglipForImageClassification| B[SiglipClassificationQModel]
    A -->|Default| C[SiglipQModel]
    B --> D["SiglipImageProcessor and classifier"]
    C --> E["SiglipProcessor and paired model"]
```


### CLAP

Use [LAION CLAP HTSAT unfused](https://huggingface.co/laion/clap-htsat-unfused/tree/8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a)
to compare audio clips with text. Load with
`model = GPTQModel.load("laion/clap-htsat-unfused", convert_bin=True, placement=PlacementConfig(device="cpu"))`
to convert the legacy PyTorch archive once with DataShoal. Pass mono
48 kHz waveforms of up to ten seconds to
`inputs = model.processor(audio=clips, sampling_rate=48000, text=prompts)`.
Tokenicer prepares the text. The audio processor repeats whole clips and
pads the remainder with silence. Read `model.model(**inputs).logits_per_audio`
for one row per clip and one column per prompt. Split longer recordings
before processing with this checkpoint.

For longer clips, load [LAION CLAP HTSAT fused](https://huggingface.co/laion/clap-htsat-fused/tree/365dea6ef167def6676140ed93bbc43f84dabb28)
with `GPTQModel.load("laion/clap-htsat-fused", placement=PlacementConfig(device="cpu"))`. Use the same
processor call and pass both `input_features` and `is_longer` for calibration
and inference. Fusion combines a full-recording overview with three sampled
ten-second crops. Short clips repeat across four views. For a batch of short
clips the processor selects one for fusion. Seed NumPy before preprocessing
for repeatable sampling.

Calibrate with audio-only rows from `dict(model.processor(audio=clip, sampling_rate=48000))`.
GPTQ and plain AWQ pack 12 attention and feed-forward projections in the
last audio stage. The earlier stages, text encoder, projection heads and
normalization layers stay dense. AWQ folds no scales.

### CLAP Text

To use the text tower separately, save the CLAP release's `text_config`
as `config.json` with `model_type` set to `clap_text_model` and
`architectures` set to `["ClapTextModel"]`. Save the `text_model.`
weights without their prefix in `model.safetensors`. Pass pretokenized
`input_ids` and `attention_mask` for calibration and inference. Tokenicer
can prepare the inputs from the original RoBERTa tokenizer files.
The encoder returns bidirectional token states in `last_hidden_state` and
a pooled vector in `pooler_output`. Use eager attention. GPTQ and plain
AWQ pack six projections per encoder block and keep the pooler dense.

For projected features, set `architectures` to `["ClapTextModelWithProjection"]`
and retain both `text_model.` and `text_projection.` prefixes. The two dense
projection layers return unnormalized `text_embeds` alongside `last_hidden_state`.
Use the release’s ReLU projection and eager attention.

### CLAP Audio

To extract standalone features, use a local copy of either CLAP release
above. Keep the weights and preprocessor settings. Replace the copy's
`config.json` with its `audio_config` object and set `model_type` to
`clap_audio_model` and `architectures` to `["ClapAudioModel"]`.
Load the directory with `GPTQModel.load` and use the same audio-only rows
for calibration and inference. The model returns the unprojected feature map
in `last_hidden_state` and its spatial mean in `pooler_output`. It requires
no tokenizer and packs the same 12 final-stage projections.

For an embedding in CLAP’s shared projection space, set `architectures`
to `["ClapAudioModelWithProjection"]` instead. Keep the `audio_projection`
weights alongside the audio encoder. The model returns the feature map and
the unnormalized `audio_embeds` vector (512 values per clip on the linked
releases). Normalize that vector before computing cosine scores. GPTQ and
plain AWQ keep both projection layers dense.

### FLAVA image encoder

Use `GPTQModel.load(image_dir)` on a standalone `FlavaImageModel` directory.
To extract one from [facebook/flava-full](https://huggingface.co/facebook/flava-full/tree/51e2b5fac49169959b01da7f3708d8e0d8d7304a),
save `image_config` with `model_type="flava_image_model"` and
`architectures=["FlavaImageModel"]`. Copy the image preprocessor configuration
and save the `flava.image_model.` tensors to safetensors with that prefix removed.
Pass `pixel_values` to get normalized class and patch states plus the pooled
class vector. Optional `bool_masked_pos` takes one Boolean per patch.
GPTQ and plain AWQ pack six attention and MLP projections per block.
The patch embedder, mask token, norms and pooler stay dense.

### FLAVA text

For standalone text features, save the `text_config` from
[facebook/flava-full](https://huggingface.co/facebook/flava-full/tree/51e2b5fac49169959b01da7f3708d8e0d8d7304a)
as `config.json` with model type `flava_text_model` and architecture
`FlavaTextModel`. Save the converted `flava.text_model.` tensors in
`model.safetensors` with that prefix removed. Load the directory with
`GPTQModel.load` and use eager attention. Pass Tokenicer's `input_ids`,
`attention_mask` and optional `token_type_ids` for inference and calibration.
The model returns normalized token states in `last_hidden_state` and the
pooled first token in `pooler_output`. GPTQ and plain AWQ pack 72 attention
and MLP projections across 12 layers. Embeddings, norms and pooler stay dense.

### FLAVA multimodal

To load the fusion encoder alone, save `multimodal_config` from
[facebook/flava-full](https://huggingface.co/facebook/flava-full/tree/51e2b5fac49169959b01da7f3708d8e0d8d7304a)
as `config.json` with model type `flava_multimodal_model` and architecture
`FlavaMultimodalModel`. Save the converted `flava.multimodal_model.` tensors
in `model.safetensors` with that prefix removed. Use `GPTQModel.load` with
eager attention and supply projected image and text features concatenated
as `hidden_states` of shape `[batch, tokens, 768]` for calibration and inference.
The optional binary `attention_mask` includes the prepended class token, so
its shape is `[batch, tokens + 1]` for this release. Outputs include
`last_hidden_state` and `pooler_output`. GPTQ and plain AWQ pack 36 projections
across six layers. The class token, norms and pooler stay dense.

### FLAVA

Load [facebook/flava-full](https://huggingface.co/facebook/flava-full/tree/51e2b5fac49169959b01da7f3708d8e0d8d7304a)
with `model = GPTQModel.load("facebook/flava-full", placement=PlacementConfig(device="cpu"), convert_bin=True)`.
Pass an RGB image and candidate captions to
`inputs = model.processor(images=image, text=captions, padding=True, return_tensors="pt")`.
Move inputs to the model device and cast pixels to its compute dtype.
`model.model(**inputs).logits_per_image` scores each caption using the normalized
projections of the two encoders' first tokens and the learned temperature.

To fuse a batch of images with one caption per image, use
`result = model.model(**inputs, use_multimodal_encoder=True)`.
Read `result.multimodal_embeddings` for the joint sequence or
`result.multimodal_output.pooler_output` for one vector per pair.
The sequence begins with the multimodal class token, followed by the image
class token, patch tokens and text tokens. The attention mask excludes text
padding. Scoring without fusion still allows different image and text counts.

Image-only calibration selects the six attention and feed-forward projections
in each of 12 image blocks for GPTQ or plain AWQ. The text and fusion encoders
and all cross-tower projections stay dense. The pretraining heads, codebook
and individual tower poolers remain outside this inference profile.

| Checkpoint | Paired scores | Joint embeddings |
| --- | --- | --- |
| Original release or new full export | Default | Request fusion with aligned batches |
| Earlier paired-only quantized export | Default | Raises `ValueError`. Re-export from the original weights to include fusion. |

```mermaid
flowchart TD
    A["FlavaModel.forward"] --> B{"use_multimodal_encoder"}
    B -->|false| S["Compute paired scores"]
    B -->|true| C{"Fusion weights and aligned batches"}
    C -->|no| D["Raise ValueError"]
    C -->|yes| E["Project image and text states before final norms"]
    E --> F["FlavaMultimodalEncoder"]
    F --> G["Return scores, joint tokens and pooled vectors"]
```

### AltCLIP

Load [BAAI/AltCLIP](https://huggingface.co/BAAI/AltCLIP/tree/17788d7d45af0e41d0f10682fe91d655ac96435c)
with `model = GPTQModel.load("BAAI/AltCLIP", placement=PlacementConfig(device="cpu"), convert_bin=True)`.
DataShoal converts the original PyTorch archive once. Tokenicer handles
the multilingual prompts. Prepare the batch with
`inputs = model.processor(images=image, text=["a dog", "一只猫"])` and
read `model.model(**inputs).logits_per_image` for image-to-text scores.

Use image-only calibration rows from `dict(model.processor(images=image))`.
GPTQ and plain AWQ pack the four attention projections and two feed-forward
projections in each of the 24 vision blocks. The text encoder, text
transformation, alignment projections, embeddings and norms stay dense.
AWQ does not fold scales.

### AltCLIP Text

For multilingual token features, copy the converted BAAI/AltCLIP weights
and save the release's `text_config` as `config.json` with model type
`altclip_text_model` and architecture `AltCLIPTextModel`.
Load this directory with `GPTQModel.load`. Use Tokenicer with the release's
XLM-RoBERTa files to prepare `input_ids` and `attention_mask` for calibration
and inference. The standalone encoder returns transformed token vectors in
`last_hidden_state` and the first token in `pooler_output`.
GPTQ and plain AWQ pack all 144 attention and feed-forward projections.
The transformation after the encoder stays dense.

### AltCLIP Vision

For standalone image features, make a local copy of the converted BAAI/AltCLIP
checkpoint above. Keep the image processor configuration and weights.
Replace the copy's `config.json` with its `vision_config` object, setting
`model_type` to `altclip_vision_model` and `architectures` to
`["AltCLIPVisionModel"]`. The loader accepts both the original
`vision_model.` prefix and bare vision weights.

Load that directory with `GPTQModel.load`. Pass `pixel_values` to the model
for `last_hidden_state` and the normalized class token in `pooler_output`.
The standalone encoder needs no tokenizer. GPTQ and plain AWQ pack all
144 attention and feed-forward projections with the same image-only
calibration rows as AltCLIP.

### Chinese CLIP

Download the [Chinese CLIP ViT-B/16 safetensors revision](https://huggingface.co/OFA-Sys/chinese-clip-vit-base-patch16/tree/f2a455dcf33a4efd2db7c1e02f7f431a70a4b0cd)
including `config.json`, `preprocessor_config.json`, `vocab.txt` and
`model.safetensors`. The main branch's PyTorch file includes a noncontiguous
tensor that DataShoal rejects. Load the local snapshot with
`model = GPTQModel.load(path, placement=PlacementConfig(device="cpu"))`. Assign
`inputs = model.processor(images=image, text=["春节", "圣诞节"])`, then call
`model.model(**inputs)` and read `logits_per_image`. Tokenicer handles
the released BERT vocabulary.

Calibrate with image-only rows from `dict(model.processor(images=image))`.
GPTQ and plain AWQ pack Q, K, V, attention output and both feed-forward
projections in each vision layer. The text tower, embedding layers, norms,
feature projections and logit scale stay dense. AWQ folds no scales.

### Chinese CLIP text

Save the [Chinese CLIP](#chinese-clip) snapshot's `text_config` as
`config.json` with model type `chinese_clip_text_model` and architecture
`ChineseCLIPTextModel`. For this joint release set `add_pooling_layer`
to `false` because the text tower has no pooler weights. Save the
`text_model.` tensors without that prefix in `model.safetensors` and copy
`vocab.txt` for Tokenicer. Supply pretokenized `input_ids`, `attention_mask`
and optional `token_type_ids` to obtain bidirectional `last_hidden_state`.
Standalone checkpoints with a trained pooler also return `pooler_output`.
GPTQ and plain AWQ pack six attention and feed-forward projections in
each block. Embeddings, layer norms and the optional pooler stay dense.

### Chinese CLIP vision

For image features alone, save the [Chinese CLIP](#chinese-clip) snapshot's
`vision_config` as a separate `config.json` with model type
`chinese_clip_vision_model` and architecture `ChineseCLIPVisionModel`.
Copy `preprocessor_config.json` and save the `vision_model.` tensors in
`model.safetensors` with that prefix removed. The standalone encoder takes
`pixel_values` and returns `last_hidden_state` and the normalized class
token in `pooler_output`. It requires no vocabulary. GPTQ and plain AWQ
pack the same six projections per block as the joint model.

### LayoutLMv3 Base

Load [Microsoft LayoutLMv3 Base](https://huggingface.co/microsoft/layoutlmv3-base/tree/cfbbbff0762e6aab37086fdd4739ad14fe7d5db4)
with `model = GPTQModel.load("microsoft/layoutlmv3-base")`. Supply tokenized `input_ids`, an
`attention_mask`, integer `bbox` coordinates in left, top, right, bottom order on a 0–1000 scale
and normalized RGB `pixel_values` shaped [batch, 3, 224, 224]. Read `model.model(**inputs).last_hidden_state`
for text states followed by 197 image states. Prepare OCR, token alignment and pixels externally.
GPTQ and plain AWQ pack six projections per encoder layer. Spatial embeddings, relative biases,
patch projection and normalization stay dense. This profile excludes task heads.

### LayoutLMv3 FUNSD

Load the [FUNSD token classifier](https://huggingface.co/nielsr/layoutlmv3-finetuned-funsd/tree/2a5cf00b2faa7e246217036feb53b1511e9f2451)
with `model = GPTQModel.load("nielsr/layoutlmv3-finetuned-funsd")`. Supply externally aligned
token IDs, bounding boxes, an attention mask and optional page pixels as for
[LayoutLMv3 Base](#layoutlmv3-base). Use the same inputs for calibration.
`model.model(**inputs).logits` returns seven scores per input token, excluding page patches.
Ignore special tokens and padding when mapping predictions back to OCR words.
GPTQ and plain AWQ pack 72 encoder projections and keep the linear classifier dense.

Check token labels on representative forms before deployment. In a CPU BF16 probe,
calibration used four random page images with the same two ordinary tokens.
With group size 32, GPTQ and AWQ matched both FP32 labels on that token sequence
but only two of six on a second synthetic sequence. For a more conservative option,
use `group_size=16` and `dynamic={r"-:^layoutlmv3[.]encoder[.]layer[.][0-9][.]": {}}`
to pack only the final two blocks. GPTQ then matched six of six labels on the second
sequence and AWQ matched five. These counts measure agreement with FP32 on synthetic
inputs. They do not estimate accuracy on the FUNSD dataset.

### LayoutLMv3 document QA

Load [the MP-DocVQA checkpoint](https://huggingface.co/rubentito/layoutlmv3-base-mpdocvqa/tree/214250468762cb2d1b5979ca1574fd297d8036c3)
with `model = GPTQModel.load("rubentito/layoutlmv3-base-mpdocvqa", convert_bin=True)`.
Use [LayoutLMv3 Base](#layoutlmv3-base) inputs for inference and calibration.
Supply the question and OCR tokens together, with aligned boxes and page pixels.
The QA architecture selects a two-layer span head over the joint encoder output.
Read `start_logits` and `end_logits` from `model.model(**inputs)`. Restrict answers
to OCR token positions because both score arrays include the question, special
tokens and any visual positions. Handle page selection and OCR externally.

GPTQ and plain AWQ pack the 72 encoder projections and retain both span head
projections in their original compute precision.

### LayoutLMv3 RVL-CDIP

Load the [RVL-CDIP document classifier](https://huggingface.co/gordonlim/layoutlmv3-base-finetuned-rvlcdip/tree/d049bf0112a891583ea4c43b259023ddd1374a34)
with `model = GPTQModel.load("gordonlim/layoutlmv3-base-finetuned-rvlcdip")`.
Supply [LayoutLMv3 Base](#layoutlmv3-base) inputs for calibration and inference.
The classifier reads the first encoder state and returns `model.model(**inputs).logits`
with shape `[batch, 16]`. GPTQ and plain AWQ pack all 72 encoder projections
and keep both classifier projections dense.

### VisualBERT NLVR2

Load the [VisualBERT NLVR2 safetensors revision](https://huggingface.co/uclanlp/visualbert-nlvr2/tree/3f1de120616e16fba676e16e2ccb9dc4852bd9a3)
with `model = GPTQModel.load("uclanlp/visualbert-nlvr2", hub=HubConfig(revision="3f1de120616e16fba676e16e2ccb9dc4852bd9a3"))`.
Supply BERT statement IDs, an attention mask and precomputed 1024-wide
region features for the image pair. Pass the valid-region mask and the
region type IDs used by your feature pipeline.
Use `model.model(input_ids=ids, attention_mask=mask, visual_embeds=regions, visual_attention_mask=valid, visual_token_type_ids=types).logits`
for two scores from the pooled first token. Calibrate with the same inputs.
GPTQ and plain AWQ quantize 72 joint encoder projections. Embeddings, region
projection, pooler and classifier stay dense. AWQ applies no scale folds.


### VisualBERT VCR

Load the [VisualBERT VCR safetensors revision](https://huggingface.co/uclanlp/visualbert-vcr/tree/dfd971a5c7594b89f6fd5af88cf63c54da582c2e)
with `model = GPTQModel.load("uclanlp/visualbert-vcr", hub=HubConfig(revision="dfd971a5c7594b89f6fd5af88cf63c54da582c2e"))`.
Supply BERT token IDs shaped `[batch, choices, tokens]` for each question
and candidate answer, and precomputed region features shaped
`[batch, choices, regions, 512]`. Include per-choice masks for padded inputs.
Use `model.model(input_ids=ids, attention_mask=mask, token_type_ids=types, visual_embeds=regions, visual_attention_mask=valid).logits`
to get one score per choice. Region extraction is external.

| Architecture | Previous behavior | Current behavior |
| --- | --- | --- |
| `VisualBertForMultipleChoice` | The VQA head rejected the scalar classifier weights. | Each choice passes through the shared joint encoder and pooler, then the scalar classifier restores the batch and choice axes. |

```mermaid
flowchart LR
    A[select_model_definition] -->|VisualBertForMultipleChoice| B[VisualBertMultipleChoiceQModel]
    B --> C{Matching batch and choice axes?}
    C -->|No| D[ValueError]
    C -->|Yes| E[Flatten choices into batch]
    E --> F[Joint encoder and pooler] --> G[One score per choice]
```

Calibrate with the same per-choice tensors. GPTQ and plain AWQ pack 72
encoder projections. Embeddings, region projection, pooler and classifier
stay dense. AWQ applies no scale folds.

### LayoutLM Base

Load [Microsoft LayoutLM Base and document QA](https://huggingface.co/microsoft/layoutlm-base-uncased/tree/30e3cdd39c11f09757b0fcf7598533d05052acef)
with `model = GPTQModel.load("microsoft/layoutlm-base-uncased", placement=PlacementConfig(device="cpu"))`.
Pass `input_ids`, `attention_mask` and `bbox` to `model.model` for token features
(`last_hidden_state`) and a document vector (`pooler_output`). Supply OCR boxes as
integer left, top, right, bottom coordinates normalized to 0–1000, shaped
`[batch, tokens, 4]`. Repeat each word's box for every subtoken and include
positions for special and padding tokens. Omitted boxes default to zeros.

Use the same tensor dictionaries for calibration. GPTQ and plain AWQ pack
the 72 attention and feed-forward projections across 12 bidirectional blocks.
Token and spatial embeddings, normalization and pooling remain dense.

For masked token prediction, load a checkpoint with the `LayoutLMForMaskedLM`
architecture and trained prediction weights. Supply the same inputs with mask
token IDs at the positions to predict. Read `logits` shaped
`[batch, tokens, vocabulary]`. The prediction head stays dense. The base
encoder alone does not include the prediction weights.

For extractive answers, load
[Impira LayoutLM Document QA](https://huggingface.co/impira/layoutlm-document-qa/tree/beed3c4d02d86017ebca5bd0fdf210046b907aa6)
with `model = GPTQModel.load("impira/layoutlm-document-qa", placement=PlacementConfig(device="cpu"))`.
Use the checkpoint tokenizer for the question and document pair. Supply
aligned boxes for the entire sequence, including question and separator
tokens. Omit token type IDs since this checkpoint has a single segment.
The dense answer head returns `start_logits` and `end_logits` per token.
Choose a span within the document tokens, with the end at or after the
start. All LayoutLM profiles require external OCR and box alignment.

For token classification, load
[LayoutLM FUNSD](https://huggingface.co/mrm8488/layoutlm-finetuned-funsd/tree/a34c75dc3cf7c2576b64135162cafc745005dc0d)
with `model = GPTQModel.load("mrm8488/layoutlm-finetuned-funsd", placement=PlacementConfig(device="cpu"))`.
Use the same aligned inputs as the base encoder. The dense classifier returns
`model.model(**inputs).logits` shaped `[batch, tokens, 13]`. Ignore padding and
special tokens when reading predictions. The checkpoint names classes
`LABEL_0` through `LABEL_12`. Supply the training label map to interpret them.

For document classification, load the
[Impira document classifier](https://huggingface.co/impira/layoutlm-document-classifier/tree/3f2dc7ed21a1290059c9c5e80e2bdf96b632902b)
with `model = GPTQModel.load("impira/layoutlm-document-classifier", convert_bin=True)`.
DataShoal converts the legacy checkpoint to safetensors once. Use the same
aligned inputs as the base encoder for inference and calibration.
`model.model(**inputs).logits` has shape `[batch, 19]`. Map each predicted
index through `model.model.config.id2label`. GPTQ and plain AWQ pack 72
encoder projections and leave the pooler and classifier dense.

### LXMERT encoder

For joint language and region features, set `architectures` to
`["LxmertModel"]` in a local copy of the [VQA checkpoint](#lxmert-vqa),
or load a standalone encoder with unprefixed weights. Supply the same
token IDs, region features, boxes and masks as for VQA. Read
`language_output`, `vision_output` and `pooled_output` from
`model.model(**inputs)`. GPTQ and plain AWQ pack the same 54 language
projections as VQA. The encoder has no answer head.

### LXMERT pretraining

Set `architectures` to `["LxmertForPreTraining"]` in a local copy of
[unc-nlp/lxmert-base-uncased](https://huggingface.co/unc-nlp/lxmert-base-uncased/tree/628572c96242d1496147beec1c13a1bb7869605d).
Use `convert_bin=True` for the original weights. Supply the same inputs as
[VQA](#lxmert-vqa). Read masked-token scores from `prediction_logits`,
image-text matching scores from `cross_relationship_score` and 9,500 answer
scores from `question_answering_score`. This route requires the answer head
and supports inference only. GPTQ and plain AWQ pack the same 54 language
projections as VQA. All prediction heads remain dense, including the visual
prediction weights used only for training.

### LXMERT VQA

Load [LXMERT VQA](https://huggingface.co/unc-nlp/lxmert-vqa-uncased/tree/945e6172c6c93befbe8d64683f22d34cb567e8ab)
with `GPTQModel.load("unc-nlp/lxmert-vqa-uncased", convert_bin=True, placement=PlacementConfig(device="cpu"))`.
Supply question token IDs, detector features `visual_feats` shaped
`[batch, regions, 2048]` and normalized boxes `visual_pos` shaped
`[batch, regions, 4]` in xyxy order. Pass `attention_mask` and
`visual_attention_mask` for padded inputs. Read the 3,129 answer scores
from `model.model(**inputs).question_answering_score`. The detector and
answer vocabulary are external.

Use the same inputs for calibration. GPTQ and plain AWQ pack 54 projections
in the nine language blocks. Region projections, region and cross-modal
layers, pooling and the answer head stay dense.

### VisualBERT encoder

Set `architectures` to `["VisualBertModel"]` in a local copy of the
[VQA checkpoint](#visualbert-vqa), or load a standalone encoder. Both
`visual_bert.`-prefixed and bare weights work. Pass precomputed region
features alongside text IDs, using `attention_mask` for text and
`visual_attention_mask` for regions. The regions must be unaligned.

`model.model(input_ids=ids, visual_embeds=regions)` returns
`last_hidden_state` in text-then-region order and `pooler_output`
from the first token. GPTQ and plain AWQ pack six projections per
encoder layer. The region projection, embeddings and pooler stay dense.

### VisualBERT pretraining

Load the [VQA-COCO pretraining safetensors revision](https://huggingface.co/uclanlp/visualbert-vqa-coco-pre/tree/b776b03402c72d93059fe6c5d9e59936f4b643b0)
with `model = GPTQModel.load("uclanlp/visualbert-vqa-coco-pre", hub=HubConfig(revision="b776b03402c72d93059fe6c5d9e59936f4b643b0"))`.
Pass token IDs and unaligned 2048-wide region features with their corresponding
attention masks. For inference, `result = model(**batch)` returns
`result.prediction_logits` for text positions followed by region positions and
`result.seq_relationship_logits` with two scores per pair. The vocabulary decoder
shares the input embedding weights. Both heads stay dense while GPTQ and plain
AWQ pack 72 encoder projections.

### VisualBERT VQA

Load the [VisualBERT VQA safetensors revision](https://huggingface.co/uclanlp/visualbert-vqa/tree/6ffa1c08c38f4ef95a63570cb3480003b128640d)
with `model = GPTQModel.load("uclanlp/visualbert-vqa", hub=HubConfig(revision="6ffa1c08c38f4ef95a63570cb3480003b128640d"))`.
The original binary release predates PyTorch ZIP serialization.
Supply right-padded BERT question IDs ending in a question mark and separator,
an attention mask, precomputed 2048-wide detector region features and their mask.
Use `model.model(input_ids=ids, attention_mask=mask, visual_embeds=regions, visual_attention_mask=valid).logits`
for 3129 answer scores. The caller supplies the detector, question IDs and answer
vocabulary. Aligned regions and the bypass encoder are unsupported.
Calibrate with the same tensor dictionaries. GPTQ and plain AWQ quantize six
projections per joint encoder layer. Embeddings, region projection, pooler and
answer head stay dense. AWQ applies no scale folds.


### ViLT encoder

Load a standalone ViLT checkpoint with `architectures` set to
`["ViltModel"]`. To extract features from the VQA release below, change
that field in a local copy. The loader accepts bare encoder weights and
weights prefixed with `vilt.`.

Pass `input_ids`, an optional text `attention_mask` and one unpadded RGB
`pixel_values` tensor per example. The joint `last_hidden_state` contains
the text sequence, image class token and all patch tokens in raster order.
The `pooler_output` comes from the first text token. Use full patch grids
and equal image shapes within a batch. GPTQ and plain AWQ pack the six
linear projections per encoder layer and keep the pooler dense.

### ViLT VQA

Load the [ViLT VQA release](https://huggingface.co/dandelin/vilt-b32-finetuned-vqa/tree/d0a1f6ab88522427a7ae76ceb6e1e1e7b68a1d08)
with `model = GPTQModel.load("dandelin/vilt-b32-finetuned-vqa", placement=PlacementConfig(device="cpu"), convert_bin=True)`.
DataShoal converts the legacy weights once. Pass an RGB image and a short
question to `inputs = model.processor(image, text="How many people are there?", return_tensors="pt")`.
Read the answer with `model.model.config.id2label[model.model(**inputs).logits.argmax(-1).item()]`.
Keep questions within 40 tokens including special tokens. Use one image
per example or batch images with equal resized dimensions.

Calibrate with paired questions and images. GPTQ and plain AWQ pack the
72 attention and feed-forward projections in the joint encoder. Embeddings,
patch projection, pooling and the answer classifier stay dense.

### ViLT NLVR2

Load the [two-image ViLT classifier](https://huggingface.co/dandelin/vilt-b32-finetuned-nlvr2/tree/d72f414aeb17ccbc50114a64346b3ce4bb6954b1)
with `model = GPTQModel.load("dandelin/vilt-b32-finetuned-nlvr2", placement=PlacementConfig(device="cpu"), convert_bin=True)`.
Pass two ordered RGB images per statement using
`inputs = model.processor([left, right], text="Only the left image shows a dog.")`.
Read the prediction with `model.model.config.id2label[model.model(**inputs).logits.argmax(-1).item()]`.
Keep each statement within 40 tokens including special tokens. Images must
have equal resized dimensions without padding. For batches, list consecutive
pairs in statement order. Pixel tensors have shape `[batch, 2, 3, height, width]`.

Use the same paired inputs for calibration. GPTQ and plain AWQ pack the 72
shared encoder projections once. The two image positions have distinct
modality embeddings. Their pooled representations feed a dense classifier.

### ViLT retrieval

Load the [ViLT COCO checkpoint](https://huggingface.co/dandelin/vilt-b32-finetuned-coco/tree/2f3f7f3f62a3f4f429c26309256485bbd9b0e40a)
with `model = GPTQModel.load("dandelin/vilt-b32-finetuned-coco", placement=PlacementConfig(device="cpu"), convert_bin=True)`.
To rank two captions for one RGB image, use
`inputs = model.processor([image, image], text=["a cat", "a bus"])`.
Read one raw score per pair with `scores = model.model(**inputs).logits[:, 0]`.
Higher scores indicate stronger matches. Supply one image per caption, with
equal resized dimensions and at most 40 tokens including special tokens.

Use paired rows for calibration. GPTQ and plain AWQ pack all 72 encoder
projections without scale folding. The embeddings, pooler and scalar
`rank_output` stay dense.

| Checkpoint | Previous loader | Current loader |
| --- | --- | --- |
| ViLT retrieval | VQA with missing classifier weights | COCO ranking head |
| ViLT NLVR2 and VQA | Task classifier | Unchanged |

```mermaid
flowchart TD
    A[ViLT architectures] -->|ViltForImageAndTextRetrieval| B[ViltRetrievalQModel]
    A -->|ViltForImagesAndTextClassification| C[ViltPairQModel]
    A -->|Default| D[ViltQModel]
    B --> E[One image per caption]
    E -->|Mismatched batch| F[ValueError]
    E -->|Aligned| G[Joint encoder and pooler]
    G --> H[rank_output]
```

### BridgeTower retrieval

Load the [BridgeTower base ITM-MLM release](https://huggingface.co/BridgeTower/bridgetower-base-itm-mlm/tree/6cfb318bb08588808368a9ab1fe26609bc148f1f)
with `model = GPTQModel.load("BridgeTower/bridgetower-base-itm-mlm", placement=PlacementConfig(device="cpu"), convert_bin=True)`.
The loader recognizes the paired text and vision architecture names in
the original config. DataShoal converts the ZIP weights once. Use
`inputs = model.processor(images=[image], text=["a bird"])` with one caption
per image. Tokenicer prepares the text. Read the match scores from
`model.model(**inputs).logits[:, 1]`.

The same release contains an independent masked language head. To select
it, copy the original release to a local directory before quantization.
Set `"model_type": "bridgetower"` and
`"architectures": ["BridgeTowerForMaskedLM"]` in the copy's `config.json`.
Load that directory with `convert_bin=True`. Pass the image and text such
as `"a photo of a <mask>"` to the processor. The model returns
`logits` shaped `[batch, tokens, vocabulary]`. Use the row at the mask
position to rank replacements. Each exported checkpoint keeps its selected
head. Reload the original release to switch tasks.

For joint features, set `"model_type": "bridgetower"` and
`"architectures": ["BridgeTowerModel"]` in a local copy. Load the original
task weights or a standalone checkpoint with the `bridgetower.` prefix
removed. Pass `input_ids`, `attention_mask` and `pixel_values` directly to
`model.model`. The encoder returns `text_features` and `image_features` after
fusion. The `pooler_output` concatenates the pooled text and image vectors
in that order. This route accepts preprocessed inputs without tokenizer
files and omits both task heads.

Calibrate with image rows containing `pixel_values`.
GPTQ and plain AWQ pack 48 projections across the 12 vision blocks.
The text encoder, bridges, fusion layers, poolers and any selected head stay dense.
AWQ applies no scale folds.

### GroupViT text

To extract text features from [GroupViT GCC-YFCC](#groupvit-image-text-scoring),
save its `text_config` as `config.json` with model type `groupvit_text_model`
and architecture `GroupViTTextModel`. Keep the converted safetensors weights.
Load this directory with `GPTQModel.load`. Supply pretokenized `input_ids`
and `attention_mask` from the release tokenizer through Tokenicer. Use the
same keys for calibration. The encoder returns `last_hidden_state` and
`pooler_output` before the contrastive projection. GPTQ and plain AWQ
pack 72 projections across all 12 text layers.

### GroupViT vision

To extract group features from [GroupViT GCC-YFCC](#groupvit-image-text-scoring),
save its `vision_config` as `config.json` with model type `groupvit_vision_model`
and architecture `GroupViTVisionModel`. Copy `preprocessor_config.json` and
save the `vision_model.` weights with their prefix in `model.safetensors`.
Pass `pixel_values` to obtain the eight final group tokens in `last_hidden_state`
and their mean in `pooler_output`. GPTQ and plain AWQ pack six projections
in each of the six first-stage blocks. Group assignment and later stages
stay dense. Use eager attention.

### GroupViT image-text scoring

Load [NVIDIA GroupViT GCC-YFCC](https://huggingface.co/nvidia/groupvit-gcc-yfcc/tree/751f6d9a37c9e9e42ba527cc99d3c21b137bd2a3)
with `model = GPTQModel.load("nvidia/groupvit-gcc-yfcc", placement=PlacementConfig(device="cpu"), convert_bin=True)`.
DataShoal converts the PyTorch ZIP checkpoint once. For a PIL image, prepare
`inputs = model.processor(images=image, text=["a cat", "a dog"])` and read
`model.model(**inputs).logits_per_image` with one column per prompt. Tokenicer
handles the text. For pixel segmentation use
`scores = model.model(**inputs, output_segmentation=True).segmentation_logits`.
The shape is `(images, prompts, 224, 224)` on the processed image grid.
Use `scores.argmax(dim=1)` for the prompt index at each pixel.

Calibrate with image-only rows from `dict(model.processor(images=image))`.
GPTQ and plain AWQ pack 36 attention and MLP projections across the first six
vision blocks. The two grouping operations, later vision stages, text encoder
and projection heads stay dense. AWQ applies no scale folds.

### CLIPSeg text encoder

Load a standalone `CLIPSegTextModel` directory with `GPTQModel.load(path)`.
For RD64 refined, use the nested `text_config` as the local `config.json`,
set `model_type` to `clipseg_text_model` and set `architectures` to
`["CLIPSegTextModel"]`. The loader accepts bare and `clip.text_model.`
weights. Supply pretokenized `input_ids` and an optional `attention_mask`
for calibration and inference. Use Tokenicer externally for text encoding.

The encoder returns per-token `last_hidden_state` and `pooler_output`
before text projection. GPTQ and plain AWQ pack six projections per
encoder block and preserve the embeddings and normalization layers.

### CLIPSeg vision encoder

Load a standalone `CLIPSegVisionModel` directory with `GPTQModel.load(path)`.
For the RD64 refined release, use a local copy containing the nested
`vision_config` as `config.json` with `model_type` set to `clipseg_vision_model`
and `architectures` set to `["CLIPSegVisionModel"]`. Keep the image processor.
The loader accepts the original `clip.vision_model.` prefix or bare vision keys.
Pass `pixel_values` to obtain class and patch tokens in `last_hidden_state`
and the normalized class token in `pooler_output`. At 352 pixels per side
the encoder interpolates the position grid and returns 485 tokens.
GPTQ and plain AWQ pack six projections per block. The text tower and
segmentation decoder are absent from the standalone export.

### CLIPSeg RD64 refined

For paired image and text scoring, save the standalone `clip` submodel with
`architectures=["CLIPSegModel"]` and include the image processor files. Pass
Tokenicer-prepared `input_ids`, an optional `attention_mask` and `pixel_values`
to `model.model`. Each row of `logits_per_text` scores one query against all
images. GPTQ and AWQ calibrate on pixels and pack the six linear projections
per vision block. The text tower and joint projections stay dense. AWQ uses
no scale folding.

[CIDAS CLIPSeg RD64 refined](https://huggingface.co/CIDAS/clipseg-rd64-refined/tree/999e0328d9e10b484360c477313983f9afdd7050)
produces one foreground mask per image. Load it with
`model = GPTQModel.load("CIDAS/clipseg-rd64-refined", placement=PlacementConfig(device="cpu"))`.
Use `pixels = model.processor(images, return_tensors="pt").pixel_values`
for the target images and apply the same processor to the prompt images.
Call `model.model(pixel_values=pixels, conditional_pixel_values=prompts).logits`.
Each mask contains 352 × 352 logits. Apply sigmoid to get probabilities.

Supply one prompt per target. Text prompts use externally prepared CLIP
`input_ids` and an optional `attention_mask`. Precomputed prompts use
`conditional_embeddings` with shape `[batch, 512]`. Pass exactly one prompt
type. The processor handles images only.

For calibration, supply rows containing `pixel_values` from the image
processor. GPTQ and plain AWQ pack the six attention and feed-forward
projections in each of the 12 vision blocks. The text encoder, projection
heads and mask decoder stay dense. AWQ applies no scale folds.

### ViT Base features

[ViT Base Patch16 224 ImageNet-21k](https://huggingface.co/google/vit-base-patch16-224-in21k/tree/b4569560a39a0f1af58e3ddaf17facf20ab919b0)
returns normalized class and patch tokens in `last_hidden_state` and a
768-dimensional class vector in `pooler_output`. Load it with
`model = GPTQModel.load("google/vit-base-patch16-224-in21k", placement=PlacementConfig(device="cpu"))`
and pass a PIL image to `model(**model.processor(image))`. GPTQ and plain
AWQ pack 72 encoder projections. The patch embedding, layer norms and
pooler's linear projection remain dense.

### ViT image classification

[Google ViT Base Patch16 224](https://huggingface.co/google/vit-base-patch16-224/tree/3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3)
accepts RGB images and returns ImageNet class logits. The native image
processor resizes and normalizes the input. The checkpoint includes a dense
classifier and patch embeddings. GPTQ and plain AWQ pack the four attention
and two MLP projections in each of the twelve encoder blocks.

```python
from PIL import Image
from gptqmodel import PlacementConfig, GPTQModel

model = GPTQModel.load("google/vit-base-patch16-224", placement=PlacementConfig(device="cpu"))
pixels = model.processor(Image.open("photo.jpg").convert("RGB"))
label = model(**pixels).logits.argmax(-1).item()
print(model.model.config.id2label[label])
```

For calibration, pass a list of processor outputs as tensor dictionaries,
one per image. The released checkpoint uses 224 × 224 pixels. To run a
different patch grid, pass `interpolate_pos_encoding=True` in the forward call.

For a local checkpoint declaring `ViTForMaskedImageModeling`, load the directory
with `GPTQModel.load`. The checkpoint needs a mask token and a pixel decoder.
Pass `pixel_values` and an optional boolean `bool_masked_pos` tensor of shape
`[batch, patches]`. Each true entry replaces one patch in row-major order.
The model returns `reconstruction` and, when given a mask, the mean absolute
error over masked pixels as `loss`. Masked input requires `encoder_stride`
equal to `patch_size`. Supply the same tensor keys for calibration. GPTQ and
plain AWQ leave the mask token and decoder dense.

### ViT Hybrid

[Google ViT Hybrid Base BiT 384](https://huggingface.co/google/vit-hybrid-base-bit-384/tree/e8cc9d5fe904240b3b0035837daeabff06202bf2)
uses a three-stage BiT backbone to produce a 24 × 24 feature grid. Load it
with `model = GPTQModel.load("google/vit-hybrid-base-bit-384", placement=PlacementConfig(device="cpu"))`.
For a PIL image, `model(**model.processor(image)).logits` returns ImageNet
class scores. The processor resizes the shorter side to 384 pixels and
takes a square center crop.

For standalone features, set `"architectures": ["ViTHybridModel"]` in a
local copy of this release's `config.json` alongside the weights and processor
settings. Load that directory with `GPTQModel.load` and read
`model(**model.processor(image)).last_hidden_state`. Each image yields
577 vectors of width 768, with the class token followed by 576 patch tokens.
The encoder omits the classifier and has no pooling layer.

For calibration, provide a list of `dict(model.processor(image))` samples.
GPTQ and plain AWQ pack the six linear projections in each of 12 ViT
blocks. The convolutional backbone, patch projection, embeddings, norms
and classifier remain dense. AWQ does not fold scales.

### PVT Tiny

[Zetatech PVT Tiny](https://huggingface.co/Zetatech/pvt-tiny-224/tree/6a44ba96dda6a6f3e2b6913682acfa0071482e83)
uses learned positions on a fixed 224 × 224 image grid. The final stage
prepends a class token for ImageNet classification.

Load the classifier with `model = GPTQModel.load("Zetatech/pvt-tiny-224", placement=PlacementConfig(device="cpu"))`.
Use `model(**model.processor(image)).logits.argmax(dim=-1)` for class IDs.
Set `output_hidden_states=True` to collect all eight block outputs and the
final normalized sequence.

For token features, set `"architectures": ["PvtModel"]` in the local
checkpoint's `config.json` and load the directory with `GPTQModel.load`.
This selects the same encoder and omits the classifier weights.
`model(**model.processor(image)).last_hidden_state` has shape
`[batch, 50, 512]`. Token zero is the class token. The other 49 tokens
form the 7 × 7 patch grid in row-major order.

For calibration, pass a list of `model.processor(image)` batches. GPTQ and
plain AWQ pack the 12 attention and MLP projections in the last stage.
The earlier stages, patch embeddings, class token, normalization and
classifier (when present) stay dense.

### PVTv2 B0

[OpenGVLab PVTv2 B0](https://huggingface.co/OpenGVLab/pvt_v2_b0/tree/bafa29fe7664535848bf1b64b72ade2ab27b9360)
resizes RGB images to 224 × 224 and returns 1,000 ImageNet logits per image.
Pass `output_hidden_states=True` for all four spatial feature maps.

Load the classifier with `model = GPTQModel.load("OpenGVLab/pvt_v2_b0", placement=PlacementConfig(device="cpu"))`.
Use `model(**model.processor(image)).logits.argmax(dim=-1)` for class IDs.

For a standalone encoder, copy the release locally and set
`"architectures": ["PvtV2Model"]` in its `config.json` before loading.
The loader drops the classifier and keeps the encoder weights. For example,
`encoder = GPTQModel.load(local_dir, placement=PlacementConfig(device="cpu"))` followed by
`encoder(**encoder.processor(image)).last_hidden_state` returns a
`[1, 256, 7, 7]` spatial feature map. The packed checkpoint preserves
the encoder selection.

For multiscale output, set `"architectures": ["PvtV2Backbone"]` and choose
`out_features` (names `stage1` through `stage4`) or `out_indices` (0 through 3).
The `feature_maps` tuple contains the selected channel-first grids in stage
order and defaults to the last grid. Pass `output_hidden_states=True` to
receive all four grids in `hidden_states` as well.

For calibration, use batches from `model.processor(image)`. GPTQ and plain AWQ
pack the 12 attention and MLP projections in the last two blocks. The first
three stages, convolutions, normalization and classifier stay dense. The
supported checkpoint uses spatial reduction attention and biased QKV projections.

### Mask2Former Swin Tiny

[Mask2Former Swin Tiny ADE20K](https://huggingface.co/facebook/mask2former-swin-tiny-ade-semantic/tree/c8cf1b5e823aee214d937d0d001c1850ba44ef6a)
supports semantic segmentation. Use the loaded processor for RGB calibration images and inference,
then call `model.processor.image_processor.post_process_semantic_segmentation(outputs)`.
GPTQ and plain AWQ pack 12 projections in the final Swin stage. The deformable pixel decoder,
masked query decoder and prediction heads stay dense. Start with FP16 compute and 4-bit groups
of 16. Verify pixel labels on representative images
after packing because the masks influence subsequent attention decisions.

For standalone features, set `architectures` to `["Mask2FormerModel"]` in a local copy
of the release config. Use the image processor and pass `pixel_values` to the loaded model.
It returns the final encoder, pixel decoder and query states plus the initial mask logits
and one mask prediction per query decoder layer. The mask predictor guides attention and
stays dense. Class labels require the segmentation variant.

### MaskFormer Swin Tiny

[MaskFormer Swin Tiny ADE20K](https://huggingface.co/facebook/maskformer-swin-tiny-ade/tree/ea43bbf72d30ee4278deb93bc3d8bd2856c4c6ec)
supports semantic segmentation. Pass RGB images through the loaded processor for calibration
and inference. Decode the class and mask query logits using
`model.processor.image_processor.post_process_semantic_segmentation(outputs, target_sizes=[(height, width)])`.
GPTQ and plain AWQ (4 bits, group size 32) quantize the last Swin stage’s 12 attention
and MLP projections. The earlier stages, feature pyramid, DETR decoder and heads stay dense.

For standalone features, set `architectures` to `["MaskFormerModel"]` in a local copy of the
ADE20K checkpoint configuration. The loader accepts both the original `model.` prefix and
standalone weights. It returns `encoder_last_hidden_state`, `pixel_decoder_last_hidden_state`
and `transformer_decoder_last_hidden_state` without allocating either prediction head.
Use the same RGB calibration and final-stage quantization settings as for segmentation.

### UperNet ConvNeXt Tiny

[OpenMMLab UperNet ConvNeXt Tiny](https://huggingface.co/openmmlab/upernet-convnext-tiny/tree/876ffc56b819a829448f7e81e9f8606deef6fb65)
segments images into 150 ADE20K classes. Load it with
`model = GPTQModel.load("openmmlab/upernet-convnext-tiny")`. For a PIL image, run
`output = model(**model.processor(image))` and restore its label map with
`model.processor.post_process_semantic_segmentation(output, [(image.height, image.width)])[0]`.

For GPTQ or plain AWQ, supply one `dict(model.processor(image))` per calibration
image. Both methods pack the two MLP projections in each of the 18 backbone
blocks. Convolutions, residual scales, stage norms and both segmentation heads
remain dense. The auxiliary training head is preserved on export.

### MiT-B0

The [MiT-B0 ImageNet classifier](https://huggingface.co/nvidia/mit-b0/tree/80983a413c30d36a39c20203974ae7807835e2b4)
shares the SegFormer B0 encoder. Load the legacy weights with
`model = GPTQModel.load("nvidia/mit-b0", convert_bin=True, placement=PlacementConfig(device="cpu"))`.
For an RGB image, `model(**model.processor(image)).logits` returns one
score per ImageNet class. The processor resizes each image to 512 × 512.
The classifier averages the final spatial features before scoring 1,000 classes.

Calibrate with image processor batches. GPTQ and plain AWQ pack the final
stage's 12 attention and MLP projections. The classifier, first three stages,
patch embeddings, depthwise convolutions and norms stay dense.

### MiT-B0 features

For a standalone encoder, make a local copy of the MiT-B0 checkpoint above
and set `"architectures": ["SegformerModel"]` in its `config.json`.
Keep the image processor config and weights. Load the copy with
`model = GPTQModel.load(path, convert_bin=True, placement=PlacementConfig(device="cpu"))`. The loader
uses the 192 encoder tensors and omits the two ImageNet classifier tensors.
Quantize this copy to export the encoder alone, using the same final-stage
GPTQ or plain AWQ policy as the classifier.

Pass an RGB image through `model.processor(image)` and call
`output = model(**inputs, output_hidden_states=True)` with the resulting
`inputs`. The four maps in `output.hidden_states` have 32, 64, 160 and 256
channels. At the default 512 × 512 resolution, `output.last_hidden_state`
is the final map with shape `[batch, 256, 16, 16]`.

| Architecture | Previous result | Current result |
| --- | --- | --- |
| `SegformerModel` | Rejected | Spatial encoder features |
| `SegformerForImageClassification` | Class logits | Unchanged |
| Missing or `SegformerForSemanticSegmentation` | Segmentation logits | Unchanged |
| Other or mixed names | Rejected | Rejected |

```mermaid
flowchart LR
    A["segformer_definition"] -->|SegformerModel| B["SegformerFeaturesQModel"]
    B --> C["SegformerEncoder"] --> D["Spatial feature maps"]
    A -->|Classifier| E["SegformerClassificationQModel"]
    A -->|Segmentation or unspecified| F["SegformerQModel"]
    A -->|Other or mixed| G["ValueError"]
```

### SegFormer B0

The native [ADE20K checkpoint](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512/tree/489d5cd81a0b59fab9b7ea758d3548ebe99677da)
predicts 150 semantic classes. The processor resizes RGB images to 512 × 512
and interpolates logits to the requested height and width before selecting
the class at each pixel.

```python
import torch
from PIL import Image
from gptqmodel import PlacementConfig, DtypeConfig, GPTQModel

segmenter = GPTQModel.load(
    "nvidia/segformer-b0-finetuned-ade-512-512", placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32),
)
image = Image.open("photo.jpg").convert("RGB")
with torch.inference_mode():
    result = segmenter(**segmenter.processor(image))
mask, = segmenter.processor.post_process_semantic_segmentation(
    result, target_sizes=[(image.height, image.width)],
)
```

Use image processor batches for calibration. GPTQ and plain AWQ pack the
12 attention and MLP projections in the final stage. The first three stages,
patch embeddings, depthwise convolutions, norms and segmentation head stay dense.

### LightGlue SuperPoint

[LightGlue SuperPoint](https://huggingface.co/ETH-CVG/lightglue_superpoint/tree/5f5f626efee99f37dbc9eafea879d24d297aeab8)
matches pairs of images with a dense SuperPoint detector and nine adaptive
matching layers. Load with `model = GPTQModel.load("ETH-CVG/lightglue_superpoint", placement=PlacementConfig(device="cpu"))`.
For two PIL images call `output = model.model(**model.processor([left, right]))`.
Filter padded points with `output.mask` and unmatched points with
`output.matches >= 0`. Match indices refer to the original point order
even when intermediate layers prune candidates.

Use one image pair with visible corners per calibration row. Plain AWQ and
GPTQ at 4 bits and group size 32 pack the self-attention, cross-attention
and MLP projections in all nine layers. Calibration replays the captured
features through the full stack. Inference uses confidence-based stopping
and point pruning. The position projector, confidence heads and assignment
heads stay dense. No AWQ scales are folded across views.

### SuperGlue Outdoor

[SuperGlue Outdoor](https://huggingface.co/magic-leap-community/superglue_outdoor/tree/f4041f88aa6789c46558efaafc98316c6b58a382)
matches keypoints across pairs of images. Load with
`model = GPTQModel.load("magic-leap-community/superglue_outdoor", placement=PlacementConfig(device="cpu"))`.
Pass a pair of PIL images to `inputs = model.processor([left, right])` and call
`output = model.model(**inputs)`. Coordinates are normalized by width and height.
Use `output.mask` to exclude padding and `output.matches >= 0` to select mutual
matches. The standard SuperPoint detector processes grayscale views at 480 × 640.
Detector precision can change the number of points.

For 4-bit GPTQ or plain AWQ use group size 32 and one pair per calibration
row with visible corners in both views. All 18 graph layers pack query, key,
value, output and both MLP projections. Cross-view attention swaps the source
of keys and values. No AWQ scales are folded. The detector, coordinate encoder,
batch norms, final projection and optimal transport remain dense.

### GLPN KITTI

[GLPN KITTI](https://huggingface.co/vinvino02/glpn-kitti/tree/e9e84852cb27aa6347db0f98bf86e296505ac014)
publishes legacy PyTorch ZIP weights. Use
`model = GPTQModel.load("vinvino02/glpn-kitti", placement=PlacementConfig(device="cpu"), convert_bin=True)`
to convert them once with DataShoal. Subsequent loads reuse the safetensors.

The processor rounds each RGB image dimension down to a multiple of 32.
Use `output = model(**model.processor(image))` and
`model.processor.post_process_depth_estimation(output, [(image.height, image.width)])[0]["predicted_depth"]`
to restore a depth map to the original image size.

For image features, copy the converted checkpoint, processor and configuration
to a local directory. Set `"architectures": ["GLPNModel"]` in its `config.json`
and load that directory. The encoder omits the decoder and depth head.
Use `output = model(**model.processor(image), output_hidden_states=True)` for
four BCHW maps. For a 128 × 192 input, `output.last_hidden_state` has shape
`(1, 512, 4, 6)`.

| Local `architectures` | Previous loader | Current loader |
| --- | --- | --- |
| `["GLPNModel"]` | Depth estimation | Image features |
| Missing or `["GLPNForDepthEstimation"]` | Depth estimation | Depth estimation |
| Other nonempty declarations | Depth estimation | Error |

```mermaid
flowchart LR
    A["GPTQModel.load"] --> B{"glpn_definition"}
    B -->|GLPNModel| C["GLPNFeaturesQModel"] --> D["GLPNModel"]
    B -->|Depth or default| E["GLPNQModel"] --> F["GLPNForDepthEstimation"]
    B -->|Ambiguous or unsupported| G["ValueError"]
    style G stroke:#d33,stroke-width:2px
```

For either architecture, pass processor outputs as calibration batches.
GPTQ and plain AWQ pack the 18 attention and MLP projections in the final encoder stage. Earlier stages,
depthwise convolutions, normalization, feature fusion and the depth head stay dense.

### ViTPose backbone

Load a standalone `VitPoseBackbone` directory with `GPTQModel.load(path)`.
To extract one from [ViTPose++ Small](#vitpose-small), save its
`backbone_config` as `config.json`, copy `preprocessor_config.json` and
save the `backbone.*` weights in `model.safetensors` with that prefix removed.

For each 256 × 192 RGB person crop, the last encoder stage returns 192
normalized patch tokens. Read `model(pixel_values=crops, dataset_index=ids).feature_maps[0]`.
Use one integer ID per crop for ViTPose++ Small. Omit `dataset_index` for
[Base Simple](#vitpose-base-simple). The output shape is
`[persons, 192, hidden_size]` with width 384 for Small and 768 for Base.
The backbone omits the heatmap decoder.

Use the same person boxes and calibration inputs as the pose estimator.
GPTQ and plain AWQ pack the 72 shared encoder projections. The patch
convolution and all dataset experts stay dense.

### ViTPose Base Simple

[ViTPose Base Simple](https://huggingface.co/usyd-community/vitpose-base-simple/tree/a93ac0c67e0b7e2c55287d21d4c460c8f3c54d45)
predicts 17 joint heatmaps for each person. Supply your own person boxes.
Load with `model = GPTQModel.load("usyd-community/vitpose-base-simple")`.
For one RGB image use `inputs = model.processor(image, boxes=[[[x, y, width, height]]])`
with COCO pixel coordinates. Move the returned `pixel_values` to the model
device and dtype. Read `model(**inputs).heatmaps` in box order, with shape
`[persons, 17, 64, 48]`. Decode the heatmaps in your application.

For GPTQ or plain AWQ, provide calibration rows with one prepared crop
`[1, 3, 256, 192]` per row. The 72 encoder projections are eligible for packing.
The padded patch convolution and the simple heatmap decoder remain dense.
This checkpoint uses a single expert without flip augmentation.

### ViTPose++ Small

[ViTPose++ Small](https://huggingface.co/usyd-community/vitpose-plus-small/tree/0c30b6534bb621af0162b481176742577264e36e)
uses the same person boxes and crop processor as ViTPose Base Simple.
Load with `model = GPTQModel.load("usyd-community/vitpose-plus-small")`.
Supply one integer `dataset_index` per crop in both inference and calibration.
For COCO, use `dataset_index = torch.zeros(len(pixel_values), dtype=torch.long, device=pixel_values.device)`.
Read `model(pixel_values=pixel_values, dataset_index=dataset_index).heatmaps`
in box order with shape `[persons, 17, 64, 48]`.

Each encoder layer routes crops to one of six dataset experts (IDs 0 through 5).
GPTQ and plain AWQ can pack the 72 shared attention and MLP projections.
The dataset experts stay dense so calibration can cover a subset of IDs.
The patch convolution and transposed convolution heatmap decoder also stay dense.

| Operation | Base Simple | ViTPose++ Small |
| --- | --- | --- |
| Backbone | One shared MLP | Shared MLP plus a dataset-specific projection |
| Crop routing | No ID required | One integer ID per crop |
| Decoder | Bilinear interpolation | Two transposed convolutions |

```mermaid
flowchart TD
    A[VitPoseForPoseEstimation] --> B{Six experts?}
    B -->|No| C[Base Simple]
    B -->|Yes| D{Valid dataset_index?}
    D -->|No| E[ValueError]
    D -->|Yes| F[PoseExpertLayer]
    F --> G["mlp.down"]
    F --> H["mlp.experts selected by dataset_index"]
    G --> J[Concatenate and add residual]
    H --> J
    J --> K[PoseClassicHead after the last layer]
    C --> L[Heatmaps]
    K --> L
```

### SAM HQ ViT-B

[HQ Segment Anything](https://huggingface.co/syscv-community/sam-hq-vit-base/tree/f906a2e3f60fda2f12eb717cef18614f66c43124)
uses the [SAM ViT-B](#sam-vit-b) image and prompt coordinates. Load
`syscv-community/sam-hq-vit-base` and prepare calibration images with its
image processor. GPTQ and plain AWQ quantize 48 encoder projections.
The prompt encoder, neck and HQ decoder stay dense.

For repeated prompts, cache both outputs of
`image_embeddings, intermediate_embeddings = model.model.get_image_embeddings(pixel_values)`.
Pass both by name to `model.model` with the new prompts. The decoder uses
the first global block and the final image features to refine masks.
It ranks three proposals by descending IoU. Set `multimask_output=False`
for one proposal or `hq_token_only=True` for the shared refinement mask.
The latter preserves the IoU scores of the original proposals.

Check mask overlap on held-out prompts before packing every block. To keep
the early feature grid dense, start with FP16 compute, group size 16 and
`dynamic={r"-:^encoder[.]layers[.][0-9][.]": {}}`. This packs eight
projections across the final two blocks.

### SAM vision encoder

For standalone [SAM ViT-B](#sam-vit-b) features, use a local checkpoint
with the nested `vision_config` as its top-level config, `model_type`
set to `sam_vision_model` and `architectures` set to `["SamVisionModel"]`.
Keep the `vision_encoder.*` tensors and `preprocessor_config.json`.
Pass the processor's padded 1024 × 1024 RGB batch as `pixel_values`.
The `last_hidden_state` output has shape [batch, 256, 64, 64].

GPTQ and plain AWQ pack 48 projections across 12 image blocks. The
patch embedding, relative positions, norms and convolutional neck stay dense.
Use the full SAM checkpoint for prompt-conditioned masks.

### SAM HQ vision encoder

For the [SAM HQ ViT-B](#sam-hq-vit-b) image tower, save its `vision_config`
as `config.json` with `model_type="sam_hq_vision_model"` and
`architectures=["SamHQVisionModel"]`. Keep the `vision_encoder.*` tensors
in `model.safetensors` and copy `preprocessor_config.json` alongside it.

Pass `pixel_values` alone. The output includes the 256-channel neck map in
`last_hidden_state` and four channels-last grids in `intermediate_embeddings`,
one per global attention block in execution order. The HQ mask decoder uses
the first grid for refinement. GPTQ and plain AWQ pack 48 projections across
the twelve blocks and keep the neck dense.

### SAM ViT-B

[Segment Anything](https://huggingface.co/facebook/sam-vit-base) accepts
`pixel_values` from the image processor. Resize prompt coordinates to the
1024-pixel longest edge and use the top-left origin of the padded image.
Pass `input_points` shaped [batch, prompts, clicks, 2] with matching
`input_labels` (1 for foreground, 0 for background), or `input_boxes`
shaped [batch, prompts, 4] with x and y corner pairs. Use
`model.model.get_image_embeddings(pixel_values)` once and pass
`image_embeddings` instead of pixels for repeated prompts.

The decoder returns three 256 × 256 mask logits and IoU scores per prompt,
or one when `multimask_output=False`. Upsample to the padded size, crop
padding and resize to the source image before thresholding at zero.
For calibration, supply image batches. GPTQ and plain AWQ pack the fused
QKV, output and two MLP projections in each of 12 vision blocks.
The neck, prompt encoder and two-way mask decoder stay dense.
For a more conservative starting point, use FP16 compute and group size 16
with `dynamic={r"-:^encoder[.]layers[.][0-9][.]": {}}` on the quantization
config. This packs only layers 10 and 11. Check binary mask overlap on
your own prompts before packing all blocks. A small shift in logits can
change many pixels near the threshold.

### SAM 2.1 Hiera Tiny

Use [SAM 2.1 Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny) for
still-image masks. The release uses the `sam2_video` key. This port loads
the image weights only and omits tracking and memory. Resize the RGB image
to 1024 × 1024 with the processor. Scale each point or box along the two
axes independently to that square, using the SAM prompt shapes above.
Reuse the three feature maps from `model.model.get_image_embeddings(pixel_values)`
as `image_embeddings` for repeated prompts. Resize the 256 × 256 logits to
the original size before thresholding at zero.

Calibrate with batches of `pixel_values`. GPTQ and plain AWQ pack eight
projections across the final two Hiera blocks. The first ten blocks,
transition shortcut, pyramid neck, prompt encoder and mask decoder stay dense.

### SAM 2.1 vision

For a standalone Hiera Tiny encoder, use the `vision_config` object from
[SAM 2.1 Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny) as
`config.json` with `architectures` set to `["Sam2VisionModel"]`. Copy the
image processor configuration and save the `vision_encoder.` weights as
`model.safetensors`, removing that prefix. The model type is
`sam2_vision_model`.

Pass RGB `pixel_values` with height and width divisible by 32. The encoder
returns channel-last `last_hidden_state` at stride 32, plus channel-first
`fpn_hidden_states` and `fpn_position_encoding` at strides 4, 8 and 16.
These features precede prompt conditioning and memory addition.
GPTQ and plain AWQ quantize the eight attention and MLP projections in the
last two blocks. The transition shortcut and pyramid convolutions stay dense.

### SegGPT ViT Large

[BAAI SegGPT ViT Large](https://huggingface.co/BAAI/seggpt-vit-large/tree/77b179b5a1b50a48bd04ef3138804cfacc2ced73)
predicts an RGB mask for a query image given one example image and its
mask. Load it with `model = GPTQModel.load("BAAI/seggpt-vit-large", placement=PlacementConfig(device="cpu"))`.
For PIL RGB images and a black and white prompt mask (0 and 255), call
`inputs = model.processor(query, prompt_images=example, prompt_masks=mask)`.
The processor resizes all three inputs to 448 × 448. Pass the inputs to
`model.model(**inputs)` in the model's dtype. The lower 448 rows of
`pred_masks` contain the normalized query mask. The default embedding type
is instance. Semantic prompts use `embedding_type="semantic"` on the model.
To combine prompts for one query, pass `model.processor([query, query],
    prompt_images=[first, second], prompt_masks=[mask1, mask2])` and call
`model.model(**inputs, feature_ensemble=True)`. Repeat the query once per
prompt. Each encoder layer averages the query attention across the batch
while retaining separate prompt features. Custom patch masks and training
are unsupported.

For standalone encoder features, load a `SegGptModel` checkpoint with the same
three prompt inputs. The output includes a raw `last_hidden_state` grid of
shape `[batch, 56, 28, 1024]` and four normalized `intermediate_hidden_states`
grids. Pass `output_hidden_states=True` for the embeddings and every layer
output. Before the third block merges image and mask streams, the leading
dimension is twice the batch size. The encoder has no mask decoder.

Use one such tensor dictionary per calibration example. GPTQ and plain
AWQ quantize the fused QKV, attention output and two MLP projections in
each of 24 encoder layers. The two streams merge after layer three.
Relative position tables, embeddings, norms and the mask decoder stay
dense. The port performs no AWQ scale folding.

### ViTMatte Small

[ViTMatte Small Composition-1k](https://huggingface.co/hustvl/vitmatte-small-composition-1k/tree/6a58ad7646403c1df626fbd746900aec7361ea1d)
estimates foreground opacity from an RGB image and a matching single-channel trimap.
Load with `model = GPTQModel.load("hustvl/vitmatte-small-composition-1k")`.
Pass PIL images to `model.processor(image, trimaps=trimap)`, using 0 for background,
128 for unknown and 255 for foreground. The processor adds bottom and right padding
to multiples of 32. Crop `model(**inputs).alphas[..., :image.height, :image.width]`
to recover the original dimensions after moving inputs to the model device and dtype.

For calibration, supply one `pixel_values` tensor per row, shaped `[1, 4, H, W]`.
Use representative trimaps and a consistent padded size. GPTQ and plain AWQ pack
the fused QKV, output and two MLP projections in all 12 ViTDet blocks.
The spatial residual convolutions and matte decoder stay dense. Evaluate edge
quality after packing, particularly around fine foreground detail.

### ZoeDepth NYU

[Intel ZoeDepth NYU](https://huggingface.co/Intel/zoedepth-nyu/tree/52ae69caf7896c927909b3ceab4249c235e16dc1)
estimates indoor metric depth from RGB images. Load the single-domain
softplus checkpoint with `model = GPTQModel.load("Intel/zoedepth-nyu")`.
For a PIL image, use `output = model(**model.processor(image))` and
`model.processor.post_process_depth_estimation(output, source_sizes=[(image.height, image.width)])[0]["predicted_depth"]`
to remove reflection padding and recover the source resolution.

For GPTQ or plain AWQ, supply one `dict(model.processor(image))` per
calibration image with batch size one. Each of the 24 BEiT blocks packs
four attention and two MLP projections. The relative position biases, scales,
feature pyramid, relative-depth head and metric bin refinement stay dense.
The multi-domain routing variant is unsupported.

### DPT encoder

For class and patch tokens, set `"architectures": ["DPTModel"]` in a local copy of the
[DPT Large ADE20K](https://huggingface.co/Intel/dpt-large-ade) config. Keep the corresponding
processor and safetensors weights. Both the original `dpt.` keys and bare encoder keys load.
Call `model = GPTQModel.load(local_path)` and read `model(pixel_values=pixels).last_hidden_state`.
Each image yields one class token followed by one token per 16 × 16 patch. This encoder omits
the pooler and task heads. GPTQ and AWQ target six projections in each of the 24 blocks.

### DPT Large

[Intel DPT Large](https://huggingface.co/Intel/dpt-large/tree/bc15f29aa3a80d532f2ed650b5e16ac48d8958f9)
predicts relative depth from an RGB image. This port supports the nonhybrid ViT
backbone with projected class-token readout. Hybrid convolutional backbones
are outside this port's scope.

Load with `model = GPTQModel.load("Intel/dpt-large")` and run
`output = model(**model.processor(images=image))`. The raw map is
`output.predicted_depth`. To restore the image dimensions, call
`model.processor.post_process_depth_estimation(output, target_sizes=[(image.height, image.width)])`
and read `predicted_depth` from the first result.

GPTQ and plain AWQ quantize six attention and MLP projections in each of
24 encoder blocks. Patch embeddings, readouts, reassembly, fusion and the
depth head stay dense. The first fusion block has no skip input, so the
native model omits its unused skip branch, matching the published weights.

### DPT Large ADE20K

[Intel DPT Large ADE20K](https://huggingface.co/Intel/dpt-large-ade/tree/5ca59e2439c8340340eafccba2377816903f444a)
labels pixels with one of 150 classes. Use
`model = GPTQModel.load("Intel/dpt-large-ade", convert_bin=True)` to convert
the legacy weights once with DataShoal. For an RGB PIL image, run
`output = model(**model.processor(image))`. To recover the original dimensions,
use `model.processor.post_process_semantic_segmentation(output, [(image.height, image.width)])[0]`.
This resizes the class scores before selecting each pixel's label.

| DPT checkpoint | Previous behavior | Current behavior |
| --- | --- | --- |
| Depth estimation | Depth map | Same depth map |
| Semantic segmentation | Rejected | Batch-normalized fusion and pixel classifier |
| Hybrid backbone | Rejected | Rejected |

```mermaid
flowchart LR
    A[DPTConfig] -->|Projected ViT| B[DPTBackbone]
    A -->|Hybrid| C[Reject]
    B --> D[DPTNeck]
    D -->|Depth| E[RelativeDepthHead]
    D -->|Segmentation| F[DPTMaskHead]
    F --> G[Upsample class scores]
```

The released processor uses 480 × 480 inputs. Calibrate with rows from
`model.processor(image)`. GPTQ and plain AWQ pack 144 projections across 24
encoder blocks. Fusion, readouts, segmentation and auxiliary heads stay dense.
The auxiliary head is retained for export and skipped during inference.

### Depth Anything V2 Small

[Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/tree/5426e4f0f36572d16453bbda7a8389317b1bef99)
estimates relative depth from a single RGB image. GPTQ and plain AWQ pack the
DINOv2 attention and MLP projections. The patch embedding, normalization,
residual gains, spatial fusion and depth head retain their dense weights.
Plain AWQ uses no cross-layer scale folds. The released checkpoint was verified
with group-size-128 4-bit packing and BF16 CPU inference on the Torch backends.
Calibrate with rows from `model.processor(image)` as tensor-keyword inputs.

```python
from PIL import Image
import torch
from gptqmodel import PlacementConfig, GPTQModel

model = GPTQModel.load("depth-anything/Depth-Anything-V2-Small-hf", placement=PlacementConfig(device="cpu"))
image = Image.open("scene.jpg").convert("RGB")
with torch.inference_mode():
    outputs = model(**model.processor(image))
    depth = model.processor.post_process_depth_estimation(
        outputs, target_sizes=[(image.height, image.width)],
    )[0]["predicted_depth"]
```

The depth values express relative distance within the image. The V2 Small
release has the DINOv2 GELU backbone and a relative-depth head.

### OWL-ViT text encoder

To encode queries independently of images, copy the [Base Patch32](#owl-vit-base-patch32)
safetensors into a new directory and save its `text_config` as `config.json`.
Set `model_type` to `owlvit_text_model` and `architectures` to `["OwlViTTextModel"]`.
The loader accepts both `text_model.*` and `owlvit.text_model.*` weights.

Pass `input_ids` and `attention_mask` to the loaded model and use the same
keys for GPTQ or plain AWQ calibration. The released context holds 16 tokens
including special tokens. For raw queries, copy the detector tokenizer files
and call `gptqmodel.utils.loading.load_tokenizer(path, model_config=model.model.config, return_tokenicer=True)`.
Tokenicer pads queries with ID zero. The encoder returns token states and the
pooled state at the highest token ID. All 72 attention and MLP projections
are eligible for quantization.

### OWL-ViT vision encoder

Load an `OwlViTVisionModel` directory with `GPTQModel.load(path)`. To use the
[Base Patch32 detector](#owl-vit-base-patch32) as a vision encoder, copy
`preprocessor_config.json` and the safetensors weights into a new directory.
Use the detector's `vision_config` as the entire new `config.json`, setting
`model_type` to `owlvit_vision_model` and `architectures` to `["OwlViTVisionModel"]`.
Both `vision_model.*` and `owlvit.vision_model.*` weights are supported.

Pass `model.processor(images=image)` as keyword arguments to the model.
At 768 × 768, Base Patch32 returns 577 class and patch states in
`last_hidden_state` and the normalized class state in `pooler_output`.
Use image-only calibration rows for GPTQ or plain AWQ. Each of the 12
encoder blocks packs six projections. No tokenizer is needed.

### OWL-ViT Base Patch32

For paired image and text retrieval, load a directory whose config declares
`architectures: ["OwlViTModel"]` with the encoder weights, tokenizer and image
processor. `model = GPTQModel.load(path)` selects the two encoders without
detection heads. Call `model(input_ids=ids, attention_mask=mask, pixel_values=pixels)`
for normalized embeddings and pairwise logits. Use equal batch sizes with aligned
pairs for `return_loss=True`. GPTQ and plain AWQ calibrate on pixels and pack
Q, K, V, attention output and both MLP linears per vision block. The text tower,
feature projections and learned logit scale remain dense.

Load [google/owlvit-base-patch32](https://huggingface.co/google/owlvit-base-patch32/tree/cbc355fb364588351c5d51c7f74465e8e7ec6f72)
for text-guided object detection. With a PIL image, call
`detector = GPTQModel.load("google/owlvit-base-patch32", placement=PlacementConfig(device="cpu"))` and
`inputs = detector.processor(images=image, text=["a photo of a dog", "a photo of a cat"])`.
Tokenicer prepares the CLIP queries. Run `outputs = detector(**inputs)`, then use
`detector.processor.post_process_grounded_object_detection(outputs, threshold=0.1, target_sizes=[(image.height, image.width)])`
to get scores, zero-based query indices and corner coordinates in pixels.
For multiple images, supply a common list of queries or equal-length lists per image.

Calibrate with image-only rows from `detector.processor(images=image)`. GPTQ and
plain AWQ quantize 72 vision encoder projections. The text tower, embeddings,
normalization, CLIP output projections and detection heads stay dense.
AWQ scale folding is outside this profile.

For image-guided detection, supply one cropped exemplar per target image with
`pair = detector.processor(images=image, query_images=exemplar)` and run
`result = detector.model.image_guided_detection(**pair)`. Match
`result.logits.sigmoid()` to `result.target_pred_boxes` in patch order.
Boxes contain normalized center coordinates, width and height.

### OWLv2 text encoder

For [OWLv2 Base Patch16 Ensemble](#owlv2-base-patch16-ensemble), follow the
[OWL-ViT text workflow](#owl-vit-text-encoder) with the OWLv2 detector weights
and tokenizer files. Set `model_type` to `owlv2_text_model` and `architectures`
to `["Owlv2TextModel"]` in the extracted text configuration. The loader accepts
`owlv2.text_model.*` and `text_model.*` keys. Tokenicer handles raw queries.
Pretokenized calibration and inference require only `input_ids` and
`attention_mask`. GPTQ and plain AWQ can pack all 72 text projections.
Use `pooler_output` for the unprojected query vector and `last_hidden_state`
for each token's features.

### OWLv2 vision encoder

For standalone features from [OWLv2 Base Patch16 Ensemble](#owlv2-base-patch16-ensemble),
follow the [OWL-ViT vision workflow](#owl-vit-vision-encoder) using OWLv2 weights
and preprocessing. Set `model_type` to `owlv2_vision_model` and `architectures`
to `["Owlv2VisionModel"]` in the extracted vision configuration.
Both standalone `vision_model.*` and detector `owlv2.vision_model.*` keys work.
The image processor pads to a square before resizing to 960 pixels. Each image
returns 3,601 token states and a pooled class vector. GPTQ and plain AWQ pack
72 visual projections with image-only calibration.

### OWLv2 Base Patch16 Ensemble

For image–text similarity, load a standalone `Owlv2Model` checkpoint with
`model_type="owlv2"`, `architectures=["Owlv2Model"]`, both towers, both
projections, the learned logit scale and the OWLv2 processor and tokenizer
files. Pass `input_ids`, `attention_mask` and `pixel_values` to obtain
normalized embeddings and similarity logits. The image and query batches
can differ in size. Calibrate GPTQ or AWQ with pixel batches. Only the
vision encoder attention and MLP projections are packed. AWQ uses no folds.

Load [google/owlv2-base-patch16-ensemble](https://huggingface.co/google/owlv2-base-patch16-ensemble/tree/cfd3195ba4ea9592eec887ded089f4c08eff231d)
with `GPTQModel.load("google/owlv2-base-patch16-ensemble", placement=PlacementConfig(device="cpu"))`.
Use the [OWL-ViT text query workflow](#owl-vit-base-patch32). Tokenicer handles
CLIP prompts. The image processor pads the bottom or right edge to a square
and resizes to 960 × 960. Provide the original height and width when decoding
boxes. The decoder uses the longer edge to scale both axes. Each of the 3,600
patches also receives a query-independent score in `outputs.objectness_logits`.

Use image-only calibration rows. GPTQ and plain AWQ quantize the 72 linear
projections in the vision encoder. The text encoder, embeddings, normalization,
CLIP output projections, box head, class head and objectness head remain dense.
For image-guided detection, pass one exemplar crop per target image, as in
[OWL-ViT](#owl-vit-base-patch32). OWLv2 selects the query patch with the
highest objectness score. Both models support
`detector.processor.post_process_image_guided_detection(result, threshold=0.5, target_sizes=[(image.height, image.width)])`.
The threshold applies to sigmoid probabilities. Non-maximum suppression
removes overlapping boxes at an IoU threshold of 0.3 by default. Returned
scores are scaled for display relative to the image peak. Use the original
logits for comparisons across images.

### YOLOS Tiny

Load `hustvl/yolos-tiny` for COCO object detection. The native processor resizes and
pads images. Pass the original heights and widths to recover pixel coordinates.

```python
from gptqmodel import PlacementConfig, GPTQModel

detector = GPTQModel.load("hustvl/yolos-tiny", placement=PlacementConfig(device="cpu"))
batch = detector.processor(images=image, return_tensors="pt")
detections = detector.processor.post_process_object_detection(
    detector(**batch), threshold=0.5, target_sizes=[image.size[::-1]],
)
```

Supply an RGB PIL image for `image` and pass processor output batches as calibration
rows. GPTQ and plain AWQ pack the 72 attention and feed-forward projections in
the 12 encoder layers. Patch projection, detection tokens and prediction heads
stay dense. This port covers the biased Tiny architecture with input positions
only. [Released checkpoint](https://huggingface.co/hustvl/yolos-tiny/tree/95a90f3c189fbfca3bcfc6d7315b9e84d95dc2de)

For image features, set `"architectures": ["YolosModel"]` in the local copy of
the Tiny detector’s `config.json` and load that directory. The encoder omits
the prediction heads and has no pooler. Its `last_hidden_state` contains the
class token, one token per 16 × 16 patch of the padded image, then 100 detection
tokens. For example, a 240 × 320 batch produces 401 tokens of width 192 per
image. Both quantizers pack the same 72 projections as in the detector.

In a two-photo smoke test with 13 separate calibration images, symmetric 4-bit
GPTQ at group sizes 16 and 64 and asymmetric 4-bit AWQ at group size 64
retained both cat and dog detections at a 0.45 threshold. AWQ produced an
extra overlapping dog box. With six calibration images and symmetric group
size 32, both methods lost the dog detections. Check scores and box overlap
on your own validation images.

### DEIMv2 Nano

The [DEIMv2 Nano COCO checkpoint](https://huggingface.co/harshaljanjani/DEIMv2_HGNetv2_N_COCO_Transformers/tree/b23bfb92684c98e1adf60939fdef28e409991f68)
uses HGNetV2 and adds feature maps across scales. Use the [D-FINE detection
example](#d-fine-nano) below with
`harshaljanjani/DEIMv2_HGNetv2_N_COCO_Transformers` as the model ID.
The processor resizes to 640 × 640 and returns one image batch to use as a
calibration row. Set `batch_size=1`. GPTQ and plain AWQ pack the six
self-attention and MLP projections of the hybrid encoder. The backbone,
feature pyramid, gated refinement decoder and detection heads remain dense.
This port covers Nano inference. Lite encoders and DINOv3 backbones require
different layouts.

For standalone features, set `architectures` to `["Deimv2Model"]` in a local
copy of the Nano config. Load the detector weights or the `model.` tensors
with that prefix removed. The same six encoder projections are quantized.
Use `encoder_last_hidden_state` for the two spatial maps and
`intermediate_hidden_states` for the stack of decoder queries. The standalone
decoder keeps the initial proposals fixed and omits the class and box heads.
Quantization can reorder the top proposals, so compare spatial features
separately from query positions.

### D-FINE Nano

Load the published D-FINE Nano COCO safetensors for object detection. The
processor resizes RGB images to 640 × 640 by default. The detector returns
class logits and normalized center-format boxes. Post-processing applies
sigmoid confidence scores and converts the boxes to corner coordinates.
[Pinned checkpoint](https://huggingface.co/ustc-community/dfine-nano-coco/tree/066438d3d8f0da137a37b38fdf3368fd4afceced)

```python
from PIL import Image
import torch
from gptqmodel import PlacementConfig, GPTQModel

model = GPTQModel.load("ustc-community/dfine-nano-coco", placement=PlacementConfig(device="cpu"))
with Image.open("scene.jpg") as image, torch.inference_mode():
    outputs = model(**model.processor(images=image))
    detections = model.processor.post_process_object_detection(
        outputs, target_sizes=[(image.height, image.width)],
    )[0]
```

For query features, load a standalone `DFineModel` Nano checkpoint.
For a 640 × 640 image, `last_hidden_state` holds 300 query vectors of width
128. The three decoder layers use fixed encoder proposals. Their states
are stacked along the first dimension of `intermediate_hidden_states`.
Use `enc_topk_bboxes` for normalized proposals. The standalone checkpoint
omits the decoder classification and box refinement heads.

GPTQ and plain AWQ pack the six self-attention and feed-forward projections
in the hybrid encoder. The HGNetV2 backbone, feature pyramid, class heads
and iterative box-refinement decoder stay dense. Pass each processor output
as a calibration row with `batch_size=1`. The port supports inference and
image calibration for the released Nano layout.

### Table Transformer

For table detection on document pages, use the [object detection example](#rt-detrv2-r18)
with [`microsoft/table-transformer-detection`](https://huggingface.co/microsoft/table-transformer-detection/tree/2357cbe2b5a5d1c03e54f32764f06058933b65ab).
The processor limits the longer page edge to 800 pixels. Keep the pixel
mask alongside image values when calibrating padded batches. The detector
predicts boxes for upright and rotated tables.

GPTQ and plain AWQ pack 36 encoder projections. The ResNet-18 backbone,
object queries, decoder and two detection heads remain dense. Queries
and keys include spatial positions, so this plan disables joint AWQ folding.

```mermaid
flowchart LR
    A[Document page] --> B[ResNet-18]
    B --> C[Pre-normalized encoder]
    C --> D[15 object queries in the decoder]
    D --> E[Table labels and boxes]
```

### Deformable DETR ResNet-50

Load [SenseTime Deformable DETR](https://huggingface.co/SenseTime/deformable-detr/tree/83ecd26945199939cb82806f988debdb71e6f43e)
with `model = GPTQModel.load("SenseTime/deformable-detr", placement=PlacementConfig(device="cpu"))`.
Use the [RT-DETRv2 example](#rt-detrv2-r18) with both `pixel_values` and
`pixel_mask` from the processor. The mask determines the valid region at
each resolution. This port covers the four-level single-stage release
without iterative box refinement.

For standalone features, set `architectures` to
`["DeformableDetrModel"]` in a local copy of the configuration. Keep
the image processor and either the complete detector checkpoint or
the weights under `model.` with that prefix removed. The feature model
returns encoder memory, decoder query states, intermediate decoder
states and initial and intermediate reference points. Its reference
points are normalized centers, so use the detector for bounding boxes.

GPTQ and plain AWQ pack 24 encoder projections across six layers. The
value, output and two feed-forward projections are independent targets.
The learned sampling offsets and weights stay dense, as do the backbone,
decoder and detection heads.

```mermaid
flowchart LR
    Image --> ResNet --> Pyramid[Four feature resolutions]
    Mask --> Centers[Valid pixel centers] --> Encoder
    Pyramid --> Encoder[Deformable encoder]
    Encoder --> Decoder[Object query decoder]
    Decoder --> Detections[Class scores and boxes]
```

### Conditional DETR ResNet-50

Load [Microsoft Conditional DETR](https://huggingface.co/microsoft/conditional-detr-resnet-50/tree/8f8795fb7c319c7862d4f4cd699e76bb09cf2593)
with `model = GPTQModel.load("microsoft/conditional-detr-resnet-50", placement=PlacementConfig(device="cpu"))`.
Follow the [RT-DETRv2 example](#rt-detrv2-r18) and keep the processor's
`pixel_mask` alongside `pixel_values` during calibration and inference.
The processor ranks 100 query-class pairs by sigmoid score before applying
the confidence threshold. Multiple classes can refer to the same box.

GPTQ and plain AWQ pack all 36 encoder projections. The ResNet-50 backbone,
conditional decoder and detection heads stay dense. Query and key inputs
include spatial positions, so the plan leaves AWQ groups independent.

```mermaid
flowchart LR
    Image --> Backbone[ResNet-50] --> Encoder
    Queries --> Centers[Reference points] --> Decoder
    Encoder --> Decoder[Content and spatial cross-attention]
    Decoder --> Scores[Independent class scores]
    Decoder --> Boxes[Boxes relative to reference points]
```

#### Conditional DETR features

To extract features, set `"architectures": ["ConditionalDetrModel"]` in a
local copy of the release config and load the directory with `GPTQModel.load`.
Both root-level and `model.`-prefixed weights work. The same 36 encoder
projections can be packed. Use `last_hidden_state` for decoder queries,
`encoder_last_hidden_state` for spatial memory and `reference_points`
for normalized query centers shaped `[queries, batch, 2]`. This route omits
the detection heads, so skip object detection postprocessing.

### RF-DETR features

To extract spatial features and decoder queries, copy the original
[RF-DETR Nano](#rf-detr-nano) release locally and set `architectures` to
`["RfDetrModel"]` in `config.json`. Keep the original weight names, fused
decoder projections and processor. You can omit the final `class_embed.*`
and `bbox_embed.*` tensors. Keep all encoder proposal heads.

For each unpadded 384 × 384 image, `backbone_features` contains a 256 × 24 × 24
projected map. `last_hidden_state` holds the 300 normalized decoder queries.
The model also returns both decoder layers, the selected proposal features
and coordinates, and the initial and intermediate reference points. GPTQ and
plain AWQ pack the same 72 backbone projections as detection. Quantization
can reorder proposals, so query indices can change across precision levels.

### RF-DETR Seg Nano

Load [Roboflow RF-DETR Seg Nano](https://huggingface.co/Roboflow/rf-detr-seg-nano/tree/472badbc863609789ce1f69311244c670bdfd2b9)
with the [RF-DETR Nano](#rf-detr-nano) workflow. The processor rescales RGB values
before resizing to 312 × 312. The checkpoint architecture selects the instance
mask head. GPTQ and plain AWQ pack the same 72 backbone projections as detection.
The four spatial blocks and query projection stay dense.

For each image, `pred_masks` holds 100 raw 78 × 78 mask logits in query order.
Select queries using `output.logits.sigmoid().amax(-1)`, then bilinearly
resize their masks to the original height and width and threshold at zero.
The box postprocessor sorts detections independently, so keep the query
indices when pairing masks with boxes.

```mermaid
flowchart LR
    A[Backbone features] --> B[Upsample and refine]
    A --> C[Decoder queries]
    C --> D[Class scores and boxes]
    C --> E[Query projection]
    E --> F[Per-query mask logits]
    B --> F
```

### RF-DETR Nano

Load [Roboflow RF-DETR Nano](https://huggingface.co/Roboflow/rf-detr-nano/tree/9f201577d9415f0378084748d27e68586e6b3600)
with the [RT-DETRv2 example](#rt-detrv2-r18). Use the released processor
to resize each RGB image to 384 × 384. Pass original image sizes to
`post_process_object_detection` to recover pixel coordinates. This port
supports single-level detection with unpadded inputs.

GPTQ and plain AWQ pack the 72 query, key, value, output and MLP
projections in the twelve DINOv2 blocks. The projector, proposal banks,
decoder and output heads stay dense. Inference uses the first query group.

```mermaid
flowchart LR
    A[Patch windows] --> B[Local and global DINOv2 blocks]
    B --> C[Four stage outputs]
    C --> D[Single feature map]
    D --> E[Top 300 proposals]
    E --> F[Two decoder layers]
    D --> F
    F --> G[Class scores and boxes]
```

### LW-DETR Tiny

Use the [object detection example](#rt-detrv2-r18) with
[`stevenbucaille/lwdetr_tiny_60e_coco`](https://huggingface.co/stevenbucaille/lwdetr_tiny_60e_coco/tree/a5e6c1b4f0c4ba2a0d7c22e57a4d6abcc9da7d60).
The processor resizes RGB images to 640 × 640. For custom inputs, each
dimension must be a multiple of 64 and the image must contain at least
100 patches of 16 × 16 pixels.

GPTQ and plain AWQ pack the 36 attention and MLP projections in the six
ViT blocks. The patch embedding, layer scales, convolutional projector,
proposal heads and deformable decoder stay dense. The plan disables
joint AWQ folding and supports the single-scale detector.

On two held-out photos, full-backbone 4-bit quantization at group size 32
changed the detected classes. FP16 with group size 16 preserved both class
lists at a 0.5 threshold for GPTQ. For AWQ at those settings, keep the first
four blocks dense with `dynamic={r"-:^model[.]backbone[.]layers[.][0123][.]": {}}`
to reproduce that comparison. We used eight calibration
images. Full COCO accuracy is unmeasured.

```mermaid
flowchart LR
    A[RGB image] --> B[Local and global ViT blocks]
    B --> C[Concatenate three feature maps]
    C --> D[Single-scale projector]
    D --> E[Rank 100 proposals]
    D --> F[Deformable decoder]
    E --> F
    F --> G[Class scores and refined boxes]
```

### DAB-DETR ResNet-50

Use the [object detection example](#rt-detrv2-r18) with
[`IDEA-Research/dab-detr-resnet-50`](https://huggingface.co/IDEA-Research/dab-detr-resnet-50/tree/d8e2856ee1f7a28088f0b8069ceebf2a44cb5042).
The decoder refines 300 learned box anchors. Keep the processor's pixel mask
with the image values when calibrating padded batches.

GPTQ and plain AWQ pack 36 encoder projections. The shared spatial scale
network, PReLU slopes, backbone, decoder and output heads remain dense.
Query and key inputs include scaled spatial positions, so the plan
disables joint AWQ folding.

```mermaid
flowchart LR
    A[ResNet-50 features] --> B[Position-scaled encoder]
    B --> C[Decoder]
    D[Learned box anchors] --> C
    C --> E[Anchor update]
    E --> C
    E --> F[Scored boxes]
```

### DETR ResNet-50

Use the [RT-DETRv2 example](#rt-detrv2-r18) with
[`facebook/detr-resnet-50`](https://huggingface.co/facebook/detr-resnet-50/tree/1d5f47bd3bdd2c4bbfa585418ffe6da5028b4c0b).
The image processor preserves aspect ratio and pads batches. Keep the
`pixel_mask` with each calibration sample so the encoder and decoder can
exclude padded tokens. The processor discards the background class when
scoring detections.

GPTQ and plain AWQ quantize the six linear projections in each of six
encoder layers. The backbone, decoder and output heads stay dense. Query
and key projections receive spatial positions while values receive the
original features, so the plan disables joint AWQ folding.

```mermaid
flowchart LR
    A[RGB images] --> B[ResNet-50 features]
    B --> C[Six encoder layers]
    D[Padding mask] --> C
    D --> E[Object query decoder]
    C --> E
    E --> F[Class scores and normalized boxes]
```

### DETR features

For standalone `DetrModel` checkpoints, load the directory with
`GPTQModel.load` and pass `pixel_values` with an optional BHW `pixel_mask`.
The output contains decoder queries in `last_hidden_state` and spatial tokens
in `encoder_last_hidden_state`. To extract the backbone and transformer from
[DETR panoptic](#detr-panoptic), retain only the `detr.model.` tensors,
strip that prefix, and set `architectures` to `["DetrModel"]` in a local
copy of the configuration. Keep the image processor configuration.
[DETR calibration](#detr-resnet-50) packs the 36 encoder projections
with GPTQ or plain AWQ and keeps the decoder dense.

### DETR panoptic

Load [facebook/detr-resnet-50-panoptic](https://huggingface.co/facebook/detr-resnet-50-panoptic/tree/d53b52a799403a8867920f82c869e40732b47037)
with `convert_bin=True` to convert the original PyTorch ZIP once. Follow
[DETR calibration](#detr-resnet-50), including the padding mask. GPTQ and
plain AWQ pack the same 36 encoder projections. The decoder, feature pyramid
and mask head stay dense.

| Architecture in the DETR config | Previous behavior | Current output |
| --- | --- | --- |
| Detection or unspecified | Detector | Class logits and normalized boxes |
| `DetrForSegmentation` | Detector had no mask head | Also returns `pred_masks` |
| Unknown or mixed | Detector fallback | Raises a configuration error |

```mermaid
flowchart LR
    A[DETR config] --> B[detr_definition]
    B -->|Detection| C[DetrForObjectDetection]
    B -->|Segmentation| D[DetrForSegmentation]
    B -->|Other| E[Error]
    D --> F[Decoder queries and encoder memory]
    F --> G[BoxAttn]
    G --> H[MaskHead]
    I[ResNet pyramid] --> H
    H --> J[Query mask logits]
```

Each query has a mask at one quarter of the padded input resolution.
For a single unpadded image, resize the logits to the original image size
using bilinear interpolation and apply sigmoid for mask probabilities.
For padded batches, remove padding before resizing. The caller selects
foreground queries and merges overlapping masks into segment IDs.

### PP-DocLayoutV2

Use the [RT-DETRv2 example](#rt-detrv2-r18) with
[PaddlePaddle/PP-DocLayoutV2_safetensors](https://huggingface.co/PaddlePaddle/PP-DocLayoutV2_safetensors/tree/880e8971b88938518611c54fc0f59ad57849c9d4)
and an RGB page. The processor resizes to 800 × 800 with bicubic interpolation
and returns page regions in predicted reading order. Each result includes
`order_seq`, the rank of each retained region before confidence filtering.
The model detects layout regions without transcribing their contents.

Calibrate with page images. GPTQ and plain AWQ pack six projections in the
intra-scale encoder. The HGNetV2 backbone, feature pyramid, decoder, detection
heads and reading-order network stay dense.

```mermaid
flowchart LR
    A["PPDocLayoutV2ImageProcessor"] --> V{"Valid BCHW page, dimensions divisible by 32?"}
    V -->|No| X["ValueError"]
    V -->|Yes| B["DFineBackbone (HGNetV2)"]
    B --> C["RTDetrV2HybridEncoder"]
    C --> D["RTDetrV2Decoder"]
    D --> E["Class scores and region boxes"]
    E --> F["ReadingOrder"]
    E --> G["Filter and scale detections"]
    F --> G
    G --> H["Page regions in reading order"]
```

### PP-DocLayoutV2 features

Set `architectures` to `["PPDocLayoutV2Model"]` in a local copy of the
[PP-DocLayoutV2](#pp-doclayoutv2) checkpoint. The loader accepts the original
`model.` prefix or bare encoder and decoder weights. Pass the processed page
as `pixel_values` to get three spatial feature maps, the initial proposal
coordinates and the decoder states. Each decoder layer uses the same
proposal boxes. The standalone model omits per-layer classification,
box refinement and reading order. Use `last_hidden_state` for query features.

GPTQ and plain AWQ pack six intra-scale encoder projections. The backbone,
proposal heads and decoder stay dense.

### PP-DocLayoutV3

For all six decoder stages, set `architectures` to `["PPDocLayoutV3Model"]`
in a local copy of the release configuration. Keep the image processor
and either the original weights or standalone weights without the `model.`
prefix. Load with `GPTQModel.load` and pass `pixel_values`. The standalone
output includes three encoder feature maps, query states, reference boxes,
`out_order_logits` of shape `[batch, stages, queries, queries]` and
`out_masks` of shape `[batch, stages, queries, height/4, width/4]`.
Returning all masks uses more memory than returning the last stage alone.

Use the [RT-DETRv2 example](#rt-detrv2-r18) with
[PaddlePaddle/PP-DocLayoutV3_safetensors](https://huggingface.co/PaddlePaddle/PP-DocLayoutV3_safetensors/tree/e4f489dc536556fc1be02b973ba06756e0d4a2ac)
and an RGB document page. The processor resizes pages to 800 × 800.
Call `processor.post_process_object_detection` with the original page sizes
to get boxes, scores, labels and `order_seq` in reading order. The detector
also returns `out_masks` with one grid of logits per query at quarter resolution.
Use `outputs.out_masks > 0` for binary masks. Polygon tracing is outside this port.

Calibrate with document images. GPTQ and plain AWQ pack the six attention
and feed-forward projections in the intra-scale encoder. The backbone,
mask pyramid, decoder, shared detection heads and order head stay dense.

```mermaid
flowchart LR
    A["PPDocLayoutV3ImageProcessor"] --> B{"BCHW page with sides divisible by 32?"}
    B -->|No| X["ValueError"]
    B -->|Yes| C["DFineBackbone"]
    C -->|Coarse stages| D["RTDetrV2HybridEncoder"]
    C -->|Fine stage| E["Mask features"]
    D --> F["MaskPyramid"]
    F --> E
    E --> G["mask_boxes"]
    D -->|Top queries| G
    G --> H["BoxRefinement"]
    H --> I["Boxes, scores and reading order"]
    E --> J["Query masks"]
    H --> J
```

### PP-DocLayoutV4

Use the [RT-DETRv2 example](#rt-detrv2-r18) with
[PaddlePaddle/PP-DocLayoutV4_safetensors](https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_safetensors/tree/129c3f7aa406953441d56d443ac6883733d69f24)
and RGB document pages. Pass one original `(height, width)` pair per page
to `processor.post_process_object_detection` as `target_sizes`. Each result
includes `polygon_points` in pixels, enclosing boxes, scores, labels,
`order_seq` and five `warp_params`. To inspect individual links, read
`successor_order_logits` and `relative_order_logits` from the model output
before thresholding.

For standalone page features set `"architectures": ["PPDocLayoutV4Model"]`
in a local copy of the checkpoint's `config.json`. Load it with
`GPTQModel.load` and pass the same processed pages. Both standalone keys and
the release's `model.` prefix are supported. The first output is
`last_hidden_state`, with one row per query. Use `encoder_last_hidden_state`
for the three spatial maps and `intermediate_reference_points[:, -1]`
for the final ten-coordinate regions. The standalone model also returns
class logits, reading-order scores and page warp parameters.

Calibrate on pages with representative layouts. GPTQ and plain AWQ pack
the intra-scale encoder's six attention and feed-forward projections.
The backbone, decoder, warp and order heads remain dense.

```mermaid
flowchart LR
    A["PPDocLayoutV4ImageProcessor"] --> B["DFineBackbone"]
    B --> C["RTDetrV2HybridEncoder"]
    C --> D["PageWarp"]
    C --> E["PolygonDecoder"]
    E --> F["Quadrilaterals and class scores"]
    E --> G["Successor and relative order"]
    G --> H["OrderFusion"]
    F --> I["Regions in reading order"]
    H --> I
```

### RT-DETR R18

Load [PekingU/rtdetr_r18vd](https://huggingface.co/PekingU/rtdetr_r18vd/tree/ac77a11ff0170a41b771c03264987f8ce2b0d753)
with the [RT-DETRv2 example](#rt-detrv2-r18) below by setting the checkpoint
to `"PekingU/rtdetr_r18vd"`. The original detector divides sampling offsets
by the fixed point count per feature level. GPTQ and plain AWQ pack the same
six encoder projections and keep the decoder and detection heads dense.

### RT-DETRv2 R18

For standalone image features, load an R18 checkpoint with `architectures`
set to `["RTDetrV2Model"]`. Use `last_hidden_state` for query embeddings
and `encoder_last_hidden_state` for the three feature grids. The decoder
uses fixed encoder proposals at every layer. Its `intermediate_logits`
tuple is empty. Use the detector checkpoint below for refined detections.

The native RT-DETRv2 port supports the published
[ResNet-18-vd COCO checkpoint](https://huggingface.co/PekingU/rtdetr_v2_r18vd).
Its image processor resizes the RGB image to 640 × 640 and decodes normalized
boxes back into the original image dimensions.

```python
import torch
from PIL import Image
from gptqmodel import PlacementConfig, DtypeConfig, GPTQModel

detector = GPTQModel.load(
    "PekingU/rtdetr_v2_r18vd", placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32),
)
image = Image.open("photo.jpg").convert("RGB")
batch = detector.processor(image).to(detector.model.device)
with torch.inference_mode():
    outputs = detector(**batch)
detections = detector.processor.post_process_object_detection(
    outputs, threshold=0.5, target_sizes=[(image.height, image.width)],
)
```

GPTQ and plain AWQ pack the six intra-scale encoder projections. The ResNet
backbone, convolutional feature pyramid, iterative box decoder and detection
heads stay dense. Pass image-processor batches as calibration samples.

```mermaid
flowchart LR
    A["RGB image"] --> B["RTDetrV2Backbone"]
    B --> C["RTDetrV2HybridEncoder intra-scale attention and pyramid"]
    C --> D["Rank anchors by encoder class scores"]
    D --> E["RTDetrV2Decoder iterative box refinement"]
    E --> F["Object classes and scaled boxes"]
```

### PP-OCRv5 mobile recognition

Load PaddlePaddle's PP-OCRv5 mobile recognition safetensors to read cropped
text lines. The processor returns recognized text and its CTC confidence.
[PP-OCRv5 mobile recognition checkpoint](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_rec_safetensors)

```python
from PIL import Image
from gptqmodel import PlacementConfig, GPTQModel

model = GPTQModel.load("PaddlePaddle/PP-OCRv5_mobile_rec_safetensors", placement=PlacementConfig(device="cuda:0"))
with Image.open("text-line.png") as image:
    batch = model.processor(images=image, return_tensors="pt").to("cuda:0")
result = model.processor.post_process_text_recognition(model(**batch))
```

Pass processor `pixel_values` as calibration rows. Four-bit GPTQ and plain
AWQ with the Torch backend and `group_size=-1` pack the four attention and
feed-forward projections in each SVTR layer. The PP-LCNetV3 feature extractor,
bridge convolutions and character classifier retain dense weights.

### PP-OCRv5 server recognition

Load PaddlePaddle's server recognition model to read cropped text lines. It
uses HGNetV2 visual features and the same SVTR neck and Tokenicer CTC character
decoder as the mobile variant.
[PP-OCRv5 server recognition checkpoint](https://huggingface.co/PaddlePaddle/PP-OCRv5_server_rec_safetensors/tree/542979d7cc3791732bb12af35313a6840952d79f)

```python
from PIL import Image
from gptqmodel import PlacementConfig, GPTQModel

model = GPTQModel.load("PaddlePaddle/PP-OCRv5_server_rec_safetensors", placement=PlacementConfig(device="cpu"))
with Image.open("text-line.png") as image:
    batch = model.processor(images=image, return_tensors="pt")
result = model.processor.post_process_text_recognition(model(**batch))
```

Use processor `pixel_values` for calibration. Four-bit GPTQ and plain AWQ with
the Torch backend and `group_size=-1` pack four projections per SVTR layer. The
HGNetV2 backbone, bridge convolutions and CTC character classifier stay dense.
Saved models include the processor's character dictionary for offline reload.

### PP-OCRv6 small and tiny recognition

Load either released safetensors checkpoint to transcribe cropped text lines.
The native processor prepares BGR pixels and uses Tokenicer for greedy CTC
decoding. It returns text with mean per-character confidence.
[PP-OCRv6 small](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_safetensors/tree/fe049fb103f57443fe8840c54ed06b702f3c1de5) · [PP-OCRv6 tiny](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_safetensors/tree/6f2d2d51b4b4226d7a2329a02f416f4994106f3a)

```python
from PIL import Image
from gptqmodel import PlacementConfig, GPTQModel, SDPAttn

model = GPTQModel.load("PaddlePaddle/PP-OCRv6_small_rec_safetensors", placement=PlacementConfig(device="cpu"), attn=SDPAttn())
with Image.open("text-line.png") as image:
    batch = model.processor(images=image)
result = model.processor.post_process_text_recognition(model(**batch))
```

Pass processor `pixel_values` as calibration rows. Four-bit GPTQ and plain
AWQ with the Torch backend and `group_size=-1` pack eight SVTR projections
on small, and the 160-to-80 hidden projection on tiny. Tiny has no attention
and uses the default attention setting. Both PP-LCNetV4 backbones, the
convolutional necks and the CTC classifiers retain dense weights. Tiny's
quantized projection is about 1.2% of its parameters.

### TrOCR line OCR

Load the original TrOCR image-to-text safetensors with `GPTQModel.load`.
GPT-QModel selects the native line OCR pipeline when the released
`vision-encoder-decoder` config contains a ViT encoder and a TrOCR decoder.
The `trocr` model type continues to select a standalone causal decoder.
[Base Printed](https://huggingface.co/microsoft/trocr-base-printed) · [Base Handwritten](https://huggingface.co/microsoft/trocr-base-handwritten)

```python
from PIL import Image
from gptqmodel import PlacementConfig, GPTQModel

model = GPTQModel.load("microsoft/trocr-base-printed", placement=PlacementConfig(device="cuda:0"))
batch = model.processor(images=Image.open("line.png").convert("RGB"), return_tensors="pt")
ids = model.generate(**batch.to("cuda:0"), max_new_tokens=64)
lines = model.processor.batch_decode(ids, skip_special_tokens=True)
```

For GPTQ or AWQ calibration, call the processor with a line image and its
transcript as `text`. The processor returns image pixels and target labels.
Both methods pack the decoder's self-attention, cross-attention and MLP
projections. The ViT encoder and tied token embedding and output head stay
dense. Tokenicer loads the released RoBERTa tokenizer files and encodes and
decodes text.

### Grounding DINO

For multimodal features, load a standalone `GroundingDinoModel` checkpoint.
Use the same processor inputs as the detector below. The result exposes
`encoder_last_hidden_state_vision`, `encoder_last_hidden_state_text` and
`last_hidden_state` for the decoder queries. The decoder keeps its initial
proposal coordinates at every layer. Use the detector checkpoint for
refined boxes. Both routes quantize the BERT projections only.

GPT-QModel loads [Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71)
for zero-shot object detection. Its processor takes an image and candidate phrases and
uses Tokenicer for text encoding and label decoding. The model returns token logits
and normalized center-format boxes. Postprocessing returns detected phrases and
corner-format boxes in the image's original pixel coordinates.

```python
from PIL import Image

from gptqmodel import PlacementConfig, GPTQModel

image = Image.open("garden.jpg").convert("RGB")
model = GPTQModel.load("IDEA-Research/grounding-dino-tiny", placement=PlacementConfig(device="cpu"))
inputs = model.processor(images=image, text=["flower pot", "watering can"])
outputs = model(**inputs)
detections = model.processor.post_process_grounded_object_detection(
    outputs, target_sizes=[(image.height, image.width)]
)[0]
```

GPTQ and AWQ calibrate the six attention and feed-forward projections in each BERT
block with the same bidirectional phrase mask and position IDs used by detection.
Use processor batches with representative candidate phrases as calibration input.
The Swin backbone, multimodal encoder and detector decoder, proposal and box heads,
and text embeddings stay dense. Packed checkpoints reload through `GPTQModel.load`
with the same processor and detection API.

### Donut

Load the released CORD v2 receipt parser or DocVQA checkpoint with
`GPTQModel.load(..., convert_bin=True)`. DataShoal converts the
original PyTorch ZIP weights once, and later loads reuse the safetensors.
The registry key `donut` selects the published `vision-encoder-decoder`
composition when its submodels are Donut Swin and mBART.
[CORD v2](https://huggingface.co/naver-clova-ix/donut-base-finetuned-cord-v2) · [DocVQA](https://huggingface.co/naver-clova-ix/donut-base-finetuned-docvqa)

```python
from PIL import Image
from gptqmodel import GPTQModel

model = GPTQModel.load("naver-clova-ix/donut-base-finetuned-docvqa", convert_bin=True)
prompt = "<s_docvqa><s_question>What is the total?</s_question><s_answer>"
with Image.open("invoice.png") as image:
    inputs = model.processor(images=image).to(model.model.device)
ids = model.tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(model.model.device)
result = model.generate(**inputs, decoder_input_ids=ids, max_new_tokens=24)
print(model.processor.decode(result[0]))
```

Use `<s_cord-v2>` as the CORD decoder prompt. `model.processor.token2json`
parses a decoded sequence containing document field tags. To calibrate a
4-bit GPTQ or plain AWQ checkpoint, supply rows with `pixel_values` and task
`decoder_input_ids`. The quantizer covers ten linear projections per mBART
decoder block and keeps the Swin encoder and relative-position tables dense.

```mermaid
flowchart LR
    I[Document image] --> P[DonutImageProcessor]
    P --> E[DonutVisionEncoder]
    T[Tokenicer task token IDs] --> D[MBartDecoder]
    E --> D
    D --> H[Language modeling head]
```

### Nystromformer

Load `NystromformerModel` checkpoints with eager attention. The supported full-attention configuration
uses equal `num_landmarks` and `segment_means_seq_len`, as in `uw-madison/nystromformer-512`.
GPTQ and AWQ pack six projections per block. The depthwise value convolution remains dense.

`NystromformerForMaskedLM` returns vocabulary logits for each token. The prediction head stays dense and
shares the input embedding weights when `tie_word_embeddings` is enabled.

`NystromformerForSequenceClassification` scores the first token using a dense classification head.
It supports regression, single-label and multi-label classification.

`NystromformerForTokenClassification` returns one score per label for every input token.
Use `-100` to exclude padding or special tokens from the loss. The classifier stays dense.

`NystromformerForQuestionAnswering` scores answer spans in tokenized question and context pairs.
The dense span head returns `start_logits` and `end_logits` after GPTQ or AWQ encoder quantization.

`NystromformerForMultipleChoice` accepts token IDs and masks shaped `[batch, choices, tokens]`
during calibration and inference. Its dense scoring head returns one logit per choice.

### Nougat

Load either released safetensors checkpoint with `GPTQModel.load`. Nougat
reads a rasterized scientific document page and generates Markdown and LaTeX
from the decoder's beginning-of-sequence token. The checkpoint uses the `donut`
registry entry for its Donut-Swin encoder and mBART decoder. The processor
metadata selects margin cropping, page resizing and normalization for Nougat.
[Small](https://huggingface.co/facebook/nougat-small) · [Base](https://huggingface.co/facebook/nougat-base)

```python
from PIL import Image
from gptqmodel import GPTQModel

model = GPTQModel.load("facebook/nougat-small")
with Image.open("paper-page.png") as image:
    inputs = model.processor(images=image).to(model.model.device)
ids = model.generate(**inputs, max_new_tokens=512)
pages = model.processor.batch_decode(ids, skip_special_tokens=True)
print(pages[0])
```

For optional Markdown cleanup, call `model.processor.post_process_generation(pages)`.
Tokenicer provides this method with the optional `nltk` and `Levenshtein`
packages. Calibrate GPTQ or AWQ with `pixel_values` and `decoder_input_ids`
from representative pages and their text. Quantization covers 40 decoder
projections on Small and 100 on Base, keeping the Swin encoder and untied
output head dense.

```mermaid
flowchart LR
    C[Donut-Swin and mBART config] --> D[DonutQModel]
    D --> P[DonutImageProcessor.from_dict]
    P -->|Nougat processor metadata| N[NougatImageProcessor]
    P -->|Donut processor metadata| I[DonutImageProcessor]
    N --> S[NougatProcessor and Tokenicer]
```

### Pix2Struct

Use `GPTQModel.load` for the complete Pix2Struct captioning or document
question-answering checkpoint. Pass an image to the processor, with `text`
for a DocVQA question or an optional TextCaps decoder prefix. DocVQA renders
its question into the image. The reference `Arial.TTF` downloads to the Hub
cache on first use. For offline processing, reuse that cached file or pass
`font_path` or `font_bytes` to the processor.
[TextCaps Base](https://huggingface.co/google/pix2struct-textcaps-base) · [DocVQA Base](https://huggingface.co/google/pix2struct-docvqa-base) · [Reference font](https://huggingface.co/ybelkada/fonts)

```python
from PIL import Image
from gptqmodel import GPTQModel

model = GPTQModel.load("google/pix2struct-docvqa-base")
inputs = model.processor(Image.open("invoice.png"), text="What is the invoice number?")
ids = model.generate(**inputs.to(model.model.device), max_new_tokens=32)
print(model.processor.decode(ids[0], skip_special_tokens=True))
```

For GPTQ or plain AWQ calibration, pass processor batches with
`flattened_patches`, `attention_mask`, and representative `labels` or
`decoder_input_ids`. Tokenize labels with `model.tokenizer`. Quantization
covers the 11 linear projections per decoder block. The image encoder,
relative-position table, token embedding, and output head retain their
loaded precision.

```mermaid
flowchart LR
    I[Image and optional question] --> P[Pix2StructProcessor]
    P --> E[Pix2StructVisionEncoder]
    T[Decoder tokens or labels] --> D[Pix2StructDecoder]
    E --> D
    D --> H[Language modeling head]
```

### BLIP-2 OPT

Load the Salesforce 2.7B or 2.7B COCO checkpoint for captioning and image
questions. The first uses a 224-pixel vision input with explicit image IDs.
The COCO release uses 364-pixel images and an embedding prefix.
[2.7B checkpoint](https://huggingface.co/Salesforce/blip2-opt-2.7b) · [COCO checkpoint](https://huggingface.co/Salesforce/blip2-opt-2.7b-coco)

```python
from PIL import Image
from gptqmodel import PlacementConfig, GPTQModel

model = GPTQModel.load("Salesforce/blip2-opt-2.7b", placement=PlacementConfig(device="cuda:0"))
with Image.open("photo.jpg") as image:
    inputs = model.processor(images=image, text="Question: What is in the photo? Answer:", return_tensors="pt")
tokens = model.generate(**inputs.to("cuda:0"), max_new_tokens=24)
caption = model.processor.batch_decode(tokens, skip_special_tokens=True)[0]
```

Omit the text to generate a caption from the image. Pass processor-prepared
image and text batches as calibration rows. GPTQ and plain AWQ quantize the
OPT decoder's attention and feed-forward projections. The vision tower,
Q-Former, image projection, and output head remain dense.

```mermaid
flowchart LR
    A["Blip2Processor image"] --> B["Blip2VisionModel"]
    B --> C["Blip2QFormerModel learned queries"]
    C --> D["language_projection"]
    E["Tokenicer OPT prompt"] --> F["_image_conditioned_inputs"]
    D --> F
    F -->|"Explicit placeholder replacement"| G["OPTForCausalLM"]
    F -->|"Legacy embedding prefix"| G
```

### BLIP-2 FLAN-T5 XL

Load `Salesforce/blip2-flan-t5-xl` with `GPTQModel.load` for image captioning
and image question answering. Pass the image and optional question through
`model.processor`, then generate and decode the answer with that processor.
[FLAN-T5 XL checkpoint](https://huggingface.co/Salesforce/blip2-flan-t5-xl)

```python
from PIL import Image
from gptqmodel import PlacementConfig, GPTQModel

model = GPTQModel.load("Salesforce/blip2-flan-t5-xl", placement=PlacementConfig(device="cuda:0"))
with Image.open("photo.jpg") as image:
    batch = model.processor(images=image, text="Question: What is in the photo? Answer:", return_tensors="pt")
tokens = model.generate(**batch.to("cuda:0"), max_new_tokens=24)
answer = model.processor.batch_decode(tokens, skip_special_tokens=True)[0]
```

For calibration, add `decoder_input_ids` or target `labels` to each
processor-prepared image and prompt row. With labels, the native T5 model
shifts targets to prepare decoder inputs. GPTQ and plain AWQ quantize the
T5 decoder's self-attention, cross-attention, and gated feed-forward
projections. The vision tower, Q-Former, T5 encoder, and independent output
head remain dense.

```mermaid
flowchart LR
    V["BLIP-2 projected image queries"] --> P["_image_conditioned_inputs"]
    T["Tokenicer T5 prompt"] --> P
    P --> E["T5Encoder"]
    E --> D["T5Decoder"]
    Y["Decoder input IDs or shifted labels"] --> D
    D --> H["Independent T5 language modeling head"]
```

### InstructBLIP FLAN-T5 XL

The Q-Former sees the instruction through a separate Tokenicer BERT tokenizer.
Its learned image queries attend to the vision features and supply a prefix to
the FLAN-T5 encoder. GPTQ and plain AWQ target the 264 T5 decoder projections.
The vision encoder, Q-Former, language projection, T5 encoder, token table
and untied head stay dense. [Released checkpoint](https://huggingface.co/Salesforce/instructblip-flan-t5-xl)

```python
from PIL import Image
from gptqmodel import PlacementConfig, GPTQModel

model = GPTQModel.load("Salesforce/instructblip-flan-t5-xl", placement=PlacementConfig(device="cuda:0"))
inputs = model.processor(
    images=Image.open("photo.jpg").convert("RGB"),
    text="How many birds are visible?",
    return_tensors="pt",
).to("cuda:0")
ids = model.generate(**inputs, max_new_tokens=16)
print(model.processor.batch_decode(ids, skip_special_tokens=True))
```

Use the processor with an empty instruction string to request an unprompted
caption. For calibration, pass processed image-instruction pairs with target
`labels` or explicit `decoder_input_ids`. Saved checkpoints include the
language tokenizer and the separate `qformer_tokenizer/` assets.

For image-conditioned features, select `"architectures": ["InstructBlipModel"]`
in a local copy of the FLAN-T5 XL configuration. Load the directory and
pass the processed image and instruction with `decoder_input_ids`. Read
`output.language_model_outputs.last_hidden_state` for decoder features and
`output.language_model_outputs.encoder_last_hidden_state` for the combined
image and prompt context. The feature model omits the vocabulary projection.
It uses the same decoder quantization plan and both Tokenicer tokenizers.

The full XL feature inventory contains 1,362 tensors and 264 eligible
decoder projections. CPU parity and packed reload were checked with the
first pretrained layer of each tower at the original widths. This reduced
configuration packs 11 projections.

```mermaid
flowchart LR
    V[Image encoder] --> Q[Instruction Q-Former]
    Q --> P[Projected queries and prompt]
    P --> E[FLAN-T5 encoder]
    E --> D[FLAN-T5 decoder]
    D --> F[InstructBlipModel decoder features]
    D --> H[Conditional generation vocabulary projection]
```

### InstructBLIPVideo

The released InstructBLIP FLAN-T5 XL checkpoint includes distinct image and
video prompt tokens. Load it directly and pass a list of decoded frames as
`videos`. Four frames follow the published usage recipe. Batched clips need
equal frame counts and one instruction per clip. [Released checkpoint](https://huggingface.co/Salesforce/instructblip-flan-t5-xl/tree/bf9bd58cb3bb06e88c03b80f9cc346b90094bc6d)

```python
from PIL import Image
from gptqmodel import PlacementConfig, GPTQModel

model = GPTQModel.load("Salesforce/instructblip-flan-t5-xl", placement=PlacementConfig(device="cuda:0"))
frames = [Image.open(f"frame-{index}.jpg").convert("RGB") for index in range(4)]
inputs = model.processor(
    videos=frames, text="What happens in the clip?", return_tensors="pt",
).to("cuda:0")
ids = model.generate(**inputs, max_new_tokens=32)
print(model.processor.batch_decode(ids, skip_special_tokens=True))
```

Use processor outputs and target `labels` or `decoder_input_ids` for
activation calibration. GPTQ and plain AWQ pack the 264 FLAN-T5 decoder
projections. The vision and instruction towers, T5 encoder, token table and
output head keep floating-point weights. The `instructblipvideo` model type
supports the FLAN-T5 checkpoint layout. Vicuna uses a separate text decoder.

```mermaid
flowchart LR
    Clip[Decoded frames] --> P[InstructBlipVideoVideoProcessor]
    P --> V[InstructBlipVisionModel]
    Text[Instruction] --> T[Tokenicer]
    T --> Q[Repeat Q-Former tokens across frames]
    V --> F[InstructBlipQFormerModel and language projection]
    Q --> F
    F --> B[Regroup frame queries into video prefixes]
    T --> S[Video slots and language prompt]
    B --> E[FLAN-T5 encoder]
    S --> E
    E --> D[FLAN-T5 decoder and cache]
```


### PaliGemma and PaliGemma 2

Load a complete PaliGemma checkpoint with `GPTQModel.load`. Pass PIL images
and a prompt to `model.processor`, then pass the resulting batch to
`model.generate`. The processor uses the resolution and image token count
declared by the checkpoint.

For GPTQ or AWQ, calibrate with processor batches containing images, prompts
and representative suffixes. GPT-QModel quantizes the Gemma or Gemma 2
language decoder and keeps the SigLIP vision tower and projector in
floating point.

### LLaVA-NeXT

Load the checkpoint with `GPTQModel.load`. Pass PIL images and text to
`model.processor` with one `<image>` placeholder per image, or format messages
with the checkpoint's chat template. The processor selects a tile grid from
the original resolution and prepares the batch for `model.generate`.

For GPTQ or AWQ, use processor-prepared calibration rows with representative
images and text. Quantization targets the language decoder projections and
keeps the CLIP vision tower, projector, and image newline in floating point.

### Granite 4.0 3B Vision

The model supports text-only and any-resolution image-to-text generation.
Image requests use the released vision adapter, SigLIP image encoder, and
Q-Former projectors. GPTQ and AWQ quantize the six base projections in each
language decoder layer. Saved artifacts carry the adapter safetensors and
configuration for image inference.

```mermaid
flowchart LR
    Text[Prompt] --> Processor[Granite4VisionProcessor]
    Image[Image] --> Processor
    Processor -->|Tiles| Vision[SigLIP and Q-Former projectors]
    Processor -->|Tokenicer IDs| Decoder[Granite4VisionTextModel]
    Vision -->|Image feature routes| Decoder
    Adapter[Vision adapter safetensors] -->|Image request rows| Decoder
    Decoder --> Tokens[Generated tokens]
```

[Granite 4.0 3B Vision checkpoint](https://huggingface.co/ibm-granite/granite-4.0-3b-vision/tree/bf108f36960fb4df79bf035e506c592f4ee3c2d3)

### Granite Speech 3.3

Load the complete Granite Speech checkpoint, including its speech adapter,
with `GPTQModel.load`. Pass a 16 kHz mono waveform to `model.processor` with
one `<|audio|>` placeholder per clip, then pass the result to `model.generate`.
For text-only prompts, omit the waveform and audio placeholder.

For GPTQ or AWQ, calibrate with processor-prepared speech and text rows.
Quantization targets the base Granite decoder projections. The acoustic
encoder, projector, and speech adapter retain floating-point weights.

### LLaVA-OneVision

Load a `llava_onevision` checkpoint with `GPTQModel.load`. Use `model.processor`
with one `<image>` or `<video>` marker per input, or apply the checkpoint's
multimodal chat template. Pass nested image lists to group several photos
in the same conversation. For batches of videos, sample each clip to the
same number of frames.

For GPTQ or AWQ, calibrate with processor-prepared rows containing images
or video clips and representative text. Quantization targets the Qwen2
decoder. The SigLIP tower and multimodal projector stay in floating point.

### LLaVA-NeXT-Video

Load a `llava_next_video` checkpoint with `GPTQModel.load`. Pass images and
sampled clips to `model.processor` with one `<image>` or `<video>` marker per
input. Use equal frame counts for clips in the same batch. Pass the processor
output to `model.generate` or use it as a calibration row with representative text.

GPTQ and AWQ target the language decoder. The CLIP tower, frame pooling
and multimodal projector retain floating-point weights.

### Granite Speech Plus 4.1

Load the `granite_speech_plus` checkpoint with `GPTQModel.load`. Prepare a
16 kHz mono waveform and a prompt with one `<|audio|>` marker per clip.
The audio projector consumes the configured encoder block inputs together
with the final encoder output.

Use processor batches for calibration and generation. GPTQ and AWQ quantize
the language decoder while retaining the audio encoder and projector in
floating point.

### Moonshine Tiny and Base

Load the checkpoint with `GPTQModel.load` and pass a 16 kHz mono waveform to
`model.processor`. Pass the resulting batch to `model.generate` and use
`model.processor.batch_decode` to read the transcript.

For GPTQ or AWQ, prepare one waveform and representative transcript with
`model.processor(audio, text=transcript, sampling_rate=16000)` per calibration
row. The plan quantizes the text decoder, including cross-attention
projections. The waveform encoder and tied token weights stay in floating
point. Use short audio clips that fit the checkpoint's context.

### Moonshine Streaming Tiny, Small, and Medium

Use the same 16 kHz waveform and transcript calibration workflow as Moonshine.
The processor pads the audio batch to the published frame boundary. GPTQ and
AWQ pack the ten linear projections per text decoder block, including
cross-attention. The waveform frontend, audio encoder, learned audio positions,
and any encoder-to-decoder projection stay in floating point.

```mermaid
flowchart LR
    A[MoonshineStreamingProcessor] --> B[WaveformFrontend]
    B --> C[MoonshineStreamingEncoder]
    C --> D[MoonshineStreamingDecoder]
    D --> E[EncoderDecoderCache]
    D --> F[Transcript tokens]
```

The model accepts a complete utterance per generation call. The encoder uses
its checkpoint's attention windows and the decoder reuses cross-attention
keys and values while generating the transcript. Live incremental audio
ingestion across calls is outside this interface.

### LightOnOCR 1 and 2

Load LightOnOCR-1B-1025 or LightOnOCR-2-1B with `GPTQModel.load`. Use the
checkpoint processor's chat template for document images, then pass the
processor batch to `model.generate`. The processor inserts one image token per
merged group of Pixtral patches.

```mermaid
flowchart LR
    A[Checkpoint config] --> B{LightOnOCR architecture}
    B -->|yes| C[LightOnOcrConfig]
    B -->|ordinary Mistral 3| D[Mistral3Config]
    C --> E[Pixtral tower and patch merger]
    E --> F[Qwen3 language decoder]
```

The original checkpoints identify their architecture as LightOnOCR under the
`mistral3` model type. GPT-QModel reads that combination as `lighton_ocr` and
uses the canonical type when saving. GPTQ and AWQ pack the Qwen3 linears while
the image tower, patch merger, and projector stay in floating point.

### Qianfan-OCR

Load `baidu/Qianfan-OCR` with `GPTQModel.load` for document OCR and image
question answering. The processor crops each image into square tiles, appends
a thumbnail for multi-tile images, and adds 256 context tokens per tile.
Set `crop_to_patches=False` to process each image as a single tile. GPTQ and
AWQ quantize the Qwen3 text decoder's projections and keep the vision tower
and projector in floating point. The lazy loader resolves tensor ownership
from the indexed shards' validated headers because the release index names
the wrong shard for three tensors. It keeps the checkpoint files intact.
[Released checkpoint](https://huggingface.co/baidu/Qianfan-OCR/tree/623bf5d20d446abdb36606aa4547cd0c18886fe5)

```python
from PIL import Image
from gptqmodel import GPTQModel

model = GPTQModel.load("baidu/Qianfan-OCR")
inputs = model.processor.apply_chat_template(
    [{"role": "user", "content": [
        {"type": "image", "image": Image.open("invoice.png")},
        {"type": "text", "text": "What is the invoice total?"},
    ]}],
    add_generation_prompt=True,
    enable_thinking=False,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
).to(model.model.device)
output = model.generate(**inputs, max_new_tokens=32)
print(model.processor.batch_decode(output[:, inputs.input_ids.shape[-1]:], skip_special_tokens=True))
```

```mermaid
flowchart LR
    A[Document image] --> B[Image tiles]
    A --> C[Tokenicer chat template and context IDs]
    B --> D[Vision tower and projector]
    D --> E[Qwen3 text decoder]
    C --> E
```

### IDEFICS

Load the original `HuggingFaceM4/idefics-9b-instruct` with `GPTQModel.load`.
Pass an interleaved prompt to the processor. It uses Tokenicer for text,
batches the images, and builds a visibility mask from the image positions.

```python
from PIL import Image
from gptqmodel import GPTQModel

model = GPTQModel.load("HuggingFaceM4/idefics-9b-instruct")
inputs = model.processor(
    text=["User:", Image.open("birds.png"), "How many birds are in this image?\nAssistant:"],
    return_tensors="pt",
).to(model.model.device)
output = model.generate(**inputs, max_new_tokens=32)
print(model.processor.batch_decode(output[:, inputs.input_ids.shape[-1]:], skip_special_tokens=True))
```

```mermaid
flowchart LR
    A[Interleaved prompt] --> B[IdeficsProcessor]
    B --> C[Tokenicer IDs and image visibility]
    B --> D[CLIP visual tokens]
    D --> E[Perceiver latents]
    C --> F[IdeficsDecoderLayer]
    E --> G[Periodic gated visual attention]
    G --> F
    F --> H[Self-attention KV cache]
    F --> I[Base and added vocabulary logits]
    E --> J[Reuse image latents on decode]
    J --> G
```

| Checkpoint component | GPT-QModel behavior |
| --- | --- |
| Ordered visual attention blocks | Resolve each gate ordinal to its decoder layer using the checkpoint's interval. Replay the gate with the same visual latents during calibration. |
| Self-attention and decoder MLP projections | Pack seven projections per layer with GPTQ or plain AWQ. Calibration accepts processor output dictionaries. |
| CLIP tower, Perceiver, visual gates, and output head | Keep the released weights dense. |

### Idefics2

Load `HuggingFaceM4/idefics2-8b`, `idefics2-8b-base` or
`idefics2-8b-chatty` with `GPTQModel.load`. Use one `<image>` placeholder per
input image. The Instruct and Chatty checkpoints enable five-view image splitting
by default. The Base checkpoint uses one view. You can pass
`do_image_splitting=False` to the processor to use one view for a call.

```python
from PIL import Image
from gptqmodel import GPTQModel

model = GPTQModel.load("HuggingFaceM4/idefics2-8b")
inputs = model.processor(
    images=Image.open("page.png"),
    text="User:<image> Transcribe the heading on this page.<end_of_utterance>\nAssistant:",
    return_tensors="pt",
).to(model.model.device)
output = model.generate(**inputs, max_new_tokens=32)
print(model.processor.batch_decode(output[:, inputs.input_ids.shape[-1]:], skip_special_tokens=True))
```

GPTQ and plain AWQ pack the Mistral decoder. The SigLIP vision tower and
Perceiver connector stay dense. Calibration can use conversations or
processor output dictionaries.

### Idefics3

Load `HuggingFaceM4/Idefics3-8B-Llama3` with `GPTQModel.load`. The
native processor expands each image into local tiles and an overview according
to the checkpoint settings. Supply one `<image>` placeholder per image.

```python
from PIL import Image
from gptqmodel import GPTQModel

model = GPTQModel.load("HuggingFaceM4/Idefics3-8B-Llama3")
batch = model.processor(
    images=Image.open("page.png"),
    text="<image> Transcribe the heading on this page.",
    return_tensors="pt",
).to(model.model.device)
answer = model.generate(**batch, max_new_tokens=32)
print(model.processor.batch_decode(answer[:, batch.input_ids.shape[-1]:], skip_special_tokens=True))
```

GPTQ and AWQ pack the Llama decoder. The vision tower and projection run in
the configured model dtype. For image calibration, pass either conversations
through the processor or processor output dictionaries in the calibration
dataset. AWQ uses plain quantization for this port.

### ViP-LLaVA

Load the released ViP-LLaVA 7B checkpoint with `GPTQModel.load`. Use its
LLaVA processor to turn visually marked images and questions into a batch
for `model.generate`. The projector normalizes the concatenation of the
selected CLIP patch features before projecting them into the text decoder.

GPTQ and AWQ quantize the seven linears per decoder block. The vision tower,
projector, and language head stay in floating point by default. Use images
and prompts for calibration through the checkpoint processor.

### LUKE

`LukeForMultipleChoice` scores alternatives grouped as `[batch, choices, tokens]`.
Use matching batch and choice axes for entity IDs and mention positions during
calibration and inference.

`LukeForQuestionAnswering` returns `start_logits` and `end_logits` for the
question and context tokens. Restrict candidate spans to context positions.

`LukeForTokenClassification` predicts one label per word token. Entity mentions
can influence those predictions without adding rows to the logits.

`LukeForSequenceClassification` uses the pooled word representation for
classification or regression. You can supply entity mentions alongside the text.

For `LukeForMaskedLM`, read `logits` for word predictions and `entity_logits`
when you provide entity inputs. Use a checkpoint with an explicit
`lm_head.decoder.weight`. The entity decoder shares the entity embedding
when weight tying is enabled.

Load a standalone `LukeModel` with its pooler. For entity-aware inference supply
`entity_ids`, `entity_attention_mask` and `entity_position_ids` alongside word inputs.
Position lists use -1 padding. Read `last_hidden_state` for words and
`entity_last_hidden_state` for entities. Provide entity IDs and positions directly.
Text calibration packs the six standard encoder projections per layer while
entity embeddings and the three extra pair-specific queries stay dense.

### SqueezeBERT

For `SqueezeBertForQuestionAnswering`, tokenize the question and context as a
pair with Tokenicer. Pass the attention mask and token type IDs alongside the
input IDs. Use `start_logits` and `end_logits` to select an answer span within
the context. Supply both token positions to compute the span loss.

For `SqueezeBertForTokenClassification`, read one vector of logits per input
token. Supply integer labels aligned to the input IDs and use `-100` for
padding and other positions to exclude from the loss.

For `SqueezeBertForSequenceClassification`, use the pooled classifier logits
for each input sentence or sentence pair. The pooler and classification head
stay dense. For supervised loss, pass one class index per input for single-label
classification, a floating-point target matrix for multi-label classification,
or scalar targets for a one-output regression model.

For `SqueezeBertForMaskedLM`, read the vocabulary logits at masked positions
or supply token labels with `-100` at positions excluded from the loss. The
importer also recognizes the original SqueezeBERT pretraining layout without
an architecture field. It keeps the masked prediction weights and drops the
sentence-pair classifier. The vocabulary projection stays dense and shares
the input embeddings when the configuration specifies tied weights.

Use `prepare_squeezebert` once on a local `SqueezeBertModel` or task checkpoint with
one `model.safetensors` file. Supply a fresh destination. The importer splits
each grouped pointwise kernel and its bias into four independent linear projections
and converts the ungrouped attention output into one linear projection. The
standard layout packs 21 matrices per layer. Other group counts are unsupported.

Import `prepare_squeezebert` from `gptqmodel.models.ports.squeezebert.checkpoint`
and call `prepare_squeezebert("squeezebert-encoder", "squeezebert-linear")`.
Pass the returned path to `GPTQModel.load` with a group size of 64 for int4
quantization of the 768-channel encoder.

Reuse the prepared directory for dense inference and quantization. Supply
Tokenicer-compatible tokenizer assets in the source directory. For standard
BERT WordPiece releases, use the `BertTokenizer` class in the local copy of
`tokenizer_config.json`. Provide the attention mask for padded batches.

### ModernBERT

For `ModernBertForMultipleChoice`, group tokenized alternatives into
`[batch, choices, tokens]` tensors for both inference and calibration.
Each choice receives one logit. CLS pooling takes its first unmasked position.

`ModernBertForQuestionAnswering` uses the prediction head and a two-output
classifier. Pass a tokenized question and context pair to get `start_logits`
and `end_logits` at each position.

`ModernBertForTokenClassification` produces a vector of logits at every input
position. Use the attention mask to exclude padding when reading predicted tags.

For `ModernBertForSequenceClassification`, supply an attention mask with padded
batches. The model uses either the first token or the mean over unmasked tokens
according to `classifier_pooling`. It returns one vector of logits per sequence.

For masked token prediction, load [ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base)
and tokenize a sentence containing `[MASK]` with the loaded tokenizer. Select
`logits` at each mask position. The prediction head and vocabulary decoder stay dense.

Load a `ModernBertModel` encoder checkpoint with `GPTQModel.load` and pass
`input_ids` and a two-dimensional `attention_mask` to obtain `last_hidden_state`.
The encoder alternates global attention with bidirectional local windows.
GPTQ and plain AWQ pack the fused QKV, attention output, fused gate and
value, and MLP output projections. Embeddings and norms stay dense.

### ModernBERT Decoder

Load a `ModernBertDecoderForSequenceClassification` checkpoint with
`model = GPTQModel.load(path)`. Pass token IDs and an attention mask to
`model(**inputs).logits` to get one score per label for each sequence.
The classifier uses the last non-padding token for left or right padding.
Supply tokenized sequences for GPTQ or plain AWQ calibration. Each layer
packs the four attention projections, fused MLP input and MLP output.
The prediction head and classifier stay dense.

### Molmo2

The native `molmo2` port supports the pre-norm decoder with per-head query/key
normalization used by Molmo2 4B and 8B. The Molmo2-O-7B decoder uses a different
normalization and rotary layout and is unsupported. The [released Molmo2 4B
checkpoint](https://huggingface.co/allenai/Molmo2-4B/tree/042abfa7a38879a376cec03d949eff0aefaa0600)
uses the repository's published safetensors and processor assets.

The processor accepts text, images, or one video per prompt. Use one visual
modality per batch. Tokenicer renders the released chat template and handles
text encoding and decoding. The public generation interface returns token
sequences from the released template and task prompt.

GPTQ and plain AWQ pack the seven decoder projections per layer. The vision
tower, visual pooling and projection, token embeddings, and output head remain
dense. Plain AWQ uses an empty scale-fold plan.

### HyperCLOVAX Vision V2

GPT-QModel supports text, image and video generation for HyperCLOVAX-SEED-Think-32B.
The native processor converts images and videos into spatiotemporal patches,
adds the matching prompt placeholders and fills video durations from the clip
metadata. Tokenicer renders the published chat template and tokenizes text.
[Released checkpoint](https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Think-32B/tree/3c2b6338613c4e5ede30788d868363125a262934)

GPTQ and plain AWQ pack the seven attention and MLP projections in each of the
72 language layers. The Qwen2.5-VL vision tower, bridge projection, token
embeddings and output head remain dense. Pass image or video processor batches
as calibration rows. The separately released Vision Instruct 3B checkpoint
uses the distinct `hyperclovax_vlm` architecture.

```mermaid
flowchart LR
    A["HyperCLOVAXVisionV2Processor"] --> B["Prompt with image and video placeholders"]
    A --> C["Packed patches and grid sizes"]
    C --> D["Qwen2.5-VL vision tower and linear projector"]
    B --> E["HyperCLOVAXVisionV2Model"]
    D --> E
    E --> F["HyperCLOVAX decoder and KV cache"]
```

### VideoLLaMA3

Load [VideoLLaMA3-2B-Image-HF](https://huggingface.co/lkhl/VideoLLaMA3-2B-Image-HF/tree/8694f8ccf5df92ac306ed46149e1e96cb319d90e)
with `GPTQModel.load`. Its processor accepts images with `<|image_pad|>` slots
and sampled video frames with `<|video_pad|>` slots. Provide video FPS and
frame indices to render timestamps. The processor retains all tokens for the
first frame and keeps changed tokens from later frames, retaining at least
one token per frame. Pass the resulting tensors to `model.generate`.

GPTQ and plain AWQ pack seven Qwen2 linears per decoder block. The shared
vision tower, projector, and tied token embedding and language head stay in
floating point. Processor batches can be used directly for calibration.

Validation used the stock `video_llama_3` safetensors conversion for images
and sampled video tensors. The original DAMO release uses a custom
`videollama3_qwen2` checkpoint layout.

### Video-LLaVA

Load `LanguageBind/Video-LLaVA-7B-hf` with `GPTQModel.load`. Pass the
processor a prompt with `<image>` or `<video>` placeholders and the
corresponding images or clips. For the released checkpoint, supply eight
sampled video frames per clip. Pass the resulting tensors to `model.generate`.

Images and video frames use separate CLIP towers and one shared projector.
The default image path removes the image class token. A video retains one
class token per frame, so an eight-frame clip contributes 2,056 video slots.

GPTQ and plain AWQ pack the decoder linears and retain both visual encoders
and their shared projector in floating point. Processor batches can be used
directly for calibration.

### Speech2Text

Load a Speech2Text checkpoint with `GPTQModel.load`. The processor converts
16 kHz mono waveforms into Kaldi-style log mel filterbanks with
utterance-level mean and variance normalization. Pass the processor batch
to `model.generate` and decode the result with the processor. For MuST-C
multilingual translation, pass the target language token as
`forced_bos_token_id` using `model.processor.tokenizer.lang_code_to_id`.

GPTQ and plain AWQ quantize the ten linears per decoder block. The
convolutional subsampler and encoder stay in floating point. Prepare one
waveform and target transcript or translation per calibration row.

The original Large LibriSpeech and MuST-C releases ship pickle weights.
Use a safetensors copy with the same tensor names and processor assets
for loading those checkpoints.

### NVIDIA Canary 1B v2

Canary transcribes and translates 16 kHz mono speech. Request transcription
with `source_language`, or supply `target_language` for translation. The
processor uses the checkpoint's language prompt template with Tokenicer.
The same processor works for the released safetensors and for GPT-QModel
checkpoints. [NVIDIA Canary 1B v2](https://huggingface.co/nvidia/canary-1b-v2)

```python
from gptqmodel import GPTQModel

model = GPTQModel.load("nvidia/canary-1b-v2")
inputs = model.processor.apply_transcription_request(
    waveform, source_language="en", target_language="fr",
).to(model.model.device)
ids = model.generate(**inputs, max_new_tokens=100)
print(model.processor.batch_decode(ids, skip_special_tokens=True))
```

GPTQ and plain AWQ pack the 80 attention and MLP projections in the text
decoder. The FastConformer audio encoder, decoder embedding and tied language
head use floating-point weights. Use one waveform and its prompted transcript
or translation per calibration row.

### SeamlessM4T v1 text-to-text

Load a standalone `SeamlessM4TForTextToText` checkpoint with its tokenizer
and generation configuration. Tokenicer handles the source text. The target
language comes from the checkpoint’s `text_decoder_lang_to_code_id` table.
For example, pass `model.tokenizer("Hello", src_lang="eng", return_tensors="pt")`
as keyword arguments to `model.generate` with `tgt_lang="fra"`.

Calibrate with paired `input_ids` and `decoder_input_ids`. GPTQ and plain AWQ
pack ten projections per decoder block. The text encoder and shared token
embeddings stay dense. The full multimodal release defaults to speech input.

### SeamlessM4T v1 speech-to-text

The Medium and Large releases support 16 kHz mono speech recognition and
speech-to-text translation. Both use the CC BY-NC 4.0 checkpoint license and
ship legacy PyTorch ZIP weights. Enable `convert_bin` for the first
load so DataShoal converts the original weights and caches the safetensors
file. [Medium checkpoint](https://huggingface.co/facebook/hf-seamless-m4t-medium) · [Large checkpoint](https://huggingface.co/facebook/hf-seamless-m4t-large)

```python
from gptqmodel import GPTQModel

model = GPTQModel.load("facebook/hf-seamless-m4t-medium", convert_bin=True)
inputs = model.processor(waveform, sampling_rate=16_000).to(model.model.device)
ids = model.generate(**inputs, tgt_lang="fra", max_new_tokens=80)
print(model.processor.batch_decode(ids, skip_special_tokens=True))
```

GPTQ and plain AWQ pack ten text decoder linears per block. The Conformer
speech encoder and its downsampling adapter stay in floating point. For
calibration, use one processed waveform per row and set
`decoder_input_ids` from `model.processor.tokenizer(text_target=translation,
tgt_lang="fra", return_tensors="pt").input_ids`. The target language must
match the translation in each row. The packed checkpoint contains the
speech-to-text path.

### SeamlessM4T v2 speech-to-text

The Large release supports 16 kHz mono speech recognition and
speech-to-text translation. It ships two safetensors shards under CC BY-NC 4.0.
Target the spoken language for recognition or another supported language for
translation. [Large checkpoint](https://huggingface.co/facebook/seamless-m4t-v2-large)

```python
from gptqmodel import GPTQModel

model = GPTQModel.load("facebook/seamless-m4t-v2-large")
inputs = model.processor(waveform, sampling_rate=16_000).to(model.model.device)
ids = model.generate(**inputs, tgt_lang="fra", max_new_tokens=80)
print(model.processor.batch_decode(ids, skip_special_tokens=True))
```

```mermaid
flowchart LR
    Waveform["16 kHz waveform"] --> Features["Stacked log-mel features"]
    Features --> Acoustic["Chunked Conformer"] --> Adapter["Downsampling adapter"]
    Adapter --> Decoder["Text decoder"] --> Text["Tokenicer text"]
```

GPTQ and plain AWQ pack 240 linears across the 24 text decoder blocks.
The acoustic encoder and downsampling adapter run in floating point. Supply
one processed waveform per calibration row and set `decoder_input_ids` from
`model.processor.tokenizer(text_target=translation, tgt_lang="fra", return_tensors="pt").input_ids`.
The packed checkpoint contains the speech encoder and the text decoder with its
tied output embedding. The original release also contains 386 text encoder,
210 text-to-unit, and 207 vocoder tensors for its other tasks.

Acoustic attention permits valid frames in the current chunk and configured
preceding chunks. This matches the default SDPA path in Transformers 5.26.
Its eager backend adds the Boolean mask to attention logits, so padded or
multi-chunk input can produce different tokens there.

### SeamlessM4T v2 text-to-text

Load a standalone `SeamlessM4Tv2ForTextToText` checkpoint with its tokenizer
and generation configuration. The original multimodal release defaults to
speech input. For text translation, pass the Tokenicer output from
`model.tokenizer("The library is near the station.", src_lang="eng", return_tensors="pt")`
to `model.generate(**inputs, tgt_lang="fra")`. The saved target language table
supplies the French decoder prefix.

Calibrate with paired `input_ids` and `decoder_input_ids`. GPTQ and plain AWQ
target ten projections per decoder block. The text encoder and shared token
embedding stay dense. The Large text stacks have 24 layers each. CPU packing
and offline reload were checked on the first two pretrained layers of each
stack at the original widths.

```mermaid
flowchart LR
    A[Tokenicer source tokens] --> B[Text encoder]
    B --> C[Text decoder]
    D[Target language prefix] --> C
    C --> E[Translation tokens]
```

### SpeechT5 ASR

Load `microsoft/speecht5_asr` with `GPTQModel.load` and set
`convert_bin=True` to convert the released PyTorch ZIP weights
once with DataShoal. The processor prepares 16 kHz mono waveforms and
uses Tokenicer's SentencePiece character tokenizer for the transcript.
SpeechT5 uses eager attention to compute content-dependent relative-key scores.
[SpeechT5 ASR checkpoint](https://huggingface.co/microsoft/speecht5_asr)

```python
from gptqmodel import GPTQModel

model = GPTQModel.load("microsoft/speecht5_asr", convert_bin=True)
inputs = model.processor(audio=waveform, sampling_rate=16_000).to(model.model.device)
ids = model.generate(**inputs, max_new_tokens=80)
print(model.processor.batch_decode(ids, skip_special_tokens=True))
```

GPTQ and plain AWQ pack ten linears per text decoder block. The waveform
frontend, acoustic encoder, and tied token embedding and output head stay
in floating point. Calibrate with one waveform and `text_target` transcript
per row, or provide `decoder_input_ids` with processor-prepared waveforms.

### HuBERT frame features

A checkpoint declaring `"architectures": ["HubertModel"]` returns frame
features in `model(**inputs).last_hidden_state` with shape
`[batch, frames, hidden_size]`. Use the waveform processor at 16 kHz.
No tokenizer or transcript is needed.

To extract features from the SUPERB release below, set that architecture in
a local copy of `config.json` alongside the weights and processor settings.
The loader accepts the released `hubert.` prefix and ignores the emotion
head. GPTQ and plain AWQ pack six projections per block and save a standalone
encoder with unprefixed keys. Keep the original config for emotion prediction.

### HuBERT audio classification

[SUPERB HuBERT Base ER](https://huggingface.co/superb/hubert-base-superb-er/tree/bac0e14e92f7f9fd56671c5060e572e883cad667)
predicts one emotion per 16 kHz mono recording. The released processor preserves
waveform amplitudes and supplies an attention mask for padded batches. Set
`convert_bin=True` to let DataShoal convert this release’s weights once.

```python
import torch
from gptqmodel import PlacementConfig, DtypeConfig, GPTQModel, HubConfig

model = GPTQModel.load(
    "superb/hubert-base-superb-er",
    hub=HubConfig(revision="bac0e14e92f7f9fd56671c5060e572e883cad667"),
    placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), convert_bin=True,
)
inputs = model.processor(waveform, sampling_rate=16_000)
with torch.inference_mode():
    label = model(**inputs).logits.argmax(-1).item()
print(model.model.config.id2label[label])
```

GPTQ and AWQ pack six linear layers in each of the 12 encoder blocks. The
convolutional front end, learned mixture of 13 hidden states, projector and
classifier stay dense. Calibration uses waveform batches without transcripts.

### Wav2Vec2 encoder

Use a checkpoint with `architectures` set to `["Wav2Vec2Model"]` to extract
frame representations without loading a tokenizer. For example, make a local
copy of [SUPERB keyword spotting](https://huggingface.co/superb/wav2vec2-base-superb-ks/tree/372e0486cd83e6f0c05c20a27262e9ca09450d24)
and change that field in its `config.json`. Keep the processor metadata and
weights. The loader accepts both bare and `wav2vec2.`-prefixed weights and
ignores the classifier. Use `convert_bin=True` for the original PyTorch ZIP.

```python
from gptqmodel import GPTQModel


def extract_frames(waveform, checkpoint="./wav2vec2-encoder"):
    model = GPTQModel.load(checkpoint, convert_bin=True)
    inputs = model.processor(audio=waveform, sampling_rate=16_000).to(model.model.device)
    output = model(**inputs)
    return output.last_hidden_state, output.extract_features
```

For one second of mono audio, this checkpoint produces 49 frames with 768
contextual features and 512 normalized convolution features each. Calibrate
with one processed waveform per row. GPTQ and plain AWQ pack the four
attention projections and two feed-forward projections per block. The
waveform frontend and position convolution remain dense.

<a id="wav2vec2-ctc"></a>

### Wav2Vec2 and HuBERT CTC

Load `facebook/wav2vec2-base-960h` or
`facebook/wav2vec2-large-robust-ft-libri-960h` with `GPTQModel.load`.
The processor reads 16 kHz mono waveforms and applies the checkpoint's
normalization and attention-mask settings. Tokenicer collapses repeated
frame predictions and removes CTC blanks.

HuBERT uses the same processor interface. The HuBERT Large and X-Large
fine-tuned checkpoints have 24 and 48 encoder blocks. The X-Large release
includes safetensors at its default revision. For Large, select
revision `ba42e7f7a888fd65f7af7849c452e3e7d5216aad` for safetensors.
[HuBERT Large safetensors](https://huggingface.co/facebook/hubert-large-ls960-ft/tree/ba42e7f7a888fd65f7af7849c452e3e7d5216aad) · [HuBERT X-Large](https://huggingface.co/facebook/hubert-xlarge-ls960-ft)

```python
from gptqmodel import GPTQModel

model = GPTQModel.load("facebook/wav2vec2-base-960h")
inputs = model.processor(audio=waveform, sampling_rate=16_000).to(model.model.device)
frames = model.generate(**inputs)
print(model.processor.batch_decode(frames))
```

GPTQ and plain AWQ pack six linears per acoustic encoder block. The
waveform frontend, position convolution, and CTC head stay in floating
point by default. Calibrate with one processed waveform per row.
Processor calls also accept `text` to prepare labels for CTC loss.

### LASR CTC

LASR CTC accepts 16 kHz mono audio. The processor computes log-mel frames
and uses Tokenicer for text. GPTQ and plain AWQ pack eight projections per
encoder block. The convolutional subsampler, depthwise convolutions and CTC
head retain their dense weights.

```python
from gptqmodel import GPTQModel

model = GPTQModel.load("samwell/medasr-ghana")
inputs = model.processor(audio=waveform, sampling_rate=16000).to(model.device)
ids = model.generate(**inputs)
text = model.processor.batch_decode(ids, skip_special_tokens=True)
```

The public Ghana and Ghana v2 checkpoints both use safetensors.
[Ghana](https://huggingface.co/samwell/medasr-ghana) · [Ghana v2](https://huggingface.co/samwell/medasr-ghana-v2)

### Wav2Vec2-BERT classification

Load a `Wav2Vec2BertForSequenceClassification` checkpoint such as
[English digits](https://huggingface.co/dmusingu/muk-english-digits-classification/tree/dcb1d14e3c2d0b0303a56f91721bddfb99d4944b).
Use the audio processor to prepare `input_features` and an `attention_mask`
for padded clips. The classifier returns one set of logits per clip without
a vocabulary or tokenizer. GPTQ and AWQ pack the eight attention and MLP
projections per layer, keeping convolutions, projector and classifier dense.
AWQ uses direct packing without scale folding.

### Wav2Vec2-BERT encoder

Use `"architectures": ["Wav2Vec2BertModel"]` in the checkpoint configuration
for standalone acoustic features. For example, set the `architectures` field
in a local copy of the [English CV16 release](https://huggingface.co/hf-audio/wav2vec2-bert-CV16-en/tree/be3a861666d0d9379e1409e9d9f44fc98e535a1a).
Keep the original safetensors and processor configuration. The encoder
accepts bare or `wav2vec2_bert.`-prefixed weights and skips the CTC head.
It needs no vocabulary or tokenizer.

```python
from gptqmodel import GPTQModel


def encode_speech(checkpoint, waveform):
    model = GPTQModel.load(checkpoint)
    inputs = model.processor(audio=waveform, sampling_rate=16_000).to(model.model.device)
    output = model(**inputs)
    return output.last_hidden_state, output.extract_features
```

For one second of 16 kHz mono audio, CV16 produces 49 normalized input
frames of width 160 in `extract_features` and 25 contextual frames of
width 1024 after the adapter in `last_hidden_state`. GPTQ and plain AWQ
target the four attention and four feed-forward linears per block. Calibrate
with processed waveforms. The projection, relative-key embeddings,
convolutions and adapter stay dense.

### Wav2Vec2-BERT frame classification

Load a checkpoint declaring `Wav2Vec2BertForAudioFrameClassification` with
`add_adapter=false`. Use the audio processor at 16 kHz and pass its
`input_features` and `attention_mask` to the model. Logits retain the padded
frame axis, so use the feature mask when selecting valid predictions.
No text vocabulary is needed.

GPTQ and plain AWQ pack eight projections per block. The classifier and
optional learned layer weights stay dense. CPU checks used a pretrained
English encoder and a seeded head. Task accuracy remains unmeasured.

### Wav2Vec2-BERT speaker embeddings

Load a `Wav2Vec2BertForXVector` checkpoint with `add_adapter=False`.
Use the audio processor on 16 kHz speech and pass `input_features` and
`attention_mask` to the model. Each utterance needs at least two frames
after the time-delay layers. Read `embeddings` for the speaker vector.
GPTQ and plain AWQ pack eight projections per encoder layer and keep
the time-delay network and speaker projections dense.

### Wav2Vec2-BERT CTC

The released CV16 English and Cantonese checkpoints support native CTC
inference, GPTQ, and plain AWQ. The processor accepts 16 kHz mono waveforms
and prepares the checkpoint's stacked log-mel features. Tokenicer handles
transcript encoding and CTC decoding using each checkpoint's vocabulary.
[English release](https://huggingface.co/hf-audio/wav2vec2-bert-CV16-en/tree/be3a861666d0d9379e1409e9d9f44fc98e535a1a) · [Cantonese release](https://huggingface.co/alvanlii/wav2vec2-BERT-cantonese/tree/5644c5d64120b3110af5b4f761d3ffa5c02dd1f0)

```python
from gptqmodel import GPTQModel

model = GPTQModel.load("hf-audio/wav2vec2-bert-CV16-en")
inputs = model.processor(audio=waveform, sampling_rate=16_000).to(model.model.device)
print(model.processor.batch_decode(model.generate(**inputs)))
```

```mermaid
flowchart LR
    A[16 kHz waveform] --> B[Stacked log-mel features and padding mask]
    B --> C[Relative-key Conformer blocks]
    C --> D[Strided adapter and updated frame lengths]
    D --> E[CTC frame IDs]
    E --> F[Tokenicer transcript]
```

GPTQ and plain AWQ pack eight linears per encoder block. The feature projection,
relative-key embeddings, convolution branches, subsampling adapter, and CTC
head stay dense. Calibrate with one processed waveform per row.

### Wav2Vec2-Conformer encoder

To extract acoustic features from a [Conformer CTC release](#wav2vec2-conformer-ctc),
set `"architectures": ["Wav2Vec2ConformerModel"]` in a local copy of
`config.json` alongside the weights and preprocessor configuration. Load the
directory with `model = GPTQModel.load(local_path)`. The original configuration
continues to select the CTC head.

Use `inputs = model.processor(waveforms, sampling_rate=16000)` with mono audio.
Keep the padding mask for clips of different lengths. `model(**inputs)` returns
normalized frontend features in `extract_features` and contextual frames in
`last_hidden_state`. Use the processor batches for calibration. GPTQ and plain
AWQ pack eight projections per block and retain the convolution branches,
BatchNorm statistics and relative or rotary position parameters.

### Conformer keyword spotting

Load [the Speech Commands classifier](https://huggingface.co/juliensimon/wav2vec2-conformer-rel-pos-large-finetuned-speech-commands)
with `GPTQModel.load` and pass 16 kHz waveforms through `model.processor`.
`Wav2Vec2ConformerForSequenceClassification` returns one row of logits per
recording. Pass the processor's attention mask with padded batches to
exclude padding during pooling. No vocabulary is required.

GPTQ and AWQ pack the four attention and four feed-forward projections
per layer. Convolutions, relative position projections and the classification
head remain dense.

### Wav2Vec2-Conformer frame classification

Load a `Wav2Vec2ConformerForAudioFrameClassification` checkpoint with
`model = GPTQModel.load(local_path)`. Pass mono recordings to
`inputs = model.processor(waveforms, sampling_rate=16000)`. Keep the padding
mask when batching different lengths. `model(**inputs).logits` has one row
per acoustic frame, including padding. Ignore padded frames when scoring.

Use processor batches directly for calibration. GPTQ and AWQ pack eight
projections per encoder block and preserve the dense frame classifier and
optional layer weights. No transcript vocabulary is required.

### Wav2Vec2-Conformer speaker embeddings

Load a `Wav2Vec2ConformerForXVector` checkpoint with `GPTQModel.load` and
pass mono 16 kHz waveforms through its audio processor. Read `embeddings`
for one speaker vector per utterance. GPTQ and AWQ pack eight projections
per encoder block and preserve the time-delay network, statistics pooling
and speaker head in floating point. No tokenizer is required.

### Wav2Vec2-Conformer CTC

For acoustic features without transcript decoding, see the [standalone encoder](#wav2vec2-conformer-encoder).

The two Large LibriSpeech releases support native CTC inference, GPTQ, and
plain AWQ. Enable `convert_bin=True` on the first load of the
relative-position release to convert its PyTorch ZIP through DataShoal. The
rotary release ships safetensors with the frequency table that GPT-QModel
preserves in packed checkpoints.
[Relative-position release](https://huggingface.co/facebook/wav2vec2-conformer-rel-pos-large-960h-ft/tree/ca7f36f527f234b3cd4f05ecee30361f971e8e33) · [Rotary release](https://huggingface.co/facebook/wav2vec2-conformer-rope-large-960h-ft/tree/6b36ef01c6443c67ae7ed0822876d091ab50e4aa)

```python
from gptqmodel import GPTQModel

model = GPTQModel.load("facebook/wav2vec2-conformer-rope-large-960h-ft")
inputs = model.processor(audio=waveform, sampling_rate=16_000).to(model.model.device)
print(model.processor.batch_decode(model.generate(**inputs)))
```

16 kHz waveform → convolutional frontend → Conformer encoder → CTC frame IDs → Tokenicer transcript.

Each encoder block packs eight linears across its two feed-forward blocks
and self-attention. Calibrate with one processed waveform per row. The
convolutions, relative key projection, and CTC head keep their floating-point
weights.

### Data2Vec Audio CTC

The released Base and Large LibriSpeech checkpoints use PyTorch ZIP weights.
Pass `convert_bin=True` on the first load to convert them through
DataShoal. GPT-QModel reuses the converted files on subsequent loads.
[Base checkpoint](https://huggingface.co/facebook/data2vec-audio-base-960h) · [Large checkpoint](https://huggingface.co/facebook/data2vec-audio-large-960h)

```python
from gptqmodel import GPTQModel

model = GPTQModel.load("facebook/data2vec-audio-base-960h", convert_bin=True)
inputs = model.processor(audio=waveform, sampling_rate=16_000).to(model.model.device)
print(model.processor.batch_decode(model.generate(**inputs)))
```

The composite processor follows the released attention-mask setting. Pass
`return_attention_mask=True` to request a waveform mask for padded batches.
GPTQ and plain AWQ pack six linears per encoder block. The waveform frontend,
five positional convolutions, and CTC head stay dense.

### Data2Vec Audio classification

Load the [GTZAN classifier](https://huggingface.co/veluchs/data2vec-audio-base-960h-finetuned-gtzan/tree/675cd6e450db1a1fa2d725e393707681d4e0c1a0)
with `GPTQModel.load(path, convert_bin=True)` for the original PyTorch ZIP.
Its `Data2VecAudioForSequenceClassification` architecture selects a
waveform processor without a tokenizer. Pass mono audio to
`model.processor(samples, sampling_rate=16000)` and use
`model(**inputs).logits` for one score per class and recording.
GPTQ and plain AWQ pack six linears per encoder layer. The frontend,
positional convolutions, projector and classifier stay dense.

### Data2Vec Audio frame classification

For `Data2VecAudioForAudioFrameClassification`, use the same 16 kHz waveform
processor as above. Logits have shape `[batch, frames, labels]` and include
padded frames. The frame classifier and optional layer weights stay dense
during GPTQ and plain AWQ. CPU validation used the pretrained base encoder
with a seeded three-label head. Task accuracy remains unverified.

### Data2Vec Audio speaker embeddings

Load a checkpoint with `Data2VecAudioForXVector` weights and a waveform
processor. Pass 16 kHz mono recordings to `model.processor` and read
`model(**inputs).embeddings` for one speaker vector per recording.
GPTQ and plain AWQ pack six linears per encoder layer and keep the
time-delay layers, speaker projection and classifier dense. Validation
used the Base encoder with a seeded head and covered numerical parity
and packed reloads. Speaker verification accuracy remains unmeasured.

### Data2Vec Audio encoder

For frame features, use a local copy of the
[Base checkpoint](https://huggingface.co/facebook/data2vec-audio-base-960h/tree/32331f3123e703528918aa688a9a38232d58c872)
and set `"architectures": ["Data2VecAudioModel"]` in its `config.json`.
Keep `preprocessor_config.json` alongside the weights. Load the directory with
`GPTQModel.load(path, convert_bin=True)` for the original PyTorch ZIP file.
The encoder loads the acoustic weights and ignores the CTC head. It accepts
16 kHz audio through `model.processor` without a tokenizer.
Use `model(**inputs).last_hidden_state` for contextual frames and
`model(**inputs).extract_features` for normalized convolutional features.
GPTQ and plain AWQ pack six linears per layer. The frontend and stacked
positional convolutions remain dense.

### UniSpeech CTC

The Spanish and French UniSpeech releases take 16 kHz audio and produce
phoneme sequences. The tokenizer declared by the saved processor assets is
Tokenicer's phoneme CTC tokenizer. Decoding frame predictions requires the
phoneme vocabulary. Encoding transcripts from raw text additionally uses
the optional `phonemizer` package and its eSpeak-NG backend.
[Spanish checkpoint](https://huggingface.co/microsoft/unispeech-1350-en-168-es-ft-1h) · [French checkpoint](https://huggingface.co/microsoft/unispeech-1350-en-353-fr-ft-1h)

```python
from gptqmodel import GPTQModel

model = GPTQModel.load("microsoft/unispeech-1350-en-168-es-ft-1h", convert_bin=True)
inputs = model.processor(audio=waveform, sampling_rate=16_000).to(model.model.device)
print(model.processor.batch_decode(model.generate(**inputs)))
```

DataShoal converts the released PyTorch ZIP weights and reuses the resulting
safetensors files. GPTQ and plain AWQ quantize six encoder projections per
layer. The waveform frontend, positional convolution, and CTC head stay dense.

```mermaid
flowchart LR
    A["UniSpeech checkpoint"] --> B["Tokenicer phoneme vocabulary"]
    B --> C["Check a non-special phoneme decodes"]
    C --> D["Use the native audio processor"]
    D --> E["Acoustic encoder and CTC frame IDs"]
    E --> F["Tokenicer phoneme decode"]
```

### UniSpeech encoder

To extract features from the [Spanish release](https://huggingface.co/microsoft/unispeech-1350-en-168-es-ft-1h),
set `"architectures": ["UniSpeechModel"]` in a local copy of `config.json`
alongside the checkpoint and preprocessor assets. Load the directory with
`model = GPTQModel.load(local_path, convert_bin=True)`. For a 16 kHz mono
waveform, call `batch = model.processor(waveform, sampling_rate=16000)`,
then `output = model(**batch)`. Each frame has 512 normalized convolution
features in `output.extract_features` and 1,024 contextual features in
`output.last_hidden_state`. This path skips the phoneme tokenizer and CTC
head. GPTQ and plain AWQ pack 144 projections across 24 encoder blocks.

### UniSpeech classification

`UniSpeechForSequenceClassification` returns one vector of class logits per
16 kHz waveform. Supply the attention mask for padded inputs. GPTQ and plain
AWQ pack six projections per encoder layer without folds. The optional layer
weights, projector and classifier stay dense. No tokenizer is required.

Previously classification checkpoints reached CTC validation. Dense and
packed loads now use the same architecture check.

```mermaid
flowchart TD
    A["local_model_loader_for_config and select_model_definition"] --> B{"unispeech_definition architecture"}
    B -->|UniSpeechModel| C["UniSpeechEncoderQModel"]
    C --> D["Wav2Vec2AudioProcessor and UniSpeechModel"]
    B -->|UniSpeechForSequenceClassification| I["UniSpeechClassificationQModel"]
    I --> J["Wav2Vec2AudioProcessor and UniSpeechForSequenceClassification"]
    B -->|Other| E["UniSpeechCTCQModel"]
    E --> F{"DecoderCheckpointLoader accepts the architecture?"}
    F -->|Yes| G["UniSpeechProcessor and UniSpeechForCTC"]
    F -->|No| H["Reject mismatched checkpoint"]
    classDef error fill:#fee,color:#500,stroke:#b00
    class H error
```

### UniSpeech-SAT CTC

UniSpeech-SAT transcribes 16 kHz mono waveforms through the shared CTC
processor. Both verified checkpoints use legacy PyTorch ZIP weights. Pass
`convert_bin=True` to convert them through DataShoal and cache
the safetensors files for later loads. [Base LibriSpeech](https://huggingface.co/microsoft/unispeech-sat-base-100h-libri-ft) · [Large TIMIT](https://huggingface.co/patrickvonplaten/unispeech-sat-large-timit-ft)

```python
from gptqmodel import GPTQModel

model = GPTQModel.load("microsoft/unispeech-sat-base-100h-libri-ft", convert_bin=True)
inputs = model.processor(audio=waveform, sampling_rate=16_000).to(model.model.device)
print(model.processor.batch_decode(model.generate(**inputs)))
```

The Base checkpoint uses group normalization in the waveform frontend and
omits a padding mask by default. Large uses layer normalization and a padding
mask. GPTQ and plain AWQ pack six linears per encoder block. The frontend,
positional convolution, and CTC head stay dense.

### UniSpeech-SAT XVector

Load [Base Plus SV](https://huggingface.co/microsoft/unispeech-sat-base-plus-sv)
with `GPTQModel.load("microsoft/unispeech-sat-base-plus-sv", convert_bin=True)`
to cache the legacy weights as safetensors. Prepare mono waveforms with
`model.processor(audio=waveforms, sampling_rate=16_000, padding=True)`. The
processor preserves sample amplitudes and returns a padding mask. It needs
no transcript or tokenizer.

Use `model(**inputs).embeddings` for one 512-dimensional vector per
utterance. Compare vectors with cosine similarity. For GPTQ and plain AWQ,
calibrate with waveform batches. Both methods pack 72 encoder projections
and keep the waveform frontend, layer weighting, time-delay layers,
statistics pooling and speaker head dense.

### UniSpeech-SAT diarization

Load [Base Plus SD](https://huggingface.co/microsoft/unispeech-sat-base-plus-sd/tree/5aba16d1c7a91748fd0f08d26d57587a426aa765)
with `model = GPTQModel.load("microsoft/unispeech-sat-base-plus-sd", convert_bin=True)`.
Prepare mono audio with
`inputs = model.processor(audio=waveforms, sampling_rate=16_000, padding=True)`.
The processor preserves amplitudes and returns a padding mask. It needs no tokenizer.

`model(**inputs).logits.sigmoid()` gives two independent speaker activity
scores per frame. Each frame spans 400 samples and starts 320 samples after
the previous one. For padded batches, keep only frames that fit within each
original waveform. The two speaker slots are local to the recording.
GPTQ and plain AWQ pack 72 encoder projections. The frontend, learned layer
mixture and frame classifier stay dense.

### UniSpeech-SAT classification

Load [Russian speech emotion recognition](https://huggingface.co/Aniemore/unispeech-sat-emotion-russian-resd/tree/2d35506076e1f431ab103135e62f19793807b09a)
with `GPTQModel.load("Aniemore/unispeech-sat-emotion-russian-resd")`. Pass
16 kHz mono waveforms through the audio processor. The classifier averages
projected frames over valid audio and returns seven logits per clip. GPTQ and
plain AWQ pack the six attention and MLP projections per encoder layer and
keep the projector and classifier dense.

### UniSpeech-SAT encoder

To extract features from [Base Plus SV](https://huggingface.co/microsoft/unispeech-sat-base-plus-sv/tree/a492b4bf41b1bd2fa6e6d07c6eae573b3f711b66),
copy the checkpoint locally and set `"architectures": ["UniSpeechSatModel"]`
in the copy's `config.json`. Load it with
`model = GPTQModel.load(local_path, convert_bin=True)`. The waveform processor
accepts 16 kHz mono audio. Pass its batch to `model(**batch)` for
`extract_features` and `last_hidden_state`. The speaker head is ignored.
GPTQ and plain AWQ pack six projections per block and keep the frontend dense.
The original configuration still loads the XVector head.

<details>
<summary>How UniSpeech-SAT selects an encoder or task head</summary>

Dense and packed loads use the same architecture selector. Previously,
a standalone encoder or sequence classifier reached the CTC architecture check and failed.

```mermaid
flowchart TD
    A["local_model_loader_for_config and select_model_definition"] --> B{"Single architecture in unispeech_sat_definition"}
    B -->|UniSpeechSatModel| K["UniSpeechSatEncoderQModel"]
    K --> L["Wav2Vec2AudioProcessor and UniSpeechSatModel"]
    B -->|UniSpeechSatForSequenceClassification| M["UniSpeechSatSequenceClassificationQModel"]
    M --> N["Wav2Vec2AudioProcessor and UniSpeechSatForSequenceClassification"]
    B -->|UniSpeechSatForAudioFrameClassification| I["UniSpeechSatFrameClassificationQModel"]
    I --> J["Wav2Vec2AudioProcessor and UniSpeechSatForAudioFrameClassification"]
    B -->|UniSpeechSatForXVector| C["UniSpeechSatXVectorQModel"]
    C --> D["Wav2Vec2AudioProcessor and UniSpeechSatForXVector"]
    B -->|Other| E["UniSpeechSatCTCQModel"]
    E --> F{"DecoderCheckpointLoader accepts the architecture?"}
    F -->|Yes| G["UniSpeechSatProcessor and UniSpeechSatForCTC"]
    F -->|No| H["Reject mismatched checkpoint"]
    classDef error fill:#fee,color:#500,stroke:#b00
    class H error
```

</details>

### Fun-ASR-Nano

Transcribe 16 kHz mono waveforms with the published Fun-ASR-Nano-2512
checkpoint. The processor uses the checkpoint's Kaldi log-mel frontend,
low-frame-rate stacking, and Tokenicer's template and tokenizer. Transcription
requests accept Chinese, English, or Japanese language hints, context, and
hotwords. [Fun-ASR-Nano-2512-hf](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512-hf/tree/418ca82f6ae519ef4d16e0510252dfb65923c5e2)

```python
from gptqmodel import PlacementConfig, GPTQModel

model = GPTQModel.load("FunAudioLLM/Fun-ASR-Nano-2512-hf", placement=PlacementConfig(device="cuda:0"))
inputs = model.processor.apply_transcription_request(waveform, language="en").to("cuda:0")
sequences = model.generate(**inputs, max_new_tokens=128)
transcripts = model.processor.batch_decode(
    sequences[:, inputs.input_ids.shape[1]:], skip_special_tokens=True,
)
```

Use processor batches as calibration rows. GPTQ and plain AWQ pack the
28-layer Qwen3 decoder. The SAN-M acoustic encoder, adaptor, and tied text
embedding and output head stay dense.

### Granite Speech 5.0 TurboCTC

Run multilingual CTC transcription with the IBM Granite Speech 5.0 470M
TurboCTC safetensors release. The processor takes 16 kHz waveform arrays
and applies the checkpoint's waveform padding, log-mel and delta features.
Tokenicer decodes the greedy frame IDs.
[Granite Speech 5.0 470M TurboCTC](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc/tree/b8e0718e5b6d70b2e079add8a07c7689c95b89f1)

```python
from gptqmodel import PlacementConfig, GPTQModel

model = GPTQModel.load("ibm-granite/granite-speech-5.0-470m-turboctc", placement=PlacementConfig(device="cuda:0"))
inputs = model.processor(audio=waveform, sampling_rate=16_000, return_tensors="pt").to("cuda:0")
frame_ids = model.generate(**inputs)
print(model.processor.batch_decode(frame_ids, skip_special_tokens=True))
```

Use processor batches as calibration rows. GPTQ and plain AWQ pack eight
projections per acoustic block. The frontend, relative key tables,
convolutional branches, self-conditioning and tied CTC head stay dense.

### OmniASR CTC

The OmniASR CTC 300M v2 safetensors checkpoint accepts batches of 16 kHz mono
waveforms. The processor normalizes each waveform, supplies a padding mask,
and delegates grouped CTC decoding to Tokenicer.
[OmniASR CTC 300M v2](https://huggingface.co/hf-audio/omniasr-ctc-300m-v2/tree/fb9c4942543c9f3dbfa09df7d448618dd47cd1b5)

```python
from gptqmodel import PlacementConfig, GPTQModel

model = GPTQModel.load("hf-audio/omniasr-ctc-300m-v2", placement=PlacementConfig(device="cuda:0"))
inputs = model.processor(audio=waveforms, sampling_rate=16_000).to("cuda:0")
print(model.processor.batch_decode(model.generate(**inputs), skip_special_tokens=True))
```

Use processor batches as calibration rows. GPTQ and plain AWQ pack six
projections per acoustic Transformer layer. The waveform frontend, positional
convolution, and CTC head stay dense by default.

### SEW CTC

Load the Tiny LibriSpeech CTC checkpoint and pass 16 kHz mono waveforms to
the processor. Tokenicer decodes the greedy CTC frame IDs. The published
group-normalized frontend omits the padding mask by default. Pass
`return_attention_mask=True` to use valid-length masks for a right-padded batch.
[SEW Tiny checkpoint](https://huggingface.co/asapp/sew-tiny-100k-ft-ls100h/tree/282405e252aa2b62852aaee7c3f62b2ada94a36f)

```python
from gptqmodel import GPTQModel

model = GPTQModel.load("asapp/sew-tiny-100k-ft-ls100h")
inputs = model.processor(audio=waveform, sampling_rate=16_000).to(model.model.device)
print(model.processor.batch_decode(model.generate(**inputs)))
```

GPTQ and plain AWQ pack six linears per acoustic Transformer layer. The
waveform frontend, strided position convolution, upsampling projection, and
CTC head stay dense. Supply processor batches as calibration rows.

For standalone features, load a checkpoint with `"architectures": ["SEWModel"]`
in `config.json`. To use the Tiny release this way, change that field in a
local copy and pass its directory to `GPTQModel.load`. Both bare weights and
`sew.`-prefixed weights work. The audio processor needs no vocabulary. Read
`model(**inputs).last_hidden_state` for the restored frame sequence. An
incomplete final squeeze window yields zero-padded frames. The standalone
export omits the CTC head and keeps the same six packed projections per layer.

For keyword spotting, load a `SEWForSequenceClassification` checkpoint such as
[SEW Mid](https://huggingface.co/anton-l/sew-mid-100k-ft-keyword-spotting)
with `GPTQModel.load`. For legacy weights, opt in with
`convert_bin=True`. Process waveforms at 16 kHz and
read `model(**inputs).logits` for one prediction per clip. The audio processor
requires no vocabulary. GPTQ and plain AWQ keep the projector and classifier
dense and pack 144 encoder projections on this 24-layer checkpoint.

### SEW-D CTC

For [keyword spotting](https://huggingface.co/anton-l/sew-d-mid-400k-ft-keyword-spotting/tree/e101f125b71e56cf53cf1ffc1c9ae51cfeafa83c),
load the converted safetensors with `SEWDForSequenceClassification` in
`architectures`. Pass 16 kHz waveforms and request `return_attention_mask=True`
for padded audio. Read `model(**inputs).logits` for one prediction per clip.
GPTQ and plain AWQ leave the projector and classifier dense. No vocabulary is required.

The ASAPP Tiny and Mid-K127 safetensors accept 16 kHz mono waveforms. Tokenicer
decodes the greedy CTC frame IDs. Pass `return_attention_mask=True` for a
right-padded batch so decoding retains only the valid acoustic frames.
[Tiny](https://huggingface.co/asapp/sew-d-tiny-100k-ft-ls100h/tree/1966cdcfbd2123ee90b003c2aa6ec6fe204cc4d8) · [Mid-K127](https://huggingface.co/asapp/sew-d-mid-k127-400k-ft-ls100h/tree/4a0ee8aff5e3f1d06fda2907264eda6821a0f5ff)

```python
from gptqmodel import GPTQModel

model = GPTQModel.load("asapp/sew-d-tiny-100k-ft-ls100h")
inputs = model.processor(waveforms, sampling_rate=16_000, return_attention_mask=True)
print(model.processor.batch_decode(model.generate(**inputs.to(model.model.device))))
```

Supply processor batches as calibration rows. GPTQ and plain AWQ pack the
six attention and MLP projections per acoustic Transformer layer. The
waveform frontend, strided position convolution, relative embedding table,
frame restoration projection, and CTC head stay dense.

For standalone acoustic features, set `"architectures": ["SEWDModel"]` in
the `config.json` of a local copy of the Tiny release. Pass its directory
to `GPTQModel.load` and use the same waveform processor. Read
`model(**inputs.to(model.model.device)).last_hidden_state` for the restored
frames. Both bare and `sew_d.`-prefixed weights are supported. The standalone
model uses eager relative attention and loads without a vocabulary or CTC head.

### WavLM CTC

The Base and Base Plus LibriSpeech checkpoints publish PyTorch ZIP weights.
Pass `convert_bin=True` to convert them through DataShoal on the
first load. Later loads reuse the generated safetensors.
[Base checkpoint](https://huggingface.co/patrickvonplaten/wavlm-libri-clean-100h-base/tree/4b5f3af55ea5c6fd93efb929912f3ea6da950474) · [Base Plus checkpoint](https://huggingface.co/patrickvonplaten/wavlm-libri-clean-100h-base-plus/tree/02c289c4471cd1ba4b0ff3e7c304afe395c5026a)

```python
from gptqmodel import GPTQModel

model = GPTQModel.load(
    "patrickvonplaten/wavlm-libri-clean-100h-base-plus",
    convert_bin=True,
)
inputs = model.processor(audio=waveform, sampling_rate=16_000).to(model.model.device)
print(model.processor.batch_decode(model.generate(**inputs)))
```

The processor applies the checkpoint's padding mask to batched 16 kHz mono
waveforms and uses Tokenicer for CTC decoding. GPTQ and plain AWQ pack six
linears per encoder block. The waveform frontend, position convolutions,
shared relative position table, per-layer attention gates, and CTC head stay
dense.

### WavLM encoder

For standalone acoustic features, load a checkpoint whose `config.json`
declares `"architectures": ["WavLMModel"]`. To use the encoder from
[Base Plus SV](#wavlm-xvector), set that field in a separate local copy and
call `model = GPTQModel.load(local_path, convert_bin=True)`. The original
configuration continues to select the speaker head.

Pass 16 kHz mono waveforms to `inputs = model.processor(waveforms, sampling_rate=16000)`
and retain the padding mask. `model(**inputs)` returns normalized convolutional
features in `extract_features` and contextual frames in `last_hidden_state`.
Calibration uses the same processor batches. GPTQ and plain AWQ pack six
attention and MLP projections per block. The frontend, shared relative
position table and per-layer gates stay dense.

### WavLM XVector

Load [WavLM Base Plus SV](https://huggingface.co/microsoft/wavlm-base-plus-sv/tree/feb593a6c23c1cc3d9510425c29b0a14d2b07b1e)
with `GPTQModel.load("microsoft/wavlm-base-plus-sv", convert_bin=True)`.
DataShoal converts the legacy weights once. Pass 16 kHz mono waveforms to
`model.processor(waveforms, sampling_rate=16000)` and keep the padding mask
when batching clips of different lengths. Compare the 512-dimensional
vectors in `model(**inputs).embeddings` with cosine similarity.

For calibration, supply processor batches as rows. GPTQ and plain AWQ pack
the 72 attention and MLP projections in the acoustic encoder. The relative
position gates, learned layer mixture, time-delay network, statistics
pooling and speaker projections stay dense.

### WavLM sequence classification

Load the [Russian emotion classifier](https://huggingface.co/Aniemore/wavlm-emotion-russian-resd/tree/7a4ca18b34adff59b56b451acc7ff44fc43a12dc)
with `model = GPTQModel.load("Aniemore/wavlm-emotion-russian-resd")`. Pass 16 kHz
waveforms through `model.processor` and preserve the attention mask when batching.
The classifier pools valid frames and returns one logit vector per utterance.
GPTQ and plain AWQ pack six projections per encoder layer and keep the relative
position gates, projector and classifier dense. No tokenizer is required.

### WavLM frame classification

Load [WavLM Base Plus SD](https://huggingface.co/microsoft/wavlm-base-plus-sd/tree/5bd86f0662bd55704109a794c6a1b1790ea0f91a)
with `model = GPTQModel.load("microsoft/wavlm-base-plus-sd", convert_bin=True)`.
DataShoal converts the legacy weights once. Pass mono waveforms to
`inputs = model.processor(waveforms, sampling_rate=16000)` and keep the mask
when batching different lengths. Use `model(**inputs).logits.sigmoid()` for
per-frame speaker activity. Both speakers can be active at once. Each
400-sample window advances by 320 samples (20 ms). Ignore trailing frames
that extend into padding. The model assigns two speaker slots within a clip.
Linking identities across clips is up to the caller.

Use processor batches for calibration. GPTQ and plain AWQ pack the same 72
encoder projections as WavLM XVector. The relative position gates, learned
layer mixture and frame classifier stay dense.

### Whisper

Load an audio-to-text release such as `openai/whisper-tiny` or
`openai/whisper-large-v3-turbo` with `GPTQModel.load`. Pass 16 kHz mono
waveforms to the checkpoint processor and use its output for generation.
Multilingual checkpoints accept a language and a transcription or translation
task. To transcribe audio longer than 30 seconds, set `truncation=False` and
`padding="longest"` on the processor and request timestamps during generation.

```python
from gptqmodel import GPTQModel

model = GPTQModel.load("openai/whisper-tiny")
inputs = model.processor(
    audio=waveform, sampling_rate=16_000, return_attention_mask=True, return_tensors="pt",
).to(model.model.device)
tokens = model.generate(**inputs, language="en", task="transcribe")
print(model.processor.batch_decode(tokens, skip_special_tokens=True))
```

GPTQ and plain AWQ pack six self-attention and feed-forward linears per
decoder block. The acoustic encoder and decoder cross-attention stay in
floating point. Use one processor batch per calibration row with
`batch_size=1`. Pass the transcript as `text` when preparing the row or
provide `decoder_input_ids` alongside the acoustic features.

For language identification, load `sanchit-gandhi/whisper-medium-fleurs-lang-id`.
Pass 16 kHz mono waveforms to `model.processor` with `return_tensors="pt"`
and use the resulting `input_features` for calibration and inference. Read
`model.model(input_features=features).logits` and map the highest scoring
class through `model.model.config.id2label`. No tokenizer is needed.
GPTQ and plain AWQ pack six projections per encoder block (144 in this
release). The convolutions, projector and classifier stay in floating point.

| Selection | Previous behavior | Current behavior |
| --- | --- | --- |
| `whisper_definition` sees `WhisperForAudioClassification` | Selected a standalone decoder | Selects the audio encoder and classification head |
| `_save_tokenizer_and_processor` receives a standalone feature extractor | Skipped preprocessing metadata | Saves the feature settings for offline reload |

```mermaid
flowchart TD
    A["whisper_definition(architectures)"] -->|WhisperForAudioClassification| B[WhisperClassifierQModel]
    A -->|WhisperForConditionalGeneration| C[WhisperConditionalQModel]
    A -->|Other| D[WhisperDecoderQModel]
    B --> E["WhisperFeatureExtractor → input_features"]
    E --> F["encoder.layers → projector → classifier"]
    E --> G["_save_tokenizer_and_processor"]
    G --> H["preprocessor_config.json"]
```

### Parakeet

Load the safetensors releases of NVIDIA Parakeet CTC 0.6B and 1.1B, RNN-T
0.6B and 1.1B, or TDT 0.6B v3 with `GPTQModel.load`. Pass 16 kHz mono
waveforms to the processor. The RNN-T and TDT generation outputs include
token durations for timestamp decoding.

```python
from gptqmodel import GPTQModel

model = GPTQModel.load("nvidia/parakeet-tdt-0.6b-v3")
inputs = model.processor(audio=waveform, sampling_rate=16_000, return_tensors="pt")
output = model.generate(**inputs.to(model.model.device), return_dict_in_generate=True)
text, timestamps = model.processor.decode(
    output.sequences, durations=output.durations, skip_special_tokens=True,
)
```

GPTQ and plain AWQ pack eight linears in each FastConformer block. The
relative-position projection, convolutions, and prediction heads stay in
floating point. Use representative processor batches containing
`input_features` and `attention_mask` for calibration. Each row carries its
own batch dimension, and transcripts are optional.

### T5, FLAN-T5, and mT5

For token labeling, load a fine-tuned `T5ForTokenClassification` checkpoint.
Pass token IDs and an attention mask to `model(**inputs)`. The `logits` tensor
has shape `[batch, tokens, labels]`. Select the highest score per token and
exclude padding with the attention mask. The classifier stays dense during
GPTQ and plain AWQ calibration of the encoder.

Load a standalone `T5EncoderModel` checkpoint with `model = GPTQModel.load(path)`.
Tokenize the source with `inputs = model.tokenizer(text, return_tensors="pt")`
and read `model(**inputs).last_hidden_state` for one vector per token.
For GPTQ or plain AWQ calibration, supply source IDs and attention masks.
Each encoder layer packs six projections, or seven with a gated feed-forward
network. Token embeddings, normalization and relative attention bias stay dense.

Load a fine-tuned `T5ForSequenceClassification` checkpoint to read
`model(**inputs).logits`. Each source sequence must have the same positive
number of EOS tokens. The classifier uses the decoder state at the final
source EOS position. Source IDs and attention masks suffice for calibration.
GPTQ and plain AWQ pack decoder projections and keep the classifier dense.

Load conditional generation checkpoints such as `google-t5/t5-small` and
`google/flan-t5-base` through `GPTQModel.load`. The local tokenizer handles
inputs and paired targets. Pass tokenized inputs to `model.generate` for
text-to-text inference.

```python
from gptqmodel import GPTQModel

model = GPTQModel.load("google/flan-t5-base")
inputs = model.tokenizer("translate English to French: The library is near the station.", return_tensors="pt")
tokens = model.generate(**inputs.to(model.model.device), max_new_tokens=32)
print(model.tokenizer.batch_decode(tokens, skip_special_tokens=True))
```

GPTQ and plain AWQ pack the decoder's self-attention, cross-attention, and
feed-forward projections. T5 packs ten linears per block. FLAN-T5 and mT5
pack eleven. The encoder, shared token embedding, learned relative attention
bias, and output head stay in floating point by default.

For calibration, use paired source and target tensors with `input_ids`,
`attention_mask`, and `labels` in each batch. The tokenizer accepts
`text_target` when preparing the pair. Use `-100` for padding positions in
`labels`, and pass `decoder_attention_mask` when supplying a padded decoder
sequence explicitly.

For extractive QA, load a `T5ForQuestionAnswering` checkpoint. Pass source
`input_ids` and `attention_mask` for inference or calibration. The decoder
shifts the source IDs unless you supply `decoder_input_ids` or decoder
embeddings. Read `start_logits` and `end_logits` at decoder positions.
Provide `start_positions` and `end_positions` together for span loss. GPTQ
and plain AWQ pack the decoder projections and keep the span head dense.
CPU parity used T5 Small with a seeded span head. Answer quality requires
a trained head.

For sequence classification, load a fine-tuned `MT5ForSequenceClassification`
checkpoint. Supply source IDs with the same number of EOS tokens in each row.
The classifier uses the final EOS position and stays dense during decoder quantization.

For mT5 token classification, load an `MT5ForTokenClassification` checkpoint.
Supply source IDs and an attention mask. The dense classifier produces one
row of label scores per token. Exclude padding from loss with label `-100`.

For extractive question answering, load an `MT5ForQuestionAnswering` checkpoint.
Supply a question and passage pair to get `start_logits` and `end_logits` at
source positions. The decoder derives shifted input IDs when omitted.

For encoder-only mT5 features, load an `MT5EncoderModel` export and provide
source IDs and attention masks. The returned `last_hidden_state` contains
one vector per token. GPTQ and plain AWQ pack seven projections per gated
encoder layer and keep the embedding, norms and relative bias dense.

For mT5 features, load an `MT5Model` export with its tokenizer. Provide
source and decoder token IDs and read `encoder_last_hidden_state` and
`last_hidden_state`. GPTQ and AWQ pack the decoder projections and retain
the encoder and shared embedding in floating point. For generation, use
`MT5ForConditionalGeneration`.

For `google/mt5-small` and `google/mt5-base`, pass the safetensors revision to
`GPTQModel.load`. The default branches carry legacy ZIP archives with tensor
layouts outside the current converter's row-major support.

| Checkpoint | Safetensors revision |
| --- | --- |
| `google/mt5-small` | [`ac245b7b0958fe4b841d4a8d606664045eaee9a8`](https://huggingface.co/google/mt5-small/tree/ac245b7b0958fe4b841d4a8d606664045eaee9a8) |
| `google/mt5-base` | [`cd38c4262b2b5b92de8c0443cb1e4f0a497f324c`](https://huggingface.co/google/mt5-base/tree/cd38c4262b2b5b92de8c0443cb1e4f0a497f324c) |

For `csebuetnlp/mT5_multilingual_XLSum`, pass `convert_bin=True`
on the first load to convert and cache its original weights.

### Switch Transformers

Load the published Switch-base-8 checkpoint with `convert_bin=True` for the
first load. DataShoal converts its PyTorch ZIP weights to safetensors for
reuse. Tokenicer prepares text inputs and decodes the output tokens.
[Switch-base-8 checkpoint](https://huggingface.co/google/switch-base-8/tree/92fe2d22b024d9937146fe097ba3d3a7ba146e1b)

```python
from gptqmodel import GPTQModel

model = GPTQModel.load("google/switch-base-8", convert_bin=True)
inputs = model.tokenizer("The train arrives at <extra_id_0> in the morning.", return_tensors="pt")
tokens = model.generate(**inputs.to(model.model.device), max_new_tokens=16)
print(model.tokenizer.batch_decode(tokens, skip_special_tokens=True))
```

Use paired source and target tensors (`input_ids`, `attention_mask`, and
`labels`) for calibration. Include a range of target tokens to cover the
routed feed-forward experts. GPTQ and plain AWQ pack decoder self-attention,
cross-attention, and selected feed-forward linears. The encoder, router,
relative-position bias, and tied token embedding and output head remain
dense.

For encoder and decoder features, load a checkpoint declaring
`"architectures": ["SwitchTransformersModel"]`. Supply `input_ids`,
`attention_mask`, and `decoder_input_ids`. Read
`output.encoder_last_hidden_state` for source tokens and
`output.last_hidden_state` for decoder tokens. Both have width 768 on
Switch-base-8. This model omits the vocabulary projection and retains
the same decoder quantization plan. Of its 204 eligible linear layers,
96 belong to the routed experts.

```mermaid
flowchart LR
    A[Switch checkpoint] --> B[Encoder and decoder]
    B --> C[SwitchTransformersModel hidden states]
    B --> D[Conditional generation vocabulary projection]
    D --> E[Token logits]
```

The router selects one expert per token. Within each sequence, it accepts
assignments up to each expert's capacity in token order. An overflow token
receives a zero feed-forward update and retains its residual. A cached
continuation counts assignments among its new decoder positions. A full
prefix replay counts all positions supplied in that call.

### UMT5

For `UMT5ForQuestionAnswering`, tokenize question and context together and
pass `input_ids` and `attention_mask` for calibration and inference. By default
the model shifts the source IDs for the decoder so that `start_logits` and
`end_logits` align with source positions. Restrict candidate spans to context
tokens. Only the decoder projections are packed.

For `UMT5ForTokenClassification`, use `input_ids` and `attention_mask`
for calibration and inference. GPTQ and AWQ pack seven projections per
encoder layer and keep the classifier in floating point. Read per-token
class scores from `logits`. Set labels to `-100` to exclude tokens from loss.

For `UMT5ForSequenceClassification`, pass `input_ids` and `attention_mask`
for calibration and inference. Include the same positive number of EOS tokens
in every example. The model shifts the source IDs to form decoder inputs
and classifies the decoder state at the final source EOS position. Read
class scores from `logits`. The classification head stays in floating point.

For standalone `UMT5EncoderModel` checkpoints, supply `input_ids` and
`attention_mask` for calibration and inference. GPTQ and AWQ pack seven
linear projections per encoder layer and retain the relative attention biases
in floating point. Read token features from `last_hidden_state`.

For `UMT5Model` checkpoints, supply `input_ids` and `decoder_input_ids` with
their respective attention masks. Read encoder features from
`encoder_last_hidden_state` and decoder features from `last_hidden_state`.
Use `UMT5ForConditionalGeneration` checkpoints for generation.

UMT5 uses a learned relative attention bias table in each encoder and decoder
self-attention layer. For encoder-decoder checkpoints, GPTQ and plain AWQ
pack eleven decoder linears per block
using the same paired source and target calibration as T5. The encoder and
each layer's bias table stay in floating point.

Load `google/umt5-small` or `google/umt5-base` with
`convert_bin=True` on the first load. GPT-QModel recognizes their
`UMT5ForConditionalGeneration` architecture and reuses the converted weights
on subsequent loads.

### Longformer

For `LongformerForMultipleChoice`, pair a prompt with each candidate and use
`[batch, choices, tokens]` inputs during calibration and inference. Tokens
after the paired separator receive global attention by default. Supply an
explicit mask to change which tokens can read the entire sequence.

For extractive question answering, pass a question and context pair to
`LongformerForQuestionAnswering`. With standard three-separator tokenization,
tokens before the first separator receive global attention. Supply an explicit
`global_attention_mask` for custom input layouts or precomputed embeddings.

For token classification, load `LongformerForTokenClassification` and pass
`global_attention_mask` when selected tokens need full-document context.
By default the classifier uses only local windows and scores each token.

For sequence classification, load `LongformerForSequenceClassification`.
The first token receives global attention by default. Pass an explicit
`global_attention_mask` to override that choice during calibration and inference.

For masked-token prediction, use a `LongformerForMaskedLM` checkpoint with its
vocabulary projection. The original Longformer Base configuration omits
`architectures`. Set it to `["LongformerForMaskedLM"]` in the local export
to select the prediction head. The projection stays in floating point.

Load a standalone `LongformerModel` export of [Longformer Base](https://huggingface.co/allenai/longformer-base-4096)
with its pooler and tokenizer. Pass `attention_mask` for valid tokens and
`global_attention_mask` for tokens that attend across the entire document.
GPTQ and AWQ pack the local query, key and value projections, the shared
attention output and both feed-forward projections. The separate global
projections remain in floating point.

### LongT5

For encoder and decoder features, load a standalone `LongT5Model` checkpoint
with `GPTQModel.load`. Pass `input_ids`, `attention_mask` and
`decoder_input_ids` to the model. Read `encoder_last_hidden_state` for the
source and `last_hidden_state` for the target. This variant omits the
language modeling head. Use the conditional generation checkpoint to
generate text.

LongT5 uses the checkpoint's `encoder_attention_type` to select local or
transient-global attention. Both use the native T5 decoder and the same paired
source and target calibration as T5. GPTQ and plain AWQ pack the decoder's
attention and feed-forward linears. The encoder stays in floating point.

```mermaid
flowchart LR
    A["Encoder tokens"] --> B["Local attention windows"]
    A -->|Transient-global| C["Pool tokens into global blocks"]
    C --> D["Encoder attention"]
    B --> D
    D --> E["T5 decoder cross-attention"]
```

Load `google/long-t5-local-base` and `google/long-t5-tglobal-large` directly from
their safetensors. For `google/long-t5-tglobal-base`, set
`convert_bin=True` on the first load to convert and cache its legacy
ZIP weights.

### FSMT translation

Use the native FSMT port with the published
[WMT19 English-to-German checkpoint](https://huggingface.co/facebook/wmt19-en-de).
Install `gptqmodel[moses]` to enable Tokenicer's FSMT provider, which reads
the two vocabulary files and the shared BPE merges.

```python
from gptqmodel import GPTQModel

model = GPTQModel.load("facebook/wmt19-en-de")
batch = model.tokenizer("The train leaves at nine.", return_tensors="pt").to(model.model.device)
translation = model.tokenizer.decode(model.generate(**batch)[0], skip_special_tokens=True)
```

Use paired source and target texts for calibration and include
`decoder_input_ids` when supplying already tokenized tensors. GPTQ and plain
AWQ pack ten decoder projections per layer. The post-norm encoder, position
tables and tied embedding and output weights stay dense.

```mermaid
flowchart LR
    A["Tokenicer FSMT source encoding"] --> B["FSMTEncoder"]
    B --> C["FSMTDecoder cross-attention"]
    C --> D["Tied LM head and beam search"]
    D --> E["Tokenicer FSMT target decoding"]
```

## Marian OPUS-MT

Load the published safetensors for `Helsinki-NLP/opus-mt-fr-en` or
`Helsinki-NLP/opus-mt-tc-big-en-fr` with `GPTQModel.load`. Pass source
text to the checkpoint tokenizer and decode the generated target tokens
with the same tokenizer. Multilingual OPUS-MT checkpoints use a source
prefix such as `>>fr<<` to select the target language.

```python
from gptqmodel import GPTQModel

model = GPTQModel.load("Helsinki-NLP/opus-mt-fr-en")
inputs = model.tokenizer("Le train arrive à midi.", return_tensors="pt").to(model.model.device)
tokens = model.generate(**inputs, max_new_tokens=48)
print(model.tokenizer.batch_decode(tokens, skip_special_tokens=True))
```

GPTQ and plain AWQ pack ten linears per translation decoder block. The
encoder, embeddings, sinusoidal positions, and output head stay in
floating point by default. Use the tokenizer's `text_target` argument
to prepare paired source and target tensors for calibration.

```mermaid
flowchart LR
    A["GPTQModel.load"] --> B["Marian checkpoint architecture"]
    B -->|"MarianMTModel"| C["MarianTranslationQModel"]
    B -->|"MarianForCausalLM"| D["MarianQModel"]
    C --> E["Paired source and target calibration"]
    D --> F["Standalone decoder calibration"]
```

For releases that publish pre-ZIP PyTorch weights, such as the original
`Helsinki-NLP/opus-mt-en-de`, provide a safetensors export of the same
checkpoint and its tokenizer assets.

### LED long-document summarization

Load the [AllenAI LED Base MS² safetensors](https://huggingface.co/allenai/led-base-16384-ms2)
or [LED Base Book Summary](https://huggingface.co/pszemraj/led-base-book-summary)
for encoder-decoder summarization. The encoder attends to nearby tokens in
blocks and has separate projections for selected global queries. These
releases support up to 16,384 source tokens. Tokenicer loads the checkpoint
tokenizer.

```python
import torch
from gptqmodel import PlacementConfig, GPTQModel

model = GPTQModel.load("allenai/led-base-16384-ms2", placement=PlacementConfig(device="cuda:0"))
batch = model.tokenizer("The council approved funds to repair the bridge.", return_tensors="pt").to("cuda:0")
batch["global_attention_mask"] = torch.zeros_like(batch["attention_mask"])
batch["global_attention_mask"][:, 0] = 1
tokens = model.generate(**batch, max_new_tokens=32)
summaries = model.tokenizer.batch_decode(tokens, skip_special_tokens=True)
```

Keep `global_attention_mask` aligned with the source rows. A value of one
selects a global token, and a zero in `attention_mask` excludes padding
from both attention branches. For calibration, supply Tokenicer source tensors
with `labels` or `decoder_input_ids`.
GPTQ and plain AWQ quantize the decoder's self-attention, cross-attention,
and MLP projections. The sparse encoder, tied embeddings, and output head
stay dense.

### LED question answering

Load an `LEDForQuestionAnswering` checkpoint with `GPTQModel.load`. Pass
`input_ids`, `attention_mask` and an aligned `global_attention_mask` to
`model.model(**inputs)`. The result contains `start_logits` and `end_logits`
for each decoder position. The decoder shifts source IDs by one position
unless you supply `decoder_input_ids`. Provide `start_positions` and
`end_positions` together to compute the span loss.

GPTQ and plain AWQ use the same decoder projections as summarization and
keep the span head dense. CPU verification used LED Base Book Summary with
a seeded span head to check numerical parity. Answer quality requires a
trained span head.

### Pegasus-X long-document summarization

Load [Google Pegasus-X Base](https://huggingface.co/google/pegasus-x-base)
through `GPTQModel.load`. The original release contains a legacy PyTorch ZIP
checkpoint, so set `convert_bin=True` to convert it once with
DataShoal. Tokenicer loads the released tokenizer. The
[Base arXiv](https://huggingface.co/google/pegasus-x-base-arxiv) fine-tune has
the same vocabulary and publishes only its weights and configuration.
For that checkpoint, place the original Base tokenizer assets in the local
arXiv checkpoint directory before loading it.

```python
from gptqmodel import PlacementConfig, GPTQModel

model = GPTQModel.load("google/pegasus-x-base", convert_bin=True, placement=PlacementConfig(device="cuda:0"))
batch = model.tokenizer("The park board approved a wetland restoration plan.", return_tensors="pt").to("cuda:0")
ids = model.generate(**batch, max_new_tokens=32)
summaries = model.tokenizer.batch_decode(ids, skip_special_tokens=True)
```

The source can contain up to 16,384 tokens. Each text token attends to the
tokens in its local block and to the learned global tokens. The global tokens
attend to all visible source tokens and each other. Every other layer shifts
the block boundaries by half a block. Only the text stream goes to the
decoder. GPTQ and plain AWQ pack the decoder's self-attention, cross-attention,
and MLP projections. Provide source tensors with `labels` or
`decoder_input_ids` for calibration.

```mermaid
flowchart LR
    A["Source IDs and padding mask"] --> B["PegasusXEncoder"]
    G["Learned global tokens"] --> B
    B --> C["Staggered block and global attention"]
    C --> D["Text memory at source length"]
    D --> E["PegasusXDecoder with self and cross KV cache"]
    F["Decoder prefix or shifted labels"] --> E
    E --> H["Vocabulary logits"]
```

### mBART translation

Load the published safetensors for `facebook/mbart-large-en-ro` or
`facebook/mbart-large-50-many-to-many-mmt` with `GPTQModel.load`. Set the
source language on the tokenizer. For original mBART, pass the target
language token as `decoder_start_token_id`. For mBART-50, pass it as
`forced_bos_token_id`.

```python
from gptqmodel import GPTQModel

model = GPTQModel.load("facebook/mbart-large-50-many-to-many-mmt")
tokenizer = model.tokenizer
tokenizer.tokenizer.src_lang = "en_XX"
target = tokenizer.tokenizer.convert_tokens_to_ids("fr_XX")
inputs = tokenizer("The train arrives at noon.", return_tensors="pt").to(model.model.device)
tokens = model.generate(**inputs, forced_bos_token_id=target, max_new_tokens=48)
print(tokenizer.batch_decode(tokens, skip_special_tokens=True))
```

GPTQ and plain AWQ pack ten linears per translation decoder block. The
encoder, shared embedding, learned positions, and output head stay in
floating point by default. Set `tgt_lang` on the tokenizer and pass
`text_target` to prepare paired source and target calibration tensors.

#### mBART sequence classification

Load a checkpoint with `architectures` set to `["MBartForSequenceClassification"]`
and trained `classification_head` weights. Use `model = GPTQModel.load(path)`,
set `model.tokenizer.tokenizer.src_lang`, then pass the source tokens and
attention mask to `model(**inputs).logits`. Each sequence in a batch needs
the same positive number of EOS tokens. The classifier uses the decoder
state at the last source EOS position, including when a language tag follows.

For GPTQ or plain AWQ, calibrate with source-only tokenizer outputs.
Each decoder block contributes four self-attention projections, four
cross-attention projections and two feed-forward projections. The encoder,
shared token table and classifier stay dense.

| Checkpoint architecture | Previous route | Current route |
| --- | --- | --- |
| `MBartForQuestionAnswering` | Standalone decoder | Shared mBART encoder and decoder, then start and end scores |
| `MBartForSequenceClassification` | Standalone decoder | Shared mBART encoder and decoder, then EOS pooling and classification |
| `MBartForConditionalGeneration` | Translation | Shared mBART encoder and decoder, then vocabulary projection |
| `MBartForCausalLM` | Standalone decoder | Standalone decoder |

#### mBART extractive question answering

Load a checkpoint declaring `MBartForQuestionAnswering` with trained
`qa_outputs` weights. Set the source language on the tokenizer and encode
the question and context in the format used for training. With
`result = model(**inputs)`, read `result.start_logits` and `result.end_logits`
for a score at each decoder position. Restrict candidate spans to context tokens.

Without explicit decoder inputs, mBART moves the final non-padding source
token to the beginning and shifts the remaining tokens right. This preserves
the source sequence length. Source-only calibration uses the same shift.
GPTQ and plain AWQ pack ten projections per decoder block and leave the
encoder, shared embeddings and span head dense.

### M2M100 and dense NLLB

Load `facebook/m2m100_418M` or `facebook/nllb-200-distilled-600M` with
`convert_bin=True` on the first load to convert and cache their
original ZIP weights. Set the source language on the tokenizer and pass
the target language token as `forced_bos_token_id`.

```python
from gptqmodel import GPTQModel

model = GPTQModel.load("facebook/nllb-200-distilled-600M", convert_bin=True)
tokenizer = model.tokenizer
tokenizer.tokenizer.src_lang = "eng_Latn"
target = tokenizer.tokenizer.convert_tokens_to_ids("fra_Latn")
inputs = tokenizer("The train arrives at noon.", return_tensors="pt").to(model.model.device)
tokens = model.generate(**inputs, forced_bos_token_id=target, max_new_tokens=48)
print(tokenizer.batch_decode(tokens, skip_special_tokens=True))
```

For M2M100, use language codes such as `"en"` and get the target token
with `tokenizer.tokenizer.get_lang_id("fr")`.

GPTQ and plain AWQ pack ten linears per decoder block. The encoder and
shared embeddings stay in floating point. Use paired source and target
calibration rows as for T5.


### Kyutai Speech-to-Text

The native port supports the released [Kyutai STT 2.6B English checkpoint](https://huggingface.co/kyutai/stt-2.6b-en-trfs/tree/005de8e7800698a4c9963a5ac000e185b410c2f5). It accepts 24 kHz mono audio and uses Tokenicer to decode transcript tokens.

```python
from gptqmodel import PlacementConfig, GPTQModel

model = GPTQModel.load("kyutai/stt-2.6b-en-trfs", placement=PlacementConfig(device="cuda:0"))
batch = model.processor(waveform_24khz, sampling_rate=24000, return_tensors="pt").to(model.model.device)
tokens = model.generate(**batch)
transcript = model.processor.batch_decode(tokens[:, 1:].cpu(), skip_special_tokens=True)
```

The processor adds the release's initial silence and trailing delay. The Mimi codec encodes
audio frames, and the temporal decoder sums each frame's codebook embeddings with its text
token embedding. For single-recording streaming, pass complete, processor-padded
waveform blocks with shape `[1, 1, samples]` to `model.model.generate_stream(blocks)`.
Each block has a sample count divisible by 1,920. The decoder and Mimi encoder keep
separate bounded attention caches, and convolution history belongs to the stream.

GPTQ and plain AWQ pack the decoder's 288 attention and feed-forward projections.
The Mimi codec, joint embedding and independently stored text head stay dense.
Pass processor outputs as calibration rows to `CalibrationConfig`. For teacher-forced
calibration, include one text ID per complete codec frame, starting with BOS.

### NVIDIA Nemotron ASR Streaming

The [English 0.6B release](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b)
takes 16 kHz mono speech. GPTQ and AWQ pack the acoustic encoder's attention
and feed-forward projections. The subsampler, relative-key projections,
convolutions, LSTM predictor, and joint network stay dense. Calibrate with
batches from the processor. Transcripts are optional.

```python
from gptqmodel import GPTQModel, SDPAttn

model = GPTQModel.load("nvidia/nemotron-speech-streaming-en-0.6b", attn=SDPAttn())
batch = model.processor(waveform, sampling_rate=16000, return_tensors="pt").to(model.model.device)
result = model.generate(**batch)
texts = model.processor.batch_decode(result.sequences, skip_special_tokens=True)
```

For streaming, supply an iterator of mel tensors with shape
`[batch, mel_frames, 128]` and pass the matching `num_lookahead_tokens` to
`model.generate`. The released lookaheads are 13, 6, 1, and 0 encoder frames.
The first chunk requires `1 + 8 * lookahead` mel frames. Later chunks require
`8 * (lookahead + 1)` mel frames each. Pad the final chunk to the same size.
The processor exposes the chunk sizes in both frames and samples. Use a
centered first chunk and overlap subsequent raw audio windows by
`n_fft - hop_length` samples. Generation processes each chunk as the iterator
supplies it. The acoustic K/V and convolution states retain bounded context.

### Wav2Vec2 XVector

Load the [SUPERB speaker verification checkpoint](https://huggingface.co/anton-l/wav2vec2-base-superb-sv/tree/eb0be47779dda10620d068ab579fca970ee7e417)
with `model = GPTQModel.load("anton-l/wav2vec2-base-superb-sv", convert_bin=True)`.
Pass 16 kHz mono recordings to `model.processor` and use
`model(**inputs).embeddings` for speaker comparisons. Include the attention
mask when padding a batch. GPTQ and plain AWQ pack six projections per
encoder layer and preserve the time-delay network and speaker head in
floating point. No tokenizer is required.

### Wav2Vec2 frame classification

Load a `Wav2Vec2ForAudioFrameClassification` checkpoint with a waveform
processor. For the [Japanese speech diarization release](https://huggingface.co/Ivydata/wav2vec2-large-speech-diarization-jp/tree/adeb5b68b9a335035d90c81f1d36f27cb4c2270c),
convert the legacy weights with DataShoal and supply a local
`preprocessor_config.json`. We tested normalized 16 kHz mono audio with
attention masks. GPTQ and AWQ pack six projections per encoder block and
keep the frame classifier dense. Logits include padded frames.

### Wav2Vec2 keyword spotting

Load the [SUPERB keyword classifier](https://huggingface.co/superb/wav2vec2-base-superb-ks/tree/372e0486cd83e6f0c05c20a27262e9ca09450d24)
with `model = GPTQModel.load("superb/wav2vec2-base-superb-ks", convert_bin=True)`.
DataShoal converts the released PyTorch ZIP weights to safetensors once.
Pass 16 kHz mono samples to `inputs = model.processor(waveform, sampling_rate=16000)`.
Read the predicted label with `model.model.config.id2label[model(**inputs).logits.argmax(-1).item()]`
for a single clip. The classifier pools valid frames into 12 command, silence
and unknown scores. It uses no transcript tokenizer.

For calibration, supply one processor result per clip. GPTQ and plain AWQ
pack six projections in each of the 12 encoder blocks. The convolutional
frontend, layer weights, projector and classifier stay dense.

### Audio Spectrogram Transformer

The [MIT AudioSet checkpoint](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593/tree/f826b80d28226b62986cc218e5cec390b1096902)
classifies 16 kHz mono audio across 527 sound categories. Supply at least
400 samples per waveform. The processor pads or truncates log mel features
to 1,024 frames and normalizes them with the released AudioSet statistics.

To extract features, set `architectures` to `["ASTModel"]` in a local copy
of the checkpoint’s `config.json` and pass that directory to `GPTQModel.load`.
The encoder omits the classification head and returns `last_hidden_state`
with shape `(batch, 1214, 768)`. Its `pooler_output` averages the normalized
classification and distillation tokens. Quantized exports preserve this selection.

```python
from gptqmodel import PlacementConfig, GPTQModel

model = GPTQModel.load("MIT/ast-finetuned-audioset-10-10-0.4593", placement=PlacementConfig(device="cpu"))
inputs = model.processor(audio=waveform, sampling_rate=16000)
scores = model(**inputs).logits.sigmoid()
```

For calibration, pass a list of processor output dictionaries with batch
size one. GPTQ and plain AWQ pack six projections in each of 12 encoder
blocks. The patch convolution, learned embeddings, layer norms and
classification head keep their dense weights.

### Audio Flamingo 3

GPT-QModel supports audio-conditioned text generation from NVIDIA's Audio Flamingo 3
base checkpoint. The Whisper-style encoder consumes 16 kHz mono waveforms in
30-second windows. Tokenicer renders the released chat template and encodes the
text. A request packs one recording per prompt and keeps up to 600 seconds of audio.
[Pinned NVIDIA release](https://huggingface.co/nvidia/audio-flamingo-3-hf/tree/7d4bae64ee29878af6504ae6f6bb3e40492838ad)

```python
import torch
from gptqmodel import PlacementConfig, DtypeConfig, GPTQModel

model = GPTQModel.load(
    "nvidia/audio-flamingo-3-hf", placement=PlacementConfig(device="cuda"), dtypes=DtypeConfig(compute=torch.bfloat16),
)
batch = model.processor.apply_transcription_request(samples, sampling_rate=16_000)
output = model.generate(**batch.to(model.model.device), max_new_tokens=128, use_cache=True)
transcript = model.processor.batch_decode(output[:, batch.input_ids.shape[1]:], skip_special_tokens=True)
```

Pass processor batches through `CalibrationConfig(dataset=batches)` to
quantize the 196 Qwen2 decoder projections with GPTQ or plain AWQ. The Whisper
encoder, audio projector, input embedding, and language-model head remain dense.
This port covers the base audio-to-text checkpoint.

```mermaid
flowchart LR
    A["AudioFlamingo3Processor"] --> B["Speech windows and valid mel frames"]
    A --> C["Tokenicer prompt with audio positions"]
    B --> D["Whisper encoder and audio projection"]
    C --> E["Validate audio positions"]
    D --> E
    E --> F["Qwen2 text generation"]
    E -->|Count mismatch| G["ValueError"]
```

### Music Flamingo

GPT-QModel supports audio-conditioned text generation, GPTQ, and plain AWQ for
[NVIDIA Music Flamingo 2601](https://huggingface.co/nvidia/music-flamingo-2601-hf/tree/6b5be086d52f65a1e204cb0faf70bf54e2741ecd).
The processor accepts one 16 kHz mono recording per prompt and keeps up to
1,200 seconds in 30-second windows. Tokenicer renders the released chat template
and encodes the audio boundary and content tokens. Audio times restart for each
recording, including when a batch contains clips of different lengths.

```python
import torch
from gptqmodel import PlacementConfig, DtypeConfig, GPTQModel

model = GPTQModel.load(
    "nvidia/music-flamingo-2601-hf", placement=PlacementConfig(device="cuda"), dtypes=DtypeConfig(compute=torch.bfloat16),
)
conversation = [{"role": "user", "content": [
    {"type": "audio", "audio": samples},
    {"type": "text", "text": "Describe the sound in one short sentence."},
]}]
batch = model.processor.apply_chat_template(
    conversation, tokenize=True, return_dict=True, add_generation_prompt=True,
)
tokens = model.generate(**batch.to(model.model.device), max_new_tokens=64, use_cache=True)
texts = model.processor.batch_decode(tokens[:, batch.input_ids.shape[1]:], skip_special_tokens=True)
```

Pass processor batches through `CalibrationConfig(dataset=batches)` to quantize
the 196 Qwen2 decoder projections. The Whisper encoder, audio projector, text
embedding and language-model head remain dense.

```mermaid
flowchart LR
    A["Waveform windows"] --> B["Whisper encoder and pooling"]
    C["Tokenicer prompt with bounded audio spans"] --> D["Assign pooled windows to clip spans"]
    B --> D
    D --> E["Rotate frames using clip-relative time"]
    E --> F["Audio projector"]
    F --> G["Insert audio at content marker positions"]
    C --> G
    G --> H["Qwen2 text generation"]
    D -->|Span mismatch| I["ValueError"]
```

### Voxtral Realtime

GPT-QModel loads the standard safetensors release of
[Voxtral Mini 4B Realtime 2602](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602).
The processor accepts mono 16 kHz waveform samples and uses Tokenicer for the
released Tekken tokenizer. GPTQ and plain AWQ quantize the language decoder.
The causal audio encoder, audio projector, delay gates and tied embedding stay
dense. Calibration accepts a list of processor batches from separate speech clips.

```python
from gptqmodel import GPTQModel, HubConfig, SDPAttn

model = GPTQModel.load("/path/to/checkpoint", hub=HubConfig(offline=True), attn=SDPAttn())
processor = model.processor
batch = processor(waveform, sampling_rate=16000)
tokens = model.generate(**batch)
print(processor.batch_decode(tokens[:, batch.input_ids.shape[-1]:], skip_special_tokens=True))
```

For a single recording, pass an iterator of processed audio chunks to
`model.generate_stream(chunks)`. The first chunk takes
`processor.num_samples_first_audio_chunk` samples and produces the prefill
prompt. With the released processor the second chunk starts at sample 8,760;
every later chunk advances by `processor.raw_audio_length_per_tok` (1,280)
samples. Each follow-up chunk takes `processor.num_samples_per_audio_chunk`
(1,680) samples. Set `is_streaming=True` for every chunk and
`is_first_audio_chunk=False` for the follow-ups. Append silence at the end so
the delayed transcript can finish. The iterator yields one greedy token per
audio step and stops at EOS or when chunks run out. Decode accumulated token
IDs through the processor.

### VibeVoice ASR

`vibevoice_asr` supports Microsoft's published VibeVoice ASR checkpoint for
speaker-attributed transcription with segment timestamps. Pass mono 24 kHz
waveforms to the processor. A batch can contain different clip lengths. The
processor applies the released waveform normalization and uses the Tokenicer
chat template to create the corresponding audio slots. An optional `prompt`
adds transcription context such as names or vocabulary.

```python
from gptqmodel import PlacementConfig, GPTQModel

model = GPTQModel.load("microsoft/VibeVoice-ASR-HF", placement=PlacementConfig(device="cuda:0"))
batch = model.processor.apply_transcription_request(waveform, sampling_rate=24000)
ids = model.generate(**batch, sample=False, max_new_tokens=256)
segments = model.processor.decode(ids[:, batch.input_ids.shape[-1]:], return_format="parsed")
```

The acoustic and semantic encoders retain their causal convolution history
between waveform chunks. Both encoders, their projectors, the embedding table
and the separate transcript head use dense weights. GPTQ and plain AWQ pack
the 196 attention and MLP projections of the Qwen2 decoder. Supply
processor-prepared tensors as calibration rows. The `sample=False` option
makes the acoustic latent deterministic.

```mermaid
flowchart LR
    A[Mono waveform] --> B["VibeVoiceAsrProcessor"]
    B --> C["Normalized samples and padding mask"]
    B --> D["Tokenicer prompt with audio slots"]
    C --> E["Causal acoustic and semantic encoders"]
    E --> F["Sum the projected audio frames"]
    F --> G["Fill audio slots"]
    D --> G
    G --> H["Qwen2 decoder with KV cache"]
    H --> I["Tokenicer transcript and speaker segments"]
    G -->|Counts differ by row| J[ValueError]
    classDef error fill:#fce8e6,stroke:#b42318,color:#7a271a
    class J error
```

[Published VibeVoice ASR checkpoint](https://huggingface.co/microsoft/VibeVoice-ASR-HF/tree/f22241c2062b3b25272bf117397e03d73381037a)


## MMS VITS speech synthesis

The native single-speaker VITS port supports the stochastic duration and
HiFi-GAN geometry in the [MMS English checkpoint](https://huggingface.co/facebook/mms-tts-eng).
Tokenicer reads the published character inventory and normalization options.

```python
import torch
from gptqmodel import EagerAttn, GPTQModel

model = GPTQModel.load("facebook/mms-tts-eng", attn=EagerAttn())
batch = model.tokenizer("The sky is clear today.", return_tensors="pt").to(model.model.device)
with torch.inference_mode():
    result = model(**batch)
waveform = result.waveform[0, :result.sequence_lengths[0]]
sampling_rate = model.model.config.sampling_rate
```

GPTQ and plain AWQ pack the 24 text attention projections. The convolutional
feed-forward network, position weights, stochastic duration flow, posterior
weights, and waveform decoder stay dense. Eager attention applies the
relative key and value terms.

```mermaid
flowchart LR
    A["Tokenicer character IDs"] --> B["VitsEncoder relative attention"]
    B --> C["VitsDuration and latent prior"]
    C --> D["VitsLatentFlow"]
    D --> E["VitsVocoder waveform"]
```

### SigLIP2 text encoder

Use the `text_config` object from [SigLIP2 Base NaFlex](#siglip2-base-naflex)
as a local `config.json` with `architectures` set to `["Siglip2TextModel"]`.
Supply the text weights with or without the `text_model.` prefix. Pass
pretokenized `input_ids` and `attention_mask` tensors from Tokenicer, preserving
the final position used for pooling. GPTQ and plain AWQ keep the output
projection and token embeddings dense.

### SigLIP2 vision encoder

For standalone NaFlex features, copy the [SigLIP2 Base NaFlex](#siglip2-base-naflex)
checkpoint locally and replace `config.json` with its `vision_config` object.
Set `architectures` to `["Siglip2VisionModel"]` and keep the image processor
configuration and vision weights. Pass the processor’s `pixel_values`,
`pixel_attention_mask` and `spatial_shapes` together during calibration and
inference. GPTQ and plain AWQ pack the encoder projections and leave the
attention pooling head dense.

### SigLIP2 Base NaFlex

Load [Google SigLIP2 Base NaFlex](https://huggingface.co/google/siglip2-base-patch16-naflex/tree/b53b807d3a2d5e2b3911292f2d69e5341cdc064c)
with `model = GPTQModel.load("google/siglip2-base-patch16-naflex", placement=PlacementConfig(device="cpu"))`.
For image and text scoring, pass an RGB image and candidate captions to
`inputs = model.processor(images=image, text=captions, return_tensors="pt")`.
Read `model.model(**inputs).logits_per_image` for the image-by-caption score matrix.

For GPTQ and AWQ, use image-only processor outputs as calibration rows.
Keep `pixel_values`, `pixel_attention_mask` and `spatial_shapes` together so that
each image retains its patch grid and padding. The 12 vision blocks pack 72
attention and MLP projections. Patch embeddings, attention pooling, text
encoding and scoring stay dense. AWQ uses no scale folds.

#### SigLIP2 NaFlex image classification

For a `Siglip2ForImageClassification` checkpoint such as
[Minachist's SO400M detector](https://huggingface.co/Minachist/ai-illust-detector-siglip2-so400m-patch16-naflex/tree/2b7cd127469b4a943e9b35d25d89bbc578706659),
pass images alone to `model.processor(images=image, return_tensors="pt")`.
Read `model.model(**inputs).logits` for one score per label. The classifier
averages valid patches and needs no tokenizer. Keep the same three NaFlex
inputs for calibration. Use group size 16 for the 4304-wide MLP. GPTQ and
plain AWQ pack 162 projections across the 27 encoder blocks and keep the
classifier dense.
