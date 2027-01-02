# Fusion model qualification

Fusion is opt-in and post-quantization only. A definition's `fusable` contract
admits explicit model types and sibling role groups. Projection paths, live
parents and roles come exclusively from `model.module_plan()`; matching a name,
shape, or inheritance chain does not grant eligibility.

<!-- BEGIN GENERATED: fusion-summary -->
The checked-in [qualification inventory](../tests/module_tree/fixtures/fusable_models.json)
accounts for all **553 registered model types**: **76 qualified** and **477 not
qualified for the standard dense executor**. Qualified means the real tiny native
model resolves the declared parents and the planner admits them. It does not
mean every layer or quantization setting is compatible. The standard matrix
excludes routed experts. The separate opt-in Torch GPTQ path supports
`bailing_moe`, `klear`, `llada2_moe`, `xing4_0`. It requires
routed experts with frozen LoRA on both projections. Enable it with
`model.fuse(overrides={"expert_gate_up": True})`. Each routed expert shares
one base multiplication across its own gate and up projections.

The native numerical matrix covers **97 qualified model/parent/family groups**, each
with GPTQ and AWQ, FP16 and BF16: **388 cases** using symmetric INT4,
`group_size=128`, `desc_act=False`, and Marlin on NVIDIA CUDA. All use separate
native-forward baselines plus an independent integer-code weight oracle with
`rtol=atol=2e-3`. Together with one registry contract and 76 real-model topology
checks, the qualification suite has **465 passing cases** in the tested
Transformers 5.26 / Torch 2.15.0+cu132 environment. The full-model generation,
accuracy and performance results in the [fusion planner guide](fusion-planner.md)
are measured on Llama 3.2 1B; they are not measurements for every architecture.
<!-- END GENERATED: fusion-summary -->

## Declaration and consumption

```mermaid
flowchart TD
    DEF["Definition.fusable"] --> TYPE{"Runtime model_type explicitly admitted?"}
    TYPE -->|"no"| REJECT["ValueError before fusion mutation"]
    TYPE -->|"yes"| COMPLETE{"Composition complete and conflict-free?"}
    COMPLETE -->|"no"| REJECT
    COMPLETE -->|"yes"| PROFILES["FusableConfig.profiles_for(model_type)"]
    PROFILES --> PLAN["FusionPlanner reads model.module_plan()"]
    PLAN --> LAYERS["get_layers_with_prefixes<br/>resolve alternatives and deduplicate stacks"]
    LAYERS --> CHECK{"Tree-resolved roles and live parent,<br/>effective config and source checks pass?"}
    CHECK -->|"no"| SKIP["Record skip reason"]
    CHECK -->|"yes"| GROUP["_FusionGroup<br/>one contiguous packed quantized operator"]
    GROUP --> MATH["Split outputs consumed by unchanged native parent math"]
    style REJECT fill:#fff1f0,stroke:#cf1322
    style SKIP fill:#fff1f0,stroke:#cf1322
```

`LlamaFusableConfig()` retains llama-only defaults. Target-first `merge(...)`
composes reusable `qkv` and `gate_up` role profiles without importing source model
identities. No Python class path or parent-type whitelist is part of the config.
The actual parent resolves from the tree's sibling roles and its live `forward`
is validated before fusion. Optional per-model role variants use `model_profiles`.

```python
from gptqmodel import FusableConfig, LlamaFusableConfig
from gptqmodel.models.definitions.qwen2 import Qwen2QModel

fusable = FusableConfig("qwen2").merge(LlamaFusableConfig())
attention_only = FusableConfig("qwen2_moe").merge(LlamaFusableConfig(), profiles=("qkv",))
audio = FusableConfig("qwen2_audio").merge(Qwen2QModel.fusable)

# Repeated merges permit source-specific profile selection and local overrides.
mlp = FusableConfig("mlp_policy").profile("gate_up", roles=("gate", "up"))
custom = (
    FusableConfig("custom_model")
    .merge(LlamaFusableConfig(), profiles=("qkv",))
    .merge(mlp)
    .override("qkv", enabled=False, layers=(0, 1))
)
```

All operations return frozen configurations without changing their inputs.
Identical contributions deduplicate, including diamond composition. Conflicting
profiles require `replace_profile()`; conflicting inherited policy requires
`override()`. Incomplete or unresolved configurations cannot execute fusion.
Profile origins and winning scoped policy appear in the returned plan's printed
and extracted diagnostics. See the [composition flow and precedence contract](fusion-planner.md#merge-extend-and-override).
A definition without a qualified contract rejects `model.fuse()`;
`model.fuse(False)` remains valid. Composition never enables fusion.

The compiler rejects projection calls guarded by conditions, loops, exception
or context-manager scopes, comprehensions or lambdas, as well as rewritten or
in-place-mutated parent inputs. These projections cannot safely move to the
single fused invocation at the first projection. Preamble indexer/cache work
is preserved once, with the original continuation used on fallback. Additional
weight references, decorated forwards, and instance overrides also fail closed.
Gemma4/Gemma3n shared-KV attention is consequently excluded while compatible
MLPs remain eligible. Ripple's value-residual and chunked helper forwards are
not admitted by this executor.

## Qualified model types

The table lists eligibility contracts. Runtime skip reasons still apply for
unsupported layouts, dtypes, hooks, effective config mismatches or excluded
leaves. Multimodal profiles cover only the declared decoder text stack.

<!-- BEGIN GENERATED: fusion-qualified -->
| Model type | Definition | Profiles | Observed runtime parents (test evidence) |
| --- | --- | --- | --- |
| `afmoe` | `AfMoeQModel` | `qkv` | `AfmoeAttn` |
| `cohere` | `LlamaQModel` | `qkv`, `gate_up` | `CohereAttn`, `CohereMLP` |
| `cohere2` | `LlamaQModel` | `gate_up` | `Cohere2MLP` |
| `cohere_compass` | `CohereCompassQModel` | `gate_up` | `CohereCompassMLP` |
| `deepseek_ocr2` | `DeepSeekOCR2QModel` | `qkv` | `LlamaAttn` |
| `deepseek_vl` | `DeepSeekVLQModel` | `qkv`, `gate_up` | `LlamaAttn`, `LlamaMLP` |
| `diffusion_gemma` | `DiffusionGemmaQModel` | `gate_up` | `Gemma4UnifiedTextMLP` |
| `dots1` | `Dots1QModel` | `qkv` | `Dots1Attn` |
| `ernie4_5` | `Ernie4_5QModel` | `qkv`, `gate_up` | `Ernie4_5Attn`, `Ernie4_5MLP` |
| `ernie4_5_moe` | `Ernie4_5_MoeQModel` | `qkv` | `Ernie4_5_MoeAttn` |
| `ernie4_5_vl_moe` | `Ernie4_5_VLMoeQModel` | `qkv` | `Ernie4_5_VLMoeTextAttn` |
| `exaone4` | `Exaone4QModel` | `gate_up` | `Exaone4MLP` |
| `exaone4_5` | `Exaone4_5QModel` | `gate_up` | `Exaone4MLP` |
| `falcon_h1` | `FalconH1QModel` | `gate_up` | `FalconH1MLP` |
| `flint` | `FlintQModel` | `qkv` | `FlintAttn` |
| `gemma` | `LlamaQModel` | `gate_up` | `GemmaMLP` |
| `gemma2` | `Gemma2QModel` | `gate_up` | `Gemma2MLP` |
| `gemma3` | `Gemma3ForConditionalGenerationGPTQ` | `gate_up` | `Gemma3MLP` |
| `gemma3_text` | `Gemma3QModel` | `gate_up` | `Gemma3MLP` |
| `gemma3n_text` | `Gemma3nTextQModel` | `gate_up` | `Gemma3nTextMLP` |
| `gemma4` | `Gemma4ForConditionalGenerationGPTQ` | `gate_up` | `Gemma4UnifiedTextMLP` |
| `gemma4_text` | `Gemma4TextQModel` | `gate_up` | `Gemma4UnifiedTextMLP` |
| `gemma4_unified` | `Gemma4UnifiedForConditionalGenerationGPTQ` | `gate_up` | `Gemma4UnifiedTextMLP` |
| `gemma4_unified_text` | `Gemma4UnifiedTextQModel` | `gate_up` | `Gemma4UnifiedTextMLP` |
| `granite` | `LlamaQModel` | `gate_up` | `GraniteMLP` |
| `helium` | `LlamaQModel` | `gate_up` | `HeliumMLP` |
| `hrm_text` | `HrmTextQModel` | `gate_up` | `HrmTextMLP` |
| `hunyuan_v1_dense` | `HunYuanDenseV1QModel` | `gate_up` | `HunYuanDenseV1MLP` |
| `hunyuan_vl` | `HunYuanVLQModel` | `gate_up` | `HunYuanVLMLP` |
| `hy_v3` | `HYV3QModel` | `qkv` | `HYV3Attn` |
| `inkling_mm_model` | `InklingMMQModel` | `qkv` | `InklingAttn` |
| `internvl` | `InternVLQModel` | `qkv`, `gate_up` | `Qwen2Attn`, `Qwen2MLP` |
| `lfm2` | `LFM2QModel` | `gate_up` | `Lfm2MLP` |
| `lfm2_vl` | `LFM2VLQModel` | `gate_up` | `Lfm2MLP` |
| `llama` | `LlamaQModel` | `qkv`, `gate_up` | `LlamaAttn`, `LlamaMLP` |
| `llava` | `LlavaQModel` | `qkv`, `gate_up` | `LlamaAttn`, `LlamaMLP` |
| `longcat_flash` | `LongCatFlashQModel` | `gate_up` | `LongcatFlashMLP` |
| `minicpm3` | `MiniCpm3QModel` | `gate_up` | `MiniCPM3MLP` |
| `minicpmv4_6` | `MiniCPMV4_6QModel` | `qkv`, `gate_up` | `Qwen3_5Attn`, `Qwen3_5MLP` |
| `minimax_m3_vl` | `MiniMaxM3VLGPTQ` | `qkv` | `MiniMaxM3VLAttn` |
| `ministral3` | `Ministral3GPTQ` | `gate_up` | `Ministral3MLP` |
| `mistral` | `LlamaQModel` | `gate_up` | `MistralMLP` |
| `mistral3` | `Mistral3GPTQ` | `gate_up` | `MistralMLP` |
| `mllama` | `MLlamaQModel` | `qkv`, `gate_up` | `MllamaTextSelfAttn`, `MllamaTextMLP` |
| `mllama_text_model` | `MLlamaTextQModel` | `qkv`, `gate_up` | `MllamaTextSelfAttn`, `MllamaTextMLP` |
| `muse_glimmer` | `MuseGlimmerQModel` | `gate_up` | `MuseGlimmerTextMLP` |
| `olmo` | `LlamaQModel` | `gate_up` | `OlmoMLP` |
| `olmo2` | `Olmo2QModel` | `qkv`, `gate_up` | `Olmo2Attn`, `Olmo2MLP` |
| `olmo3` | `Olmo3QModel` | `qkv`, `gate_up` | `Olmo3Attn`, `Olmo3MLP` |
| `olmo_hybrid` | `OlmoHybridQModel` | `qkv`, `gate_up` | `OlmoHybridAttn`, `OlmoHybridMLP` |
| `ovis2` | `Ovis2QModel` | `qkv`, `gate_up` | `Qwen2Attn`, `Qwen2MLP` |
| `phimoe` | `PhiMoEGPTQForCausalLM` | `qkv` | `PhimoeAttn` |
| `qwen2` | `Qwen2QModel` | `qkv`, `gate_up` | `Qwen2Attn`, `Qwen2MLP` |
| `qwen2_5_omni` | `Qwen2_5_OmniGPTQ` | `gate_up` | `Qwen2MLP` |
| `qwen2_5_vl` | `Qwen2_5_VLQModel` | `gate_up` | `Qwen2MLP` |
| `qwen2_audio` | `Qwen2AudioGPTQ` | `qkv`, `gate_up` | `Qwen2Attn`, `Qwen2MLP` |
| `qwen2_moe` | `Qwen2MoeQModel` | `qkv` | `Qwen2MoeAttn` |
| `qwen2_vl` | `Qwen2VLQModel` | `gate_up` | `Qwen2MLP` |
| `qwen3` | `Qwen3QModel` | `qkv`, `gate_up` | `Qwen3Attn`, `Qwen3MLP` |
| `qwen3_5` | `Qwen3_5QModel` | `qkv`, `gate_up` | `Qwen3_5Attn`, `Qwen3_5MLP` |
| `qwen3_5_moe` | `Qwen3_5_MoeQModel` | `qkv` | `Qwen3_5MoeAttn` |
| `qwen3_5_moe_text` | `Qwen3_5_MoeTextQModel` | `qkv` | `Qwen3_5MoeAttn` |
| `qwen3_5_text` | `Qwen3_5TextQModel` | `qkv`, `gate_up` | `Qwen3_5Attn`, `Qwen3_5MLP` |
| `qwen3_moe` | `Qwen3MoeQModel` | `qkv` | `Qwen3MoeAttn` |
| `qwen3_next` | `Qwen3NextGPTQ` | `qkv` | `Qwen3NextAttn` |
| `qwen3_omni_moe` | `Qwen3OmniMoeGPTQ` | `qkv` | `Qwen3VLTextAttn` |
| `qwen3_vl` | `Qwen3_VLQModel` | `qkv`, `gate_up` | `Qwen3VLTextAttn`, `Qwen3MLP` |
| `qwen3_vl_moe` | `Qwen3_VL_MoeQModel` | `qkv` | `Qwen3VLTextAttn` |
| `qwen4_exp` | `Qwen4ExpQModel` | `qkv` | `Qwen4ExpTextAttn` |
| `qwen4_exp_text` | `Qwen4ExpTextQModel` | `qkv` | `Qwen4ExpTextAttn` |
| `qwen4_moe_text` | `Qwen4MoeTextQModel` | `qkv` | `Qwen4IndexedAttn` |
| `seed_oss` | `LlamaQModel` | `gate_up` | `LlamaMLP` |
| `smollm3` | `LlamaQModel` | `gate_up` | `LlamaMLP` |
| `smolvlm` | `SmolVLMQModel` | `qkv`, `gate_up` | `LlamaAttn`, `LlamaMLP` |
| `solar_open` | `SolarOpenQModel` | `qkv` | `SolarOpenAttn` |
| `stablelm` | `LlamaQModel` | `gate_up` | `StableLmMLP` |
<!-- END GENERATED: fusion-qualified -->

## Types without a qualified executor

These entries remain explicit rejections. A missing implementation or fixture
is a qualification gap, not evidence that fusion is mathematically impossible.
Already combined projections need no QKV/gate-up concatenation. Remote code
requires its own actual-parent and numerical validation; an inherited Llama
layout alone does not authorize it.

<!-- BEGIN GENERATED: fusion-unqualified -->
| Model type | Definition | Reason |
| --- | --- | --- |
| `Emu3` | `Emu3DecoderQModel` | Definition does not opt this model type into projection fusion. |
| `agnes` | `AgnesQModel` | Package-owned hybrid multimodal implementation; fusion executor and recurrent replay remain unqualified. |
| `albert` | `AlbertQModel` | The shared encoder groups use separate attention projections. |
| `altclip` | `AltCLIPQModel` | AltCLIP has no qualified fusion profile for the bidirectional vision encoder. |
| `altclip_text_model` | `AltCLIPTextQModel` | AltCLIP has no qualified fusion profile for the standalone text encoder. |
| `altclip_vision_model` | `AltCLIPVisionQModel` | AltCLIP Vision has no qualified fusion profile for the bidirectional vision encoder. |
| `apertus` | `ApertusQModel` | Native forward hides the declared projection calls; projection fusion is not eligible. |
| `apertus1p5` | `Apertus1p5QModel` | Package-owned multimodal implementation; fusion executor remains unqualified. |
| `apertus1p5_text` | `Apertus1p5TextQModel` | Package-owned Apertus 1.5 text implementation; fusion executor remains unqualified. |
| `arcee` | `ArceeQModel` | Definition does not opt this model type into projection fusion. |
| `aria` | `AriaQModel` | Definition does not opt this model type into projection fusion. |
| `aria_text` | `AriaTextQModel` | Definition does not opt this model type into projection fusion. |
| `audio-spectrogram-transformer` | `ASTQModel` | AST uses bidirectional audio attention. Projection fusion remains unqualified. |
| `audioflamingo3` | `AudioFlamingo3QModel` | Whisper-conditioned Qwen2 text decoder. Fusion has not been qualified. |
| `axk1` | `AXK1QModel` | Definition does not opt this model type into projection fusion. |
| `axk2` | `AXK2QModel` | No separate, non-expert QKV or gate/up role group in the declared module tree. |
| `baichuan` | `BaiChuanQModel` | Package-owned fused-QKV Baichuan implementation; fusion executor remains unqualified. |
| `bailing_hybrid` | `BailingMoeQModel` | Package-owned dense/MLA/recurrent/MoE layouts; no qualified fused executor. |
| `bailing_moe` | `BailingMoeQModel` | Only the opt-in routed expert gate/up path with frozen Torch GPTQ LoRA is qualified. |
| `bamba` | `BambaQModel` | Definition does not opt this model type into projection fusion. |
| `bart` | `BartQModel` | Definition does not opt this model type into projection fusion. |
| `beam` | `BeamQModel` | Definition does not opt this model type into projection fusion. |
| `beit` | `BeitQModel` | Beit uses bidirectional attention. Projection fusion remains unqualified. |
| `bert` | `BertDecoderQModel` | Definition does not opt this model type into projection fusion. |
| `bert-generation` | `BertGenerationQModel` | Definition does not opt this model type into projection fusion. |
| `big_bird` | `BigBirdDecoderQModel` | Definition does not opt this model type into projection fusion. |
| `bigbird_pegasus` | `BigBirdPegasusQModel` | Definition does not opt this model type into projection fusion. |
| `biogpt` | `BioGptQModel` | Definition does not opt this model type into projection fusion. |
| `bitnet` | `BitNetQModel` | Definition does not opt this model type into projection fusion. |
| `blenderbot` | `BlenderbotQModel` | Definition does not opt this model type into projection fusion. |
| `blenderbot-small` | `BlenderbotSmallQModel` | Definition does not opt this model type into projection fusion. |
| `blip` | `BlipQModel` | BLIP caption decoder self-attention and image-conditioned cross-attention projection fusion remain unqualified. |
| `blip-2` | `Blip2QModel` | BLIP-2 OPT and FLAN-T5 XL decoder fusion with image-conditioned input remains unqualified. |
| `blip_text_model` | `BlipTextQModel` | BLIP text encoder fusion with optional image conditioning remains unqualified. |
| `blip_vision_model` | `BlipVisionQModel` | BLIP vision has no qualified fusion profile for the bidirectional image encoder. |
| `bloom` | `BloomQModel` | No separate, non-expert QKV or gate/up role group in the declared module tree. |
| `blt` | `BltQModel` | Definition does not opt this model type into projection fusion. |
| `bridgetower` | `BridgeTowerQModel` | BridgeTower has no qualified fusion profile for the bidirectional vision encoder. |
| `brumby` | `BrumbyQModel` | Package-owned power-retention implementation; fusion executor and retention replay remain unqualified. |
| `camembert` | `CamembertDecoderQModel` | Definition does not opt this model type into projection fusion. |
| `canary` | `CanaryQModel` | Projection fusion has not been qualified for the Canary decoder with cross-attention. |
| `chatglm` | `ChatGLMQModel` | No separate, non-expert QKV or gate/up role group in the declared module tree. |
| `chinese_clip` | `ChineseCLIPQModel` | ChineseCLIP has no qualified fusion profile for the bidirectional vision encoder. |
| `chinese_clip_text_model` | `ChineseCLIPTextQModel` | ChineseCLIP has no qualified fusion profile for the standalone text encoder. |
| `chinese_clip_vision_model` | `ChineseCLIPVisionQModel` | ChineseCLIP has no qualified fusion profile for the standalone vision encoder. |
| `clap` | `ClapQModel` | CLAP has no qualified fusion profile for the windowed audio encoder. |
| `clap_audio_model` | `ClapAudioQModel` | CLAP Audio has no qualified fusion profile for the windowed audio encoder. |
| `clap_text_model` | `ClapTextQModel` | CLAP has no qualified fusion profile for the standalone text encoder. |
| `clip` | `CLIPQModel` | CLIP has no qualified fusion profile for the bidirectional vision encoder. |
| `clip_text_model` | `CLIPTextQModel` | CLIP text has no qualified fusion profile for its causal text encoder. |
| `clip_vision_model` | `CLIPVisionQModel` | CLIP has no qualified fusion profile for the bidirectional vision encoder. |
| `clipseg` | `CLIPSegQModel` | CLIPSeg has no qualified fusion profile for the bidirectional vision encoder. |
| `clipseg_text_model` | `CLIPSegTextQModel` | CLIPSeg has no qualified fusion profile for the causal text encoder. |
| `clipseg_vision_model` | `CLIPSegVisionQModel` | CLIPSeg has no qualified fusion profile for the bidirectional vision encoder. |
| `clover_moe` | `CloverMoeQModel` | Package-owned hybrid recurrent/MoE block-diffusion implementation; fusion executor and recurrent replay remain unqualified. |
| `codegen` | `CodeGenQModel` | No separate, non-expert QKV or gate/up role group in the declared module tree. |
| `cohere2_moe` | `Cohere2MoeQModel` | Native forward hides the declared projection calls; projection fusion is not eligible. |
| `cohere_asr_v2` | `CohereAsrV2QModel` | Cross-attention keys and values consume speech encoder features. |
| `cohere_compass_text` | `CohereCompassTextQModel` | Definition does not opt this model type into projection fusion. |
| `conditional_detr` | `ConditionalDetrQModel` | Conditional DETR adds spatial positions to encoder query and key inputs and has no fusion qualification. |
| `convbert` | `ConvBertQModel` | Attention and convolution share queries and retain separate projections. |
| `convnext` | `ConvNextQModel` | ConvNeXt has no attention projections. |
| `convnextv2` | `ConvNextV2QModel` | ConvNeXt V2 has no attention projections. |
| `cpmant` | `CpmAntQModel` | Definition does not opt this model type into projection fusion. |
| `ctrl` | `CTRLQModel` | Definition does not opt this model type into projection fusion. |
| `cvt` | `CvtQModel` | Cvt patch attention has no qualified fusion profile. |
| `cwm` | `CwmQModel` | Definition does not opt this model type into projection fusion. |
| `d_fine` | `DFineQModel` | D-FINE gives Q and K image position embeddings while V reads image features directly. Its hybrid encoder has no qualified fusion profile. |
| `dab-detr` | `DabDetrQModel` | DAB-DETR adds scaled spatial positions to encoder query and key inputs and has no fusion qualification. |
| `data2vec-audio` | `Data2VecAudioCTCQModel` | Data2Vec Audio CTC keeps split projections in its acoustic encoder. |
| `data2vec-text` | `Data2VecTextDecoderQModel` | Definition does not opt this model type into projection fusion. |
| `data2vec-vision` | `Data2VecVisionQModel` | Data2VecVision uses bidirectional attention. Projection fusion remains unqualified. |
| `dbrx` | `DbrxQModel` | No separate, non-expert QKV or gate/up role group in the declared module tree. |
| `deberta` | `DebertaQModel` | The attention input projection already interleaves QKV within each head. |
| `deberta-v2` | `DebertaV2QModel` | Disentangled attention reuses individual projections for relative positions. |
| `deci` | `DeciLMQModel` | Heterogeneous no-op, linear and GQA attention/MLP layouts have no qualified fused executor. |
| `decision_transformer` | `DecisionTransformerQModel` | No separate, non-expert QKV or gate/up role group in the declared module tree. |
| `deepseek_v2` | `DeepSeekV2QModel` | MLA has normalized low-rank Q/KV stages; no dense or expert projection fusion is qualified. |
| `deepseek_v3` | `DeepSeekV3QModel` | Native MLA low-rank attention and routed/shared experts have no independently qualified fused executor. |
| `deepseek_v32` | `DeepSeekV32QModel` | No separate, non-expert QKV or gate/up role group in the declared module tree. |
| `deepseek_v4` | `DeepSeekV4QModel` | Native sliding/compressed attention and hash/routed experts have no independently qualified fused executor. |
| `deepseek_v41` | `DeepSeekV41FlashQModel` | The published FP8 and FP4 weights use dedicated projection modules. |
| `deepseek_vl_hybrid` | `DeepSeekVLHybridQModel` | Projection fusion has not been qualified on the decoder path receiving dual-resolution visual tokens. |
| `deepseek_vl_v2` | `DeepSeekVLV2QModel` | Dense/MLA attention and routed/shared-expert native fusion are not independently qualified; fusion remains disabled. |
| `deformable_detr` | `DeformableDetrQModel` | Deformable DETR samples multiscale features and has no fusion qualification. |
| `deimv2` | `Deimv2QModel` | DEIMv2 hybrid encoder projections await fusion qualification. |
| `deit` | `DeiTQModel` | DeiT uses bidirectional attention. Projection fusion remains unqualified. |
| `depth_anything` | `DepthAnythingQModel` | Depth Anything uses bidirectional DINOv2 attention. Projection fusion remains unqualified. |
| `detr` | `DetrQModel` | DETR adds spatial positions to encoder query and key inputs and has no fusion qualification. |
| `diffllama` | `DiffLlamaQModel` | Definition does not opt this model type into projection fusion. |
| `dinov2` | `Dinov2QModel` | DINOv2 uses bidirectional patch attention. Projection fusion remains unqualified. |
| `dinov2_with_registers` | `Dinov2WithRegistersQModel` | DINOv2 uses bidirectional patch attention. Projection fusion remains unqualified. |
| `dinov3_convnext` | `DINOv3ConvNextQModel` | DINOv3 ConvNeXt has no attention projections. |
| `dinov3_vit` | `DINOv3ViTQModel` | DINOv3 uses bidirectional patch attention. Projection fusion remains unqualified. |
| `distilbert` | `DistilBertQModel` | The shared BERT encoder uses separate post-normalized projections. |
| `doge` | `DogeQModel` | Definition does not opt this model type into projection fusion. |
| `donut` | `DonutQModel` | Donut keeps separate mBART decoder projections for self-attention, visual memory and the MLP. Projection fusion has not been qualified. |
| `dory` | `DoryQModel` | Definition does not opt this model type into projection fusion. |
| `dots3_note` | `Dots3NoteQModel` | Explicit native calibration/expert adapter; fusion executor is unqualified and no profile is enabled by this extraction. |
| `dots3_note_text` | `Dots3NoteTextQModel` | Definition does not opt this model type into projection fusion. |
| `dots_ocr` | `DotsOCRQModel` | Package-owned dots.ocr multimodal decoder; fusion executor has not been qualified. |
| `dpt` | `DPTQModel` | DPT uses bidirectional ViT attention. Projection fusion remains unqualified. |
| `dream` | `DreamQModel` | Bidirectional diffusion attention and gated MLP have no qualified fused executor. |
| `electra` | `ElectraDecoderQModel` | Definition does not opt this model type into projection fusion. |
| `emu3_text_model` | `Emu3DecoderQModel` | Definition does not opt this model type into projection fusion. |
| `ergo` | `ErgoQModel` | Definition does not opt this model type into projection fusion. |
| `ernie` | `ErnieDecoderQModel` | Definition does not opt this model type into projection fusion. |
| `ernie4_5_moe_vl` | `Ernie4_5_VLMoeQModel` | Package-owned native ERNIE VL legacy alias; QKV executor admission has not been qualified for this alias. |
| `ernie5_5_moe` | `Ernie5_5QModel` | Hybrid HCA/MLA-DSA attention, mHC residual streams, latent MoE and a bundled DSpark draft have no independently qualified fused executor. |
| `exaone` | `ExaOneQModel` | Custom/remote implementation: no installed native config; executor has not been qualified. |
| `exaone4_5_text` | `Exaone4QModel` | Custom/remote implementation: no installed native config; executor has not been qualified. |
| `exaone_moe` | `ExaoneMoeQModel` | Definition does not opt this model type into projection fusion. |
| `falcon` | `FalconQModel` | Native Transformers 5 Falcon with historical RW config adaptation and a family-local eager ALiBi correction; fusion executor has not been qualified. |
| `falcon_mamba` | `FalconMambaQModel` | No separate, non-expert QKV or gate/up role group in the declared module tree. |
| `fast_vlm` | `FastVlmQModel` | FastVLM projection fusion with FastViT-conditioned context remains unqualified. |
| `flava` | `FlavaQModel` | Flava has no qualified fusion profile for the bidirectional vision encoder. |
| `flava_image_model` | `FlavaImageQModel` | FLAVA Image has no qualified fusion profile for the bidirectional vision encoder. |
| `flava_multimodal_model` | `FlavaMultimodalQModel` | FlavaMultimodal has no qualified fusion profile for the multimodal encoder. |
| `flava_text_model` | `FlavaTextQModel` | FlavaText has no qualified fusion profile for the bidirectional text encoder. |
| `flex_olmo` | `FlexOlmoQModel` | Definition does not opt this model type into projection fusion. |
| `florence2` | `Florence2QModel` | Florence-2 decoder fusion with image-conditioned BART encoder states remains unqualified. |
| `fnet` | `FNetQModel` | Fourier mixing has no attention projections and the feed-forward projections are sequential. |
| `focalnet` | `FocalNetQModel` | FocalNet has no attention projections. |
| `fsmt` | `FSMTQModel` | FSMT uses split post-norm decoder projections and has no fusion qualification. |
| `fun_asr_nano` | `FunAsrNanoQModel` | SAN-M and adaptor use dense projections. Fused projection execution has not been qualified for the audio-conditioned Qwen3 decoder. |
| `fuyu` | `FuyuQModel` | Definition does not opt this model type into projection fusion. |
| `gemma3n` | `Gemma3nForConditionalGenerationGPTQ` | Only the text decoder MLP has been qualified for fusion. |
| `gemma4_assistant` | `Gemma4AssistantQModel` | The assistant consumes shared keys and values from the parent model. |
| `gemma4_unified_assistant` | `Gemma4UnifiedAssistantQModel` | The assistant consumes shared keys and values from the parent model. |
| `gigachat3_5` | `GigaChat35QModel` | Hybrid MLA/GatedDeltaNet MoE with gated pre/post norms; no qualified fusion executor. |
| `gigachat4` | `GigaChat4QModel` | Hybrid MLA/DSA/GatedDeltaNet MoE with gated pre/post norms; no qualified fusion executor. |
| `git` | `GitQModel` | Definition does not opt this model type into projection fusion. |
| `glm` | `GlmQModel` | Native forward hides the declared projection calls; projection fusion is not eligible. |
| `glm4` | `GlmQModel` | Native forward hides the declared projection calls; projection fusion is not eligible. |
| `glm4_moe` | `GLM4MoEGPTQ` | Native forward hides the declared projection calls; projection fusion is not eligible. |
| `glm4_moe_lite` | `Glm4MoeLiteQModel` | No separate, non-expert QKV or gate/up role group in the declared module tree. |
| `glm4v` | `Glm4vGPTQ` | Native forward hides the declared projection calls; projection fusion is not eligible. |
| `glm4v_moe` | `Glm4vMoeQModel` | Native forward hides the declared projection calls; projection fusion is not eligible. |
| `glm4v_moe_text` | `Glm4vMoeTextQModel` | Native forward hides the declared projection calls; projection fusion is not eligible. |
| `glm5_next` | `Glm5NextQModel` | No separate, non-expert QKV or gate/up role group in the declared module tree. |
| `glm_moe_dsa` | `GlmMoeDsaQModel` | No separate, non-expert QKV or gate/up role group in the declared module tree. |
| `glm_ocr` | `GlmOCRGPTQ` | Native forward hides the declared projection calls; projection fusion is not eligible. |
| `glmasr` | `GlmASRGPTQ` | Installed native layout does not resolve the definition decoder prefix; needs separate layout validation. |
| `glpn` | `GLPNQModel` | The final GLPN stage has no qualified fusion profile. |
| `got_ocr2` | `GotOcr2QModel` | Definition does not opt this model type into projection fusion. |
| `gpt-sw3` | `GPT2QModel` | Definition does not opt this model type into projection fusion. |
| `gpt2` | `GPT2QModel` | No separate, non-expert QKV or gate/up role group in the declared module tree. |
| `gpt_bigcode` | `GptBigCodeQModel` | No separate, non-expert QKV or gate/up role group in the declared module tree. |
| `gpt_neo` | `GptNeoQModel` | Native forward hides the declared projection calls; projection fusion is not eligible. |
| `gpt_neox` | `GPTNeoXQModel` | No separate, non-expert QKV or gate/up role group in the declared module tree. |
| `gpt_neox_japanese` | `GPTNeoXJapaneseQModel` | Definition does not opt this model type into projection fusion. |
| `gpt_oss` | `GPTOSSGPTQ` | Native forward hides the declared projection calls; projection fusion is not eligible. |
| `gpt_pangu` | `PanguAlphaQModel` | Package-owned PanGu-alpha top-query decoder; fusion executor has not been qualified. |
| `gptj` | `GptJQModel` | Native forward hides the declared projection calls; projection fusion is not eligible. |
| `granite4_vision` | `Granite4VisionQModel` | Projection fusion has not been qualified for the vision adapter. |
| `granite_docling` | `GraniteDoclingQModel` | Definition does not opt this model type into projection fusion. |
| `granite_speech` | `GraniteSpeechQModel` | Projection fusion has not been qualified for the conditional speech adapter. |
| `granite_speech5_ctc` | `GraniteSpeech5CTCQModel` | Projection fusion has not been qualified for audio subsampling and CTC self-conditioning. |
| `granite_speech_plus` | `GraniteSpeechPlusQModel` | Projection fusion has not been qualified for Granite Speech Plus. |
| `granite_swa` | `GraniteSWAQModel` | Per-layer sliding-window attention dispatch and post-attention attention-sink scaling are not modeled by the current fused qkv/gate_up executor. |
| `granitemoe` | `GraniteMoeQModel` | Native forward hides the declared projection calls; projection fusion is not eligible. |
| `granitemoe_swa` | `GraniteMoeSWAQModel` | Per-layer sliding-window attention dispatch and post-attention attention-sink scaling are not modeled by the current fused qkv/gate_up executor. |
| `granitemoehybrid` | `GraniteMoeHybridQModel` | Native forward hides the declared projection calls; projection fusion is not eligible. |
| `granitemoeshared` | `GraniteMoeSharedQModel` | Definition does not opt this model type into projection fusion. |
| `grinmoe` | `GrinMoeQModel` | Package-owned GRIN-MoE implementation; attention and SparseMixer expert fusion have not been qualified. |
| `grounding-dino` | `GroundingDinoQModel` | The phrase-conditioned detector uses separate BERT attention and feed-forward projections. Projection fusion awaits qualification. |
| `groupvit` | `GroupViTQModel` | GroupViT has no qualified fusion profile for the bidirectional vision encoder. |
| `groupvit_text_model` | `GroupViTTextQModel` | GroupViT has no qualified fusion profile for the causal text encoder. |
| `groupvit_vision_model` | `GroupViTVisionQModel` | GroupViT has no qualified fusion profile for the bidirectional vision encoder. |
| `hiera` | `HieraQModel` | Hiera uses pooled queries and native fused QKV. Fusion remains unqualified. |
| `hubert` | `HubertCTCQModel` | HuBERT CTC keeps split projections in its acoustic encoder. |
| `hunyuan_v1_moe` | `HunYuanMoEV1QModel` | Native forward hides the declared projection calls; projection fusion is not eligible. |
| `hy_v4` | `HYV4QModel` | Definition does not opt this model type into projection fusion. |
| `hy_v4_vl` | `HYV4VLQModel` | Definition does not opt this model type into projection fusion. |
| `hymba` | `HymbaQModel` | No separate, non-expert QKV or gate/up role group in the declared module tree. |
| `hyperclovax` | `HyperCLOVAXQModel` | Definition does not opt this model type into projection fusion. |
| `hyperclovax_vision_v2` | `HyperCLOVAXVisionV2QModel` | HyperCLOVAX text decoder with projected Qwen2.5-VL image and video features. Projection fusion has not been qualified. |
| `idefics` | `IdeficsQModel` | IDEFICS decoder fusion with periodic image-conditioned gates remains unqualified. |
| `idefics2` | `Idefics2QModel` | Projection fusion has not been qualified for the Idefics2 decoder. |
| `idefics3` | `Idefics3QModel` | Projection fusion has not been qualified for the Idefics3 decoder. |
| `ijepa` | `IJepaQModel` | I-JEPA encoder projection fusion awaits qualification. |
| `inkling2` | `Inkling2QModel` | Definition does not opt this model type into projection fusion. |
| `inkling2_loop` | `Inkling2LoopQModel` | Package-owned looped hybrid-attention decoder. QKV and gate/up fusion remain unqualified. |
| `inkling2_loop_text` | `Inkling2LoopTextQModel` | Definition does not opt this model type into projection fusion. |
| `inkling2_text` | `Inkling2TextQModel` | Definition does not opt this model type into projection fusion. |
| `inkling_text` | `InklingTextQModel` | Definition does not opt this model type into projection fusion. |
| `instella` | `InstellaQModel` | Package-owned Instella implementation; full-width Q/K normalization and projection fusion have not been qualified. |
| `instructblip` | `InstructBlipQModel` | InstructBLIP FLAN-T5 decoder fusion with instruction-conditioned image features remains unqualified. |
| `instructblipvideo` | `InstructBlipVideoQModel` | InstructBLIPVideo FLAN-T5 decoder fusion with frame-conditioned features remains unqualified. |
| `intern_s2_preview` | `InternS2PreviewQModel` | Package-owned Intern-S2 Preview hybrid attention/MoE port; fusion executor has not been qualified. |
| `internlm` | `InternLMQModel` | Package-owned InternLM 1 port; fusion executor has not been qualified. |
| `internlm2` | `InternLM2QModel` | Package-owned InternLM2/2.5 packed KV-group-interleaved QKV; fusion executor has not been qualified. |
| `internlm3` | `InternLM3QModel` | Definition does not opt this model type into projection fusion. |
| `interns1` | `InternS1QModel` | Package-owned Intern-S1 dense/MoE multimodal implementation; fusion executor has not been qualified. |
| `interns2_mobius` | `InternS2MobiusQModel` | Package-owned Intern-S2-Mobius hybrid multimodal MoE. Projection fusion qualification is pending for the shared routed banks and layer-local experts. |
| `internvl_chat` | `InternVLChatQModel` | Package-owned legacy wrapper; decoder-specific fusion execution is unqualified. |
| `iquest_q1` | `IQuestQ1QModel` | Package-owned hybrid full/sliding attention with learned sink, sandwich norms and dense/MoE layers; fusion executor has not been qualified. |
| `iquestcoder` | `IQuestCoderQModel` | Definition does not opt this model type into projection fusion. |
| `iquestloopcoder` | `IQuestLoopCoderQModel` | Package-owned IQuest two-pass looped decoder with a per-head query gate and cross-pass global/local attention; fusion executor has not been qualified. |
| `jais2` | `Jais2QModel` | Definition does not opt this model type into projection fusion. |
| `jamba` | `JambaQModel` | Native forward hides the declared projection calls; projection fusion is not eligible. |
| `janus` | `JanusQModel` | Janus projection fusion with aligned image-token context remains unqualified. |
| `jet_nemotron` | `JetNemotronQModel` | Mixed recurrent Jet mixer and full/sliding attention branches; projection fusion executor remains unqualified. |
| `jetmoe` | `JetMoeQModel` | Definition does not opt this model type into projection fusion. |
| `jev` | `JevQModel` | Definition does not opt this model type into projection fusion. |
| `k2_horizon` | `K2HorizonQModel` | Package-owned K2-Horizon dense/MoVA implementation; fusion executor has not been qualified. |
| `kimi_k2` | `DeepSeekV3QModel` | No separate, non-expert QKV or gate/up role group in the declared module tree. |
| `kimi_k25` | `KimiK25QModel` | Native Kimi-K2.5 MLA/MoE multimodal binding; fusion executor has not been qualified. |
| `kimi_k3` | `KimiK3QModel` | Explicit native calibration/expert adapter; fusion executor is unqualified and no profile is enabled by this extraction. |
| `kimi_linear` | `KimiLinearQModel` | Explicit native calibration/expert adapter; fusion executor is unqualified and no profile is enabled by this extraction. |
| `kimi_vl` | `KimiVLQModel` | Package-owned MLA/MoE multimodal decoder with MoonViT vision tower and projector; fusion executor has not been qualified. |
| `klear` | `KlearQModel` | Only the opt-in routed expert gate/up path with frozen Torch GPTQ LoRA is qualified. Dense and shared experts stay independent. |
| `kolibri1` | `Kolibri1QModel` | Definition does not opt this model type into projection fusion. |
| `kolibri1_1` | `Kolibri1_1QModel` | Definition does not opt this model type into projection fusion. |
| `kosmos-2` | `Kosmos2QModel` | Kosmos-2 decoder fusion remains unqualified for its attention-context and expanded activation normalization. |
| `kosmos-2.5` | `Kosmos25QModel` | Kosmos-2.5 keeps split decoder projections around its normalized expanded activations. |
| `kyutai_speech_to_text` | `KyutaiSpeechToTextQModel` | The audio-conditioned decoder uses split attention projections and a fused gate/up matrix. Whole-model fusion remains unqualified. |
| `laguna` | `LagunaQModel` | Native forward hides the declared projection calls; projection fusion is not eligible. |
| `lara_mini` | `LaraMiniQModel` | Definition does not opt this model type into projection fusion. |
| `lasr_ctc` | `LasrCTCQModel` | LASR CTC uses split rotary attention in a bidirectional acoustic encoder. |
| `layoutlm` | `LayoutLMQModel` | LayoutLM has no qualified fusion profile for its document encoder. |
| `layoutlmv3` | `LayoutLMv3QModel` | LayoutLMv3 has no qualified fusion profile for its joint encoder. |
| `led` | `LEDQModel` | LED decoder fusion with distinct self-attention and sparse-encoder cross-attention branches remains unqualified. |
| `levit` | `LevitQModel` | Levit patch attention has no qualified fusion profile. |
| `lfm2_moe` | `LFM2MoeQModel` | Native forward hides the declared projection calls; projection fusion is not eligible. |
| `lfm3` | `LFM3QModel` | Native Transformers 5 LFM3 hybrid short-convolution/gated-attention; fusion executor has not been qualified. |
| `lfm3_omni` | `LFM3OmniQModel` | Package-owned LFM3 Omni hybrid multimodal wrapper; fusion executor has not been qualified. |
| `lfm3_vl` | `LFM3VLQModel` | Native Transformers LFM3-VL hybrid conv/attention decoder; fusion executor has not been qualified. |
| `lightglue` | `LightGlueQModel` | Cross-image attention exchanges key and value inputs between views. |
| `lighton_ocr` | `LightOnOcrQModel` | Qwen3 decoder with Pixtral OCR conditioning. Projection fusion has not been qualified for this wrapper. |
| `llada2_moe` | `LLaDA2MoeQModel` | Only the opt-in routed expert gate/up path with frozen Torch GPTQ LoRA is qualified. |
| `llama4` | `Llama4QModel` | Native forward hides the declared projection calls; projection fusion is not eligible. |
| `llama4_text` | `Llama4TextQModel` | Native forward hides the declared projection calls; projection fusion is not eligible. |
| `llava_next` | `LlavaNextQModel` | Projection fusion has not been qualified for LLaVA-NeXT. |
| `llava_next_video` | `LlavaNextVideoQModel` | Projection fusion has not been qualified for the LLaVA-NeXT-Video decoder. |
| `llava_onevision` | `LlavaOnevisionQModel` | Projection fusion has not been qualified for LLaVA-OneVision. |
| `llava_onevision1_5` | `LlavaOnevision15QModel` | Definition does not opt this model type into projection fusion. |
| `llava_qwen2` | `LlavaQwen2QModel` | Package-owned flat LLaVA-Qwen2 multimodal decoder with MobileCLIP/CLIP vision tower; fusion executor has not been qualified. |
| `locateanything` | `LocateAnythingQModel` | Package-owned LocateAnything block-diffusion/MoonViT/localization wrapper; fusion executor has not been qualified. |
| `longformer` | `LongformerQModel` | Local and global projections follow separate sparse attention paths. |
| `longllama` | `LlamaQModel` | Package-owned LongLLaMA memory/cache port; fusion executor has not been qualified. |
| `longt5` | `LongT5QModel` | LongT5 uses the split T5 decoder attention projections with learned relative bias and encoder memory. |
| `luke` | `LukeQModel` | Definition does not opt this model type into projection fusion. |
| `lw_detr` | `LwDetrQModel` | LW-DETR alternates local and global windows and has no fusion qualification. |
| `lxmert` | `LxmertQModel` | LXMERT has no qualified fusion profile for its language encoder. |
| `m2m_100` | `M2M100QModel` | M2M100 uses split decoder projections for self-attention and encoder cross-attention. |
| `mage_vl` | `MageVLQModel` | Package-owned Mage-VL custom vision/Qwen3 multimodal binding; fusion executor has not been qualified. |
| `mamba` | `MambaQModel` | Definition does not opt this model type into projection fusion. |
| `mamba2` | `Mamba2QModel` | Definition does not opt this model type into projection fusion. |
| `marian` | `MarianQModel` | Marian standalone and translation decoders retain split attention projections. |
| `marin` | `Qwen3QModel` | Raw marin metadata is unqualified; supported Marin-32B releases serialize native qwen3 and use its existing fusion contract. |
| `mask2former` | `Mask2FormerQModel` | Mask2Former patch attention has no qualified fusion profile. |
| `maskformer` | `MaskFormerQModel` | MaskFormer patch attention has no qualified fusion profile. |
| `mbart` | `MBartQModel` | mBART standalone and translation decoders retain split attention projections. |
| `megatron-bert` | `MegatronBertDecoderQModel` | Definition does not opt this model type into projection fusion. |
| `mellum` | `MellumQModel` | Definition does not opt this model type into projection fusion. |
| `mimo` | `MimoQModel` | Package-owned MiMo-7B Qwen2 extension with full-precision auxiliary MTP; fusion executor has not been qualified. |
| `mimo_v2` | `MimoV2QModel` | Package-owned MiMo-V2 hybrid full/SWA attention, MoE and media encoders; fusion executor has not been qualified. |
| `mimo_v2_flash` | `MimoV2FlashQModel` | Native Transformers implementation; fusion executor is not qualified for its fused 3-D routed-expert layout. |
| `minicpm` | `MiniCPMGPTQ` | Package-owned original MiniCPM scaled decoder and w1/w3/w2 MoE; fusion executor has not been qualified. |
| `minicpm5_moe` | `MiniCPM5MoeQModel` | Definition does not opt this model type into projection fusion. |
| `minicpm_ocr` | `MiniCPMOcrQModel` | MiniCPM-OCR recognition with a native hybrid decoder; fusion executor has not been qualified. |
| `minicpm_sala` | `MiniCPMSALAQModel` | Package-owned MiniCPM-SALA hybrid full/Lightning decoder with sparse block selection; fusion executor has not been qualified. |
| `minicpmo` | `MiniCPMOQModel` | Package-owned MiniCPM-o multimodal Qwen/vision/audio/TTS binding; fusion executor has not been qualified. |
| `minicpmv` | `MiniCPMVQModel` | Package-owned legacy MiniCPM-V wrapper with versioned decoder/vision/resampler layouts; fusion executor has not been qualified. |
| `minicpmv4_7` | `MiniCPMV4_7QModel` | Native canvas M-RoPE and hybrid Qwen3.5 decoder with plain GPTQ and AWQ execution paths. |
| `minimax` | `MiniMaxQModel` | Package-owned original MiniMax-Text-01 partial-RoPE/hybrid-cache adapter; fusion executor has not been qualified. |
| `minimax_m2` | `MiniMaxM2GPTQ` | Native Transformers 5 MiniMax-M2 attention/MoE; fusion executor has not been qualified. |
| `minimax_m3_vl_text` | `MiniMaxM3VLTextQModel` | Definition does not opt this model type into projection fusion. |
| `ministral` | `MinistralQModel` | Definition does not opt this model type into projection fusion. |
| `mistral_large4` | `MistralLarge4QModel` | Package-owned multimodal MLA/MoE with KV sharing and shared-indexer replay; fusion executor is not qualified. |
| `mixtral` | `MixtralQModel` | Native forward hides the declared projection calls; projection fusion is not eligible. |
| `mobilebert` | `MobileBertQModel` | Queries and keys use bottleneck features while values use the wider residual stream. |
| `mobilellm` | `MobileLLMQModel` | Package-owned MobileLLM shared embedding/repeated-decoder cache port; fusion executor has not been qualified. |
| `mobilevit` | `MobileViTQModel` | MobileViT patch attention has no qualified fusion profile. |
| `modernbert` | `ModernBertQModel` | Definition does not opt this model type into projection fusion. |
| `modernbert-decoder` | `ModernBertDecoderQModel` | Definition does not opt this model type into projection fusion. |
| `molmo2` | `Molmo2QModel` | Molmo2 decoder and multimodal replay lack native fused-parent qualification. |
| `molmo3` | `Molmo3QModel` | Molmo3 decoder and multimodal replay lack native fused-parent qualification. |
| `moonshine` | `MoonshineQModel` | Projection fusion has not been qualified for the Moonshine cross-attention decoder. |
| `moonshine_streaming` | `MoonshineStreamingQModel` | Projection fusion has not been qualified for the Moonshine Streaming cross-attention decoder. |
| `moshi` | `MoshiQModel` | Definition does not opt this model type into projection fusion. |
| `moss` | `MossQModel` | Package-owned MOSS Moon-003 four-way packed Q/V/K and parallel attention/MLP; fusion executor has not been qualified. |
| `moss_transcribe_diarize` | `MossTranscribeDiarizeQModel` | Definition does not opt this model type into projection fusion. |
| `mpnet` | `MPNetQModel` | The bidirectional encoder uses separate attention projections. |
| `mpt` | `MptQModel` | No separate, non-expert QKV or gate/up role group in the declared module tree. |
| `mt5` | `MT5QModel` | mT5 uses the split T5 attention projections with learned relative bias and encoder memory. |
| `musicflamingo` | `MusicFlamingoQModel` | Whisper-conditioned Qwen2 text decoder with audio rotary time embeddings. Fusion has not been qualified. |
| `musicgen` | `MusicgenCompositeQModel` | Composite multi-codebook audio generator. Fused projection execution has not been qualified. |
| `musicgen_decoder` | `MusicgenQModel` | Definition does not opt this model type into projection fusion. |
| `musicgen_melody` | `MusicgenMelodyCompositeQModel` | Composite multi-codebook audio generator. Fused projection execution has not been qualified. |
| `musicgen_melody_decoder` | `MusicgenMelodyQModel` | Definition does not opt this model type into projection fusion. |
| `mvp` | `MvpQModel` | Definition does not opt this model type into projection fusion. |
| `nanbeige` | `NanbeigeQModel` | Package-owned Nanbeige looped decoder with per-execution KV slots; fusion executor has not been qualified. |
| `nanochat` | `NanoChatQModel` | Definition does not opt this model type into projection fusion. |
| `nemotron` | `NemotronQModel` | Definition does not opt this model type into projection fusion. |
| `nemotron-nas` | `DeciLMQModel` | Custom/remote implementation: no installed native config; executor has not been qualified. |
| `nemotron_asr_streaming` | `NemotronAsrStreamingQModel` | Cache-aware FastConformer retains split projections for relative-position attention. |
| `nemotron_h` | `NemotronHQModel` | Native Transformers 5 Nemotron-H hybrid Mamba/attention/dense or routed/shared latent MoE; fusion executor has not been qualified. |
| `nemotron_h_puzzle` | `NemotronHPuzzleQModel` | Package-owned Nemotron-H Puzzle heterogeneous Mamba/attention/latent-MoE decoder; fusion executor has not been qualified. |
| `nemotron_labs_diffusion` | `NemotronLabsDiffusionQModel` | Package-owned Nemotron Labs Diffusion tri-mode decoder with read-only diffusion drafting and causal verification; fusion executor has not been qualified. |
| `nemotron_parse` | `NemotronParseQModel` | Cross-attention keys and values use the document encoder while queries use decoder states. |
| `nemotronh_nano_omni_reasoning_v3` | `NemotronOmniQModel` | Native Transformers 5 Nemotron-H/RADIO/Parakeet with package-owned legacy Omni binding and temporal media merge; fusion executor has not been qualified. |
| `nystromformer` | `NystromformerQModel` | The value branch includes a per-head convolution. |
| `olmoe` | `OlmoeQModel` | Native forward hides the declared projection calls; projection fusion is not eligible. |
| `omniasr` | `OmniASRQModel` | Definition does not opt this model type into projection fusion. |
| `omniasr_ctc` | `OmniASRCTCQModel` | Projection fusion has not been qualified for OmniASR's bidirectional acoustic encoder. |
| `openai-gpt` | `OpenAIGPTQModel` | Definition does not opt this model type into projection fusion. |
| `openvla` | `OpenVLAQModel` | Package-owned OpenVLA Prismatic vision-language-action wrapper; fusion executor has not been qualified. |
| `opt` | `OptQModel` | Native forward hides the declared projection calls; projection fusion is not eligible. |
| `ouro` | `OuroQModel` | Package-owned Ouro recurrent shared decoder with sandwich norms and token-wise exit selection; fusion executor has not been qualified. |
| `ovis` | `OvisQModel` | Package-owned Ovis 1.x visual-vocabulary wrapper with native Llama/Qwen2/Gemma2 decoder; fusion executor has not been qualified. |
| `ovis2_5` | `Ovis2_5QModel` | Package-owned Ovis2.5 Qwen3/Siglip2 NaViT multimodal binding; fusion executor has not been qualified. |
| `ovis2_6_moe` | `Ovis2_6_MoeQModel` | Package-owned Ovis2.6 NaViT/soft-visual-vocabulary wrapper with native Qwen3 MoE; fusion executor has not been qualified. |
| `ovis2_6_next` | `Ovis2_6_NextQModel` | Package-owned Ovis2.6 NaViT/soft-visual-vocabulary wrapper with native Qwen3 Next linear-attention/MoE; fusion executor has not been qualified. |
| `owlv2` | `Owlv2QModel` | OWLv2 vision encoder projection fusion awaits qualification. |
| `owlv2_text_model` | `Owlv2TextQModel` | OWLv2 text encoder projection fusion awaits qualification. |
| `owlv2_vision_model` | `Owlv2VisionQModel` | OWLv2 vision encoder projection fusion awaits qualification. |
| `owlvit` | `OwlViTQModel` | OWL-ViT vision encoder projection fusion awaits qualification. |
| `owlvit_text_model` | `OwlViTTextQModel` | OWL-ViT text encoder projection fusion awaits qualification. |
| `owlvit_vision_model` | `OwlViTVisionQModel` | OWL-ViT vision encoder projection fusion awaits qualification. |
| `paddleocr_vl` | `PaddleOCRVLQModel` | Package-owned multimodal PaddleOCR-VL port with dense vision/projector and a GQA text decoder; fusion executor has not been qualified. |
| `paligemma` | `PaliGemmaQModel` | Image-prefix decoder. Fused projection execution has not been qualified. |
| `parakeet_ctc` | `ParakeetCTCQModel` | FastConformer encoder with relative-position attention. Projection fusion has not been qualified. |
| `parakeet_rnnt` | `ParakeetRNNTQModel` | FastConformer encoder with relative-position attention. Projection fusion has not been qualified. |
| `parakeet_tdt` | `ParakeetTDTQModel` | FastConformer encoder with relative-position attention. Projection fusion has not been qualified. |
| `param2moe` | `Param2MoeQModel` | Definition does not opt this model type into projection fusion. |
| `pegasus` | `PegasusQModel` | Definition does not opt this model type into projection fusion. |
| `pegasus_x` | `PegasusXQModel` | Pegasus-X decoder fusion with block-local encoder memory remains unqualified. |
| `persimmon` | `PersimmonQModel` | Definition does not opt this model type into projection fusion. |
| `phi` | `PhiQModel` | Native forward hides the declared projection calls; projection fusion is not eligible. |
| `phi3` | `Phi3QModel` | No compatible native projection forward: projections already combined, conditional, or preprocessed. |
| `phi3_v` | `Phi3VQModel` | No compatible native projection forward: projections already combined, conditional, or preprocessed. |
| `phi3small` | `Phi3SmallQModel` | Per-KV-group QKV layout and interleaved gate/up activation are not qualified for the projection fusion executor. |
| `phi4_multimodal` | `Phi4MultimodalQModel` | Definition does not opt this model type into projection fusion. |
| `phi4mm` | `Phi4MMGPTQ` | Package-owned legacy Phi-4 multimodal LoRA/vision/audio binding with packed QKV and gate-up; fusion executor has not been qualified. |
| `pix2struct` | `Pix2StructQModel` | The text decoder keeps split projections for its unscaled T5 attention, learned relative bias, and image memory. |
| `plamo3` | `Plamo3QModel` | Package-owned PLaMo 3 offset-norm hybrid sliding/full decoder; fusion executor has not been qualified. |
| `plbart` | `PLBartQModel` | Definition does not opt this model type into projection fusion. |
| `pp_chart2table` | `PPChart2TableQModel` | PP-Chart2Table's media-conditioned projection fusion remains unqualified. |
| `pp_doclayout_v2` | `PPDocLayoutV2QModel` | PP-DocLayoutV2 adds spatial positions to intra-scale query and key inputs and has no fusion qualification. |
| `pp_doclayout_v3` | `PPDocLayoutV3QModel` | PP-DocLayoutV3 adds spatial positions to intra-scale query and key inputs and has no fusion qualification. |
| `pp_doclayout_v4` | `PPDocLayoutV4QModel` | PP-DocLayoutV4 adds spatial positions to intra-scale query and key inputs and has no fusion qualification. |
| `pp_formulanet` | `PPFormulaNetQModel` | PP-FormulaNet's pre-norm mBART decoder fusion with projected SAM vision states remains unqualified. |
| `pp_ocrv5_mobile_rec` | `PPOCRV5MobileRecQModel` | PP-OCRv5 mobile uses fused QKV and noncausal SVTR attention. The SVTR projection fusion remains unqualified. |
| `pp_ocrv5_server_rec` | `PPOCRV5ServerRecQModel` | PP-OCRv5 server uses fused QKV and noncausal SVTR attention. The SVTR projection fusion remains unqualified. |
| `pp_ocrv6_small_rec` | `PPOCRV6SmallRecQModel` | PP-OCRv6 small uses fused QKV and noncausal SVTR attention. The SVTR projection fusion remains unqualified. |
| `pp_ocrv6_tiny_rec` | `PPOCRV6TinyRecQModel` | PP-OCRv6 tiny has one quantized temporal projection with no adjacent quantized projections to fuse. |
| `prophetnet` | `ProphetNetQModel` | Definition does not opt this model type into projection fusion. |
| `pvt` | `PvtQModel` | The final PVT stage has no qualified fusion profile. |
| `pvt_v2` | `PvtV2QModel` | The final PVTv2 stage has no qualified fusion profile. |
| `qianfan_ocr` | `QianfanOCRQModel` | Projection fusion qualification is pending for the Qwen3 decoder with Qianfan-OCR image conditioning. |
| `qwen` | `QwenQModel` | Package-owned original Qwen fused-QKV decoder with cache-owned NTK/logn attention; fusion executor has not been qualified. |
| `qwen2_5_vl_text` | `Qwen2_5_VLTextQModel` | Native Transformers 5 Qwen2.5-VL headless text backbone; generation is unsupported and fusion executor has not been qualified. |
| `qwen2_vl_text` | `Qwen2VLTextQModel` | Native Transformers 5 headless Qwen2VLTextModel feature extraction; generation is unsupported and fusion executor has not been qualified. |
| `qwen3_asr` | `Qwen3ASRQModel` | Audio-conditioned language decoder. Fused projection execution has not been qualified. |
| `qwen4` | `Qwen4QModel` | Qwen sparse attention and packed projection replay lack native fused-parent qualification. |
| `qwen4_dense` | `Qwen4QModel` | Qwen sparse attention and packed projection replay lack native fused-parent qualification. |
| `qwen4_dense_text` | `Qwen4TextQModel` | Qwen sparse attention and packed projection replay lack native fused-parent qualification. |
| `qwen4_moe` | `Qwen4MoeQModel` | Qwen sparse attention and packed projection replay lack native fused-parent qualification. |
| `qwen4_text` | `Qwen4TextQModel` | Qwen sparse attention and packed projection replay lack native fused-parent qualification. |
| `qwen4dense` | `Qwen4QModel` | Qwen sparse attention and packed projection replay lack native fused-parent qualification. |
| `qwen4moe` | `Qwen4MoeQModel` | Qwen sparse attention and packed projection replay lack native fused-parent qualification. |
| `qwen_drive` | `QwenDriveQModel` | Package-owned Qwen-Drive root VLM wrapper with native Qwen3.5 hybrid recurrent/full attention; fusion executor has not been qualified. |
| `raon1_mini` | `Raon1MiniQModel` | Package-owned Raon RDA/MLA, four-stream mHC and SiTU-MoE with persistent MXFP8 experts; fusion executor has not been qualified. |
| `recurrent_gemma` | `RecurrentGemmaQModel` | Definition does not opt this model type into projection fusion. |
| `refinedWeb` | `RwgQModel` | Native Transformers 5 Falcon with historical RW config adaptation and a family-local eager ALiBi correction; fusion executor has not been qualified. |
| `refinedWebModel` | `RwgQModel` | Native Transformers 5 Falcon with historical RW config adaptation and a family-local eager ALiBi correction; fusion executor has not been qualified. |
| `reformer` | `ReformerQModel` | Definition does not opt this model type into projection fusion. |
| `rembert` | `RemBertDecoderQModel` | Definition does not opt this model type into projection fusion. |
| `rf_detr` | `RfDetrQModel` | RF-DETR uses bidirectional DINOv2 attention. Projection fusion remains unqualified. |
| `ricursive` | `RicursiveQModel` | Package-owned Ricursive hybrid sliding/full attention with value residuals, gated attention and PeriNorm; fusion executor has not been qualified. |
| `roberta` | `RobertaDecoderQModel` | Definition does not opt this model type into projection fusion. |
| `roberta-prelayernorm` | `RobertaPreLayerNormDecoderQModel` | Definition does not opt this model type into projection fusion. |
| `roc_bert` | `RoCBertDecoderQModel` | Definition does not opt this model type into projection fusion. |
| `roformer` | `RoFormerDecoderQModel` | Definition does not opt this model type into projection fusion. |
| `rt_detr` | `RTDetrQModel` | RT-DETR adds spatial positions to intra-scale query and key inputs and has no fusion qualification. |
| `rt_detr_v2` | `RTDetrV2QModel` | RT-DETRv2 adds spatial positions to intra-scale query and key inputs and has no fusion qualification. |
| `rwkv` | `RwkvQModel` | Definition does not opt this model type into projection fusion. |
| `sam` | `SamQModel` | Sam uses relative position biases and native fused QKV. Fusion remains unqualified. |
| `sam2_video` | `Sam2QModel` | Sam2 uses hierarchical windows and native fused QKV. Fusion remains unqualified. |
| `sam2_vision_model` | `Sam2VisionQModel` | Sam2 uses hierarchical windows and native fused QKV. Fusion remains unqualified. |
| `sam_hq` | `SamHQQModel` | Sam uses relative position biases and native fused QKV. Fusion remains unqualified. |
| `sam_hq_vision_model` | `SamHQVisionQModel` | Sam uses relative position biases and native fused QKV. Fusion remains unqualified. |
| `sam_vision_model` | `SamVisionQModel` | SAM vision uses relative position biases and native fused QKV. Fusion remains unqualified. |
| `sarvam_mla` | `SarvamMLAQModel` | Definition does not opt this model type into projection fusion. |
| `sarvam_moe` | `SarvamMoEQModel` | Definition does not opt this model type into projection fusion. |
| `sdar` | `SDARQModel` | Package-owned SDAR block-diffusion decoder; projection fusion has not been qualified. |
| `seamless_m4t` | `SeamlessM4TQModel` | SeamlessM4T decoder fusion remains unqualified for the speech cross-attention path. |
| `seamless_m4t_v2` | `SeamlessM4Tv2QModel` | SeamlessM4T v2 keeps separate decoder projections for speech cross-attention. |
| `segformer` | `SegformerQModel` | The final SegFormer stage has no qualified fusion profile. |
| `seggpt` | `SegGptQModel` | SegGpt uses relative position biases and native fused QKV. Fusion remains unqualified. |
| `sensenova_loop` | `SenseNovaLoopQModel` | Custom/remote looped implementation: the mHC decoder layer runs the remote forward, so QKV and gate/up fusion needs its own native-forward qualification. |
| `sew` | `SEWCTCQModel` | Projection fusion has not been qualified for SEW's pooled acoustic encoder. |
| `sew-d` | `SEWDCTCQModel` | SEW-D attention projects both acoustic states and relative position embeddings through shared query and key weights. |
| `siglip` | `SiglipQModel` | Siglip has no qualified fusion profile for the bidirectional vision encoder. |
| `siglip2` | `Siglip2QModel` | SigLIP2 has no qualified fusion profile for the bidirectional vision encoder. |
| `siglip2_text_model` | `Siglip2TextQModel` | Standalone SigLIP2 text blocks have no qualified fusion profile. |
| `siglip2_vision_model` | `Siglip2VisionQModel` | Standalone SigLIP2 vision blocks have no qualified fusion profile. |
| `siglip_text_model` | `SiglipTextQModel` | Standalone SigLIP text blocks have no qualified fusion profile. |
| `siglip_vision_model` | `SiglipVisionQModel` | Standalone SigLIP vision blocks have no qualified fusion profile. |
| `solar_open2` | `SolarOpen2QModel` | Package-owned Solar-Open2 hybrid GQA/KDA MoE with vector-decay recurrent state; fusion executor has not been qualified. |
| `spark2_5` | `Spark2_5QModel` | Package-owned Spark2.5 packed-QKV/head-gated hybrid decoder; fusion executor has not been qualified. |
| `speech_to_text` | `Speech2TextQModel` | Projection fusion has not been qualified for the Speech2Text cross-attention decoder. |
| `speecht5` | `SpeechT5QModel` | Projection fusion has not been qualified for the SpeechT5 ASR cross-attention decoder. |
| `squeezebert` | `SqueezeBertQModel` | Definition does not opt this model type into projection fusion. |
| `stablelm_epoch` | `LlamaQModel` | Source-matched native Transformers 5 StableLM Epoch adapter; fusion executor has not been qualified. |
| `starcoder2` | `Starcoder2QModel` | Native forward hides the declared projection calls; projection fusion is not eligible. |
| `step3p5` | `Step3p5QModel` | Package-owned Step-3.5-Flash hybrid attention/MoE decoder; fusion executor has not been qualified. |
| `step3p7` | `Step3p7QModel` | Package-owned Step-3.7-Flash multimodal hybrid attention/MoE decoder; fusion executor has not been qualified. |
| `step5` | `Step5TextQModel` | Step-5 sparse-indexed MoE decoder has not been qualified for projection fusion. |
| `step5_vl` | `Step5VLQModel` | Step-5 multimodal sparse-indexed MoE decoder has not been qualified for projection fusion. |
| `step_robotics` | `StepRoboticsQModel` | Step3-VL-10B multimodal decoder has not been qualified for projection fusion. |
| `superglue` | `SuperGlueQModel` | Cross-image attention exchanges key and value inputs between views. |
| `swiftformer` | `SwiftFormerQModel` | The additive mixer has no value projection and no qualified fusion. |
| `swin` | `SwinQModel` | Shifted-window classification attention has no qualified fusion profile. |
| `swin2sr` | `Swin2SRQModel` | Swin2SR quantizes only the single MLP expansion per block. There are no sibling packed projections. |
| `swinv2` | `Swinv2QModel` | Shifted-window classification attention has no qualified fusion profile. |
| `switch_transformers` | `SwitchTransformersQModel` | Switch Transformers uses T5 relative-bias cross-attention and capacity-limited expert routing without a qualified fusion profile. |
| `t5` | `T5QModel` | T5 keeps split projections for its unscaled attention, learned relative bias, and encoder memory. |
| `table-transformer` | `TableTransformerQModel` | Table Transformer adds spatial positions to encoder query and key inputs and has no fusion qualification. |
| `telechat` | `TeleChat2QModel` | Package-owned TeleChat/TeleChat2 interleaved-KV dense decoder with source-rounded dynamic NTK RoPE; fusion executor has not been qualified. |
| `timesformer` | `TimesformerQModel` | TimeSformer uses bidirectional attention. Projection fusion remains unqualified. |
| `trocr` | `TrOCRQModel` | Definition does not opt this model type into projection fusion. |
| `trocr_vision` | `TrOCRVisionQModel` | TrOCR has separate decoder-state and vision-memory projections and has no projection fusion qualification. |
| `udop` | `UdopQModel` | UDOP uses split T5 decoder attention projections with learned relative bias and document encoder memory. |
| `umt5` | `UMT5QModel` | UMT5 uses split T5 attention projections with independently learned relative bias in every self-attention layer. |
| `unispeech` | `UniSpeechCTCQModel` | UniSpeech CTC keeps split projections in its acoustic encoder. |
| `unispeech-sat` | `UniSpeechSatCTCQModel` | UniSpeech-SAT CTC keeps split projections in its acoustic encoder. |
| `unlimited-ocr` | `UnlimitedOCRQModel` | Native Transformers 5 Unlimited-OCR conditional generation with SAM/vision encoder and dense or routed/shared MoE decoder; fusion executor has not been qualified. |
| `unlimited_ocr` | `UnlimitedOCRQModel` | Native Transformers 5 Unlimited-OCR conditional generation with SAM/vision encoder and dense or routed/shared MoE decoder; fusion executor has not been qualified. |
| `upernet` | `UperNetQModel` | ConvNeXt has no attention projections. |
| `vaultgemma` | `VaultGemmaQModel` | Definition does not opt this model type into projection fusion. |
| `vibevoice_asr` | `VibeVoiceAsrQModel` | Audio-conditioned decoder with two dense speech encoders. Fused projections have not been qualified. |
| `video_llama_3` | `VideoLlama3QModel` | Projection fusion has not been qualified for the VideoLLaMA3 decoder. |
| `video_llava` | `VideoLlavaQModel` | Projection fusion has not been qualified for the Video-LLaVA decoder. |
| `videomae` | `VideoMAEQModel` | VideoMAE uses bidirectional attention. Projection fusion remains unqualified. |
| `vilt` | `ViltQModel` | Vilt has no qualified fusion profile for the bidirectional vision encoder. |
| `vipllava` | `VipLlavaQModel` | Projection fusion has not been qualified for ViP-LLaVA. |
| `visual_bert` | `VisualBertQModel` | VisualBERT has no qualified fusion profile for its joint encoder. |
| `vit` | `ViTQModel` | ViT uses bidirectional attention. Projection fusion remains unqualified. |
| `vit-hybrid` | `ViTHybridQModel` | ViT Hybrid uses bidirectional attention. Projection fusion remains unqualified. |
| `vit_mae` | `ViTMAEQModel` | ViTMAE uses bidirectional attention. Projection fusion remains unqualified. |
| `vit_msn` | `ViTMSNQModel` | ViT-MSN encoder projection fusion awaits qualification. |
| `vitmatte` | `VitMatteQModel` | VitMatte uses relative position biases and native fused QKV. Fusion remains unqualified. |
| `vitpose` | `VitPoseQModel` | VitPose uses ViT blocks and a separate heatmap head. Fusion remains unqualified. |
| `vitpose_backbone` | `VitPoseBackboneQModel` | ViTPose crop features and dataset-specific projections have no qualified fusion profile. |
| `vits` | `VitsQModel` | VITS retains separate relative key and value terms and uses unfused encoder attention. |
| `vivit` | `VivitQModel` | ViViT uses bidirectional attention. Projection fusion remains unqualified. |
| `vjepa2` | `VJEPA2QModel` | V-JEPA 2 encoder projection fusion awaits qualification. |
| `voxtral` | `VoxtralGPTQ` | Installed native layout does not resolve the definition decoder prefix; needs separate layout validation. |
| `voxtral_realtime` | `VoxtralRealtimeQModel` | Audio-conditioned language decoder with delay-gated normalization. Fused projections have not been qualified. |
| `wav2vec2` | `Wav2Vec2CTCQModel` | Wav2Vec2 CTC keeps split projections in its acoustic encoder. |
| `wav2vec2-bert` | `Wav2Vec2BertCTCQModel` | Wav2Vec2-BERT CTC keeps split projections in its relative-key encoder. |
| `wav2vec2-conformer` | `Wav2Vec2ConformerCTCQModel` | Wav2Vec2-Conformer CTC keeps its attention and Macaron projections split. |
| `wavlm` | `WavLMCTCQModel` | WavLM CTC keeps split projections alongside its content-dependent relative position gate. |
| `whisper` | `WhisperDecoderQModel` | Definition does not opt this model type into projection fusion. |
| `xclip` | `XCLIPQModel` | XCLIP has no qualified fusion profile for the bidirectional vision encoder. |
| `xclip_text_model` | `XCLIPTextQModel` | XCLIP has no qualified fusion profile for the causal text encoder. |
| `xclip_vision_model` | `XCLIPVisionQModel` | XCLIP has no qualified fusion profile for the bidirectional vision encoder. |
| `xglm` | `XGLMQModel` | Definition does not opt this model type into projection fusion. |
| `xing4_0` | `Xing4_0QModel` | Only the opt-in routed expert gate/up path with frozen Torch GPTQ LoRA is qualified. |
| `xlm` | `XLMDecoderQModel` | Definition does not opt this model type into projection fusion. |
| `xlm-roberta` | `XLMRobertaDecoderQModel` | Definition does not opt this model type into projection fusion. |
| `xlm-roberta-xl` | `XLMRobertaXLDecoderQModel` | Definition does not opt this model type into projection fusion. |
| `xlnet` | `XLNetDecoderQModel` | Definition does not opt this model type into projection fusion. |
| `xlstm` | `xLSTMQModel` | Definition does not opt this model type into projection fusion. |
| `xmod` | `XmodDecoderQModel` | Definition does not opt this model type into projection fusion. |
| `xverse` | `XverseQModel` | Package-owned XVERSE dense/256K and routed/shared MoE decoder; fusion executor has not been qualified. |
| `yi` | `LlamaQModel` | Native Transformers 5 Llama-backed Yi legacy alias; fusion executor has not been qualified. |
| `yolos` | `YolosQModel` | YOLOS encoder projection fusion awaits qualification. |
| `youtu` | `YoutuQModel` | Definition does not opt this model type into projection fusion. |
| `zamba` | `ZambaQModel` | No separate, non-expert QKV or gate/up role group in the declared module tree. |
| `zamba2` | `Zamba2QModel` | No separate, non-expert QKV or gate/up role group in the declared module tree. |
| `zaya` | `ZayaQModel` | Definition does not opt this model type into projection fusion. |
| `zdtaichu5_0` | `ZDTaichu5QModel` | Package-owned ZDTaichu5 C-RADIO/native Qwen3.5 hybrid multimodal binding; fusion executor has not been qualified. |
| `zoedepth` | `ZoeDepthQModel` | ZoeDepth uses relative BEiT attention. Projection fusion remains unqualified. |
<!-- END GENERATED: fusion-unqualified -->

## Adding or extending a qualification

1. Inspect the real implementation and declared module-plan roles, including
   conditional branches, shared-KV behavior and fused expert conversion.
2. Compose immutable role profiles through target-first `merge(...)`, selecting only the
   eligible families. Concrete module paths and parents must resolve from the
   definition tree; do not add HF class import paths or runtime name heuristics.
3. Add an inventory entry with a tiny real-model config, its concrete loader,
   and independently inspected parent paths/types, then regenerate this page
   with `python scripts/generate_fusion_coverage.py`. The coverage-doc test
   fails when the checked-in page is stale.
4. Run `tests/module_tree/test_fusable_models.py` and the config/consumer suites.
   The registry contract must run on CPU. Native qualification additionally
   requires the GPU matrix in both methods and dtypes; skips do not establish
   numerical qualification.
5. Measure full-model generation and target-workload performance separately
   before making architecture-specific speed or accuracy claims.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python -m pytest \
  tests/module_tree/test_fusable_models.py \
  tests/module_tree/test_fusable_config.py -q
```

See [PR #3567](https://github.com/ModelCloud/GPTQModel/pull/3567) for the
implementation and Llama end-to-end validation.

`dots3_note`: explicit fork calibration/expert adapter; fusion remains unqualified, with no profile enabled by this extraction.

`kimi_k3`: explicit fork calibration/expert adapter; fusion remains unqualified, with no profile enabled by this extraction.

`kimi_linear`: explicit fork calibration/expert adapter; fusion remains unqualified, with no profile enabled by this extraction.
