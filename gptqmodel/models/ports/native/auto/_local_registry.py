# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint model types and tasks implemented by the independent model ports.

The vendor generator owns the separate native tables. All entries here are
strings so importing the registry never imports optional model dependencies.
"""

from gptqmodel_torch.tokenization._tokenizer_classes import tokenizer_defaults

from . import _registry as vendored


_PORTS = "gptqmodel.models.ports."


def _entries(names):
    entries = {}
    for model_type, target in names.items():
        module, _, name = target.rpartition(".")
        entries[model_type] = (_PORTS + module, name)
    return entries


# These packages export names matching the public architecture and individual
# submodel names. Checkpoint model_type strings do not always match package names.
_FAMILIES = {
    "beam": "beam.Beam",
    "dory": "dory.Dory",
    "ergo": "ergo.Ergo",
    "granite_docling": "granite_docling.GraniteDocling",
    "granite_docling_text": "granite_docling.GraniteDoclingText",
    "granite_docling_vision": "granite_docling.GraniteDoclingVision",
    "hy_v4_vl": "hy_v4_vl.HYV4VL",
    "hy_v4_vl_text": "hy_v4_vl.HYV4VLText",
    "hy_v4_vl_vision": "hy_v4_vl.HYV4VLVision",
    "inkling2": "inkling2.Inkling2",
    "inkling2_text": "inkling2.Inkling2Text",
    "inkling2_vision": "inkling2.Inkling2Vision",
    "inkling2_loop": "inkling2_loop.Inkling2Loop",
    "inkling2_loop_text": "inkling2_loop.Inkling2LoopText",
    "inkling2_loop_vision": "inkling2_loop.Inkling2LoopVision",
    "kolibri1_1": "kolibri1_1.Kolibri1_1",
    "lara_mini": "lara_mini.LaraMini",
    "llava_onevision1_5": "llava_onevision1_5.LlavaOnevision15",
    "llava_onevision1_5_vision": "llava_onevision1_5.LlavaOnevision15Vision",
    "minicpm5_moe": "minicpm5_moe.MiniCPM5Moe",
    "omniasr": "omniasr.OmniASR",
    "omniasr_audio": "omniasr.OmniASRAudio",
    "omniasr_ctc": "omniasr.OmniASRCTC",
    "ovis2_5": "ovis2_5.native_ovis.Ovis2_5",
    "ovis2_5_vision": "ovis2_5.native_ovis.Ovis2_5Vision",
    "pi05": "pi05.PI05",
    "qwen4": "qwen4.Qwen4",
    "qwen4_text": "qwen4.Qwen4Text",
    "qwen4_vision": "qwen4.Qwen4Vision",
    "qwen4_moe": "qwen4_moe.Qwen4Moe",
    "qwen4_moe_text": "qwen4_moe.Qwen4MoeText",
    "qwen4_moe_vision": "qwen4_moe.Qwen4MoeVision",
    "sdar": "sdar.SDAR",
    "wavtokenizer": "wavtokenizer.WavTokenizer",
    "wavtokenizer_encoder": "wavtokenizer.WavTokenizerEncoder",
}
_VARIANTS = {
    "internlm3": ("InternLM3", "llama"),
    "iquestcoder": ("IQuestCoder", "llama"),
    "param2moe": ("Param2Moe", "glm4_moe"),
    "sarvam_moe": ("SarvamMoE", "glm4_moe"),
    "sarvam_mla": ("SarvamMLA", "deepseek_v3"),
}
_APERTUS = {"apertus1p5": "Apertus1p5", "apertus1p5_text": "Apertus1p5Text",
            "apertus1p5_vision_tokenizer": "Apertus1p5VisionTokenizer"}

# Decoder families whose three public classes share the same module and class prefix.
_DECODERS = {
    "iquestloopcoder": "iquestloopcoder.IQuestLoopCoder",
    "aria_text": "aria_text.AriaText",
    "bamba": "bamba.Bamba",
    "biogpt": "biogpt.BioGpt",
    "bitnet": "differential.BitNet",
    "blt": "blt.Blt",
    "cpmant": "cpmant.CpmAnt",
    "cwm": "cwm.Cwm",
    "diffllama": "differential.DiffLlama",
    "doge": "doge.Doge",
    "exaone_moe": "exaone_moe.ExaoneMoe",
    "flex_olmo": "flex_olmo.FlexOlmo",
    "fuyu": "fuyu.Fuyu",
    "git": "git.Git",
    "gpt_neox_japanese": "gpt_neox_japanese.GPTNeoXJapanese",
    "granitemoeshared": "granitemoeshared.GraniteMoeShared",
    "hy_v4": "hy_v4.HYV4",
    "jais2": "jais2.Jais2",
    "jetmoe": "jetmoe.JetMoe",
    "mamba": "mamba_ssm.Mamba",
    "mamba2": "mamba_ssm.Mamba2",
    "mellum": "mellum.Mellum",
    "modernbert-decoder": "modernbert_decoder.ModernBertDecoder",
    "moshi": "moshi.Moshi",
    "nanochat": "nanochat.NanoChat",
    "persimmon": "persimmon.Persimmon",
    "phi3small": "phi3small.Phi3Small",
    "recurrent_gemma": "recurrent_gemma.RecurrentGemma",
    "rwkv": "rwkv.Rwkv",
    "xglm": "xglm.XGLM",
    "xlstm": "xlstm.xLSTM",
    "zaya": "zaya.Zaya",
}

CONFIG = vendored.CONFIG | _entries({
    "speech_to_text": "speech_to_text.configuration.Speech2TextConfig",
    "video_llava": "video_llava.configuration.VideoLlavaConfig",
    "vipllava": "vipllava.configuration.VipLlavaConfig",
    "lighton_ocr": "lighton_ocr.configuration.LightOnOcrConfig",
    **{key: path + "Config" for key, path in _DECODERS.items()},
    "blt_patcher": "blt.BltPatcherConfig",
    "blt_local_encoder": "blt.BltLocalEncoderConfig",
    "blt_local_decoder": "blt.BltLocalDecoderConfig",
    "blt_global_transformer": "blt.BltGlobalTransformerConfig",
    "moss_transcribe_diarize_audio": "moss_transcribe_diarize.MossTranscribeDiarizeAudioConfig",
    "moss_transcribe_diarize": "moss_transcribe_diarize.MossTranscribeDiarizeConfig",
    "aria": "aria.AriaConfig",
    "musicgen_melody_decoder": "musicgen.MusicgenMelodyDecoderConfig",
    "musicgen_decoder": "musicgen.MusicgenDecoderConfig",
    "xlnet": "xlnet_decoder.XLNetConfig",
    "reformer": "reformer.ReformerConfig",
    "xlm": "xlm_causal.XLMConfig",
    "xmod": "bert_decoders.modeling.XmodConfig",
    "roc_bert": "bert_decoders.modeling.RoCBertConfig",
    "rembert": "bert_decoders.modeling.RemBertConfig",
    "xlm-roberta-xl": "bert_decoders.modeling.XLMRobertaXLConfig",
    "roberta-prelayernorm": "bert_decoders.modeling.RobertaPreLayerNormConfig",
    "megatron-bert": "bert_decoders.modeling.MegatronBertConfig",
    "nemotron": "decoder_variants.configuration.NemotronConfig",
    "hyperclovax": "decoder_variants.configuration.HyperCLOVAXConfig",
    "kolibri1": "decoder_variants.configuration.Kolibri1Config",
    "youtu": "decoder_variants.configuration.YoutuConfig",
    "ministral": "decoder_variants.configuration.MinistralConfig",
    "vaultgemma": "decoder_variants.configuration.VaultGemmaConfig",
    "axk1": "decoder_variants.configuration.AXK1Config",
    "arcee": "decoder_variants.configuration.ArceeConfig",
    "git_vision_model": "git.GitVisionConfig",
    "prophetnet": "prophetnet.ProphetNetConfig",
    "emu3_text_model": "emu3.Emu3TextConfig",
    "Emu3": "emu3.Emu3TextConfig",
    "trocr": "seq_decoders.TrOCRConfig",
    "plbart": "seq_decoders.PLBartConfig",
    "pegasus": "seq_decoders.PegasusConfig",
    "mvp": "seq_decoders.MvpConfig",
    "mbart": "seq_decoders.MBartConfig",
    "marian": "seq_decoders.MarianConfig",
    "blenderbot-small": "seq_decoders.BlenderbotSmallConfig",
    "blenderbot": "seq_decoders.BlenderbotConfig",
    "bigbird_pegasus": "seq_decoders.BigBirdPegasusConfig",
    "openai-gpt": "openai_gpt.OpenAIGPTConfig",
    "ctrl": "ctrl.CTRLConfig",
    "roformer": "bert_decoders.modeling.RoFormerConfig",
    "big_bird": "bert_decoders.modeling.BigBirdConfig",
    "ernie": "bert_decoders.modeling.ErnieConfig",
    "electra": "bert_decoders.modeling.ElectraConfig",
    "data2vec-text": "bert_decoders.modeling.Data2VecTextConfig",
    "xlm-roberta": "bert_decoders.modeling.XLMRobertaConfig",
    "camembert": "bert_decoders.modeling.CamembertConfig",
    "bert-generation": "bert_decoders.modeling.BertGenerationConfig",
    "bert": "bert_decoders.modeling.BertConfig",
    **{key: path + "Config" for key, path in _FAMILIES.items()},
    **{key: "language_variants." + name + "Config" for key, (name, _) in _VARIANTS.items()},
    **{key: "apertus.configuration_apertus1p5." + name + "Config" for key, name in _APERTUS.items()},
    "jev": "jev.JevConfig",
    "exaone": "exaone.configuration_exaone.ExaoneConfig",
    "molmo3": "molmo3.configuration_molmo3.Molmo3Config",
    "molmo3_adapter": "molmo3.configuration_molmo3.Molmo3AdapterConfig",
    "molmo3_text": "molmo3.configuration_molmo3.Molmo3TextConfig",
    "molmo3_vision": "molmo3.configuration_molmo3.Molmo3VisionConfig",
    "mistral_large4": "mistral_large4.MistralLarge4Config",
    "mistral_large4_text": "mistral_large4.MistralLarge4TextConfig",
})
MODEL = vendored.MODEL | _entries({
    "video_llava": "video_llava.modeling.VideoLlavaModel",
    "vipllava": "vipllava.modeling.VipLlavaModel",
    "lighton_ocr": "lighton_ocr.modeling.LightOnOcrModel",
    **{key: path + "Model" for key, path in _DECODERS.items()},
    "moss_transcribe_diarize_audio": "moss_transcribe_diarize.MossTranscribeDiarizeAudioModel",
    "moss_transcribe_diarize": "moss_transcribe_diarize.MossTranscribeDiarizeModel",
    "aria": "aria.AriaModel",
    "musicgen_melody_decoder": "musicgen.MusicgenMelodyModel",
    "musicgen_decoder": "musicgen.MusicgenModel",
    "reformer": "reformer.ReformerModel",
    "nemotron": "decoder_variants.modeling.NemotronModel",
    "hyperclovax": "decoder_variants.modeling.HyperCLOVAXModel",
    "kolibri1": "decoder_variants.modeling.Kolibri1Model",
    "youtu": "decoder_variants.modeling.YoutuModel",
    "ministral": "decoder_variants.modeling.MinistralModel",
    "vaultgemma": "decoder_variants.modeling.VaultGemmaModel",
    "axk1": "decoder_variants.modeling.AXK1Model",
    "arcee": "decoder_variants.modeling.ArceeModel",
    "emu3_text_model": "emu3.Emu3TextModel",
    "Emu3": "emu3.Emu3TextModel",
    "openai-gpt": "openai_gpt.OpenAIGPTModel",
    "ctrl": "ctrl.CTRLModel",
    **{key: path + "Model" for key, path in _FAMILIES.items()},
    **{key: "apertus.modeling_apertus1p5." + name + "Model" for key, name in _APERTUS.items()},
    "exaone": "exaone.modeling_exaone.ExaoneModel",
    "molmo3": "molmo3.modeling_molmo3.Molmo3Model",
    "molmo3_text": "molmo3.modeling_molmo3.Molmo3TextModel",
    "molmo3_vision": "molmo3.modeling_molmo3.Molmo3VisionModel",
    "mistral_large4": "mistral_large4.MistralLarge4Model",
    "mistral_large4_text": "mistral_large4.MistralLarge4TextModel",
}) | {key: vendored.MODEL[family] for key, (_, family) in _VARIANTS.items()}
CAUSAL_LM = vendored.CAUSAL_LM | _entries({
    **{key: path + "ForCausalLM" for key, path in _DECODERS.items()},
    "moss_transcribe_diarize": "moss_transcribe_diarize.MossTranscribeDiarizeForConditionalGeneration",
    "musicgen_melody_decoder": "musicgen.MusicgenMelodyForCausalLM",
    "musicgen_decoder": "musicgen.MusicgenForCausalLM",
    "xlnet": "xlnet_decoder.XLNetLMHeadModel",
    "reformer": "reformer.ReformerModelWithLMHead",
    "xlm": "xlm_causal.XLMWithLMHeadModel",
    "xmod": "bert_decoders.modeling.XmodForCausalLM",
    "roc_bert": "bert_decoders.modeling.RoCBertForCausalLM",
    "rembert": "bert_decoders.modeling.RemBertForCausalLM",
    "xlm-roberta-xl": "bert_decoders.modeling.XLMRobertaXLForCausalLM",
    "roberta-prelayernorm": "bert_decoders.modeling.RobertaPreLayerNormForCausalLM",
    "megatron-bert": "bert_decoders.modeling.MegatronBertForCausalLM",
    "nemotron": "decoder_variants.modeling.NemotronForCausalLM",
    "hyperclovax": "decoder_variants.modeling.HyperCLOVAXForCausalLM",
    "kolibri1": "decoder_variants.modeling.Kolibri1ForCausalLM",
    "youtu": "decoder_variants.modeling.YoutuForCausalLM",
    "ministral": "decoder_variants.modeling.MinistralForCausalLM",
    "vaultgemma": "decoder_variants.modeling.VaultGemmaForCausalLM",
    "axk1": "decoder_variants.modeling.AXK1ForCausalLM",
    "arcee": "decoder_variants.modeling.ArceeForCausalLM",
    "prophetnet": "prophetnet.ProphetNetForCausalLM",
    "beam": "beam.BeamForCausalLM",
    "emu3_text_model": "emu3.Emu3ForCausalLM",
    "Emu3": "emu3.Emu3ForCausalLM",
    "trocr": "seq_decoders.TrOCRForCausalLM",
    "plbart": "seq_decoders.PLBartForCausalLM",
    "pegasus": "seq_decoders.PegasusForCausalLM",
    "mvp": "seq_decoders.MvpForCausalLM",
    "mbart": "seq_decoders.MBartForCausalLM",
    "marian": "seq_decoders.MarianForCausalLM",
    "blenderbot-small": "seq_decoders.BlenderbotSmallForCausalLM",
    "blenderbot": "seq_decoders.BlenderbotForCausalLM",
    "bigbird_pegasus": "seq_decoders.BigBirdPegasusForCausalLM",
    "openai-gpt": "openai_gpt.OpenAIGPTLMHeadModel",
    "ctrl": "ctrl.CTRLLMHeadModel",
    "roformer": "bert_decoders.modeling.RoFormerForCausalLM",
    "big_bird": "bert_decoders.modeling.BigBirdForCausalLM",
    "ernie": "bert_decoders.modeling.ErnieForCausalLM",
    "electra": "bert_decoders.modeling.ElectraForCausalLM",
    "data2vec-text": "bert_decoders.modeling.Data2VecTextForCausalLM",
    "xlm-roberta": "bert_decoders.modeling.XLMRobertaForCausalLM",
    "camembert": "bert_decoders.modeling.CamembertForCausalLM",
    "roberta": "bert_decoders.modeling.RobertaForCausalLM",
    "bert-generation": "bert_decoders.modeling.BertGenerationDecoder",
    "bert": "bert_decoders.modeling.BertLMHeadModel",
    **{key: _FAMILIES[key] + "ForCausalLM" for key in ("dory", "ergo", "kolibri1_1", "lara_mini", "minicpm5_moe", "sdar")},
    "qwen4": "qwen4.Qwen4ForCausalLM",
    "qwen4_text": "qwen4.Qwen4ForCausalLM",
    "qwen4_moe": "qwen4_moe.Qwen4MoeForCausalLM",
    "qwen4_moe_text": "qwen4_moe.Qwen4MoeForCausalLM",
    "exaone": "exaone.modeling_exaone.ExaoneForCausalLM",
    "apertus1p5_text": "apertus.modeling_apertus1p5.Apertus1p5TextForCausalLM",
    "inkling2_loop_text": "inkling2_loop.Inkling2LoopForCausalLM",
    "inkling2_text": "inkling2.Inkling2ForCausalLM",
    "mistral_large4_text": "mistral_large4.MistralLarge4ForCausalLM",
}) | {key: vendored.CAUSAL_LM[family] for key, (_, family) in _VARIANTS.items()}
_CONDITIONAL = _entries({
    "video_llava": "video_llava.modeling.VideoLlavaForConditionalGeneration",
    "vipllava": "vipllava.modeling.VipLlavaForConditionalGeneration",
    "lighton_ocr": "lighton_ocr.modeling.LightOnOcrForConditionalGeneration",
    "aria": "aria.AriaForConditionalGeneration",
    "git": "git.GitForCausalLM",
    "fuyu": "fuyu.FuyuForCausalLM",
    **{key: _FAMILIES[key] + "ForConditionalGeneration"
       for key in ("granite_docling", "hy_v4_vl", "inkling2", "inkling2_loop", "llava_onevision1_5", "ovis2_5", "pi05", "qwen4", "qwen4_moe")},
    "apertus1p5": "apertus.modeling_apertus1p5.Apertus1p5ForConditionalGeneration",
    "molmo3": "molmo3.modeling_molmo3.Molmo3ForConditionalGeneration",
    "mistral_large4": "mistral_large4.MistralLarge4ForConditionalGeneration",
})
IMAGE_TEXT_TO_TEXT = vendored.IMAGE_TEXT_TO_TEXT | _CONDITIONAL
SPEECH_SEQ2SEQ = _entries({
    "omniasr": "omniasr.OmniASRForConditionalGeneration",
    "speech_to_text": "speech_to_text.modeling.Speech2TextForConditionalGeneration",
})
MULTIMODAL_LM = vendored.MULTIMODAL_LM | _CONDITIONAL | SPEECH_SEQ2SEQ | {
    "moss_transcribe_diarize": CAUSAL_LM["moss_transcribe_diarize"],
}
PRETRAINING = vendored.PRETRAINING | {k: _CONDITIONAL[k] for k in ("inkling2", "inkling2_loop")} | SPEECH_SEQ2SEQ
AUDIO_TOKENIZATION = {"wavtokenizer": MODEL["wavtokenizer"]}
CTC = _entries({"omniasr_ctc": "omniasr.OmniASRForCTC"})
DECISION = _entries({key: "jev.JevForDecision" for key in ("jev", "gemma4", "qwen2", "qwen3_5", "qwen3_5_moe", "qwen3_5_text")})
TOKEN_CLASSIFICATION = _entries({"beam": "beam.BeamForTokenClassification"})

PROCESSOR = vendored.PROCESSOR | _entries({
    "speech_to_text": "speech_to_text.processing.Speech2TextProcessor",
    "video_llava": "video_llava.processing.VideoLlavaProcessor",
    "vipllava": "native.llava.processing_llava.LlavaProcessor",
    "lighton_ocr": "lighton_ocr.processing.LightOnOcrProcessor",
    "moss_transcribe_diarize": "moss_transcribe_diarize.processing.MossTranscribeDiarizeProcessor",
    "aria": "aria.processing.AriaProcessor",
    "git": "git.processing.GitProcessor",
    "fuyu": "fuyu.processing.FuyuProcessor",
    "apertus1p5": "apertus.processing_apertus1p5.Apertus1p5Processor",
    "granite_docling": "granite_docling.GraniteDoclingProcessor",
    "hy_v4_vl": "hy_v4_vl.processing.HYV4VLProcessor",
    "jev": "jev.JevProcessor",
    "inkling2": "inkling2_loop.processing.Inkling2Processor",
    "inkling2_loop": "inkling2_loop.processing.Inkling2Processor",
    "omniasr": "omniasr.OmniASRProcessor",
    "omniasr_ctc": "omniasr.OmniASRCTCProcessor",
    "pi05": "pi05.PI05Processor",
    "ovis2_5": "ovis2_5.native_processor.Ovis2_5Processor",
    "llava_onevision1_5": "llava_onevision1_5.processing.LlavaOnevision15Processor",
    "molmo3": "molmo3.processing_molmo3.Molmo3Processor",
    "qwen4": "qwen4.processing_qwen4.Qwen4VLProcessor",
    "qwen4_moe": "qwen4.processing_qwen4.Qwen4VLProcessor",
    "mistral_large4": "mistral_large4.processing_mistral_large4.MistralLarge4Processor",
})
# These processors own checkpoint-specific component selection, e.g. a video
# processor inferred from the release's image metadata or JEV's nested backbone.
PROCESSOR_LOADERS = {key: PROCESSOR[key] for key in (
    "apertus1p5", "granite_docling", "hy_v4_vl", "inkling2", "inkling2_loop", "jev",
    "lighton_ocr", "llava_onevision1_5", "omniasr", "omniasr_ctc", "pi05", "speech_to_text", "video_llava",
)}
VIDEO_PROCESSOR = vendored.VIDEO_PROCESSOR | _entries({
    "video_llava": "video_llava.processing.VideoLlavaVideoProcessor",
    "hy_v4_vl": "hy_v4_vl.processing.HYV4VLVideoProcessor",
    "ovis2_5": "ovis2_5.native_processor.Ovis2_5VideoProcessor",
    "molmo3": "molmo3.video_processing_molmo3.Molmo3VideoProcessor",
}) | {key: vendored.VIDEO_PROCESSOR["qwen3_vl"] for key in ("qwen4", "qwen4_moe")}

DEFAULT_TOKENIZERS = tokenizer_defaults(vendored.CONFIG, vendored.TOKENIZER_CLASSES)
TOKENIZER = DEFAULT_TOKENIZERS | _entries({
    "ergo": "ergo.ErgoTokenizer",
    "phi3small": "phi3small.Phi3SmallTokenizer",
    "plamo3": "plamo3.Plamo3Tokenizer",
    "sdar": "qwen.tokenization_qwen2.Qwen2Tokenizer",
}) | {"Emu3": ("gptqmodel_torch.tokenization.emu3", "Emu3Tokenizer")}

IMAGE_PROCESSOR = vendored.IMAGE_PROCESSOR | _entries({
    "aria": "aria.processing.AriaImageProcessor",
    "git": "native.clip.image_processing_clip.CLIPImageProcessor",
    "fuyu": "fuyu.processing.FuyuImageProcessor",
    "ovis2_5": "ovis2_5.native_processor.Ovis2_5ImageProcessor",
    "apertus1p5": "apertus.image_processing_apertus1p5.Apertus1p5ImageProcessor",
    "granite_docling": "granite_docling.GraniteDoclingImageProcessor",
    "hy_v4_vl": "hy_v4_vl.processing.HYV4VLImageProcessor",
    "inkling2": "inkling2_loop.image_processing.Inkling2ImageProcessor",
    "inkling2_loop": "inkling2_loop.image_processing.Inkling2ImageProcessor",
    "molmo3": "molmo3.image_processing_molmo2.Molmo2ImageProcessor",
    "mistral_large4": "mistral_large4.processing_mistral_large4.MistralLarge4ImageProcessor",
}) | {key: vendored.IMAGE_PROCESSOR["qwen3_vl"] for key in ("qwen4", "qwen4_moe")} | {"vipllava": vendored.IMAGE_PROCESSOR["llava"]}
FEATURE_EXTRACTOR = vendored.FEATURE_EXTRACTOR | _entries({
    "speech_to_text": "speech_to_text.processing.Speech2TextFeatureExtractor",
    "moss_transcribe_diarize": "moss_transcribe_diarize.processing.MossTranscribeDiarizeFeatureExtractor",
    "omniasr": "omniasr.OmniASRFeatureExtractor",
    "omniasr_audio": "omniasr.OmniASRFeatureExtractor",
    "omniasr_ctc": "omniasr.OmniASRFeatureExtractor",
    "apertus1p5": "apertus.feature_extraction_wavtokenizer.WavTokenizerFeatureExtractor",
    "wavtokenizer": "apertus.feature_extraction_wavtokenizer.WavTokenizerFeatureExtractor",
    "wavtokenizer_encoder": "apertus.feature_extraction_wavtokenizer.WavTokenizerFeatureExtractor",
})
