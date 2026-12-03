# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint model types and tasks implemented by the independent model ports.

The vendor generator owns the separate native tables. All entries here are
strings so importing the registry never imports optional model dependencies.
"""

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

CONFIG = vendored.CONFIG | _entries({
    "modernbert-decoder": "modernbert_decoder.ModernBertDecoderConfig",
    "emu3_text_model": "emu3.Emu3TextConfig",
    "Emu3": "emu3.Emu3TextConfig",
    "fuyu": "fuyu.FuyuConfig",
    "trocr": "seq_decoders.TrOCRConfig",
    "plbart": "seq_decoders.PLBartConfig",
    "pegasus": "seq_decoders.PegasusConfig",
    "mvp": "seq_decoders.MvpConfig",
    "mbart": "seq_decoders.MBartConfig",
    "marian": "seq_decoders.MarianConfig",
    "blenderbot-small": "seq_decoders.BlenderbotSmallConfig",
    "blenderbot": "seq_decoders.BlenderbotConfig",
    "bigbird_pegasus": "seq_decoders.BigBirdPegasusConfig",
    "bitnet": "differential.BitNetConfig",
    "diffllama": "differential.DiffLlamaConfig",
    "openai-gpt": "openai_gpt.OpenAIGPTConfig",
    "ctrl": "ctrl.CTRLConfig",
    "aria_text": "aria_text.AriaTextConfig",
    "roformer": "bert_decoders.modeling.RoFormerConfig",
    "big_bird": "bert_decoders.modeling.BigBirdConfig",
    "ernie": "bert_decoders.modeling.ErnieConfig",
    "electra": "bert_decoders.modeling.ElectraConfig",
    "data2vec-text": "bert_decoders.modeling.Data2VecTextConfig",
    "xlm-roberta": "bert_decoders.modeling.XLMRobertaConfig",
    "camembert": "bert_decoders.modeling.CamembertConfig",
    "bert-generation": "bert_decoders.modeling.BertGenerationConfig",
    "bert": "bert_decoders.modeling.BertConfig",
    "nanochat": "nanochat.NanoChatConfig",
    "hy_v4": "hy_v4.HYV4Config",
    "cwm": "cwm.CwmConfig",
    "mellum": "mellum.MellumConfig",
    "exaone_moe": "exaone_moe.ExaoneMoeConfig",
    "bamba": "bamba.BambaConfig",
    "gpt_neox_japanese": "gpt_neox_japanese.GPTNeoXJapaneseConfig",
    "biogpt": "biogpt.BioGptConfig",
    "mamba2": "mamba_ssm.Mamba2Config",
    "mamba": "mamba_ssm.MambaConfig",
    "xglm": "xglm.XGLMConfig",
    "persimmon": "persimmon.PersimmonConfig",
    "jais2": "jais2.Jais2Config",
    "granitemoeshared": "granitemoeshared.GraniteMoeSharedConfig",
    "flex_olmo": "flex_olmo.FlexOlmoConfig",
    **{key: path + "Config" for key, path in _FAMILIES.items()},
    **{key: "language_variants." + name + "Config" for key, (name, _) in _VARIANTS.items()},
    **{key: "apertus.configuration_apertus1p5." + name + "Config" for key, name in _APERTUS.items()},
    "jev": "jev.JevConfig",
    "exaone": "exaone.configuration_exaone.ExaoneConfig",
})
MODEL = vendored.MODEL | _entries({
    "modernbert-decoder": "modernbert_decoder.ModernBertDecoderModel",
    "emu3_text_model": "emu3.Emu3TextModel",
    "Emu3": "emu3.Emu3TextModel",
    "fuyu": "fuyu.FuyuModel",
    "bitnet": "differential.BitNetModel",
    "diffllama": "differential.DiffLlamaModel",
    "openai-gpt": "openai_gpt.OpenAIGPTModel",
    "ctrl": "ctrl.CTRLModel",
    "aria_text": "aria_text.AriaTextModel",
    "nanochat": "nanochat.NanoChatModel",
    "hy_v4": "hy_v4.HYV4Model",
    "cwm": "cwm.CwmModel",
    "mellum": "mellum.MellumModel",
    "exaone_moe": "exaone_moe.ExaoneMoeModel",
    "bamba": "bamba.BambaModel",
    "gpt_neox_japanese": "gpt_neox_japanese.GPTNeoXJapaneseModel",
    "biogpt": "biogpt.BioGptModel",
    "mamba2": "mamba_ssm.Mamba2Model",
    "mamba": "mamba_ssm.MambaModel",
    "xglm": "xglm.XGLMModel",
    "persimmon": "persimmon.PersimmonModel",
    "jais2": "jais2.Jais2Model",
    "granitemoeshared": "granitemoeshared.GraniteMoeSharedModel",
    "flex_olmo": "flex_olmo.FlexOlmoModel",
    **{key: path + "Model" for key, path in _FAMILIES.items()},
    **{key: "apertus.modeling_apertus1p5." + name + "Model" for key, name in _APERTUS.items()},
    "exaone": "exaone.modeling_exaone.ExaoneModel",
}) | {key: vendored.MODEL[family] for key, (_, family) in _VARIANTS.items()}
CAUSAL_LM = vendored.CAUSAL_LM | _entries({
    "modernbert-decoder": "modernbert_decoder.ModernBertDecoderForCausalLM",
    "emu3_text_model": "emu3.Emu3ForCausalLM",
    "Emu3": "emu3.Emu3ForCausalLM",
    "fuyu": "fuyu.FuyuForCausalLM",
    "trocr": "seq_decoders.TrOCRForCausalLM",
    "plbart": "seq_decoders.PLBartForCausalLM",
    "pegasus": "seq_decoders.PegasusForCausalLM",
    "mvp": "seq_decoders.MvpForCausalLM",
    "mbart": "seq_decoders.MBartForCausalLM",
    "marian": "seq_decoders.MarianForCausalLM",
    "blenderbot-small": "seq_decoders.BlenderbotSmallForCausalLM",
    "blenderbot": "seq_decoders.BlenderbotForCausalLM",
    "bigbird_pegasus": "seq_decoders.BigBirdPegasusForCausalLM",
    "bitnet": "differential.BitNetForCausalLM",
    "diffllama": "differential.DiffLlamaForCausalLM",
    "openai-gpt": "openai_gpt.OpenAIGPTLMHeadModel",
    "ctrl": "ctrl.CTRLLMHeadModel",
    "aria_text": "aria_text.AriaTextForCausalLM",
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
    "nanochat": "nanochat.NanoChatForCausalLM",
    "hy_v4": "hy_v4.HYV4ForCausalLM",
    "cwm": "cwm.CwmForCausalLM",
    "mellum": "mellum.MellumForCausalLM",
    "exaone_moe": "exaone_moe.ExaoneMoeForCausalLM",
    "bamba": "bamba.BambaForCausalLM",
    "gpt_neox_japanese": "gpt_neox_japanese.GPTNeoXJapaneseForCausalLM",
    "biogpt": "biogpt.BioGptForCausalLM",
    "mamba2": "mamba_ssm.Mamba2ForCausalLM",
    "mamba": "mamba_ssm.MambaForCausalLM",
    "xglm": "xglm.XGLMForCausalLM",
    "persimmon": "persimmon.PersimmonForCausalLM",
    "jais2": "jais2.Jais2ForCausalLM",
    "granitemoeshared": "granitemoeshared.GraniteMoeSharedForCausalLM",
    "flex_olmo": "flex_olmo.FlexOlmoForCausalLM",
    **{key: _FAMILIES[key] + "ForCausalLM" for key in ("dory", "ergo", "kolibri1_1", "lara_mini", "minicpm5_moe")},
    "exaone": "exaone.modeling_exaone.ExaoneForCausalLM",
    "apertus1p5_text": "apertus.modeling_apertus1p5.Apertus1p5TextForCausalLM",
    "inkling2_loop_text": "inkling2_loop.Inkling2LoopForCausalLM",
    "inkling2_text": "inkling2.Inkling2ForCausalLM",
}) | {key: vendored.CAUSAL_LM[family] for key, (_, family) in _VARIANTS.items()}
_CONDITIONAL = _entries({
    "fuyu": "fuyu.FuyuForCausalLM",
    **{key: _FAMILIES[key] + "ForConditionalGeneration"
       for key in ("granite_docling", "hy_v4_vl", "inkling2", "inkling2_loop", "llava_onevision1_5", "ovis2_5", "pi05")},
    "apertus1p5": "apertus.modeling_apertus1p5.Apertus1p5ForConditionalGeneration",
})
IMAGE_TEXT_TO_TEXT = vendored.IMAGE_TEXT_TO_TEXT | _CONDITIONAL
SPEECH_SEQ2SEQ = _entries({"omniasr": "omniasr.OmniASRForConditionalGeneration"})
MULTIMODAL_LM = vendored.MULTIMODAL_LM | _CONDITIONAL | SPEECH_SEQ2SEQ
PRETRAINING = vendored.PRETRAINING | {k: _CONDITIONAL[k] for k in ("inkling2", "inkling2_loop")} | SPEECH_SEQ2SEQ
AUDIO_TOKENIZATION = {"wavtokenizer": MODEL["wavtokenizer"]}
CTC = _entries({"omniasr_ctc": "omniasr.OmniASRForCTC"})
DECISION = _entries({key: "jev.JevForDecision" for key in ("jev", "gemma4", "qwen2", "qwen3_5", "qwen3_5_moe", "qwen3_5_text")})
TOKEN_CLASSIFICATION = _entries({"beam": "beam.BeamForTokenClassification"})

PROCESSOR = vendored.PROCESSOR | _entries({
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
})
# These processors own checkpoint-specific component selection, e.g. a video
# processor inferred from the release's image metadata or JEV's nested backbone.
PROCESSOR_LOADERS = {key: PROCESSOR[key] for key in (
    "apertus1p5", "granite_docling", "hy_v4_vl", "inkling2", "inkling2_loop", "jev",
    "llava_onevision1_5", "omniasr", "omniasr_ctc", "pi05",
)}
VIDEO_PROCESSOR = vendored.VIDEO_PROCESSOR | _entries({
    "hy_v4_vl": "hy_v4_vl.processing.HYV4VLVideoProcessor",
    "ovis2_5": "ovis2_5.native_processor.Ovis2_5VideoProcessor",
})
TOKENIZER = vendored.TOKENIZER | _entries({
    "ergo": "ergo.ErgoTokenizer", "Emu3": "emu3.tokenization.Emu3Tokenizer",
})
IMAGE_PROCESSOR = vendored.IMAGE_PROCESSOR | _entries({
    "fuyu": "fuyu.processing.FuyuImageProcessor",
    "ovis2_5": "ovis2_5.native_processor.Ovis2_5ImageProcessor",
    "apertus1p5": "apertus.image_processing_apertus1p5.Apertus1p5ImageProcessor",
    "granite_docling": "granite_docling.GraniteDoclingImageProcessor",
    "hy_v4_vl": "hy_v4_vl.processing.HYV4VLImageProcessor",
    "inkling2": "inkling2_loop.image_processing.Inkling2ImageProcessor",
    "inkling2_loop": "inkling2_loop.image_processing.Inkling2ImageProcessor",
})
FEATURE_EXTRACTOR = vendored.FEATURE_EXTRACTOR | _entries({
    "omniasr": "omniasr.OmniASRFeatureExtractor",
    "omniasr_audio": "omniasr.OmniASRFeatureExtractor",
    "omniasr_ctc": "omniasr.OmniASRFeatureExtractor",
    "apertus1p5": "apertus.feature_extraction_wavtokenizer.WavTokenizerFeatureExtractor",
    "wavtokenizer": "apertus.feature_extraction_wavtokenizer.WavTokenizerFeatureExtractor",
    "wavtokenizer_encoder": "apertus.feature_extraction_wavtokenizer.WavTokenizerFeatureExtractor",
})
