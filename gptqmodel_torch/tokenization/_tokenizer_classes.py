# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned tokenizer class registry.

Adapted from ``transformers.models.auto.tokenization_auto`` (Apache-2.0,
Copyright 2025 The HuggingFace Team). Keeping the model-type mapping and
class-name resolution here lets the tokenization package resolve declared
tokenizer classes without importing the framework's auto tokenizer module.
"""

from __future__ import annotations


_TOKENIZER_CLASS_RESOLVERS = []

_LEAF_TOKENIZER_CLASSES = {
    "TokenizerBase": ("gptqmodel_torch.runtime.tokenization", "TokenizerBase"),
    # External tokenizer_config.json declarations select native implementations.
    "PreTrainedTokenizer": ("gptqmodel_torch.runtime.tokenization", "PythonBackend"),
    "PythonBackend": ("gptqmodel_torch.runtime.tokenization", "PythonBackend"),
    "TokenizersBackend": ("gptqmodel_torch.runtime.tokenization", "TokenizersBackend"),
    "PreTrainedTokenizerFast": ("gptqmodel_torch.runtime.tokenization", "TokenizersBackend"),
    "LlamaTokenizer": ("gptqmodel_torch.tokenization.legacy_llama", "LlamaTokenizer"),
    "IQuestCoderTokenizer": ("gptqmodel_torch.runtime.tokenization", "TokenizersBackend"),
    "LlamaTokenizerFast": ("gptqmodel_torch.tokenization.legacy_llama", "LlamaTokenizer"),
    "GemmaTokenizer": ("gptqmodel_torch.tokenization.legacy_gemma", "GemmaTokenizer"),
    "GPT2Tokenizer": ("gptqmodel_torch.tokenization.legacy_gpt2", "GPT2Tokenizer"),
    "RobertaTokenizer": ("gptqmodel_torch.tokenization.legacy_roberta", "RobertaTokenizer"),
    "RobertaTokenizerFast": ("gptqmodel_torch.tokenization.legacy_roberta", "RobertaTokenizer"),
    "Plamo3Tokenizer": ("gptqmodel_torch.tokenization.plamo3", "Plamo3Tokenizer"),
}


def tokenizer_defaults(model_types, port_classes):
    """Map model types to provider paths without importing optional tokenizer modules."""
    defaults = {}
    for model_type in model_types:
        name = TOKENIZER_MAPPING_NAMES.get(model_type)
        if name is None:
            continue
        entry = _LEAF_TOKENIZER_CLASSES.get(name)
        defaults[model_type] = entry if entry is not None else (port_classes[name], name)
    return defaults


def register_tokenizer_class_resolver(resolver):
    """Register a callable resolving package class names from the upper layer."""

    if resolver not in _TOKENIZER_CLASS_RESOLVERS:
        _TOKENIZER_CLASS_RESOLVERS.append(resolver)


def _resolve_registered_tokenizer_class(name: str):
    for resolver in _TOKENIZER_CLASS_RESOLVERS:
        value = resolver(name)
        if isinstance(value, type):
            return value
    return None


def _leaf_tokenizer_class(name: str):
    entry = _LEAF_TOKENIZER_CLASSES.get(name)
    if entry is None:
        return None
    from importlib import import_module

    return getattr(import_module(entry[0]), entry[1])


def _canonical_tokenizer_name(name: str) -> str:
    if name in {"BartTokenizer", "BartTokenizerFast"}:
        return "RobertaTokenizer"
    if name in {"BloomTokenizer", "BloomTokenizerFast"}:
        return "TokenizersBackend"
    return name


def package_tokenizer_class_from_name(name: str):
    """Resolve ``name`` through the package-owned tokenizer registry, if any."""
    if not isinstance(name, str) or not name:
        return None
    name = _canonical_tokenizer_name(name)
    from gptqmodel_torch.tokenization.legacy import legacy_tokenizer_class

    for candidate in dict.fromkeys(
        (name, name.removesuffix("Fast"), name + "Fast")
    ):
        value = _resolve_registered_tokenizer_class(candidate)
        if isinstance(value, type):
            return value
        value = legacy_tokenizer_class(candidate)
        if isinstance(value, type):
            return value
        value = _leaf_tokenizer_class(candidate)
        if isinstance(value, type):
            return value
    return None


def tokenizer_class_from_name(class_name: str):
    """Return the tokenizer class named ``class_name``, or ``None`` when absent."""
    if not isinstance(class_name, str) or not class_name:
        return None
    lookup_name = _canonical_tokenizer_name(class_name)
    tokenizer_class = package_tokenizer_class_from_name(lookup_name)
    if tokenizer_class is not None:
        return tokenizer_class
    if lookup_name.endswith("Fast"):
        return tokenizer_class_from_name(lookup_name[:-4])
    return None


# model_type -> default tokenizer class name (Transformers 5.26 ABI).
TOKENIZER_MAPPING_NAMES = {
    "step3p7": "TokenizersBackend",
    "EvollaModel": "TokenizersBackend",
    "aimv2": "CLIPTokenizer",
    "albert": "AlbertTokenizer",
    "align": "BertTokenizer",
    "aria": "TokenizersBackend",
    "audioflamingo3": "Qwen2Tokenizer",
    "aya_vision": "CohereTokenizer",
    "bark": "BertTokenizer",
    "bart": "RobertaTokenizer",
    "barthez": "BarthezTokenizer",
    "bartpho": "BartphoTokenizer",
    "beam": "TokenizersBackend",
    "bert": "BertTokenizer",
    "bert-generation": "BertGenerationTokenizer",
    "bert-japanese": "BertJapaneseTokenizer",
    "bertweet": "BertweetTokenizer",
    "big_bird": "BigBirdTokenizer",
    "bigbird_pegasus": "TokenizersBackend",
    "biogpt": "BioGptTokenizer",
    "blenderbot": "BlenderbotTokenizer",
    "blenderbot-small": "BlenderbotSmallTokenizer",
    "blip": "BertTokenizer",
    "blip-2": "GPT2Tokenizer",
    "bridgetower": "RobertaTokenizer",
    "bros": "BertTokenizer",
    "byt5": "ByT5Tokenizer",
    "camembert": "CamembertTokenizer",
    "canary": "TokenizersBackend",
    "canine": "CanineTokenizer",
    "chinese_clip": "BertTokenizer",
    "clap": "RobertaTokenizer",
    "clip": "CLIPTokenizer",
    "clipseg": "CLIPTokenizer",
    "clvp": "ClvpTokenizer",
    "code_llama": "CodeLlamaTokenizer",
    "codegen": "GPT2Tokenizer",
    "cohere": "CohereTokenizer",
    "cohere2": "CohereTokenizer",
    "colqwen2": "Qwen2Tokenizer",
    "convbert": "BertTokenizer",
    "cosmos3_omni": "Qwen2Tokenizer",
    "cpm": "CpmTokenizer",
    "cpmant": "CpmAntTokenizer",
    "ctrl": "CTRLTokenizer",
    "data2vec-audio": "Wav2Vec2CTCTokenizer",
    "data2vec-text": "RobertaTokenizer",
    "dbrx": "GPT2Tokenizer",
    "deberta": "DebertaTokenizer",
    "deberta-v2": "DebertaV2Tokenizer",
    "dia": "DiaTokenizer",
    "diffusion_gemma": "GemmaTokenizer",
    "distilbert": "BertTokenizer",
    "dots3_note": "Qwen2Tokenizer",
    "dpr": "DPRQuestionEncoderTokenizer",
    "electra": "BertTokenizer",
    "emu3": "GPT2Tokenizer",
    "ergo": "ErgoTokenizer",
    "plamo3": "Plamo3Tokenizer",
    "ernie": "BertTokenizer",
    "esm": "EsmTokenizer",
    "esmc": "EsmcTokenizer",
    "esmfold2": "EsmcTokenizer",
    "falcon_mamba": "GPTNeoXTokenizer",
    "fastspeech2_conformer": None,
    "flaubert": "FlaubertTokenizer",
    "flava": "BertTokenizer",
    "flex_olmo": "TokenizersBackend",
    "florence2": "BartTokenizer",
    "fnet": "FNetTokenizer",
    "fsmt": "FSMTTokenizer",
    "fun_asr_nano": "Qwen2Tokenizer",
    "funnel": "FunnelTokenizer",
    "gemma": "GemmaTokenizer",
    "gemma2": "GemmaTokenizer",
    "gemma3": "GemmaTokenizer",
    "gemma3_text": "GemmaTokenizer",
    "gemma3n": "GemmaTokenizer",
    "gemma3n_text": "GemmaTokenizer",
    "git": "BertTokenizer",
    "glm": "TokenizersBackend",
    "glm4": "TokenizersBackend",
    "glm4_moe": "TokenizersBackend",
    "glm4_moe_lite": "TokenizersBackend",
    "glm4v": "TokenizersBackend",
    "glm4v_moe": "TokenizersBackend",
    "glm_image": "TokenizersBackend",
    "glmasr": "TokenizersBackend",
    "got_ocr2": "TokenizersBackend",
    "gpt-sw3": "GPTSw3Tokenizer",
    "gpt2": "GPT2Tokenizer",
    "gpt_bigcode": "TokenizersBackend",
    "gpt_neo": "GPT2Tokenizer",
    "gpt_neox": "GPTNeoXTokenizer",
    "gpt_neox_japanese": "GPTNeoXJapaneseTokenizer",
    "gptj": "GPT2Tokenizer",
    "gradium_phonon_tts": "TokenizersBackend",
    "granite": "TokenizersBackend",
    "granite_speech5_ctc": "ParakeetTokenizer",
    "granitemoe": "TokenizersBackend",
    "granitemoehybrid": "TokenizersBackend",
    "granitemoeshared": "TokenizersBackend",
    "grounding-dino": "BertTokenizer",
    "groupvit": "CLIPTokenizer",
    "gte": "XLMRobertaTokenizer",
    "herbert": "HerbertTokenizer",
    "hubert": "Wav2Vec2CTCTokenizer",
    "hunyuan_vl": "Qwen2Tokenizer",
    "hyperclovax_vision_v2": "GPT2Tokenizer",
    "ibert": "RobertaTokenizer",
    "idefics": "LlamaTokenizer",
    "idefics2": "LlamaTokenizer",
    "instructblip": "GPT2Tokenizer",
    "instructblipvideo": "GPT2Tokenizer",
    "internvl": "Qwen2Tokenizer",
    "jais2": "GPT2Tokenizer",
    "jina_embeddings_v3": "XLMRobertaTokenizer",
    "kimi_k25": "TokenizersBackend",
    "kimi_linear": "TokenizersBackend",
    "kosmos-2": "TokenizersBackend",
    "lasr_ctc": "LasrTokenizer",
    "lasr_encoder": "LasrTokenizer",
    "layoutlm": "BertTokenizer",
    "layoutlmv2": "LayoutLMv2Tokenizer",
    "layoutlmv3": "LayoutLMv3Tokenizer",
    "layoutxlm": "LayoutXLMTokenizer",
    "led": "LEDTokenizer",
    "lighton_ocr": "Qwen2TokenizerFast",
    "lilt": "RobertaTokenizer",
    "llava_onevision1_5": "Qwen2Tokenizer",
    "longformer": "RobertaTokenizer",
    "luke": "LukeTokenizer",
    "lxmert": "LxmertTokenizer",
    "m2m_100": "M2M100Tokenizer",
    "mamba": "GPTNeoXTokenizer",
    "mamba2": "GPTNeoXTokenizer",
    "marian": "MarianTokenizer",
    "markuplm": "MarkupLMTokenizer",
    "mbart": "MBartTokenizer",
    "mbart50": "MBart50Tokenizer",
    "mega": "RobertaTokenizer",
    "megatron-bert": "BertTokenizer",
    "metaclip_2": "XLMRobertaTokenizer",
    "mgp-str": "MgpstrTokenizer",
    "mimo_v2_flash": "TokenizersBackend",
    "minicpm_ocr": "TokenizersBackend",
    "minicpmv4_6": "TokenizersBackend",
    "minicpmv4_7": "TokenizersBackend",
    "ministral": "TokenizersBackend",
    "ministral3": "TokenizersBackend",
    "mistral": "TokenizersBackend",
    "mistral3": "TokenizersBackend",
    "mixtral": "TokenizersBackend",
    "mluke": "MLukeTokenizer",
    "mm-grounding-dino": "BertTokenizer",
    "mobilebert": "MobileBertTokenizer",
    "moss_transcribe_diarize": "Qwen2Tokenizer",
    "mpnet": "MPNetTokenizer",
    "mpt": "GPTNeoXTokenizer",
    "mra": "RobertaTokenizer",
    "mt5": "T5Tokenizer",
    "longt5": "T5Tokenizer",
    "musicgen": "T5Tokenizer",
    "musicgen_melody": "T5Tokenizer",
    "mvp": "MvpTokenizer",
    "myt5": "MyT5Tokenizer",
    "nemo_speechlm": "TokenizersBackend",
    "nemotron3_5_asr": "ParakeetTokenizer",
    "nemotron_asr_streaming": "ParakeetTokenizer",
    "nezha": "BertTokenizer",
    "nllb": "NllbTokenizer",
    "nllb-moe": "NllbTokenizer",
    "nomic_bert": "BertTokenizer",
    "nougat": "NougatTokenizer",
    "nystromformer": "TokenizersBackend",
    "olmo": "GPTNeoXTokenizer",
    "olmo2": "TokenizersBackend",
    "olmo3": "TokenizersBackend",
    "olmo_hybrid": "TokenizersBackend",
    "olmoe": "GPTNeoXTokenizer",
    "omdet-turbo": "CLIPTokenizer",
    "omniasr": "TokenizersBackend",
    "omniasr_ctc": "ParakeetTokenizer",
    "oneformer": "CLIPTokenizer",
    "openai-gpt": "OpenAIGPTTokenizer",
    "opt": "GPT2Tokenizer",
    "ovis2": "Qwen2Tokenizer",
    "owlv2": "CLIPTokenizer",
    "owlvit": "CLIPTokenizer",
    "parakeet_ctc": "ParakeetTokenizer",
    "parakeet_rnnt": "ParakeetTokenizer",
    "parakeet_tdt": "ParakeetTokenizer",
    "pegasus": "PegasusTokenizer",
    "pegasus_x": "TokenizersBackend",
    "perceiver": "PerceiverTokenizer",
    "persimmon": "TokenizersBackend",
    "phi": "GPT2Tokenizer",
    "phobert": "PhobertTokenizer",
    "pix2struct": "TokenizersBackend",
    "pixtral": "TokenizersBackend",
    "plbart": "PLBartTokenizer",
    "pocket_tts": "TokenizersBackend",
    "pp_formulanet": "NougatTokenizer",
    "prophetnet": "ProphetNetTokenizer",
    "qdqbert": "BertTokenizer",
    "qianfan_ocr": "Qwen2Tokenizer",
    "qwen2": "Qwen2Tokenizer",
    "qwen2_5_omni": "Qwen2Tokenizer",
    "qwen2_5_vl": "Qwen2Tokenizer",
    "qwen2_audio": "Qwen2Tokenizer",
    "qwen2_moe": "Qwen2Tokenizer",
    "qwen2_vl": "Qwen2Tokenizer",
    "qwen3": "Qwen2Tokenizer",
    "qwen3_5": "Qwen3_5Tokenizer",
    "qwen3_5_moe": "Qwen3_5Tokenizer",
    "qwen3_5_moe_text": "Qwen3_5Tokenizer",
    "qwen3_5_text": "Qwen3_5Tokenizer",
    "qwen3_asr": "Qwen2Tokenizer",
    "qwen3_moe": "Qwen2Tokenizer",
    "qwen3_next": "Qwen2Tokenizer",
    "qwen3_omni_moe": "Qwen2Tokenizer",
    "qwen3_vl": "Qwen2Tokenizer",
    "qwen3_vl_moe": "Qwen2Tokenizer",
    "qwen4": "Qwen3_5Tokenizer",
    "qwen4_exp": "Qwen3_5Tokenizer",
    "qwen4_moe": "Qwen3_5Tokenizer",
    "qwen4_moe_text": "Qwen3_5Tokenizer",
    "qwen4_text": "Qwen3_5Tokenizer",
    "rag": "RagTokenizer",
    "realm": "BertTokenizer",
    "recurrent_gemma": "GemmaTokenizer",
    "reformer": "ReformerTokenizer",
    "rembert": "RemBertTokenizer",
    "retribert": "BertTokenizer",
    "roberta": "RobertaTokenizer",
    "roberta-prelayernorm": "RobertaTokenizer",
    "roc_bert": "RoCBertTokenizer",
    "roformer": "RoFormerTokenizer",
    "rwkv": "GPTNeoXTokenizer",
    "sam3": "CLIPTokenizer",
    "sam3_video": "CLIPTokenizer",
    "seamless_m4t": "SeamlessM4TTokenizer",
    "seamless_m4t_v2": "SeamlessM4TTokenizer",
    "shieldgemma2": "GemmaTokenizer",
    "siglip": "SiglipTokenizer",
    "siglip2": "Siglip2Tokenizer",
    "speech_to_text": "Speech2TextTokenizer",
    "speecht5": "SpeechT5Tokenizer",
    "splinter": "SplinterTokenizer",
    "squeezebert": "BertTokenizer",
    "stablelm": "TokenizersBackend",
    "starcoder2": "GPT2Tokenizer",
    "switch_transformers": "T5Tokenizer",
    "t5": "T5Tokenizer",
    "t5gemma": "GemmaTokenizer",
    "tapas": "TapasTokenizer",
    "tipsv2": "Tipsv2Tokenizer",
    "trocr": "XLMRobertaTokenizer",
    "tvp": "BertTokenizer",
    "udop": "UdopTokenizer",
    "umt5": "TokenizersBackend",
    "unispeech": "Wav2Vec2CTCTokenizer",
    "unispeech-sat": "Wav2Vec2CTCTokenizer",
    "vibevoice": "Qwen2TokenizerFast",
    "videoprism": "VideoPrismTokenizer",
    "vilt": "BertTokenizer",
    "visual_bert": "BertTokenizer",
    "vits": "VitsTokenizer",
    "voxtral": "TokenizersBackend",
    "voxtral_realtime": "TokenizersBackend",
    "wav2vec2": "Wav2Vec2CTCTokenizer",
    "wav2vec2-bert": "Wav2Vec2CTCTokenizer",
    "wav2vec2-conformer": "Wav2Vec2CTCTokenizer",
    "wav2vec2_phoneme": "Wav2Vec2PhonemeCTCTokenizer",
    "whisper": "WhisperTokenizer",
    "xclip": "CLIPTokenizer",
    "xglm": "XGLMTokenizer",
    "xlm": "XLMTokenizer",
    "xlm-roberta": "XLMRobertaTokenizer",
    "xlm-roberta-xl": "TokenizersBackend",
    "xlnet": "XLNetTokenizer",
    "xlstm": "GPTNeoXTokenizer",
    "xmod": "XLMRobertaTokenizer",
    "yoso": "AlbertTokenizer",
    "zaya": "GemmaTokenizer",
    "h2ovl_chat": "TokenizersBackend",
    "hyperclovax_vlm": "TokenizersBackend",
    "nvfp4": "TokenizersBackend",
    "fuyu": "TokenizersBackend",
    "phi3": "TokenizersBackend",
    "phi3_v": "TokenizersBackend",
    "internlm2": "TokenizersBackend",
    "paddleocr_vl": "TokenizersBackend",
    "llava": "TokenizersBackend",
    "step3_vl": "TokenizersBackend",
    "ernie4_5": "TokenizersBackend",
    "internlm3": "TokenizersBackend",
    "minicpmv": "TokenizersBackend",
    "molmo": "TokenizersBackend",
    "molmo2": "TokenizersBackend",
    "nemotron": "TokenizersBackend",
    "opencua": "TokenizersBackend",
    "smolvlm": "TokenizersBackend",
    "modernbert": "TokenizersBackend",
    "vipllava": "TokenizersBackend",
    "cohere_asr": "TokenizersBackend",
    "arctic": "TokenizersBackend",
    "minicpm3": "TokenizersBackend",
    "openvla": "TokenizersBackend",
    "modernbert-decoder": "TokenizersBackend",
    "minimax_m2": "TokenizersBackend",
    "chatlm": "TokenizersBackend",
    "jamba": "TokenizersBackend",
    "hyperclovax": "TokenizersBackend",
    "iquestcoder": "TokenizersBackend",
    "iquestloopcoder": "TokenizersBackend",
    "ernie4_5_moe": "TokenizersBackend",
    "phimoe": "TokenizersBackend",
    "llava_next": "TokenizersBackend",
}


# Tokenizer classes exported by Transformers 5.26.0 (top-level lazy table).
# Used by the auto registry to distinguish known framework tokenizer names
# from checkpoint Python without importing Transformers.
FRAMEWORK_TOKENIZER_CLASS_NAMES = frozenset({
    "AddedToken", "AlbertTokenizer", "AutoTokenizer", "BartTokenizer",
    "BartTokenizerFast", "BarthezTokenizer", "BartphoTokenizer", "BasicTokenizer",
    "BatchEncoding", "BertGenerationTokenizer", "BertJapaneseTokenizer", "BertTokenizer",
    "BertTokenizerLegacy", "BertweetTokenizer", "BigBirdTokenizer", "BioGptTokenizer",
    "BlenderbotSmallTokenizer", "BlenderbotTokenizer", "ByT5Tokenizer", "CLIPTokenizer",
    "CTRLTokenizer", "CamembertTokenizer", "CanineTokenizer", "CharSpan",
    "CharacterTokenizer", "ClvpTokenizer", "CodeGenTokenizer", "CodeLlamaTokenizer",
    "CodeLlamaTokenizerFast", "CohereTokenizer", "ConvBertTokenizer", "CpmAntTokenizer",
    "CpmTokenizer", "CpmTokenizerFast", "DPRContextEncoderTokenizer", "DPRContextEncoderTokenizerFast",
    "DPRQuestionEncoderTokenizer", "DPRQuestionEncoderTokenizerFast", "DPRReaderOutput", "DPRReaderTokenizer",
    "DPRReaderTokenizerFast", "DebertaTokenizer", "DebertaV2Tokenizer", "DiaTokenizer",
    "DistilBertTokenizer", "DistilBertTokenizerFast", "ErgoTokenizer", "EsmTokenizer",
    "EsmcTokenizer", "FNetTokenizer", "FNetTokenizerFast", "FSMTTokenizer",
    "FastSpeech2ConformerTokenizer", "FlaubertTokenizer", "FunnelTokenizer", "GPT2Tokenizer",
    "GPTNeoXJapaneseTokenizer", "GPTNeoXTokenizer", "GPTSw3Tokenizer", "GemmaTokenizer",
    "HerbertTokenizer", "HiggsAudioV2TokenizerConfig", "HiggsAudioV2TokenizerModel", "HiggsAudioV2TokenizerPreTrainedModel",
    "LasrTokenizer", "LayoutLMv2Tokenizer", "LayoutLMv3Tokenizer", "LayoutLMv3TokenizerFast",
    "LayoutXLMTokenizer", "LlamaTokenizer", "LlamaTokenizerFast", "LukeTokenizer",
    "M2M100Tokenizer", "MBart50Tokenizer", "MBartTokenizer", "MLukeTokenizer",
    "MPNetTokenizer", "MarianTokenizer", "MarkupLMTokenizer", "MarkupLMTokenizerFast",
    "MecabTokenizer", "MgpstrTokenizer", "MobileBertTokenizer", "MobileBertTokenizerFast",
    "MyT5Tokenizer", "NllbTokenizer", "NougatTokenizer", "OpenAIGPTTokenizer",
    "PLBartTokenizer", "ParakeetTokenizer", "PegasusTokenizer", "PerceiverTokenizer",
    "PhobertTokenizer", "PocketTTSAudioTokenizerConfig", "PocketTTSAudioTokenizerDecoderConfig", "PocketTTSAudioTokenizerDecoderModel",
    "PocketTTSAudioTokenizerEncoderConfig", "PocketTTSAudioTokenizerEncoderModel", "PocketTTSAudioTokenizerModel", "PocketTTSAudioTokenizerPreTrainedModel",
    "Pop2PianoTokenizer", "PreTrainedTokenizer", "PreTrainedTokenizerBase", "PreTrainedTokenizerFast",
    "ProphetNetTokenizer", "PythonBackend", "Qwen2Tokenizer", "Qwen3_5Tokenizer",
    "RagTokenizer", "ReformerTokenizer", "RemBertTokenizer", "RoCBertTokenizer",
    "RoFormerTokenizer", "RoFormerTokenizerFast", "RobertaTokenizer", "RobertaTokenizerFast",
    "SLOW_TO_FAST_CONVERTERS", "SeamlessM4TTokenizer", "SentencePieceBackend", "Siglip2Tokenizer",
    "SiglipTokenizer", "Speech2TextTokenizer", "SpeechT5Tokenizer", "SplinterTokenizer",
    "SqueezeBertTokenizer", "SqueezeBertTokenizerFast", "T5Tokenizer", "TOKENIZER_MAPPING",
    "TapasTokenizer", "Tipsv2Tokenizer", "TokenSpan", "TokenizersBackend",
    "UdopTokenizer", "VibeVoiceAcousticTokenizerConfig", "VibeVoiceAcousticTokenizerDecoderConfig", "VibeVoiceAcousticTokenizerDecoderModel",
    "VibeVoiceAcousticTokenizerEncoderConfig", "VibeVoiceAcousticTokenizerEncoderModel", "VibeVoiceAcousticTokenizerFeatureExtractor", "VibeVoiceAcousticTokenizerModel",
    "VibeVoiceAcousticTokenizerPreTrainedModel", "VideoPrismTokenizer", "VitsTokenizer", "Wav2Vec2CTCTokenizer",
    "Wav2Vec2PhonemeCTCTokenizer", "WavTokenizerConfig", "WavTokenizerEncoderConfig", "WavTokenizerEncoderModel",
    "WavTokenizerFeatureExtractor", "WavTokenizerModel", "WavTokenizerPreTrainedModel", "WhisperTokenizer",
    "WordpieceTokenizer", "XGLMTokenizer", "XLMRobertaTokenizer", "XLMTokenizer",
    "XLNetTokenizer", "convert_slow_tokenizer",
})

__all__ = [
    "FRAMEWORK_TOKENIZER_CLASS_NAMES",
    "TOKENIZER_MAPPING_NAMES",
    "package_tokenizer_class_from_name",
    "tokenizer_class_from_name",
]
