# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Load known legacy vocabulary formats using package-owned tokenizer classes."""

from importlib import import_module

from .util import _tokenizer_file, _tokenizer_metadata


_PROVIDERS = {
    "bert": ("legacy_bert", "BertTokenizer", "vocab.txt"),
    "electra": ("legacy_bert", "BertTokenizer", "vocab.txt"),
    "ernie": ("legacy_bert", "BertTokenizer", "vocab.txt"),
    "roformer": ("legacy_bert", "RoFormerTokenizer", "vocab.txt"),
    "roc_bert": ("legacy_bert", "RoCBertTokenizer", "word_pronunciation.json"),
    "albert": ("legacy_albert", "AlbertTokenizer", "spiece.model"),
    "deberta": ("legacy_deberta", "DebertaTokenizer", "vocab.json"),
    "deberta-v2": ("legacy_deberta", "DebertaV2Tokenizer", "spm.model"),
    "mpnet": ("legacy_mpnet", "MPNetTokenizer", "vocab.txt"),
    "mobilebert": ("legacy_mobilebert", "MobileBertTokenizer", "vocab.txt"),
    "markuplm": ("legacy_markuplm", "MarkupLMTokenizer", "vocab.json"),
    "splinter": ("legacy_splinter", "SplinterTokenizer", "vocab.txt"),
    "tipsv2": ("legacy_tipsv2", "Tipsv2Tokenizer", "tokenizer.model"),
    "bert-generation": ("legacy_bert", "BertGenerationTokenizer", "spiece.model"),
    "big_bird": ("legacy_bert", "BigBirdTokenizer", "spiece.model"),
    "ctrl": ("legacy_bpe", "CTRLTokenizer", "merges.txt"),
    "blenderbot-small": ("legacy_bpe", "BlenderbotSmallTokenizer", "merges.txt"),
    "biogpt": ("legacy_moses", "BioGptTokenizer", "merges.txt"),
    "xlm": ("legacy_moses", "XLMTokenizer", "merges.txt"),
    "gpt_neox_japanese": ("legacy_japanese", "GPTNeoXJapaneseTokenizer", "emoji.json"),
    "marian": ("legacy_translation", "MarianTokenizer", "source.spm"),
    "plbart": ("legacy_translation", "PLBartTokenizer", "sentencepiece.bpe.model"),
    "m2m_100": ("legacy_translation", "M2M100Tokenizer", "sentencepiece.bpe.model"),
    "prophetnet": ("legacy_prophetnet", "ProphetNetTokenizer", "prophetnet.tokenizer"),
    "xlm-roberta": ("legacy_xlm_roberta", "XLMRobertaTokenizer", "sentencepiece.bpe.model"),
    "trocr": ("legacy_xlm_roberta", "XLMRobertaTokenizer", "sentencepiece.bpe.model"),
    "xmod": ("legacy_xlm_roberta", "XLMRobertaTokenizer", "sentencepiece.bpe.model"),
    "gte": ("legacy_xlm_roberta", "XLMRobertaTokenizer", "sentencepiece.bpe.model"),
    "jina_embeddings_v3": ("legacy_xlm_roberta", "XLMRobertaTokenizer", "sentencepiece.bpe.model"),
    "metaclip_2": ("legacy_xlm_roberta", "XLMRobertaTokenizer", "sentencepiece.bpe.model"),
    "camembert": ("legacy_camembert", "CamembertTokenizer", "sentencepiece.bpe.model"),
    "mbart": ("legacy_mbart", "MBartTokenizer", "sentencepiece.bpe.model"),
    "mbart50": ("legacy_mbart50", "MBart50Tokenizer", "sentencepiece.bpe.model"),
    "nllb": ("legacy_nllb", "NllbTokenizer", "sentencepiece.bpe.model"),
    "nllb-moe": ("legacy_nllb", "NllbTokenizer", "sentencepiece.bpe.model"),
    "pegasus": ("legacy_pegasus", "PegasusTokenizer", "spiece.model"),
    "reformer": ("legacy_reformer", "ReformerTokenizer", "spiece.model"),
    "rembert": ("legacy_rembert", "RemBertTokenizer", "sentencepiece.model"),
    "xlnet": ("legacy_xlnet", "XLNetTokenizer", "spiece.model"),
    "xglm": ("legacy_xglm", "XGLMTokenizer", "tokenizer.json"),
    "openai-gpt": ("legacy_openai", "OpenAIGPTTokenizer", "vocab.json"),
    "blenderbot": ("legacy_blenderbot", "BlenderbotTokenizer", "vocab.json"),
    "mvp": ("legacy_mvp", "MvpTokenizer", "vocab.json"),
    "gpt-sw3": ("legacy_gpt_sw3", "GPTSw3Tokenizer", "spiece.model"),
    "cpmant": ("legacy_cpmant", "CpmAntTokenizer", "vocab.txt"),
    "code_llama": ("legacy_code_llama", "CodeLlamaTokenizer", "tokenizer.model"),
    "phobert": ("legacy_phobert", "PhobertTokenizer", "vocab.txt"),
    "myt5": ("legacy_myt5", "MyT5Tokenizer", "byte_maps.json"),
    "speecht5": ("legacy_speecht5", "SpeechT5Tokenizer", "spm_char.model"),
    "vits": ("legacy_vits", "VitsTokenizer", "vocab.json"),
    "bertweet": ("legacy_bertweet", "BertweetTokenizer", "vocab.txt"),
    "bert-japanese": (
        "legacy_bert_japanese",
        "BertJapaneseTokenizer",
        ("vocab.txt", "spiece.model"),
    ),
    "barthez": ("legacy_barthez", "BarthezTokenizer", "sentencepiece.bpe.model"),
    "bartpho": ("legacy_bartpho", "BartphoTokenizer", "sentencepiece.bpe.model"),
    "t5": ("legacy_t5", "T5Tokenizer", "spiece.model"),
    "mt5": ("legacy_t5", "T5Tokenizer", "spiece.model"),
    "longt5": ("legacy_t5", "T5Tokenizer", "spiece.model"),
    "musicgen": ("legacy_t5", "T5Tokenizer", "spiece.model"),
    "musicgen_melody": ("legacy_t5", "T5Tokenizer", "spiece.model"),
    "switch_transformers": ("legacy_t5", "T5Tokenizer", "spiece.model"),
    "byt5": ("legacy_byt5", "ByT5Tokenizer", None),
    "dia": ("legacy_dia", "DiaTokenizer", None),
    "herbert": ("legacy_herbert", "HerbertTokenizer", "vocab.json"),
    "nougat": ("legacy_nougat", "NougatTokenizer", "vocab.json"),
    "pp_formulanet": ("legacy_nougat", "NougatTokenizer", "vocab.json"),
    "canine": ("legacy_canine", "CanineTokenizer", None),
    "clvp": ("legacy_clvp", "ClvpTokenizer", "vocab.json"),
    "esm": ("legacy_esm", "EsmTokenizer", "vocab.txt"),
    "esmc": ("legacy_esmc", "EsmcTokenizer", None),
    "esmfold2": ("legacy_esmc", "EsmcTokenizer", None),
    "cpm": ("legacy_cpm", "CpmTokenizer", "spiece.model"),
    "flaubert": ("legacy_flaubert", "FlaubertTokenizer", "vocab.json"),
    "funnel": ("legacy_funnel", "FunnelTokenizer", "vocab.txt"),
    "layoutlmv2": ("legacy_layoutlmv2", "LayoutLMv2Tokenizer", "vocab.txt"),
    "layoutlmv3": ("legacy_layoutlmv3", "LayoutLMv3Tokenizer", "vocab.json"),
    "udop": ("legacy_udop", "UdopTokenizer", "spiece.model"),
    "videoprism": ("legacy_videoprism", "VideoPrismTokenizer", "spiece.model"),
    "speech_to_text": ("legacy_speech2text", "Speech2TextTokenizer", "vocab.json"),
    "tapas": ("legacy_tapas", "TapasTokenizer", "vocab.txt"),
    "luke": ("legacy_luke", "LukeTokenizer", "vocab.json"),
    "mluke": ("legacy_mluke", "MLukeTokenizer", "sentencepiece.bpe.model"),
    "mgp-str": ("legacy_mgp_str", "MgpstrTokenizer", "vocab.json"),
    "data2vec-audio": ("legacy_wav2vec2", "Wav2Vec2CTCTokenizer", "vocab.json"),
    "hubert": ("legacy_wav2vec2", "Wav2Vec2CTCTokenizer", "vocab.json"),
    "unispeech": ("legacy_wav2vec2", "Wav2Vec2CTCTokenizer", "vocab.json"),
    "unispeech-sat": ("legacy_wav2vec2", "Wav2Vec2CTCTokenizer", "vocab.json"),
    "wav2vec2": ("legacy_wav2vec2", "Wav2Vec2CTCTokenizer", "vocab.json"),
    "wav2vec2-bert": ("legacy_wav2vec2", "Wav2Vec2CTCTokenizer", "vocab.json"),
    "wav2vec2-conformer": ("legacy_wav2vec2", "Wav2Vec2CTCTokenizer", "vocab.json"),
    "wav2vec2_phoneme": ("legacy_wav2vec2", "Wav2Vec2PhonemeCTCTokenizer", "vocab.json"),
    "dpr": ("legacy_dpr", "DPRQuestionEncoderTokenizer", "vocab.txt"),
    "fsmt": ("legacy_fsmt", "FSMTTokenizer", "vocab-src.json"),
    "led": ("legacy_led", "LEDTokenizer", "vocab.json"),
    "lasr_ctc": ("legacy_lasr", "LasrTokenizer", "spiece.model"),
    "lasr_encoder": ("legacy_lasr", "LasrTokenizer", "spiece.model"),
    "layoutxlm": ("legacy_layoutxlm", "LayoutXLMTokenizer", "sentencepiece.bpe.model"),
    "lxmert": ("legacy_lxmert", "LxmertTokenizer", "vocab.txt"),
    "perceiver": ("legacy_perceiver", "PerceiverTokenizer", None),
    "rag": ("legacy_rag", "RagTokenizer", None),
    "seamless_m4t": ("legacy_seamless", "SeamlessM4TTokenizer", "sentencepiece.bpe.model"),
    "seamless_m4t_v2": ("legacy_seamless", "SeamlessM4TTokenizer", "sentencepiece.bpe.model"),
    "fnet": ("legacy_fnet", "FNetTokenizer", "spiece.model"),
}
_BY_CLASS = {entry[1]: entry for entry in _PROVIDERS.values()}
_SERIALIZED_TOKENIZER_MODULES = frozenset({
    "legacy_albert",
    "legacy_deberta",
    "legacy_bert",
    "legacy_mpnet",
    "legacy_markuplm",
    "legacy_mobilebert",
    "legacy_splinter",
    "legacy_tipsv2",
    "legacy_xlm_roberta",
    "legacy_camembert",
    "legacy_mbart",
    "legacy_mbart50",
    "legacy_nllb",
    "legacy_pegasus",
    "legacy_reformer",
    "legacy_rembert",
    "legacy_xlnet",
    "legacy_xglm",
    "legacy_openai",
    "legacy_blenderbot",
    "legacy_code_llama",
    "legacy_t5",
    "legacy_byt5",
    "legacy_dia",
    "legacy_herbert",
    "legacy_nougat",
    "legacy_esmc",
    "legacy_funnel",
    "legacy_layoutlmv2",
    "legacy_layoutlmv3",
    "legacy_barthez",
    "legacy_udop",
    "legacy_videoprism",
    "legacy_luke",
    "legacy_mluke",
    "legacy_dpr",
    "legacy_led",
    "legacy_lasr",
    "legacy_layoutxlm",
    "legacy_lxmert",
    "legacy_perceiver",
    "legacy_rag",
    "legacy_seamless",
    "legacy_fnet",
})


def legacy_tokenizer_class(name):
    """Return the package legacy tokenizer class declared as ``name``, if any."""
    if not isinstance(name, str) or not name:
        return None
    entry = _BY_CLASS.get(name.removesuffix("Fast"))
    if entry is None:
        return None
    module, class_name, _ = entry
    return getattr(import_module("." + module, __package__), class_name)


def load_legacy_tokenizer(path, *, model_config=None, metadata=None, **kwargs):
    config = kwargs.get("config") or model_config
    model_type = getattr(config, "model_type", None)
    if metadata is None:
        metadata = _tokenizer_metadata(path, "tokenizer_config.json", **kwargs)
    auto_map = metadata.get("auto_map") or getattr(config, "auto_map", None)
    if (
        isinstance(auto_map, (list, tuple))
        or isinstance(auto_map, dict)
        and "AutoTokenizer" in auto_map
    ):
        return None
    declared = metadata.get("tokenizer_class") or getattr(
        config, "tokenizer_class", None
    )
    if model_type is None and (
        not declared or declared in ("BertTokenizer", "BertTokenizerFast")
    ):
        model_type = _tokenizer_metadata(path, "config.json", **kwargs).get(
            "model_type"
        )
    if declared is None:
        entry = _PROVIDERS.get(model_type)
    elif isinstance(declared, str):
        entry = _BY_CLASS.get(declared.removesuffix("Fast"))
        if (
            entry
            and entry[1] == "BertTokenizer"
            and model_type is not None
            and model_type not in {"bert", "electra", "ernie", "mobilebert"}
        ):
            return None
    else:
        return None
    if entry is None:
        return None
    module, name, asset = entry
    serialized = _tokenizer_file(path, "tokenizer.json", **kwargs)
    if serialized:
        if module not in _SERIALIZED_TOKENIZER_MODULES or name == "BertGenerationTokenizer":
            return None
    elif asset is not None and not any(
        _tokenizer_file(path, candidate, **kwargs)
        for candidate in ((asset,) if isinstance(asset, str) else asset)
    ):
        return None
    provider = getattr(import_module("." + module, __package__), name)
    values = {
        key: value
        for key, value in kwargs.items()
        if key not in {"config", "trust_remote_code", "code_revision"}
    }
    return provider.load(path, **values)
