# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Translate checkpoint geometry at standalone decoder boundaries."""

from .config_group import expand_groups
from .deepseek_v41.candidate_config import CandidateSelectionConfig
from .deepseek_v41.dspark_config import DSparkConfig
from .deepseek_v41.engram_config import EngramConfig
from .deltanet_config import AgnesDeltaNetConfig, DeltaNetConfig, LaraDeltaNetConfig, OlmoDeltaNetConfig
from .expert_selection import ExpertSelectionConfig, PackedV2ExpertSelectionConfig
from .gemma3n_altup_config import AltUpConfig
from .gemma3n_conformer_config import ConformerAttnConfig, SubsamplingConvConfig
from .gemma4_patch_config import VisionPatchConfig
from .gemma4_unified_patch_config import PatchEmbeddingConfig
from .gemma4_window_config import AudioWindowConfig
from .gemma_ple_config import GemmaPleConfig
from .hunyuan_patch_grid import PatchGridConfig
from .hybrid_mamba_config import JambaMixerConfig, ZambaMixerConfig
from .inkling2_loop_config import InklingLoopConfig, SinglePassConfig
from .inkling_sliding import Inkling2LoopSlidingAttnConfig, Inkling2SlidingAttnConfig, SlidingAttnConfig
from .inkling_vocabulary import INKLING_TEXT_TYPES, INKLING_VOCABULARIES
from .mimo_projection import MiMoProjectionConfig
from .mla_config import LATENT_PROJECTION_FAMILIES, LatentProjectionConfig
from .nanbeige_ngram_config import NgramEmbeddingConfig
from .prophetnet_config import RelativePositionConfig as ProphetNetRelativePositionConfig
from .qwen4_indexer_config import MoeQwen4IndexerConfig, Qwen4IndexerConfig, RoutedQwen4IndexerConfig
from .qwen4_ple_config import QWEN4_TEXT_FAMILIES, QWEN4_TEXT_TYPES, checkpoint_qwen4_ple, normalize_qwen4_ple
from .qwen_omni_audio_window import AudioWindowConfig as OmniAudioWindowConfig
from .qwen_omni_audio_window import SpatialAudioWindowConfig
from .qwen_vision_window import VisionWindowConfig
from .reformer_config import REFORMER_CONFIG_GROUPS
from .ssd_config import BambaMixerConfig, Zamba2MixerConfig


_SLIDING_ATTN = {
    "mimo_v2": MiMoProjectionConfig,
    "mimo_v2_flash": MiMoProjectionConfig,
    "inkling_text": SlidingAttnConfig,
    "inkling2_text": Inkling2SlidingAttnConfig,
    "inkling2_loop_text": Inkling2LoopSlidingAttnConfig,
}
_DELTA_NET_FAMILIES = {
    **dict.fromkeys(("qwen3_next", "qwen3_5_text", "qwen3_5_moe_text", *QWEN4_TEXT_FAMILIES), DeltaNetConfig),
    "agnes_text": AgnesDeltaNetConfig,
    "lara_mini": LaraDeltaNetConfig,
    "olmo_hybrid": OlmoDeltaNetConfig,
}
# These fields describe model geometry. Quantizer, tokenizer and generation
# metadata use separate schemas and do not pass through this translation.
_MODEL_COUNTS = {
    "num_" + name: name for name in (
        "buckets", "channels", "codebooks",
        "conv_pos_embedding_groups", "conv_pos_embeddings", "dense_blocks", "dense_layers", "expert_group",
        "expert_groups", "experts", "filters", "global_layers", "hash_layers",
        "hashes", "image_with_embedding",
        "kv_heads_for_linear_attn", "kv_shared_layers", "layers_per_stack", "limited_groups",
        "ln_in_parallel_attn", "local_experts", "loops", "lstm_layers", "mamba", "mel_bins",
        "mem_blocks", "memory_tokens", "mtp_layers", "nextn_predict_layers", "passes", "patches",
        "physical_layers", "pooling_positions", "position_embeddings", "query_groups_list", "res_blocks",
        "residual_layers", "shared_experts", "sink_tokens", "visual_indicator_tokens",
    )
}
_MODEL_COUNTS.update({
    "num_key_value_heads": "kv_heads",
    "num_key_value_heads_per_layer": "kv_heads_per_layer",
    "num_global_key_value_heads": "global_kv_heads",
    "num_attention_heads": "attn_heads",
    "num_attention_heads_per_layer": "attn_heads_per_layer",
    "swa_num_attention_heads": "swa_attn_heads",
    "swa_num_key_value_heads": "swa_kv_heads",
    "num_experts_per_tok": "experts_per_token",
})


_LAYER_FIELD = {
    **dict.fromkeys(("bloom", "codegen", "ctrl", "decision_transformer", "gpt2", "gpt-sw3", "gpt_bigcode", "gptj",
                     "moss", "openai-gpt", "telechat", "xlnet"), "n_layer"),
    **dict.fromkeys(("dbrx", "mpt", "xlm"), "n_layers"),
    **dict.fromkeys(("minicpmo_audio", "moss_transcribe_diarize_audio", "qwen2_audio_encoder", "qwen2_5_omni_audio_encoder",
                     "qwen3_omni_moe_audio_encoder"), "encoder_layers"),
    **dict.fromkeys(("chatglm", "exaone", "gpt_neo", "gpt_pangu", "xglm"), "num_layers"),
}
_AUDIO_ENCODERS = {
    "gemma3n": "gemma3n_audio",
    "gemma4": "gemma4_audio",
    "minicpmo": "minicpmo_audio",
    "moss_transcribe_diarize": "moss_transcribe_diarize_audio",
    "qwen2_audio": "qwen2_audio_encoder",
    "qwen2_5_omni": "qwen2_5_omni_audio_encoder",
    "qwen2_5_omni_thinker": "qwen2_5_omni_audio_encoder",
    "qwen3_omni_moe": "qwen3_omni_moe_audio_encoder",
    "qwen3_omni_moe_thinker": "qwen3_omni_moe_audio_encoder",
    "voxtral": "voxtral_encoder",
}
# Single-stack vision towers whose checkpoint calls its transformer layer count depth.
_DEPTH_VISION = frozenset({
    "agnes", "cohere_compass", "ernie4_5_moe_vl", "ernie4_5_vl_moe", "exaone4_5",
    "glm4v", "glm4v_moe", "glm5_next", "glm_ocr", "intern_s2_preview", "llava_onevision1_5",
    "mimo_v2", "qwen2_vl", "qwen2_5_vl", "qwen2_5_omni", "qwen2_5_omni_thinker",
    "sensenova_loop", "qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe", "qwen3_omni_moe",
    "qwen3_omni_moe_thinker", "qwen4", "qwen4_dense", "qwen4dense", "qwen4_exp", "qwen4_moe", "qwen4moe",
})
_SUBMODELS = frozenset({
    "audio_config", "audio_encoder_config", "backbone_config", "codebook_config",
    "decoder", "depth_config", "encoder", "encoder_config", "language_config",
    "legacy_vision_config", "llm_config", "projector_config", "sam_config",
    "text_config", "thinker_config", "vision_config", "visual_tokenizer_config",
    "vit_config", "linear_attn_config", "loop_config", "vlm_config", "vq_config", "whisper_config",
})


def _move(config, source, target):
    if source in config and source != target:
        value = config.pop(source)
        if target in config and config[target] != value:
            raise ValueError(f"Conflicting model dimensions {source} and {target}")
        config[target] = value


def _model_counts(result, family, section, parent, source, checkpoint):
    fields = _MODEL_COUNTS.copy()
    if family in ("bloom", "codegen", "ctrl", "decision_transformer", "gpt2", "gpt-sw3", "gpt_bigcode",
                  "gptj", "moss", "openai-gpt", "telechat", "xlnet"):
        fields["n_head"] = "attn_heads"
    elif family in ("dbrx", "mpt", "xlm"):
        fields["n_heads"] = "attn_heads"
    elif family == "xglm":
        fields["attention_heads"] = "attn_heads"
    if family in ("xlstm", "mamba2"):
        fields["num_heads"] = "heads"
    elif section in ("vision_config", "legacy_vision_config", "linear_attn_config") or family in ("gpt_neo", "gpt_pangu"):
        fields["num_heads"] = "attn_heads"
        # Many vision families publish the standard num_attention_heads field;
        # only the windowed transformer towers use the shorter checkpoint name.
        if checkpoint and section == "vision_config" and parent not in _DEPTH_VISION:
            fields["num_attention_heads"] = fields.pop("num_heads")
            if source is not None and "num_heads" in source:
                fields["num_heads"] = "attn_heads"
    if section == "vision_config" and parent in ("kimi_k25", "kimi_k3"):
        fields["vt_num_attention_heads"] = "attn_heads"
    if section == "audio_config":
        fields["num_blocks"] = "blocks"
    if section == "linear_attn_config":
        fields["num_kv_heads"] = "kv_heads"
    if family in ("falcon", "RefinedWeb", "RefinedWebModel", "refinedweb", "refinedwebmodel"):
        fields["num_kv_heads"] = "configured_kv_heads"
    if family in ("kimi_k3", "kimi_linear", "raon1_mini"):
        fields["num_experts_per_token"] = "experts_per_token"
    if family == "prophetnet":
        fields.update(num_decoder_layers="decoder_layers", num_decoder_attention_heads="decoder_attention_heads")
    if checkpoint:
        spellings = {value: key for key, value in fields.items()}
        if source is not None:
            for key, name in fields.items():
                if key in source:
                    spellings[name] = key
        for name, key in spellings.items():
            _move(result, name, key)
    else:
        for key, name in fields.items():
            _move(result, key, name)


def _puzzle_block_dimensions(config, checkpoint):
    published, runtime = "num_experts_per_tok", "experts_per_token"
    source, target = (runtime, published) if checkpoint else (published, runtime)
    for name in ("block_configs", "mtp_block_configs"):
        blocks = config.get(name)
        if isinstance(blocks, list):
            normalized = []
            for block in blocks:
                if isinstance(block, dict) and block.get("block_type") == "moe":
                    block = block.copy()
                    _move(block, source, target)
                normalized.append(block)
            config[name] = normalized


def _dimensions(config, checkpoint, source=None, family=None, layer_field=None, section_name=None, parent=None):
    if not checkpoint:
        # Derived sliding geometry reads the outer count before _model_counts runs.
        config = config.copy()
        _move(config, "attention_heads", "attn_heads")
        _move(config, "attention_heads_per_layer", "attn_heads_per_layer")
        _move(config, "swa_attention_heads", "swa_attn_heads")
    result = config.copy()
    family = family or config.get("model_type")
    if family in {"hunyuan_vl_vision", "hy_v4_vl_vision"} or (
        section_name == "vision_config" and parent in {"hunyuan_vl", "hy_v4_vl"}
    ):
        PatchGridConfig.translate(result, "patch_grid", checkpoint=checkpoint, source=source)
    if family == "raon1_mini":
        from .raon1_mini_config import RaonDeltaAttnConfig

        result = RaonDeltaAttnConfig.expand_checkpoint(result)
    if "latent_projection" in result and (
        family in LATENT_PROJECTION_FAMILIES or isinstance(result["latent_projection"], LatentProjectionConfig)
    ):
        expand_groups(result, {"latent_projection": LatentProjectionConfig})
    if family in QWEN4_TEXT_FAMILIES or family in QWEN4_TEXT_TYPES and "text_config" not in config:
        result = checkpoint_qwen4_ple(config, source=source) if checkpoint else normalize_qwen4_ple(config)
        text_family = QWEN4_TEXT_TYPES.get(family, family)
        indexer_type = Qwen4IndexerConfig
        if text_family in {"qwen4_moe_text", "qwen4_exp_text"}:
            indexer_type = RoutedQwen4IndexerConfig
            if text_family == "qwen4_moe_text" and parent in QWEN4_TEXT_TYPES:
                indexer_type = MoeQwen4IndexerConfig
        if isinstance(result.get("indexer"), Qwen4IndexerConfig):
            indexer_type = type(result["indexer"])
        indexer_type.translate(result, "indexer", checkpoint=checkpoint, source=source)
    if family in ("jamba", "zamba"):
        mixer_type = JambaMixerConfig if family == "jamba" else ZambaMixerConfig
        mixer_type.translate(result, "mixer", checkpoint=checkpoint, source=source)
    if family in ("bamba", "granitemoehybrid", "zamba2"):
        mixer_type = Zamba2MixerConfig if family == "zamba2" else BambaMixerConfig
        mixer_type.translate(result, "mixer", checkpoint=checkpoint, source=source)
    delta_family = QWEN4_TEXT_TYPES.get(family, family) if "text_config" not in result else family
    if delta_family in _DELTA_NET_FAMILIES:
        _DELTA_NET_FAMILIES[delta_family].translate(result, "delta_net", checkpoint=checkpoint, source=source)
    if family in ("inkling2_text", "inkling2_loop_text"):
        loop_type = InklingLoopConfig if family == "inkling2_loop_text" else SinglePassConfig
        loop_type.translate(result, "loop", checkpoint=checkpoint, source=source)
    if family in INKLING_VOCABULARIES:
        _move(result, "vocab", "vocab_size")
        if source is not None and "vocab" in source:
            source = source.copy()
            _move(source, "vocab", "vocab_size")
        INKLING_VOCABULARIES[family].translate(result, "vocabulary", checkpoint=checkpoint, source=source)
    if family in _SLIDING_ATTN:
        for wire, name in (("swa_num_attention_heads", "swa_attn_heads"), ("swa_num_key_value_heads", "swa_kv_heads")):
            _move(result, name, wire)
            if source is not None and name in source:
                source = source.copy()
                _move(source, name, wire)
        _SLIDING_ATTN[family].translate(result, "sliding_attention", checkpoint=checkpoint, source=source)
    if family in {"deepseek_v2", "deepseek_v3", "kimi_k2"}:
        selection = PackedV2ExpertSelectionConfig if family == "deepseek_v2" else ExpertSelectionConfig
        _move(result, "experts_per_token", "num_experts_per_tok")
        if source is not None and "experts_per_token" in source:
            source = source.copy()
            _move(source, "experts_per_token", "num_experts_per_tok")
        selection.translate(result, "expert_selection", checkpoint=checkpoint, source=source)
    layer_field = layer_field or _LAYER_FIELD.get(family, "num_hidden_layers")
    vocab_field = "padded_vocab_size" if family == "chatglm" else "vocab_size"
    if checkpoint:
        if family == "longcat_flash" and "layers_hidden" in result:
            layers = result.pop("layers_hidden")
            if type(layers) is not int or layers < 2 or layers % 2:
                raise ValueError("LongCat Flash requires paired hidden layers")
            result["num_layers"] = layers // 2
        else:
            _move(result, "layers_hidden", layer_field)
        if family == "xlstm" and source is not None and source.get("num_blocks") is not None:
            result["num_blocks"] = result["num_hidden_layers"]
            if "num_hidden_layers" in source:
                result["num_hidden_layers"] = source["num_hidden_layers"]
            else:
                del result["num_hidden_layers"]
        _move(result, "vocab", vocab_field)
        if family == "chatglm" and source is not None and "padded_vocab_size" in source and "vocab_size" in source:
            result["vocab_size"] = source["vocab_size"]
    else:
        if family == "longcat_flash" and "num_layers" in result:
            pairs = result.pop("num_layers")
            if type(pairs) is not int or pairs < 1:
                raise ValueError("LongCat Flash num_layers must count decoder pairs")
            if result.setdefault("layers_hidden", 2 * pairs) != 2 * pairs:
                raise ValueError("LongCat Flash requires two hidden layers per decoder pair")
        if family == "voxtral_encoder" and "encoder_layers" in result:
            result["num_hidden_layers"] = result.pop("encoder_layers")
        if family == "xlstm":
            blocks = result.pop("num_blocks", None)
            if blocks is not None:
                # xLSTM checkpoints may override the default depth with num_blocks.
                result["num_hidden_layers"] = blocks
        _move(result, layer_field, "layers_hidden")
        _move(result, "num_hidden_layers", "layers_hidden")
        if family == "chatglm" and "padded_vocab_size" in result:
            # Tokenizer vocabulary length may exclude padding in the embedding table.
            result.pop("vocab_size", None)
        _move(result, vocab_field, "vocab")
        _move(result, "vocab_size", "vocab")
    if family in ("gemma3n_text", "gemma4_text"):
        GemmaPleConfig.translate(result, "ple", checkpoint=checkpoint, source=source)
    if family in ("qwen2_5_omni_audio_encoder", "qwen3_omni_moe_audio_encoder"):
        window = SpatialAudioWindowConfig if family == "qwen3_omni_moe_audio_encoder" else OmniAudioWindowConfig
        if "audio_window" in result or window.wire_fields.keys() & result.keys():
            window.translate(result, "audio_window", checkpoint=checkpoint, source=source)
    if family == "gemma4_unified_vision":
        PatchEmbeddingConfig.translate(result, "patch_embedding", checkpoint=checkpoint, source=source)
    if family == "gemma4_vision":
        VisionPatchConfig.translate(result, "patches", checkpoint=checkpoint, source=source)
    if family == "gemma4_audio":
        AudioWindowConfig.translate(result, "attention_window", checkpoint=checkpoint, source=source)
    if family == "gemma3n_audio":
        ConformerAttnConfig.translate(result, "conformer_attention", checkpoint=checkpoint, source=source)
        SubsamplingConvConfig.translate(result, "subsampling_conv", checkpoint=checkpoint, source=source)
    if family == "gemma3n_text":
        AltUpConfig.translate(result, "altup", checkpoint=checkpoint, source=source)
    if family in ("qwen2_5_vl_vision", "qwen2_5_omni_vision_encoder", "exaone4_5_vision") or (
        section_name == "vision_config" and parent in ("qwen2_5_vl", "qwen2_5_omni", "qwen2_5_omni_thinker", "exaone4_5")
    ):
        if "attention_window" in result or VisionWindowConfig.wire_fields.keys() & result.keys():
            VisionWindowConfig.translate(result, "attention_window", checkpoint=checkpoint, source=source)
    if family == "nanbeige":
        NgramEmbeddingConfig.translate(result, "ngram_embedding", checkpoint=checkpoint, source=source)
    if family == "prophetnet":
        _move(result, "buckets", "num_buckets")
        if source is not None and "buckets" in source:
            source = source.copy()
            _move(source, "buckets", "num_buckets")
        ProphetNetRelativePositionConfig.translate(result, "relative_position", checkpoint=checkpoint, source=source)
    if family == "reformer":
        for name in ("buckets", "hashes"):
            _move(result, name, "num_" + name)
        if source is not None and ("buckets" in source or "hashes" in source):
            source = source.copy()
            for name in ("buckets", "hashes"):
                _move(source, name, "num_" + name)
        for name, group in REFORMER_CONFIG_GROUPS.items():
            group.translate(result, name, checkpoint=checkpoint, source=source)
    if family == "deepseek_v41_text":
        CandidateSelectionConfig.translate(result, "candidate_selection", checkpoint=checkpoint, source=source)
        DSparkConfig.translate(result, "dspark", checkpoint=checkpoint, source=source)
        EngramConfig.translate(result, "engram", checkpoint=checkpoint, source=source)
    _model_counts(result, family, section_name, parent, source, checkpoint)
    if family == "nemotron_h_puzzle":
        _puzzle_block_dimensions(result, checkpoint)
    if isinstance(result.get("per_layer_config"), dict):
        declarations = {}
        for layer, overrides in result["per_layer_config"].items():
            values = overrides.copy()
            if not checkpoint:
                _move(values, "attention_heads", "attn_heads")
            _model_counts(values, family, section_name, parent, None, checkpoint)
            declarations[layer] = values
        result["per_layer_config"] = declarations
    if family == "openvla" and "vision_backbone_kwargs" in result:
        result["vision_backbone_kwargs"] = [
            _dimensions(tower, checkpoint, section_name="vision_config")
            for tower in result["vision_backbone_kwargs"]
        ]
    submodels = _SUBMODELS
    if family == "molmo3":
        submodels = submodels | {"adapter_config"}
    if family == "blt":
        submodels = submodels | {"decoder_config", "global_config", "patcher_config"}
    for key in submodels.intersection(result):
        if isinstance(result[key], dict):
            section = source.get(key) if source is not None else None
            child_family = child_layer_field = None
            child_parent = family
            if key == "text_config" and family == "deepseek_v41":
                child_family = "deepseek_v41_text"
            elif key == "text_config" and family in INKLING_TEXT_TYPES:
                child_family = result[key].get("model_type", INKLING_TEXT_TYPES[family])
            elif key == "text_config" and family in ("gemma3n", "gemma4", "agnes", "qwen3_5", "qwen3_5_moe"):
                child_family = result[key].get("model_type", family + "_text")
            elif key == "text_config" and family in QWEN4_TEXT_TYPES:
                child_family = QWEN4_TEXT_TYPES[family]
                if child_family == "qwen4_moe_text" and (
                    config.get("language_model_only") is True or config.get("architectures") == ["Qwen4MoeForCausalLM"]
                ):
                    # Text-only exports skip the multimodal preset that supplies four index heads.
                    child_parent = None
            elif key == "llm_config" and family == "zdtaichu5_0":
                child_family = result[key].get("model_type", "qwen3_5_text")
            elif key == "audio_config":
                child_family = _AUDIO_ENCODERS.get(family)
            elif key == "vision_config" and family in ("gemma4", "gemma4_unified"):
                child_family = family + "_vision"
            elif key == "vision_config" and family in _DEPTH_VISION:
                child_layer_field = "depth"
            elif key == "vision_config" and family in ("kimi_k25", "kimi_k3"):
                child_layer_field = "vt_num_hidden_layers"
            elif key == "vision_config" and family == "inkling_mm_model":
                child_layer_field = "n_layers"
            elif key == "legacy_vision_config" and family in ("minicpmv", "minicpm_v"):
                child_layer_field = "depth"
            elif key == "thinker_config":
                child_family = result[key].get("model_type", family)
            result[key] = _dimensions(
                result[key], checkpoint, section if isinstance(section, dict) else None, child_family, child_layer_field, key, child_parent,
            )
    return result


def model_dimensions(config):
    """Copy the model sections of a checkpoint into the runtime dimension vocabulary."""
    if not isinstance(config, dict):
        raise ValueError("Expected a model configuration object")
    return _dimensions(config, False)


def checkpoint_dimensions(config, *, source=None):
    """Use published field names in model sections and preserve opaque metadata."""
    return _dimensions(config, True, source)


def embedding_rows(config):
    """Return the input embedding row count from a normalized decoder config."""
    if config.get("model_type") in INKLING_VOCABULARIES:
        return config["vocabulary"].embedding_rows
    return config.get("vocab")


def dispatch_vocab(config):
    """Read a normalized standalone mapping or the external generation framework ABI."""
    return embedding_rows(config) if isinstance(config, dict) else config.vocab_size


def dispatch_layers_hidden(config):
    """Read a normalized standalone mapping or the external generation framework ABI."""
    return config["layers_hidden"] if isinstance(config, dict) else config.num_hidden_layers


class StandaloneConfigBoundary(type):
    """Normalize direct construction of a standalone model before its family initializer."""

    def __call__(cls, config, *args, **kwargs):
        return super().__call__(model_dimensions(config), *args, **kwargs)
