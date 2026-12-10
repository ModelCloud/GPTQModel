# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dots 3 Note text decoding and prepared multimodal inputs."""

import re
from collections.abc import Mapping

import torch
from torch import nn

from .checkpoint import CheckpointIndexView, rename_checkpoint_keys
from .deepseek import _DeepseekLayer, _GroupedExpertDecoder, _LatentAttention, _RoutedMLP, _validate_groups
from .deepseek_v32 import _fp32_indexed_router_keys, _IndexedAttention, _Indexer
from .dots3_note_media import _Dots3AudioTower, _Dots3VisionMoE, _Dots3VisionTower
from .llama import _positive_float, _positive_int, _RMSNorm, _rotary, packed_linear
from .llava import _ImageTokenDecoder
from .mixtral import normalize_expert_index
from .model_config import mla_config


_TEXT_DEFAULTS = {
    "attention_heads": 128, "q_lora_rank": 1024, "kv_lora_rank": 512, "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64, "v_head_dim": 128,
}
_SLIDING_DEFAULTS = {**_TEXT_DEFAULTS, "attention_heads": 64, "kv_lora_rank": 1024, "qk_nope_head_dim": 192}
_LAYOUTS = ("indexed_attention", "full_attention", "sliding_attention")


def dots3_note_text_config(config):
    text = config.get("text_config")
    data = dict(text) if text is not None else {
        key: value for key, value in config.items() if key not in ("vision_config", "audio_config", "text_config")
    }
    for key in ("quantization_config", "tie_word_embeddings", "torch_dtype", "dtype"):
        if key in config and key not in data:
            data[key] = config[key]
    return dict(data, model_type="dots3_note_text", architectures=["Dots3NoteForCausalLM"])


def _text_layout(config, kind):
    sliding = kind == "sliding_attention"
    defaults = _SLIDING_DEFAULTS if sliding else _TEXT_DEFAULTS
    first = config["layer_types"].index(kind)
    declarations = config.get("per_layer_config") or {}
    layout = {
        key: config.get(f"swa_{key}" if sliding else key, value) for key, value in defaults.items()
    }
    layout.update(declarations.get(first, declarations.get(str(first), {})))
    for key in defaults:
        _positive_int(layout[key], key)
    if layout["qk_rope_head_dim"] % 2:
        raise ValueError("Dots 3 Note rotary width must be even")
    parameters = config.get("rope_parameters") or config.get("rope_scaling") or {}
    parameters = parameters.get(kind, parameters)
    if parameters.get("rope_type", parameters.get("type", "default")) != "default":
        raise ValueError("Dots 3 Note requires fixed rotary frequencies")
    theta = config.get("swa_rope_theta", 50000.0) if sliding else config.get("rope_theta", 80000000.0)
    rope = {"type": "default", "theta": _positive_float(parameters.get("rope_theta", theta), "rope_theta")}
    normalized = mla_config({**config, **layout, "rope_parameters": {"rope_type": "default"}})
    for wire in normalized["latent_projection"].wire_fields:
        layout.pop(wire)
    for key in ("attention_bias", "rope_interleave", "mla_attention_scale", "latent_projection"):
        layout[key] = normalized[key]
    return layout, rope


class _QueryNorm(_RMSNorm):
    def __init__(self, width, epsilon, scale):
        super().__init__(width, epsilon)
        self.scale = scale

    def forward(self, x):
        return super().forward(x) * self.scale


class _Dots3Indexer(_Indexer):
    input_interleaved = True
    score_elements = 4 * 1024**2
    stable_selection = True


class _Dots3TextAttention(_IndexedAttention):
    indexer_class = _Dots3Indexer

    def __init__(self, config, index, group):
        self.kind = kind = config["layer_types"][index]
        layout, _ = config["attention_layouts"][kind]
        settings = {**config, **layout, "projection_norm_eps": config["rms_norm_eps"]}
        width, heads, rank = settings["hidden_size"], layout["attention_heads"], layout["latent_projection"].query_rank
        self.indexed_attention = kind == "indexed_attention"
        super().__init__(
            settings, index, heads, heads, layout["latent_projection"].rotary_dim, group, full_indexer=self.indexed_attention,
        )
        if config.get("apply_mla_qkv_lora_rescale", True):
            self.q_a_layernorm = _QueryNorm(rank, settings["rms_norm_eps"], (width / rank) ** 0.5)
            self.kv_lora_scale = (width / self.latent_width) ** 0.5
        self.k_rope_only_layernorm = _RMSNorm(self.rope_width, settings["rms_norm_eps"])
        self.g_proj = packed_linear(settings, width, heads, group, False)

    def prepare_rotary_key(self, key):
        return self.k_rope_only_layernorm(key)

    def _cache_and_select(self, x, query_residual, rotations, latent, kr, mask, cache, index_selection):
        if self.indexed_attention:
            return super()._cache_and_select(x, query_residual, rotations, latent, kr, mask, cache, index_selection)
        return _LatentAttention._cache_and_select(self, x, query_residual, rotations, latent, kr, mask, cache, index_selection)

    def project_context(self, x, context):
        gated = context * self.g_proj(x).sigmoid().unsqueeze(-1)
        return self.o_proj(gated.flatten(2))


class _Dots3TextMoE(_RoutedMLP):
    stable_routing = True


class _Dots3TextLayer(_DeepseekLayer):
    routed_mlp_class = _Dots3TextMoE

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        attention = _Dots3TextAttention(config, index, group)
        super().__init__(config, index, heads, kv_heads, head_dim, group, attention=attention)


def _causal_index(index, count, *, with_media):
    next_layers = (f"model.layers.{count}.", f"model.language_model.layers.{count}.")
    predictor = tuple(prefix for prefix in next_layers if prefix + "eh_proj.weight" in index.refs)
    excluded = ("model.mtp.", "model.language_model.mtp.", *predictor)
    if not with_media:
        excluded += ("audio_encoder.", "vision_encoder.", "model.audio_tower.", "model.vision_tower.")
    return CheckpointIndexView({key: ref for key, ref in index.refs.items() if not key.startswith(excluded)})


class StandaloneDots3NoteText(_GroupedExpertDecoder):
    family = "dots3_note_text"
    layer_class = _Dots3TextLayer

    def __init__(self, config):
        settings = {
            "rms_norm_eps": 1e-5, "first_k_dense_replace": 1, "n_routed_experts": 256,
            "n_shared_experts": 1, "experts_per_token": 8, "moe_intermediate_size": 1536,
            "shared_experts_intermediate_size": config.get("moe_shared_expert_intermediate_size", 1536),
            "index_n_heads": 64, "index_head_dim": 128, "index_topk": 2048,
            "n_group": 1, "topk_group": 1, "routed_scaling_factor": 1.0, "norm_topk_prob": True,
            **config,
        }
        count = _positive_int(settings.get("layers_hidden"), "layers_hidden")
        _validate_groups(settings)
        for key in ("shared_experts_intermediate_size", "n_shared_experts", "index_n_heads", "index_head_dim", "index_topk"):
            _positive_int(settings[key], key)
        if (
            settings.get("scoring_func", "sigmoid") != "sigmoid"
            or settings.get("topk_method", "noaux_tc") != "noaux_tc"
            or any(settings.get(key, "headwise") != "headwise" for key in ("attention_gate_type", "swa_attention_gate_type"))
        ):
            raise ValueError("Dots 3 Note requires headwise attention gates and sigmoid expert routing")
        kinds = settings.get("layer_types")
        full_kind = "indexed_attention" if settings.get("use_dsa", True) else "full_attention"
        if kinds is None:
            kinds = tuple(
                full_kind if i < 2 or i % 4 == 1 or not settings.get("use_sliding_window", True) else "sliding_attention"
                for i in range(count)
            )
        elif "per_layer_config" not in settings:
            kinds = tuple(full_kind if kind in ("full_attention", "indexed_attention") else kind for kind in kinds)
        if len(kinds) != count or any(kind not in _LAYOUTS for kind in kinds):
            raise ValueError("Dots 3 Note requires one supported attention mode per layer")
        if settings.get("mlp_layer_types") is None:
            frequency = _positive_int(settings.get("moe_layer_freq", 1), "moe_layer_freq")
            settings["mlp_layer_types"] = tuple(
                "sparse" if index >= settings["first_k_dense_replace"] and index % frequency == 0 else "dense"
                for index in range(count)
            )
        schedule = settings["mlp_layer_types"]
        if len(schedule) != count or any(kind not in ("dense", "sparse") for kind in schedule):
            raise ValueError("Dots 3 Note requires a dense or sparse MLP mode per layer")
        settings["layer_types"] = tuple(kinds)
        settings["attention_layouts"] = {kind: _text_layout(settings, kind) for kind in dict.fromkeys(kinds)}
        layouts = settings["attention_layouts"]
        if "indexed_attention" in kinds and layouts["indexed_attention"][0]["latent_projection"].rotary_dim > settings["index_head_dim"]:
            raise ValueError("The Dots 3 Note index head must span its rotary slice")
        window = settings.get("sliding_window")
        if window is None and "sliding_attention" in kinds:
            window = _positive_int(settings.get("sliding_window_size", 512), "sliding_window")
        settings.update(
            sliding_window=window, head_dim=settings.get("qk_rope_head_dim", 64),
            attention_heads=settings.get("attention_heads", 128), rope_parameters={}, rope_scaling=None,
        )
        super().__init__(settings)
        self.attention_layouts = self.config.pop("attention_layouts")
        self.keep_in_fp32 = _fp32_indexed_router_keys(self)
        self.unpacked_fp8_projections = {
            name for name in self.keep_in_fp32 if name.endswith(".indexer.weights_proj.weight")
        }

    def rotary_embeddings(self, position_ids, dtype):
        return {
            kind: _rotary(position_ids, layout["latent_projection"].rotary_dim, rope, dtype)
            for kind, (layout, rope) in self.attention_layouts.items()
        }

    def run_layers(self, x, input_ids, rotations, masks, cache):
        for layer, window in zip(self.model.layers, self.layer_windows, strict=True):
            x = layer(x, rotations[layer.self_attn.kind], masks[window], cache)
        return x

    def padding_attention_mask(self, causal, padding, dtype):
        mask = super().padding_attention_mask(causal, padding, dtype)
        if "indexed_attention" in self.config["layer_types"]:
            mask = mask & padding[:, None, -causal.size(-2):, None].bool()
        return mask

    def normalize_checkpoint_index(self, index):
        index = rename_checkpoint_keys(
            index, lambda name: name.replace("model.language_model.", "model.", 1) if name.startswith("model.language_model.") else name,
            self.family,
        )
        return super().normalize_checkpoint_index(_causal_index(index, self.config["layers_hidden"], with_media=False))


def _composite_key(name):
    text_owners = ("model.layers.", "model.embed_tokens.", "model.norm.")
    if name.startswith(text_owners):
        return name.replace("model.", "model.language_model.", 1)
    if name.startswith("vision_encoder."):
        name = name.removeprefix("vision_encoder.")
        if name.startswith("adapter."):
            name = "merger." + name.removeprefix("adapter.")
        name = (
            name.replace("post_trunk_norm.", "norm.")
            .replace(".norm_1.", ".norm1.").replace(".norm_2.", ".norm2.")
            .replace(".mlp.gate_weight", ".mlp.gate.weight").replace(".mlp.router_bias", ".mlp.e_score_correction_bias")
        )
        names = {"1": "gate_proj", "2": "down_proj", "3": "up_proj"}
        name = re.sub(r"(\.mlp(?:\.experts\.\d+)?)\.fc([123])\.", lambda m: f"{m[1]}.{names[m[2]]}.", name)
        return "model.vision_tower." + name
    speech = "audio_encoder.dots_encoder.speech_encoder."
    if name.startswith(speech):
        name = name.removeprefix(speech)
        if name.startswith("conv_out."):
            name = "conv_stem." + name
        name = re.sub(r"^conv2d([123])\.", lambda m: f"conv_stem.convs.{int(m[1]) - 1}.", name)
        name = (
            name.replace(".fc1.", ".mlp.gate_up_proj.").replace(".fc2.", ".mlp.down_proj.")
            .replace(".self_attn.out_proj.", ".self_attn.o_proj.")
            .replace(".self_attn_layer_norm.", ".input_layernorm.")
            .replace(".final_layer_norm.", ".post_attention_layernorm.")
        )
        return "model.audio_tower." + name
    adapter = "audio_encoder.audio_adapter.proj."
    if name.startswith(adapter):
        index, _, field = name.removeprefix(adapter).partition(".")
        owner = {"0": "norm", "1": "fc1", "3": "fc2"}.get(index)
        if owner is not None:
            return f"model.audio_tower.adapter.{owner}.{field}"
    return name


class StandaloneDots3Note(_ImageTokenDecoder):
    family = "dots3_note"
    processor_options = frozenset({
        "pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw",
        "input_features", "chunk_sample_lengths", "mm_encoder_outputs",
    })

    def __init__(self, config):
        super().__init__()
        if config.get("model_type") != self.family or config.get("architectures") not in (
            None, [], ["Dots3NoteForConditionalGeneration"], ["Dots3NoteForCausalLM"],
        ):
            raise ValueError("Expected a Dots 3 Note conditional checkpoint")
        vision, audio = config.get("vision_config"), config.get("audio_config")
        if not isinstance(vision, dict) or not isinstance(audio, dict):
            raise ValueError("Dots 3 Note conditional checkpoints require vision and audio configurations")
        self.config = config.copy()
        text = dots3_note_text_config(config)
        width = _positive_int(text.get("hidden_size"), "text hidden_size")
        vocab = _positive_int(text.get("vocab"), "text vocab_size")
        self.tied_weights = text.get("tie_word_embeddings", False)
        self.media_tokens = {
            kind: config.get(f"{kind}_token_id", default)
            for kind, default in (("image", 151660), ("video", 151680), ("audio", 151720))
        }
        if any(type(value) is not int or not 0 <= value < vocab for value in self.media_tokens.values()) or len(set(self.media_tokens.values())) != 3:
            raise ValueError("Dots 3 Note needs three distinct image, video and audio tokens in the vocabulary")
        self.model = nn.Module()
        self.model.vision_tower = _Dots3VisionTower(vision, width)
        self.model.audio_tower = _Dots3AudioTower(audio, width)
        core = self._attach_decoder(text, StandaloneDots3NoteText)
        self.text_config = core.config
        self.keep_in_fp32 = {_composite_key(name) for name in core.keep_in_fp32} | {
            f"model.vision_tower.blocks.{index}.mlp.gate.weight"
            for index, layer in enumerate(self.model.vision_tower.blocks) if isinstance(layer.mlp, _Dots3VisionMoE)
        }
        self.unpacked_fp8_projections = {_composite_key(name) for name in core.unpacked_fp8_projections}

    def normalize_checkpoint_index(self, index):
        text = self.text_config
        index = _causal_index(index, text["layers_hidden"], with_media=True)
        index = rename_checkpoint_keys(index, _composite_key, self.family)
        index = normalize_expert_index(
            index, text["n_routed_experts"], text["hidden_size"], text["moe_intermediate_size"], self.family,
            layers="model.language_model.layers",
        )
        blocks = self.model.vision_tower.blocks
        vision_banks = {
            index: len(block.mlp.experts) for index, block in enumerate(blocks) if isinstance(block.mlp, _Dots3VisionMoE)
        }
        if vision_banks:
            equivalent = blocks[next(iter(vision_banks))].mlp
            expert = equivalent.experts[0]
            index = normalize_expert_index(
                index, 0, expert.gate_proj.in_features, expert.gate_proj.out_features, self.family,
                layers="model.vision_tower.blocks", count_by_layer=vision_banks,
            )
        return index

    def get_image_features(self, pixel_values, image_grid_thw):
        return self.model.vision_tower(pixel_values, image_grid_thw)

    def get_video_features(self, pixel_values_videos, video_grid_thw):
        return self.get_image_features(pixel_values_videos, video_grid_thw)

    def get_audio_features(self, input_features, chunk_sample_lengths):
        return self.model.audio_tower(input_features, chunk_sample_lengths)

    def forward(
        self, input_ids=None, position_ids=None, attention_mask=None, cache=None, use_cache=False, *,
        inputs_embeds=None, pixel_values=None, image_grid_thw=None, pixel_values_videos=None, video_grid_thw=None,
        input_features=None, chunk_sample_lengths=None, mm_encoder_outputs=None,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids or inputs_embeds")
        if mm_encoder_outputs is not None and (
            not isinstance(mm_encoder_outputs, Mapping) or mm_encoder_outputs.keys() - self.media_tokens.keys()
        ):
            raise ValueError("Dots 3 Note media embeddings must map image, video or audio to feature tensors")
        encoded = mm_encoder_outputs or {}
        media = (
            ("image", pixel_values, image_grid_thw, self.get_image_features),
            ("video", pixel_values_videos, video_grid_thw, self.get_video_features),
            ("audio", input_features, chunk_sample_lengths, self.get_audio_features),
        )
        for kind, raw, shape, _ in media:
            if (raw is None) != (shape is None):
                raise ValueError(f"Dots 3 Note {kind} inputs require both features and their layout")
        if not encoded and all(raw is None for _, raw, _, _ in media):
            return self._text_forward(input_ids, position_ids, attention_mask, cache, use_cache, inputs_embeds=inputs_embeds)
        embed = self.get_input_embeddings()
        hidden = embed(input_ids) if inputs_embeds is None else inputs_embeds
        for kind, raw, shape, encode in media:
            features = encoded.get(kind)
            if features is None and raw is not None:
                features = encode(raw, shape)
            if features is not None:
                if not torch.is_tensor(features) or features.ndim != 2 or not features.is_floating_point():
                    raise ValueError(f"Dots 3 Note {kind} features must be a floating-point [tokens, hidden_size] tensor")
                token = self.media_tokens[kind]
                slots = input_ids.eq(token) if input_ids is not None else inputs_embeds.eq(embed.weight[token]).all(dim=-1)
                hidden = self.merge_features(hidden, slots, features, modality=kind)
        return self._text_forward(None, position_ids, attention_mask, cache, use_cache, inputs_embeds=hidden)
