# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GLM-5 Next hybrid target generation with prepared image and video input."""

import math
import re
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import CheckpointIndexView, auxiliary_checkpoint_keys, rename_checkpoint_keys, split_checkpoint_rows
from .compressed_cache import update_dense_compressed_states
from .deepseek import _fp32_router_keys, _RoutedMLP
from .deepseek_config import _validate_groups, expert_layer_config
from .deepseek_v4_ops import DeepseekV4HyperConnection
from .deepseek_v32 import _indexer_schedule, _IndexSelection
from .glm5_next_attention import _Glm5DeltaAttention, _Glm5NopeAttention
from .glm_vision import _GlmVision
from .hybrid_decoder import HybridDecoder, _HybridCache
from .llama import _MLP, _positive_int, _RMSNorm
from .llava import _ImageTokenDecoder
from .mla_config import LatentProjectionConfig
from .mixtral import normalize_expert_index


_LAYERS = "model.language_model.layers"
_LINEAR_DEFAULTS = {
    "linear_num_heads": 64, "linear_head_dim": 128, "linear_conv_kernel_dim": 4, "linear_lower_bound": -5.0,
}
_TEXT_DEFAULTS = {
    "model_type": "glm5_next_text", "vocab": 154880, "hidden_size": 4096, "intermediate_size": 12288,
    "layers_hidden": 45, "attention_heads": 64, "key_value_heads": 64, "n_routed_experts": 288,
    "n_shared_experts": 1, "experts_per_token": 8, "n_group": 1, "topk_group": 1,
    "norm_topk_prob": True, "routed_scaling_factor": 2.5, "moe_intermediate_size": 2048,
    "first_k_dense_replace": 3, "rms_norm_eps": 1e-5, "q_lora_rank": 1536, "kv_lora_rank": 512,
    "qk_rope_head_dim": 0, "qk_nope_head_dim": 256, "v_head_dim": 256, "attention_bias": False,
    "index_head_dim": 128, "index_n_heads": 32, "index_kpool": 16, "index_topk": 2048,
    "index_kpool_always_select_tail": True, "max_position_embeddings": 1048576,
    "hc_mult": 4, "hc_eps": 1e-6, "hc_sinkhorn_iters": 20, "swiglu_limit": 10.0,
    **_LINEAR_DEFAULTS,
}
_VISION_DEFAULTS = {
    "layers_hidden": 24, "hidden_size": 1024, "hidden_act": "silu", "attention_bias": True,
    "attention_heads": 16, "patch_size": 14, "in_channels": 3, "temporal_patch_size": 2,
    "spatial_merge_size": 2, "rms_norm_eps": 1e-5, "intermediate_size": 4096,
    "projection_intermediate_size": 10240, "swiglu_limit": 10.0,
}


def _text_config(options, packed):
    settings = _TEXT_DEFAULTS | options | {"quantization_config": packed}
    layers = _positive_int(settings["layers_hidden"], "GLM-5 Next num_hidden_layers")
    kinds = {"indexed_attention": "indexed_attention", "full_attention": "indexed_attention",
             "deepseek_sparse_attention": "indexed_attention", "linear_attention": "linear_attention"}
    schedule = settings.get("layer_types")
    if schedule is None:
        schedule = ["indexed_attention" if i % 4 == 3 else "linear_attention" for i in range(layers)]
    if len(schedule) != layers or any(kind not in kinds for kind in schedule):
        raise ValueError("GLM-5 Next requires one linear or indexed attention kind per layer")
    settings["layer_types"] = tuple(kinds[kind] for kind in schedule)
    settings["indexer_types"] = _indexer_schedule(settings, layers, "GLM-5 Next")
    if "indexed_attention" in settings["layer_types"]:
        first = settings["layer_types"].index("indexed_attention")
        if settings["indexer_types"][first] != "full":
            raise ValueError("GLM-5 Next needs a full indexer on the first sparse layer")
    aliases = ("attention_heads", "head_dim", "short_conv_kernel_size", "gate_lower_bound")
    linear = settings.get("linear_attn_config") or {}
    for field, alias in zip(_LINEAR_DEFAULTS, aliases, strict=True):
        settings[field] = linear.get(alias, settings[field])
    if linear.get("safe_gate", True) and settings["linear_lower_bound"] is None and linear:
        settings["linear_lower_bound"] = -5.0
    bound = settings["linear_lower_bound"]
    if bound is not None and (not math.isfinite(bound) or bound > 0):
        raise ValueError("Invalid GLM-5 Next KDA lower bound")
    for field in (*tuple(_LINEAR_DEFAULTS)[:-1], "hc_mult", "hc_sinkhorn_iters", "index_head_dim",
                  "index_n_heads", "kv_lora_rank", "q_lora_rank", "qk_nope_head_dim", "v_head_dim"):
        _positive_int(settings[field], f"GLM-5 Next {field}")
    group = _positive_int(settings["index_kpool"], "GLM-5 Next index_kpool")
    limit = _positive_int(settings["index_topk"], "GLM-5 Next index_topk")
    if (
        settings["model_type"] != "glm5_next_text" or settings["qk_rope_head_dim"] != 0 or limit % group
        or settings["attention_heads"] != settings["key_value_heads"]
        or not settings.get("mla_use_nope", True) or not settings.get("index_kpool_compress", True)
    ):
        raise ValueError("GLM-5 Next requires grouped KPool with equal NoPE MLA query and key/value heads")
    if not settings.get("mhc", True):
        raise ValueError("GLM-5 Next requires manifold-constrained hyperconnections")
    heads = settings["qk_nope_head_dim"]
    settings.update(head_dim=heads, mla_attention_scale=heads**-0.5, rope_interleave=False,
                    projection_norm_eps=settings["rms_norm_eps"])
    settings = expert_layer_config(settings)
    if len(settings["mlp_layer_types"]) != layers or set(settings["mlp_layer_types"]) - {"dense", "sparse"}:
        raise ValueError("Invalid GLM-5 Next MLP schedule")
    _validate_groups(settings)
    return settings


class _Glm5MLP(_MLP):
    def __init__(self, config, group):
        super().__init__(config, group, post_activation_limit=config["swiglu_limit"])


class _Glm5SharedMLP(_Glm5MLP):
    def __init__(self, config, group):
        super().__init__(config, None)


class _Glm5RoutedMLP(_RoutedMLP):
    expert_class = _Glm5MLP
    shared_expert_class = _Glm5SharedMLP
    stable_routing = True
    inactive_router_score = float("-inf")


class _Glm5Layer(nn.Module):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        self.linear = config["layer_types"][index] == "linear_attention"
        self.self_attn = _Glm5DeltaAttention(config, index, group) if self.linear else _Glm5NopeAttention(
            config, index, heads, kv_heads, head_dim, group, own_indexer=config["indexer_types"][index] == "full",
        )
        mlp_type = _Glm5MLP if config["mlp_layer_types"][index] == "dense" else _Glm5RoutedMLP
        self.mlp = mlp_type(config, group)
        self.input_layernorm = _RMSNorm(config["hidden_size"], config["rms_norm_eps"])
        self.post_attention_layernorm = _RMSNorm(config["hidden_size"], config["rms_norm_eps"])
        namespace = SimpleNamespace(**config)
        self.attn_hc = DeepseekV4HyperConnection(namespace)
        self.ffn_hc = DeepseekV4HyperConnection(namespace)

    @staticmethod
    def combine(residual, branch, post, mix):
        return branch.unsqueeze(-2) * post.to(branch.dtype).unsqueeze(-1) + mix.transpose(-2, -1).to(residual.dtype) @ residual

    def forward(self, streams, mask, counts, cache, index_selection):
        post, mix, hidden = self.attn_hc(streams)
        hidden = self.input_layernorm(hidden)
        branch = self.self_attn(hidden, mask, cache) if self.linear else self.self_attn(
            hidden, None, counts, cache, index_selection=index_selection,
        )
        streams = self.combine(streams, branch, post, mix)
        post, mix, hidden = self.ffn_hc(streams)
        return self.combine(streams, self.mlp(self.post_attention_layernorm(hidden)), post, mix)


class _Glm5Cache(_HybridCache):
    def __init__(self, windows):
        super().__init__(windows)
        self.compressed = {}
        self.tails = {}

    def get_compression_tail(self, layer_idx):
        return self.tails.get(layer_idx)

    def update_compressed_states(self, states, layer_idx, counts, query_length, group_size, *, tail):
        history = update_dense_compressed_states(self.compressed.get(layer_idx), states, counts, query_length, group_size)
        self.compressed[layer_idx] = history
        self.tails[layer_idx] = tail
        return history


class _Glm5NextText(HybridDecoder):
    family = "glm5_next_text"
    layer_class = _Glm5Layer
    cache_class = _Glm5Cache
    final_norm_name = "norm"

    def __init__(self, config):
        LatentProjectionConfig.translate(config, "latent_projection", checkpoint=False)
        super().__init__(config)

    def rotary_embeddings(self, position_ids, dtype):
        return None

    def full_attention_mask(self, mask, offset, timeline, hidden):
        # The pooled indexer uses the cumulative padding counts to enforce causality.
        return None

    def run_layers(self, x, input_ids, rotations, masks, cache, *, padding=None):
        past = cache.get_seq_length() if cache is not None else 0
        batch, length = x.shape[:2]
        if padding is None:
            padding = torch.ones((batch, past + length), dtype=torch.bool, device=x.device)
        if padding.shape != (batch, past + length):
            raise ValueError("GLM-5 Next attention_mask must cover the cached and current tokens")
        counts = F.pad(padding.long().cumsum(-1), (1, 0))
        linear_mask = padding[:, -length:] if length > 1 else None
        selection = _IndexSelection()
        streams = x.unsqueeze(-2).expand(-1, -1, self.config["hc_mult"], -1)
        for layer in self.model.layers:
            streams = layer(streams, linear_mask, counts, cache, selection)
        if isinstance(cache, _Glm5Cache):
            cache.seen = past + length
        return streams.mean(-2)


def _released_keys(name):
    pattern = re.fullmatch(r"(model\.language_model\.layers\.\d+\.)hc_(attn|ffn)_(base|fn|scale)", name)
    if pattern:
        return f"{pattern[1]}{pattern[2]}_hc.{pattern[3]}"
    pattern = re.fullmatch(r"(model\.language_model\.layers\.\d+\.self_attn\.)forget_gate\.(.+)", name)
    return pattern[1] + pattern[2] if pattern else name


class StandaloneGlm5Next(_ImageTokenDecoder):
    """GLM-5 Next text and prepared image/video prompts."""

    vision_options = frozenset({"image_grid_thw", "video_grid_thw", "pixel_values_videos", "mm_token_type_ids"})

    def __init__(self, config):
        super().__init__()
        if (
            config.get("model_type") != "glm5_next" or not isinstance(config.get("text_config"), dict)
            or config.get("architectures") not in (None, [], ["Glm5NextForConditionalGeneration"])
        ):
            raise ValueError("Expected Glm5NextForConditionalGeneration")
        self.config = config
        settings = _text_config(config.get("text_config") or {}, config.get("quantization_config"))
        self.tied_weights = bool(config.get("tie_word_embeddings", settings.get("tie_word_embeddings", False)))
        settings["tie_word_embeddings"] = self.tied_weights
        self.model = nn.Module()
        self._attach_decoder(settings, _Glm5NextText)
        vision = _VISION_DEFAULTS | (config.get("vision_config") or {})
        if vision.get("out_hidden_size", settings["hidden_size"]) != settings["hidden_size"]:
            raise ValueError("GLM-5 Next vision out_hidden_size must match the language model")
        rope = {"rope_theta": 10000.0, **(vision.get("rope_parameters") or {})}
        vision.update(out_hidden_size=settings["hidden_size"], rope_parameters=rope)
        self.model.visual = _GlmVision(vision, merger_width=vision["projection_intermediate_size"],
                                       post_activation_limit=vision["swiglu_limit"])
        self.image_token_id = config.get("image_token_id", 154854)
        self.video_token_id = config.get("video_token_id", 154855)
        count = settings.get("nextn_predict_layers", 0)
        if type(count) is not int or count not in (0, 1):
            raise ValueError("GLM-5 Next supports an optional single archival MTP layer")
        depth = settings["layers_hidden"]
        self.auxiliary_tensor_prefixes = (f"{_LAYERS}.{depth}.",) if count else ()
        self.keep_in_fp32 = _fp32_router_keys(self, layers=_LAYERS) | {"dt_bias", "A_log"}
        dense_fp8 = set()
        for i, layer in enumerate(self.model.language_model.layers):
            stem = f"{_LAYERS}.{i}."
            if not layer.linear:
                dense_fp8.update(stem + "self_attn." + field + ".weight" for field in ("q_a_proj", "kv_a_proj_with_mqa"))
            else:
                self.keep_in_fp32.update(stem + f"self_attn.{part}_conv1d.weight" for part in "qkv")
            if isinstance(layer.mlp, _Glm5RoutedMLP) and layer.mlp.shared_experts is not None:
                dense_fp8.update(stem + "mlp.shared_experts." + field + ".weight"
                                 for field in ("gate_proj", "up_proj", "down_proj"))
            for branch in ("attn_hc", "ffn_hc"):
                self.keep_in_fp32.update(stem + branch + "." + field for field in ("base", "scale"))
        self.unpacked_fp8_projections = frozenset(dense_fp8)

    def normalize_checkpoint_index(self, index):
        auxiliary = {name: index.refs[name] for name in auxiliary_checkpoint_keys(index, self)}
        target = CheckpointIndexView({name: ref for name, ref in index.refs.items() if name not in auxiliary})
        index = rename_checkpoint_keys(target, _released_keys, "GLM-5 Next")
        refs = dict(index.refs)
        settings = self.calibration_decoder.config
        width = settings["linear_num_heads"] * settings["linear_head_dim"]
        kernel = settings["linear_conv_kernel_dim"]
        for number, kind in enumerate(settings["layer_types"]):
            if kind != "linear_attention":
                continue
            root = f"{_LAYERS}.{number}.self_attn."
            source = root + "conv1d.weight"
            if source in refs:
                targets = tuple((root + f"{key}_conv1d.weight", width) for key in ("q", "k", "v"))
                split_checkpoint_rows(refs, source, targets, (1, kernel))
        target = normalize_expert_index(
            CheckpointIndexView(refs), settings["n_routed_experts"], settings["hidden_size"],
            settings["moe_intermediate_size"], "GLM-5 Next", layers=_LAYERS,
        )
        return CheckpointIndexView(target.refs | auxiliary) if auxiliary else target

    def media_embeddings(self, input_ids, pixel_values, *, image_grid_thw=None, pixel_values_videos=None,
                         video_grid_thw=None, mm_token_type_ids=None):
        pairs = (("image", pixel_values, image_grid_thw, self.image_token_id, 1),
                 ("video", pixel_values_videos, video_grid_thw, self.video_token_id, 2))
        if any((pixels is None) != (grid is None) for _, pixels, grid, _, _ in pairs):
            raise ValueError("GLM-5 Next pixels require matching image or video grids")
        if all(pixels is None for _, pixels, _, _, _ in pairs):
            return None
        embeddings = self.get_input_embeddings()(input_ids)
        for kind, pixels, grid, token, modality in pairs:
            slots = input_ids == token
            if mm_token_type_ids is not None:
                if mm_token_type_ids.shape != input_ids.shape or not torch.equal(slots, mm_token_type_ids == modality):
                    raise ValueError("GLM-5 Next media token types must match prompt placeholders")
            if pixels is None:
                if slots.any():
                    raise ValueError(f"GLM-5 Next {kind} tokens require prepared pixels")
                continue
            features = self.model.visual(pixels.to(device=embeddings.device), grid)
            area = self.model.visual.merge**2
            self.validate_media_groups(slots, [t * h * w // area for t, h, w in grid.tolist()],
                                       f"GLM-5 Next {kind} grids do not match prompt rows")
            embeddings = self.merge_features(embeddings, slots, features, modality=kind)
        return embeddings
