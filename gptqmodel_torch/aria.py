# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Aria's packed sparse decoder and learned image-query projector."""

import torch
from torch import nn

from .activations import ACT2FN
from .checkpoint import rename_checkpoint_keys
from .llama import _MLP, _Layer, _positive_int, _StandaloneDecoder
from .llava import _ImageTokenDecoder, _normalize_image_checkpoint_index
from .llava_config import llava_image_token_id
from .mixtral import SparseExpertMLP, normalize_expert_index
from .smolvlm import _VisionEncoder


class _AriaMLP(SparseExpertMLP):
    router_name = "router"

    def __init__(self, config, group):
        super().__init__(config, group)
        width = config["intermediate_size"] * config["moe_num_shared_experts"]
        self.shared_experts = _MLP(dict(config, intermediate_size=width), group)
        self.reduce_slots = config["reduce_experts_in_slot_order"]

    def route(self, logits):
        selected = logits.argsort(dim=-1, descending=True, stable=True)[..., :self.top_k]
        weights = logits.gather(-1, selected).softmax(dim=-1, dtype=torch.float32)
        return weights.to(logits.dtype), selected

    def forward(self, hidden):
        return super().forward(hidden) + self.shared_experts(hidden)


class _AriaLayer(_Layer):
    mlp_class = _AriaMLP


def _aria_expert_index(index, config, layers):
    def aliases(name):
        if not name.startswith(layers + "."):
            return name
        return (
            name.replace(".mlp.experts.fc1.weight", ".mlp.experts.gate_up_proj")
            .replace(".mlp.experts.fc2.weight", ".mlp.experts.down_proj")
            .replace(".mlp.experts.experts.", ".mlp.experts.")
        )

    index = rename_checkpoint_keys(index, aliases, "Aria")
    return normalize_expert_index(
        index, config["num_local_experts"], config["hidden_size"], config["intermediate_size"], "Aria",
        layers=layers, transposed=True,
    )


class StandaloneAriaText(_StandaloneDecoder):
    family = "aria_text"
    layer_class = _AriaLayer

    def __init__(self, config):
        config = {
            "intermediate_size": 4096, "rope_theta": 10000.0, "rms_norm_eps": 1e-6,
            "moe_num_experts": 8, "moe_topk": 2, "moe_num_shared_experts": 2, **config,
        }
        config["num_local_experts"] = _positive_int(config["moe_num_experts"], "moe_num_experts")
        config["num_experts_per_tok"] = _positive_int(config["moe_topk"], "moe_topk")
        config.setdefault("reduce_experts_in_slot_order", False)
        if config["num_experts_per_tok"] > config["num_local_experts"]:
            raise ValueError("moe_topk exceeds moe_num_experts")
        _positive_int(config["moe_num_shared_experts"], "moe_num_shared_experts")
        super().__init__(config)

    def normalize_checkpoint_index(self, index):
        return _aria_expert_index(index, self.config, "model.layers")


class _VisionCrossAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.layer_norm = nn.LayerNorm(width)
        self.layer_norm_kv = nn.LayerNorm(width)
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.multihead_attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.linear = nn.Linear(width, width)

    def forward(self, queries, features, mask):
        queries = self.q_proj(self.layer_norm(queries))
        memory = self.layer_norm_kv(features)
        # The released projector rounds the attention probabilities before
        # their value product, as in the eager MultiheadAttention path.
        attended, _ = self.multihead_attn(
            queries, self.k_proj(memory), self.v_proj(memory), key_padding_mask=mask,
        )
        return self.linear(attended)


class _AriaProjector(nn.Module):
    def __init__(self, width, heads, text_width, query_counts):
        super().__init__()
        self.query_counts = {
            int(patches): _positive_int(count, "projector queries") for patches, count in query_counts.items()
        }
        self.query = nn.Parameter(torch.empty(max(self.query_counts.values()), width))
        self.cross_attn = _VisionCrossAttention(width, heads)
        self.layer_norm = nn.LayerNorm(width)
        self.feed_forward = nn.Module()
        self.feed_forward.linear_in = nn.Linear(width, text_width, bias=False)
        self.feed_forward.linear_out = nn.Linear(text_width, text_width, bias=False)

    def forward(self, features, patch_mask):
        patches = features.size(1)
        if patches not in self.query_counts:
            raise ValueError(f"No Aria projector query count configured for {patches} patches")
        queries = self.query[:self.query_counts[patches]].expand(features.size(0), -1, -1)
        projected = self.layer_norm(self.cross_attn(queries, features, ~patch_mask.flatten(1)))
        return self.feed_forward.linear_out(ACT2FN["gelu_new"](self.feed_forward.linear_in(projected)))


class StandaloneAria(_ImageTokenDecoder):
    vision_options = frozenset({"pixel_mask", "vision_feature_layer"})

    def __init__(self, config):
        super().__init__()
        if config.get("model_type") != "aria" or config.get("architectures") not in (
            None, [], ["AriaForConditionalGeneration"],
        ):
            raise ValueError("Expected AriaForConditionalGeneration")
        text = dict(config.get("text_config") or {})
        legacy_text = text.get("model_type") == "aria_moe_lm"
        if not legacy_text and text.get("model_type", "aria_text") != "aria_text":
            raise ValueError("Aria requires its routed language decoder")
        if legacy_text:
            text["intermediate_size"] = text["moe_intermediate_size"]
        self.config = config.copy()
        self.tied_weights = bool(config.get("tie_word_embeddings", False))
        text.update(
            model_type="aria_text", quantization_config=config.get("quantization_config"),
            tie_word_embeddings=self.tied_weights, reduce_experts_in_slot_order=legacy_text,
        )
        self.image_token_id = llava_image_token_id({"image_token_index": 9, **config})
        vision = {
            "hidden_size": 1152, "intermediate_size": 4304, "num_hidden_layers": 27,
            "num_channels": 3, "image_size": 980, "patch_size": 14, "hidden_act": "gelu_pytorch_tanh",
            "layer_norm_eps": 1e-6, **(config.get("vision_config") or {}), "vision_use_head": False,
        }
        vision.setdefault("num_attention_heads", vision.get("attention_heads", 16))
        kind = vision.get("model_type", "idefics3_vision")
        if kind not in ("idefics3_vision", "aria_vision_model"):
            raise ValueError(f"Unsupported Aria vision encoder {kind!r}")
        self.model = nn.Module()
        self.model.vision_tower = _VisionEncoder(vision)
        if kind == "aria_vision_model":
            self.model.vision_tower.post_layernorm = nn.Identity()
        queries = config.get("projector_patch_to_query_dict") or {1225: 128, 4900: 256}
        self.model.multi_modal_projector = _AriaProjector(
            vision["hidden_size"], vision["num_attention_heads"], text["hidden_size"], queries,
        )
        self._text_config = self._attach_decoder(text, StandaloneAriaText).config
        self.patch_size = vision["patch_size"]
        self.vision_feature_layer = config.get("vision_feature_layer", -1)

    def normalize_checkpoint_index(self, index):
        index = _normalize_image_checkpoint_index(index)

        def projector_aliases(name):
            if not name.startswith("model.multi_modal_projector."):
                return name
            return (
                name.replace(".ln_ffn.", ".layer_norm.")
                .replace(".ffn.", ".feed_forward.")
                .replace(".cross_attn.ln_kv.", ".cross_attn.layer_norm_kv.")
            )

        index = rename_checkpoint_keys(index, projector_aliases, "Aria projector")
        return _aria_expert_index(index, self._text_config, "model.language_model.layers")

    def get_image_features(self, pixel_values, pixel_mask=None, vision_feature_layer=None):
        if pixel_values.ndim != 4:
            raise ValueError("Aria pixel_values must have shape [images, channels, height, width]")
        batch, _, height, width = pixel_values.shape
        if pixel_mask is not None and pixel_mask.shape != (batch, height, width):
            raise ValueError("Aria pixel_mask must match the image count and spatial dimensions")
        patch = self.patch_size
        if pixel_mask is None:
            patch_mask = torch.ones((batch, height // patch, width // patch), device=pixel_values.device, dtype=torch.bool)
        else:
            patch_mask = pixel_mask.bool().unfold(1, patch, patch).unfold(2, patch, patch).any(-1).any(-1)
        layer = self.vision_feature_layer if vision_feature_layer is None else vision_feature_layer
        features = self.model.vision_tower(pixel_values, patch_mask, feature_layer=layer)
        return self.model.multi_modal_projector(features, patch_mask)
