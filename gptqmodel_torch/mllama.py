# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Mllama decoder with request-private image cross-attention."""

from dataclasses import dataclass, field
from types import SimpleNamespace

import torch
from torch import nn

from .attention import eager_gqa
from .checkpoint import rename_checkpoint_keys, rename_checkpoint_prefixes
from .conditional_dispatch import _CrossAttentionCache
from .llama import _AppendCache, _Layer, _RMSNorm, _StandaloneDecoder
from .llama_layers import GatedMLP
from .llama_variant_config import mllama_modal_configs, mllama_text_config
from .llava import _ImageTokenDecoder, _ModalPrefill, _ModalRequest
from .mllama_layers import cross_qkv, gated_cross_residual, image_visibility
from .mllama_vision import MllamaVisionEncoder, encode_tiles, init_vision


class _CrossAttention(nn.Module):
    def __init__(self, config, index, heads, kv, dim):
        super().__init__()
        width = config["hidden_size"]
        self.head_dim, self.groups = dim, heads // kv
        self.layer_idx = index
        self.q = nn.Linear(width, heads * dim, bias=False)
        self.k = nn.Linear(width, kv * dim, bias=False)
        self.v = nn.Linear(width, kv * dim, bias=False)
        self.out = nn.Linear(heads * dim, width, bias=False)
        self.q_norm = _RMSNorm(dim, config["rms_norm_eps"])
        self.k_norm = _RMSNorm(dim, config["rms_norm_eps"])

    def forward(self, x, states, cache, mask):
        q, k, v = cross_qkv(self, x, states, cache)
        y, _ = eager_gqa(q, k, v, mask, self.head_dim**-0.5, self.groups, 0, self.training)
        return self.out(y.flatten(2))


class _DenseMLP(GatedMLP):
    def forward(self, hidden):
        return super().forward(hidden, nn.functional.silu)


class _CrossLayer(nn.Module):
    def __init__(self, config, index, heads, kv, dim):
        super().__init__()
        width, eps = config["hidden_size"], config["rms_norm_eps"]
        self.cross_attn = _CrossAttention(config, index, heads, kv, dim)
        self.cross_attn_attn_gate = nn.Parameter(torch.zeros(1))
        self.cross_attn_mlp_gate = nn.Parameter(torch.zeros(1))
        self.input_layernorm = _RMSNorm(width, eps)
        self.post_attention_layernorm = _RMSNorm(width, eps)
        self.mlp = _DenseMLP(width, config["intermediate_size"], bias=False, linear=nn.Linear)

    def forward(self, x, states, cache, mask, row_mask):
        y = self.cross_attn(self.input_layernorm(x), states, cache, mask)
        return gated_cross_residual(self, x, y, row_mask)


def decoder_layer(config, index, heads, kv, dim, group):
    if index in config["cross_attention_layers"]:
        return _CrossLayer(config, index, heads, kv, dim)
    return _Layer(config, index, heads, kv, dim, group)


class StandaloneMllamaText(_StandaloneDecoder):
    family = "mllama_text_model"
    layer_class = staticmethod(decoder_layer)
    extra_input_tokens = 8

    def __init__(self, config):
        super().__init__(mllama_text_config(config))
        self.cross_layers = frozenset(self.config["cross_attention_layers"])
        self.first_self_layer = next((i for i in range(len(self.layer_windows)) if i not in self.cross_layers), 0)

    def forward(self, input_ids=None, *, cache=None, use_cache=False, **kwargs):
        if use_cache and cache is None:
            text_cache = _AppendCache(self.layer_windows, first_layer=self.first_self_layer)
            cache = _CrossAttentionCache(text_cache, self.cross_layers, {})
        return super().forward(input_ids, cache=cache, use_cache=use_cache, **kwargs)

    def run_layers(
        self,
        x,
        input_ids,
        rotations,
        masks,
        cache,
        *,
        cross_attention_states=None,
        cross_attention_mask=None,
        full_text_row_masked_out_mask=None,
    ):
        for index, layer in enumerate(self.model.layers):
            if index in self.cross_layers:
                if cross_attention_states is not None or (
                    isinstance(cache, _CrossAttentionCache) and cache.get_seq_length(index)
                ):
                    x = layer(x, cross_attention_states, cache, cross_attention_mask, full_text_row_masked_out_mask)
            else:
                x = layer(x, rotations, masks[None], cache)
        return x


class _VisionTower(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        init_vision(self, config, MllamaVisionEncoder)


@dataclass
class _ImageRequest(_ModalRequest):
    image_cache: dict = field(default_factory=dict)
    decode_visibility: torch.Tensor | None = None


class _MllamaPrefill(_ModalPrefill):
    context_class = _ImageRequest

    def new_context(self, values):
        context = super().new_context(values)
        visibility = context.inputs.get("cross_attention_mask")
        context.decode_visibility = None if visibility is None else visibility[:, -1:]
        return context

    def forward_step(self, *, input_ids, attention_mask, cache, context, position):
        cache = _CrossAttentionCache(cache, self.model.cross_layers, context.image_cache)
        return super().forward_step(
            input_ids=input_ids, attention_mask=attention_mask, cache=cache, context=context, position=position
        )

    def continuation_inputs(self, context):
        return {"cross_attention_mask": context.decode_visibility}


class StandaloneMllama(_ImageTokenDecoder):
    vision_options = frozenset(
        {"aspect_ratio_ids", "aspect_ratio_mask", "cross_attention_mask", "cross_attention_states"}
    )

    def __init__(self, config):
        super().__init__()
        text, vision = mllama_modal_configs(config)
        self.config = config.copy()
        self.model = nn.Module()
        cfg = SimpleNamespace(**vision)
        self.model.vision_model = _VisionTower(cfg)
        self.model.multi_modal_projector = nn.Linear(cfg.vision_output_dim, text["hidden_size"])
        self._attach_decoder(text, StandaloneMllamaText)
        self.cross_layers = self._text_forward.__self__.cross_layers

    def normalize_checkpoint_index(self, index):
        index = rename_checkpoint_prefixes(
            index,
            (
                ("language_model.model.", "model.language_model."),
                ("language_model.lm_head.", "lm_head."),
                ("language_model.", "model.language_model."),
                ("vision_model.", "model.vision_model."),
                ("multi_modal_projector.", "model.multi_modal_projector."),
            ),
            "Mllama",
        )

        def vision_mlp_name(name):
            if name.startswith("model.vision_model."):
                # Native vision exports use the canonical dense projection names.
                return name.replace(".mlp.up.", ".mlp.fc1.").replace(".mlp.down.", ".mlp.fc2.")
            return name

        return rename_checkpoint_keys(index, vision_mlp_name, "Mllama vision MLP")

    def continuous_dispatch(self, **kwargs):
        dispatch = super().continuous_dispatch(**kwargs)
        dispatch.conditional = _MllamaPrefill(self)
        return dispatch

    def forward(
        self,
        input_ids=None,
        *,
        pixel_values=None,
        aspect_ratio_ids=None,
        aspect_ratio_mask=None,
        cross_attention_states=None,
        cross_attention_mask=None,
        inputs_embeds=None,
        **kwargs,
    ):
        if pixel_values is not None:
            if cross_attention_states is not None or aspect_ratio_ids is None or aspect_ratio_mask is None:
                raise ValueError("Mllama requires one image representation and tile aspect-ratio IDs and mask")
            features = encode_tiles(self.model.vision_model, pixel_values, aspect_ratio_ids, aspect_ratio_mask)
            cross_attention_states = self.model.multi_modal_projector(features).flatten(0, 2)
        row_mask = None
        if cross_attention_mask is not None:
            patches = self.model.vision_model.gated_positional_embedding.tokens
            length = input_ids.size(1) if input_ids is not None else inputs_embeds.size(1)
            cross_attention_mask, row_mask = image_visibility(cross_attention_mask, patches, length, self.dtype)
        return self._text_forward(
            input_ids,
            inputs_embeds=inputs_embeds,
            cross_attention_states=cross_attention_states,
            cross_attention_mask=cross_attention_mask,
            full_text_row_masked_out_mask=row_mask,
            **kwargs,
        )
