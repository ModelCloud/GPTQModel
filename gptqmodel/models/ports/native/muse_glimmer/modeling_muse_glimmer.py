# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Muse Glimmer multimodal decoder and packed-patch vision encoder."""

import math
import torch
from torch import nn
from gptqmodel_torch.activations import ACT2FN
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast, BaseModelOutputWithPooling
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs
from transformers.utils.deprecation import deprecate_kwarg
from ..gemma3.modeling_gemma3 import apply_rotary_pos_emb, Gemma3RMSNorm
from ..lfm2.modeling_lfm2 import Lfm2RotaryEmbedding, eager_attention_forward
from ..lfm3_vl.modeling_lfm3_vl import (
    Lfm3VlModel,
    Lfm3VlForConditionalGeneration,
    Lfm3VlPreTrainedModel,
    Lfm3VlModelOutputWithPast,
    Lfm3VlCausalLMOutputWithPast,
    AxialRotaryEmbedding,
)
from .configuration_muse_glimmer import MuseGlimmerConfig, MuseGlimmerTextConfig, MuseGlimmerVisionConfig


class MuseGlimmerRMSNorm(nn.Module):
    def __init__(self, size, eps, with_scale=False):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(size)) if with_scale else None

    def forward(self, x):
        y = x.float()
        y = (y * (y.square().mean(-1, keepdim=True) + self.eps).rsqrt()).to(x.dtype)
        return y if self.weight is None else y * self.weight


class MuseGlimmerTextNormedEmbedding(nn.Embedding):
    def __init__(self, c):
        super().__init__(c.vocab_size, c.hidden_size, c.pad_token_id)
        self.embed_norm = MuseGlimmerRMSNorm(c.hidden_size, c.rms_norm_eps)

    def forward(self, input_ids):
        return self.embed_norm(super().forward(input_ids))


class MuseGlimmerTextAttention(nn.Module):
    def __init__(self, c, i):
        super().__init__()
        self.config = c
        self.layer_idx = i
        self.head_dim = c.head_dim
        self.num_key_value_groups = c.num_attention_heads // c.num_key_value_heads
        self.is_causal = True
        h = c.hidden_size
        width = c.num_attention_heads * c.head_dim
        kv = c.num_key_value_heads * c.head_dim
        self.q_proj = nn.Linear(h, width, bias=c.attention_bias)
        self.k_proj = nn.Linear(h, kv, bias=c.attention_bias)
        self.v_proj = nn.Linear(h, kv, bias=c.attention_bias)
        self.o_proj = nn.Linear(width, h, bias=c.attention_bias)
        self.gate_proj = nn.Linear(h, width, bias=c.attention_bias)
        self.qk_norm = MuseGlimmerRMSNorm(c.head_dim, c.rms_norm_eps)

    def forward(self, x, position_embeddings, attention_mask, cache=None, **kwargs):
        def heads(proj):
            return proj(x).view(*x.shape[:2], -1, self.head_dim).transpose(1, 2)

        q = self.qk_norm(heads(self.q_proj)) * self.config.qk_scale_factor
        k = self.qk_norm(heads(self.k_proj))
        if self.config.layer_rope_theta[self.layer_idx]:
            q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        v = heads(self.v_proj)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        fn = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        y, attn = fn(
            self,
            q,
            k,
            v,
            attention_mask,
            scaling=self.head_dim**-0.5,
            dropout=self.config.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        return self.o_proj(y.flatten(2) * self.gate_proj(x).sigmoid()), attn


class MuseGlimmerTextMLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.up_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.down_proj = nn.Linear(c.intermediate_size, c.hidden_size, bias=False)
        self.act_fn = ACT2FN[c.hidden_activation]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class MuseGlimmerTextDecoderLayer(nn.Module):
    def __init__(self, c, i):
        super().__init__()
        self.self_attn = MuseGlimmerTextAttention(c, i)
        self.mlp = MuseGlimmerTextMLP(c)
        self.input_layernorm = Gemma3RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.post_attention_layernorm = Gemma3RMSNorm(c.hidden_size, c.post_norm_eps)
        self.pre_feedforward_layernorm = Gemma3RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.post_feedforward_layernorm = Gemma3RMSNorm(c.hidden_size, c.post_norm_eps)

    def forward(self, x, positions, mask, cache=None, **kwargs):
        y = self.self_attn(self.input_layernorm(x), positions, mask, cache, **kwargs)[0]
        x = x + self.post_attention_layernorm(y)
        return x + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(x)))


class MuseGlimmerPreTrainedModel(Lfm3VlPreTrainedModel):
    config_class = MuseGlimmerConfig

    def _init_weights(self, module):
        if isinstance(module, Lfm2RotaryEmbedding):
            freq, _ = module.frequencies(None, module.inv_freq.device)
            module.inv_freq.copy_(freq)
            module.original_inv_freq.copy_(freq)
        else:
            super()._init_weights(module)
        if isinstance(module, Gemma3RMSNorm):
            module.weight.fill_(1.0)


class MuseGlimmerTextModel(MuseGlimmerPreTrainedModel):
    config_class = MuseGlimmerTextConfig
    input_modalities = ("text",)
    _can_record_outputs = {"hidden_states": MuseGlimmerTextDecoderLayer, "attentions": MuseGlimmerTextAttention}

    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = MuseGlimmerTextNormedEmbedding(config)
        self.layers = nn.ModuleList(MuseGlimmerTextDecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.norm = MuseGlimmerRMSNorm(config.hidden_size, config.rms_norm_eps, True)
        self.rotary_emb = Lfm2RotaryEmbedding(config)
        self.post_init()

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds")
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            position_ids = torch.arange(x.size(1), device=x.device)[None] + (
                cache.get_seq_length() if cache is not None else 0
            )
        masks = attention_mask
        if not isinstance(masks, dict):
            builders = {"full_attention": create_causal_mask, "sliding_attention": create_sliding_window_causal_mask}
            masks = {
                kind: builders[kind](self.config, x, attention_mask, cache, position_ids)
                for kind in set(self.config.layer_types)
            }
        positions = self.rotary_emb(x, position_ids)
        for kind, layer in zip(self.config.layer_types, self.layers):
            x = layer(x, positions, masks[kind], cache, **kwargs)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(x), cache=cache)


class MuseGlimmerVisionPatchEmbedder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.patch_embedding = nn.Linear(3 * c.patch_size**2 * c.patch_temporal, c.hidden_size, bias=False)
        self.position_embedding_table = nn.Embedding(c.pos_emb_height * c.pos_emb_width, c.hidden_size)
        self.table_shape = (c.pos_emb_height, c.pos_emb_width)
        self.merge = c.merge_size

    def forward(self, pixel_values, grid_thw):
        x = self.patch_embedding(pixel_values.to(self.patch_embedding.weight.dtype))
        features = []
        table_h, table_w = self.table_shape
        for t, h, w in grid_thw.tolist():

            def neighbors(length, side):
                coords = (torch.arange(length, device=x.device).float() + 0.5) * side / length - 0.5
                left = coords.floor().long()
                corners = left[:, None] + torch.arange(2, device=x.device)
                weight = (1 - (coords[:, None] - corners).abs()).clamp_min(0)
                weight = weight * ((corners >= 0) & (corners < side))
                return corners.clamp(0, side - 1), weight

            rows, wr = neighbors(w, table_h)
            cols, wc = neighbors(h, table_w)
            index = rows[:, None, :, None] * table_w + cols[None, :, None, :]
            weight = wr[:, None, :, None] * wc[None, :, None, :]
            pos = self.position_embedding_table(index.flatten(-2))
            pos = (pos * weight.flatten(-2).unsqueeze(-1)).sum(-2)
            features.append(pos.reshape(-1, x.shape[-1]).repeat(t, 1).to(x.dtype))
        return x + torch.cat(features)


class MuseGlimmerVisionAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.head_dim = c.hidden_size // c.num_attention_heads
        self.num_key_value_groups = 1
        self.is_causal = False
        self.proj = nn.Linear(c.hidden_size, c.hidden_size)
        self.q_proj = nn.Linear(c.hidden_size, c.hidden_size)
        self.k_proj = nn.Linear(c.hidden_size, c.hidden_size)
        self.v_proj = nn.Linear(c.hidden_size, c.hidden_size)

    def forward(self, x, sizes, positions, **kwargs):
        def heads(layer):
            return layer(x).reshape(len(x), -1, self.head_dim)

        q, k = apply_rotary_pos_emb(heads(self.q_proj), heads(self.k_proj), *positions, unsqueeze_dim=1)
        fn = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        groups = [a.transpose(0, 1).unsqueeze(0).split(sizes, dim=2) for a in (q, k, heads(self.v_proj))]
        outputs = [
            fn(self, a, b, c, None, scaling=self.head_dim**-0.5, is_causal=False, **kwargs)[0]
            for a, b, c in zip(*groups)
        ]
        return self.proj(torch.cat(outputs, dim=1).reshape_as(x))


class MuseGlimmerVisionMLP(nn.Module):
    def __init__(self, h, width, out, act, bias):
        super().__init__()
        self.fc1 = nn.Linear(h, width, bias=bias)
        self.act = ACT2FN[act]
        self.fc2 = nn.Linear(width, out, bias=bias)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class MuseGlimmerVisionAdapter(MuseGlimmerVisionMLP):
    def forward(self, x):
        return self.act(super().forward(x))


class MuseGlimmerVisionEncoderLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1 = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.norm2 = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.attn = MuseGlimmerVisionAttention(c)
        self.mlp = MuseGlimmerVisionMLP(c.hidden_size, c.intermediate_size, c.hidden_size, c.hidden_act, True)

    def forward(self, x, sizes, positions, **kwargs):
        x = x + self.attn(self.norm1(x), sizes, positions, **kwargs)
        return x + self.mlp(self.norm2(x))


class MuseGlimmerVisionModel(MuseGlimmerPreTrainedModel):
    config_class = MuseGlimmerVisionConfig
    _can_record_outputs = {"hidden_states": MuseGlimmerVisionEncoderLayer, "attentions": MuseGlimmerVisionAttention}

    def __init__(self, config):
        super().__init__(config)
        c = config
        self.patch_embedder = MuseGlimmerVisionPatchEmbedder(c)
        self.rotary_emb = AxialRotaryEmbedding(c.hidden_size // c.num_attention_heads, c.rope_parameters["rope_theta"])
        self.ln_pre = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.layers = nn.ModuleList(MuseGlimmerVisionEncoderLayer(c) for _ in range(c.num_hidden_layers))
        self.ln_post = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.post_init()

    @capture_outputs
    def forward(self, pixel_values, grid_thw, **kwargs):
        x = self.ln_pre(self.patch_embedder(pixel_values, grid_thw))
        grids = grid_thw.tolist()
        window = self.config.pos_emb_height
        coordinates = []
        window_order = []
        window_sizes = []
        frame_sizes = []
        offset = 0
        for t, h, w in grids:
            rows, cols = torch.meshgrid(
                torch.arange(h, device=x.device), torch.arange(w, device=x.device), indexing="ij"
            )
            coordinates.append(torch.stack((cols + 1, rows + 1), -1).reshape(-1, 2).repeat(t, 1))
            raster = torch.arange(h * w, device=x.device).view(h, w)
            for _ in range(t):
                for r in range(0, h, window):
                    for col in range(0, w, window):
                        indices = raster[r : r + window, col : col + window].flatten()
                        window_order.append(indices + offset)
                        window_sizes.append(indices.numel())
                offset += h * w
                frame_sizes.append(h * w)
        indices = torch.cat(window_order)
        x = x[indices]
        positions = self.rotary_emb(x, torch.cat(coordinates)[indices])
        for kind, layer in zip(self.config.layer_types, self.layers):
            x = layer(x, window_sizes if kind == "window_attention" else frame_sizes, positions, **kwargs)
        x = self.ln_post(x[indices.argsort()])
        merge = self.config.merge_size
        packed = []
        for part, (t, h, w) in zip(x.split([math.prod(g) for g in grids]), grids):
            tiles = part.view(t, h // merge, merge, w // merge, merge, -1).permute(0, 1, 3, 5, 2, 4)
            packed.append(tiles.reshape(-1, self.config.hidden_size * merge**2))
        return BaseModelOutputWithPooling(last_hidden_state=torch.cat(packed))


class MuseGlimmerModelOutputWithPast(Lfm3VlModelOutputWithPast):
    pass


class MuseGlimmerCausalLMOutputWithPast(Lfm3VlCausalLMOutputWithPast):
    pass


class MuseGlimmerModel(Lfm3VlModel, MuseGlimmerPreTrainedModel):
    config_class = MuseGlimmerConfig
    output_class = MuseGlimmerModelOutputWithPast

    def __init__(self, config):
        MuseGlimmerPreTrainedModel.__init__(self, config)
        self.vision_tower = MuseGlimmerVisionModel(config.vision_config)
        self.language_model = MuseGlimmerTextModel(config.text_config)
        self.vision_adapter = MuseGlimmerVisionAdapter(
            config.out_hidden_size,
            config.projector_hidden_size,
            config.projector_hidden_size,
            config.projector_hidden_act,
            False,
        )
        self.vision_projection = nn.Linear(config.projector_hidden_size, config.text_config.hidden_size, bias=False)
        self.perception_emb_norm = MuseGlimmerRMSNorm(config.text_config.hidden_size, config.text_config.rms_norm_eps)
        self.post_init()

    def embed_input_ids(self, input_ids):
        visual = (input_ids == self.config.image_token_id) | (input_ids == self.config.video_token_id)
        return self.get_input_embeddings()(input_ids.masked_fill(visual, 0))

    def get_image_features(self, pixel_values, image_grid_thw, **kwargs):
        out = self.vision_tower(pixel_values, grid_thw=image_grid_thw, **kwargs)
        x = self.perception_emb_norm(self.vision_projection(self.vision_adapter(out.last_hidden_state)))
        sizes = image_grid_thw.prod(-1) // self.config.vision_config.merge_size**2
        out.pooler_output = x.split(sizes.tolist())
        return out


class MuseGlimmerForConditionalGeneration(Lfm3VlForConditionalGeneration, MuseGlimmerPreTrainedModel):
    config_class = MuseGlimmerConfig
    model_class = MuseGlimmerModel
    output_class = MuseGlimmerCausalLMOutputWithPast


__all__ = [
    "MuseGlimmerPreTrainedModel",
    "MuseGlimmerTextModel",
    "MuseGlimmerVisionModel",
    "MuseGlimmerModel",
    "MuseGlimmerForConditionalGeneration",
]
