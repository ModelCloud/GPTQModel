# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn

from gptqmodel_torch.attention import eager_attention

from ..depth_anything.modeling import DinoV2Attention, DinoV2Layer, DinoV2ModelBase
from ..runtime import ALL_ATTENTION_FUNCTIONS, BaseModelOutputWithPooling, can_return_tuple, capture_outputs
from ..runtime import initialization as init
from .checkpoint import normalize_checkpoint_state
from .configuration import DINOv3ViTConfig


class DINOv3Embeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.class_embedding = nn.Parameter(torch.empty(1, 1, width))
        self.register_embedding = nn.Parameter(torch.empty(1, config.num_register_tokens, width))
        self.mask_embedding = nn.Parameter(torch.empty(1, 1, width))
        self.patch_embedding = nn.Conv2d(config.num_channels, width, config.patch_size, stride=config.patch_size)
        self.bands = width // config.attention_heads // 4
        self.theta = config.rope_theta

    def forward(self, pixels, mask):
        patches = self.patch_embedding(pixels.to(self.patch_embedding.weight.dtype))
        grid = patches.shape[-2:]
        tokens = patches.flatten(2).transpose(1, 2)
        if mask is not None:
            tokens = torch.where(mask.unsqueeze(-1), self.mask_embedding, tokens)
        prefix = torch.cat((self.class_embedding, self.register_embedding), dim=1)
        state = torch.cat((prefix.expand(tokens.size(0), -1, -1), tokens), dim=1)

        # Normalize patch centers independently along each axis for rectangular grids.
        axes = [2 * ((torch.arange(n, device=pixels.device, dtype=torch.float32) + 0.5) / n) - 1 for n in grid]
        centers = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 2, 1)
        frequencies = self.theta ** (torch.arange(self.bands, device=pixels.device, dtype=torch.float32) / self.bands)
        phase = (2 * torch.pi * centers * frequencies.reciprocal()).flatten(1).repeat(1, 2)
        return state, (phase.cos().to(state.dtype), phase.sin().to(state.dtype))


def _rotate_patches(states, position_embeddings):
    cosine, sine = position_embeddings
    prefix, patches = states.split((states.size(-2) - cosine.size(-2), cosine.size(-2)), dim=-2)
    first, second = patches.chunk(2, dim=-1)
    rotated = patches * cosine + torch.cat((-second, first), dim=-1) * sine
    return torch.cat((prefix, rotated), dim=-2)


class DINOv3Attention(DinoV2Attention):
    def __init__(self, config, *, qkv_bias):
        super().__init__(config, qkv_bias=qkv_bias)
        if not config.key_bias:
            self.k.register_parameter("bias", None)

    def forward(self, hidden_states, attention_mask=None, *, position_embeddings):
        shape = (*hidden_states.shape[:2], self.num_heads, self.head_dim)
        query, key, value = (projection(hidden_states).reshape(shape).transpose(1, 2)
                             for projection in (self.q, self.k, self.v))
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention)
        attended, weights = attend(
            self, _rotate_patches(query, position_embeddings), _rotate_patches(key, position_embeddings), value,
            attention_mask, scaling=self.scale, dropout=self.dropout if self.training else 0.0,
        )
        return self.out(attended.reshape_as(hidden_states)), weights


class DINOv3Layer(DinoV2Layer):
    attention_class = DINOv3Attention

    def forward(self, hidden_states, position_embeddings, attention_mask=None, use_cache=False):
        update, _ = self.self_attn(self.input_layernorm(hidden_states), position_embeddings=position_embeddings)
        residual = hidden_states + self.attention_scale(update)
        return residual + self.mlp_scale(self.mlp(self.post_attention_layernorm(residual)))


class DINOv3ViTModel(DinoV2ModelBase):
    config_class = DINOv3ViTConfig
    main_input_name = "pixel_values"
    base_model_prefix = "dinov3_vit"
    input_modalities = ("image",)
    _supports_sdpa = True
    _supports_attention_backend = True
    _no_split_modules = ["DINOv3Layer"]
    _can_record_outputs = {"attentions": DINOv3Attention}
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        self.embedder = DINOv3Embeddings(config)
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(DINOv3Layer(config) for _ in range(config.layers_hidden))
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, DINOv3Embeddings):
            init.trunc_normal_(module.class_embedding, std=self.config.initializer_range)
            init.trunc_normal_(module.register_embedding, std=self.config.initializer_range)
            init.zeros_(module.mask_embedding)

    def get_input_embeddings(self):
        return self.embedder.patch_embedding

    @can_return_tuple
    @capture_outputs
    def forward(self, pixel_values, bool_masked_pos=None, output_hidden_states=None, **kwargs):
        if pixel_values.ndim != 4 or min(pixel_values.shape[-2:]) < self.config.patch_size:
            raise ValueError("DINOv3 ViT expects batched images containing at least one patch")
        state, positions = self.embedder(pixel_values, bool_masked_pos)
        trace = self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        states = [state] if trace else None
        for layer in self.encoder.layers:
            state = layer(state, position_embeddings=positions)
            if trace:
                states.append(state)
        hidden = self.final_layernorm(state)
        return BaseModelOutputWithPooling(last_hidden_state=hidden, pooler_output=hidden[:, 0],
                                          hidden_states=tuple(states) if trace else None)
