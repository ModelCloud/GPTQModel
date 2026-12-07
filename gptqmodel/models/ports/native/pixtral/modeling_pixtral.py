# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn
from gptqmodel_torch.activations import ACT2FN
from transformers.masking_utils import create_bidirectional_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from ..auto import NativePreTrainedModel
from ..llama.modeling_llama import LlamaRMSNorm, eager_attention_forward
from .configuration_pixtral import PixtralVisionConfig


class PixtralVisionRotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.width = config.head_dim
        self.theta = config.rope_parameters["rope_theta"]
        freq = self.frequencies()
        self.register_buffer("inv_freq", freq, persistent=False)
        self.register_buffer("original_inv_freq", freq.clone(), persistent=False)

    def frequencies(self):
        bins = torch.arange(0, self.width, 2, dtype=torch.float32)
        frequencies = 1 / (self.theta ** (bins / self.width))
        return torch.cat((frequencies[::2], frequencies[1::2]))

    def forward(self, x, position_ids):
        row_freq, col_freq = self.inv_freq.chunk(2)
        rows, cols = position_ids.unbind(-1)
        phase = torch.cat((rows[:, None] * row_freq, cols[:, None] * col_freq), dim=-1).repeat(1, 2)
        return phase.cos().to(x.dtype), phase.sin().to(x.dtype)


class PixtralMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim = config.hidden_size
        self.gate_proj = nn.Linear(dim, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(dim, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, dim, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class PixtralAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.head_dim = config.head_dim
        self.num_key_value_groups = 1
        self.is_causal = False
        width = config.hidden_size
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.q_proj = nn.Linear(width, width, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)

    def forward(self, hidden_states, attention_mask, position_embeddings, **kwargs):
        shape = (*hidden_states.shape[:2], -1, self.head_dim)
        cos, sin = position_embeddings

        def rotate(linear):
            x = linear(hidden_states).reshape(shape).transpose(1, 2)
            left, right = x.chunk(2, dim=-1)
            return x * cos + torch.cat((-right, left), dim=-1) * sin

        q, k = rotate(self.q_proj), rotate(self.k_proj)
        v = self.v_proj(hidden_states).reshape(shape).transpose(1, 2)
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        result, weights = attention(
            self,
            q,
            k,
            v,
            attention_mask,
            scaling=self.head_dim**-0.5,
            dropout=self.config.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        return self.o_proj(result.reshape_as(hidden_states)), weights


class PixtralAttentionLayer(GradientCheckpointingLayer):
    def __init__(self, config):
        super().__init__()
        self.attention_norm = LlamaRMSNorm(config.hidden_size, eps=1e-5)
        self.feed_forward = PixtralMLP(config)
        self.attention = PixtralAttention(config)
        self.ffn_norm = LlamaRMSNorm(config.hidden_size, eps=1e-5)

    def forward(self, hidden_states, attention_mask, position_embeddings, **kwargs):
        update, _ = self.attention(self.attention_norm(hidden_states), attention_mask, position_embeddings, **kwargs)
        hidden_states = hidden_states + update
        return hidden_states + self.feed_forward(self.ffn_norm(hidden_states))


class PixtralTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList(PixtralAttentionLayer(config) for _ in range(config.num_hidden_layers))

    def forward(self, inputs_embeds, attention_mask, position_embeddings, **kwargs):
        for layer in self.layers:
            inputs_embeds = layer(inputs_embeds, attention_mask, position_embeddings, **kwargs)
        return BaseModelOutputWithPooling(last_hidden_state=inputs_embeds)


class PixtralPreTrainedModel(NativePreTrainedModel):
    config_class = PixtralVisionConfig
    input_modalities = ("image",)
    base_model_prefix = "vision_encoder"
    supports_gradient_checkpointing = True
    _supports_flash_attn = True
    _supports_flex_attn = True
    _supports_attention_backend = True
    _supports_sdpa = True
    _no_split_modules = ["PixtralAttentionLayer"]
    _can_record_outputs = {"hidden_states": PixtralAttentionLayer, "attentions": PixtralAttention}

    def _init_weights(self, module):
        if isinstance(module, PixtralVisionRotaryEmbedding):
            freq = module.frequencies()
            module.inv_freq.copy_(freq)
            module.original_inv_freq.copy_(freq)
        else:
            super()._init_weights(module)


class PixtralVisionModel(PixtralPreTrainedModel):
    main_input_name = "pixel_values"

    def __init__(self, config):
        super().__init__(config)
        self.patch_conv = nn.Conv2d(
            config.num_channels, config.hidden_size, config.patch_size, stride=config.patch_size, bias=False
        )
        self.ln_pre = LlamaRMSNorm(config.hidden_size, eps=1e-5)
        self.transformer = PixtralTransformer(config)
        self.rotary_emb = PixtralVisionRotaryEmbedding(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.patch_conv

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, pixel_values, image_sizes=None, **kwargs):
        patches = self.patch_conv(pixel_values.to(self.patch_conv.weight.dtype))
        if image_sizes is None:
            grids = [patches.shape[-2:]] * patches.size(0)
        else:
            patch_h, patch_w = self.patch_conv.kernel_size
            sizes = image_sizes.tolist() if torch.is_tensor(image_sizes) else image_sizes
            grids = [(h // patch_h, w // patch_w) for h, w in sizes]
        tokens, positions, image_offsets = [], [], []
        for index, (height, width) in enumerate(grids):
            tokens.append(patches[index, :, :height, :width].flatten(1).T)
            rows = torch.arange(height, device=patches.device)
            cols = torch.arange(width, device=patches.device)
            positions.append(torch.cartesian_prod(rows, cols))
            image_offsets.append(torch.arange(height * width, device=patches.device))
        hidden = self.ln_pre(torch.cat(tokens).unsqueeze(0))
        rotation = self.rotary_emb(hidden, torch.cat(positions))
        offsets = torch.cat(image_offsets).unsqueeze(0)
        mask = create_bidirectional_mask(self.config, hidden, attention_mask=None, position_ids=offsets)
        return self.transformer(hidden, mask, rotation, position_ids=offsets, **kwargs)


__all__ = ["PixtralVisionModel", "PixtralPreTrainedModel"]
