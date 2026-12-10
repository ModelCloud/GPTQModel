# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from transformers.masking_utils import create_bidirectional_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

from gptqmodel_torch.activations import ACT2FN

from ..model_entry import TypedPreTrainedModel
from .configuration import OmniASRAudioConfig


@dataclass
class SpeechEncoderOutput(BaseModelOutputWithPooling):
    attention_mask: torch.Tensor | None = None


class ConvBlock(nn.Module):
    def __init__(self, c, index):
        super().__init__()
        width = c.conv_dim[index]
        self.conv = nn.Conv1d(c.conv_dim[index - 1] if index else 1, width, c.conv_kernel[index],
                              c.conv_stride[index], bias=c.conv_bias)
        self.layer_norm = nn.LayerNorm(width, eps=c.layer_norm_eps)
        self.activation = ACT2FN[c.hidden_act]

    def forward(self, x):
        x = self.layer_norm(self.conv(x).transpose(1, 2))
        return self.activation(x).transpose(1, 2)


class Subsampling(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv_layers = nn.ModuleList(ConvBlock(c, i) for i in range(len(c.conv_dim)))
        self.layer_norm = nn.LayerNorm(c.conv_dim[-1], eps=c.layer_norm_eps)
        self.projection = nn.Linear(c.conv_dim[-1], c.hidden_size)

    def forward(self, x):
        for block in self.conv_layers:
            x = block(x)
        return self.projection(self.layer_norm(x.transpose(1, 2)))


class ConvPositions(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv1d(c.hidden_size, c.hidden_size, c.num_conv_pos_embeddings,
                              padding=c.num_conv_pos_embeddings // 2, groups=c.num_conv_pos_embedding_groups)
        self.activation = ACT2FN[c.hidden_act]

    def forward(self, x):
        convolved = self.conv(x.transpose(1, 2))[..., :x.size(1)]
        return x + self.activation(convolved.transpose(1, 2))


def eager_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    scores = (query @ key.transpose(-1, -2)) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask
    probabilities = scores.softmax(-1, dtype=torch.float32).to(query.dtype)
    probabilities = F.dropout(probabilities, dropout, module.training)
    return (probabilities @ value).transpose(1, 2), probabilities


class AudioAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.is_causal = False
        self.q_proj = nn.Linear(c.hidden_size, c.hidden_size)
        self.k_proj = nn.Linear(c.hidden_size, c.hidden_size)
        self.v_proj = nn.Linear(c.hidden_size, c.hidden_size)
        self.out_proj = nn.Linear(c.hidden_size, c.hidden_size)

    def forward(self, x, attention_mask, **kwargs):
        b, t, width = x.shape
        def split(proj):
            return proj(x).view(b, t, self.config.num_attention_heads, -1).transpose(1, 2)

        q, k, v = split(self.q_proj), split(self.k_proj), split(self.v_proj)
        fn = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention)
        y, weights = fn(self, q, k, v, attention_mask, scaling=q.size(-1) ** -0.5,
                        dropout=self.config.attention_dropout if self.training else 0.0, **kwargs)
        return self.out_proj(y.reshape(b, t, width)), weights


class FeedForward(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.intermediate_dense = nn.Linear(c.hidden_size, c.intermediate_size)
        self.intermediate_act_fn = ACT2FN[c.hidden_act]
        self.intermediate_dropout = nn.Dropout(c.activation_dropout)
        self.output_dense = nn.Linear(c.intermediate_size, c.hidden_size)
        self.output_dropout = nn.Dropout(c.hidden_dropout)

    def forward(self, x):
        x = self.intermediate_dropout(self.intermediate_act_fn(self.intermediate_dense(x)))
        return self.output_dropout(self.output_dense(x))


class EncoderLayer(GradientCheckpointingLayer):
    def __init__(self, c):
        super().__init__()
        self.layer_norm = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.attention = AudioAttention(c)
        self.dropout = nn.Dropout(c.hidden_dropout)
        self.final_layer_norm = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.feed_forward = FeedForward(c)

    def forward(self, x, attention_mask, **kwargs):
        context, _ = self.attention(self.layer_norm(x), attention_mask, **kwargs)
        x = x + self.dropout(context)
        return x + self.dropout(self.feed_forward(self.final_layer_norm(x)))


class OmniASRAudioModel(TypedPreTrainedModel):
    config_class = OmniASRAudioConfig
    main_input_name = "input_values"
    _supports_sdpa = True
    _can_record_outputs = {"hidden_states": EncoderLayer, "attentions": OutputRecorder(AudioAttention, index=1)}
    _no_split_modules = ["EncoderLayer"]

    def __init__(self, config):
        super().__init__(config)
        self.subsampling = Subsampling(config)
        self.encode_positions = ConvPositions(config)
        self.layers = nn.ModuleList(EncoderLayer(config) for _ in range(config.layers_hidden))
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_values, padding_mask=None, output_attention_mask=True, **kwargs):
        x = self.subsampling(input_values.to(dtype=self.subsampling.conv_layers[0].conv.weight.dtype))
        frame_mask = None
        if padding_mask is not None:
            lengths = padding_mask.sum(dim=-1)
            for kernel, stride in zip(self.config.conv_kernel, self.config.conv_stride, strict=True):
                lengths = (lengths - kernel) // stride + 1
            frame_mask = torch.arange(x.size(1), device=x.device) < lengths.unsqueeze(1)
            x = x.masked_fill(~frame_mask.unsqueeze(-1), 0)
        x = self.encode_positions(x)
        mask = create_bidirectional_mask(self.config, x, frame_mask)
        for layer in self.layers:
            if self.training and torch.rand(()) < self.config.layerdrop:
                continue
            x = layer(x, mask, **kwargs)
        x = F.dropout(self.layer_norm(x), self.config.hidden_dropout, self.training)
        return SpeechEncoderOutput(last_hidden_state=x,
                                   attention_mask=frame_mask.long() if output_attention_mask and frame_mask is not None else None)
