# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Causal neural waveform synthesis from Qwen3 Omni residual audio codes."""

import math

import torch
from torch import nn

from ...runtime import OutputRecorder
from ..qwen2.modeling_qwen2 import Qwen2Model, Qwen2PreTrainedModel, Qwen2RotaryEmbedding
from ..qwen3.modeling_qwen3 import Qwen3Attention, Qwen3DecoderLayer, Qwen3RMSNorm
from .base import Qwen3OmniMoePreTrainedModel
from .configuration_qwen3_omni_moe import Qwen3OmniMoeCode2WavConfig
from ...runtime import initialization as init


class Qwen3OmniMoeCausalConvNet(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1, stride=1, groups=1):
        super().__init__()
        self.stride, self.dilation, self.kernel_size = stride, dilation, kernel_size
        self.padding = (kernel_size - 1) * dilation + 1 - stride
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, dilation=dilation, groups=groups)

    def forward(self, hidden_state):
        extra = (-hidden_state.size(-1)) % self.stride
        return self.conv(nn.functional.pad(hidden_state, (self.padding, extra)))


class Qwen3OmniMoeCausalTransConvNet(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1):
        super().__init__()
        self.left_pad = self.right_pad = kernel_size - stride
        self.conv = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride)

    def forward(self, hidden_state):
        x = self.conv(hidden_state)
        return x[..., self.left_pad : x.size(-1) - self.right_pad]


class Qwen3OmniMoeSnakeBeta(nn.Module):
    def __init__(self, in_features, alpha=1.0):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(in_features))
        self.beta = nn.Parameter(torch.zeros(in_features))

    def forward(self, hidden_states):
        alpha = self.alpha.exp()[None, :, None]
        beta = self.beta.exp()[None, :, None]
        return hidden_states + (alpha * hidden_states).sin().square() * (beta + 1e-9).reciprocal()


class Qwen3OmniMoeConvNeXtBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = Qwen3OmniMoeCausalConvNet(dim, dim, 7, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(torch.full((dim,), 1e-6))

    def forward(self, hidden_states):
        x = self.norm(self.dwconv(hidden_states).transpose(1, 2))
        x = self.gamma * self.pwconv2(self.act(self.pwconv1(x)))
        return hidden_states + x.transpose(1, 2)


class Qwen3OmniMoeCode2WavLayerScale(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.scale = nn.Parameter(torch.full((config.hidden_size,), config.layer_scale_initial_scale))

    def forward(self, x):
        return self.scale * x


class Qwen3OmniMoeCode2WavTransformerLayer(Qwen3DecoderLayer):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.self_attn.q_norm = nn.Identity()
        self.self_attn.k_norm = nn.Identity()
        self.self_attn_layer_scale = Qwen3OmniMoeCode2WavLayerScale(config)
        self.mlp_layer_scale = Qwen3OmniMoeCode2WavLayerScale(config)

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
        y, _ = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings, attention_mask, cache, **kwargs
        )
        x = hidden_states + self.self_attn_layer_scale(y)
        return x + self.mlp_layer_scale(self.mlp(self.post_attention_layernorm(x)))


class Qwen3OmniMoeCode2WavTransformerModel(Qwen2Model, Qwen3OmniMoePreTrainedModel):
    @classmethod
    def _can_set_experts_implementation(cls):
        return True

    config_class = Qwen3OmniMoeCode2WavConfig
    _can_record_outputs = {
        "hidden_states": Qwen3OmniMoeCode2WavTransformerLayer,
        "attentions": OutputRecorder(Qwen3Attention, index=1),
    }

    def __init__(self, config):
        Qwen2PreTrainedModel.__init__(self, config)
        self.layers = nn.ModuleList(
            Qwen3OmniMoeCode2WavTransformerLayer(config, i) for i in range(config.layers_hidden)
        )
        self.norm = Qwen3RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = Qwen2RotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.has_sliding_layers = True
        self.post_init()


class Qwen3OmniMoeCode2WavDecoderResidualUnit(nn.Module):
    def __init__(self, dim=16, dilation=1):
        super().__init__()
        self.act1 = Qwen3OmniMoeSnakeBeta(dim)
        self.conv1 = Qwen3OmniMoeCausalConvNet(dim, dim, 7, dilation=dilation)
        self.act2 = Qwen3OmniMoeSnakeBeta(dim)
        self.conv2 = Qwen3OmniMoeCausalConvNet(dim, dim, 1)

    def forward(self, hidden_state):
        return hidden_state + self.conv2(self.act2(self.conv1(self.act1(hidden_state))))


class Qwen3OmniMoeCode2WavDecoderBlock(Qwen3OmniMoePreTrainedModel):
    config_class = Qwen3OmniMoeCode2WavConfig

    def __init__(self, config, layer_idx):
        super().__init__(config)
        width = config.decoder_dim // (2**layer_idx)
        rate = config.upsample_rates[layer_idx]
        self.block = nn.ModuleList(
            [
                Qwen3OmniMoeSnakeBeta(width),
                Qwen3OmniMoeCausalTransConvNet(width, width // 2, 2 * rate, rate),
                *(Qwen3OmniMoeCode2WavDecoderResidualUnit(width // 2, d) for d in (1, 3, 9)),
            ]
        )

    def forward(self, hidden, **kwargs):
        for module in self.block:
            hidden = module(hidden)
        return hidden


class Qwen3OmniMoeCode2Wav(Qwen3OmniMoePreTrainedModel):
    @classmethod
    def _can_set_experts_implementation(cls):
        return True

    config_class = Qwen3OmniMoeCode2WavConfig
    main_input_name = "codes"

    def __init__(self, config):
        super().__init__(config)
        dim = config.hidden_size
        self.total_upsample = math.prod(config.upsampling_ratios) * math.prod(config.upsample_rates)
        self.pre_transformer = Qwen3OmniMoeCode2WavTransformerModel(config)
        self.code_embedding = nn.Embedding(config.quantizers * config.codebook_size, dim)
        self.register_buffer(
            "code_offset",
            (torch.arange(config.quantizers) * config.codebook_size).view(1, -1, 1),
            persistent=False,
        )
        self.upsample = nn.ModuleList(
            nn.ModuleList([Qwen3OmniMoeCausalTransConvNet(dim, dim, rate, rate), Qwen3OmniMoeConvNeXtBlock(dim)])
            for rate in config.upsampling_ratios
        )
        final_dim = config.decoder_dim // 2 ** len(config.upsample_rates)
        self.decoder = nn.ModuleList(
            [
                Qwen3OmniMoeCausalConvNet(dim, config.decoder_dim, 7),
                *(Qwen3OmniMoeCode2WavDecoderBlock(config, i) for i in range(len(config.upsample_rates))),
                Qwen3OmniMoeSnakeBeta(final_dim),
                Qwen3OmniMoeCausalConvNet(final_dim, 1, 7),
            ]
        )
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Qwen3OmniMoeCode2Wav):
            offsets = torch.arange(module.config.quantizers, device=module.code_offset.device)
            init.copy_(module.code_offset, (offsets * module.config.codebook_size).view(1, -1, 1))

    def forward(self, codes, **kwargs):
        x = self.code_embedding(codes + self.code_offset).mean(1)
        x = self.pre_transformer(inputs_embeds=x, return_dict=True, **kwargs).last_hidden_state.transpose(1, 2)
        for up, block in self.upsample:
            x = block(up(x))
        for module in self.decoder:
            x = module(x)
        return x.clamp(-1, 1)

    def chunked_decode(self, codes, chunk_size=300, left_context_size=25):
        wave = []
        for start in range(0, codes.size(-1), chunk_size):
            context = min(start, left_context_size)
            block = self(codes[..., start - context : start + chunk_size])
            wave.append(block[..., context * self.total_upsample :])
        return torch.cat(wave, dim=-1)
