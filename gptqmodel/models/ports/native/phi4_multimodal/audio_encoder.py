# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Conformer encoder and speech projections for Phi-4 multimodal."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from gptqmodel_torch.activations import ACT2FN
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from ...dbrx_ops import eager_attention_forward
from ..auto import NativePreTrainedModel
from .configuration_phi4_multimodal import Phi4MultimodalAudioConfig


def unfold_tensor(tensor, max_seq_len):
    batch, length, width = tensor.shape
    blocks = length // max_seq_len
    return tensor[:, : blocks * max_seq_len].reshape(batch * blocks, max_seq_len, width)


def adaptive_enc_mask(x_len, chunk_start_idx, left_window=0, right_window=0):
    starts = torch.as_tensor(chunk_start_idx).reshape(-1)
    positions = torch.arange(x_len, device=starts.device)
    chunk = torch.bucketize(positions, starts[1:], right=True)
    return (chunk[None, :] >= chunk[:, None] - left_window) & (chunk[None, :] <= chunk[:, None] + right_window)


class Phi4MultimodalAudioMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layer_norm = nn.LayerNorm(config.hidden_size)
        self.act_fn = ACT2FN[config.activation]
        self.gate_up_proj = nn.Linear(config.hidden_size, 2 * config.intermediate_size)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout_rate)

    def forward(self, hidden_states):
        value, gate = self.gate_up_proj(self.layer_norm(hidden_states)).chunk(2, dim=-1)
        return self.dropout(self.down_proj(value * self.act_fn(gate)))


class Phi4MultimodalAudioAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.dropout_rate
        self.is_causal = True
        self.num_key_value_groups = 1
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size)

    def forward(self, hidden_states, attention_mask, **kwargs):
        b, s, _ = hidden_states.shape
        q, k, v = (
            proj(hidden_states).reshape(b, s, -1, self.head_dim).transpose(1, 2)
            for proj in (self.q_proj, self.k_proj, self.v_proj)
        )
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        y, _ = attend(
            self,
            q,
            k,
            v,
            attention_mask,
            scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        return self.o_proj(y.reshape_as(hidden_states))


class Phi4MultimodalAudioDepthWiseSeparableConv1d(nn.Module):
    def __init__(self, config, padding=0):
        super().__init__()
        channels = config.hidden_size * config.depthwise_multiplier
        self.dw_conv = nn.Conv1d(
            config.hidden_size, channels, config.kernel_size, padding=padding, groups=config.hidden_size
        )
        self.pw_conv = nn.Conv1d(channels, config.depthwise_separable_out_channel, 1)

    def forward(self, hidden_states):
        return self.pw_conv(self.dw_conv(hidden_states))


class Phi4MultimodalAudioGluPointWiseConv(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.output_dim = config.ext_pw_out_channel
        self.b1 = nn.Parameter(torch.zeros(1, self.output_dim, 1))
        self.b2 = nn.Parameter(torch.zeros(1, self.output_dim, 1))
        self.ext_pw_conv_1d = nn.Conv1d(config.hidden_size, 2 * self.output_dim, 1)
        self.glu_act = ACT2FN[config.conv_glu_type]

    def forward(self, hidden_states):
        value, gate = self.ext_pw_conv_1d(hidden_states.transpose(1, 2)).chunk(2, dim=1)
        return ((value + self.b1) * self.glu_act(gate + self.b2)).transpose(1, 2)


class Phi4MultimodalAudioConvModule(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.kernel_size = config.kernel_size
        self.layer_norm = nn.LayerNorm(config.hidden_size)
        self.glu = Phi4MultimodalAudioGluPointWiseConv(config)
        self.dw_sep_conv_1d = Phi4MultimodalAudioDepthWiseSeparableConv1d(config, config.kernel_size - 1)
        self.act = ACT2FN[config.conv_activation]
        self.ext_pw_conv_1d = nn.Conv1d(config.hidden_size, config.ext_pw_out_channel, 1)
        self.dropout = nn.Dropout(config.dropout_rate)

    def forward(self, hidden_states):
        x = self.glu(self.layer_norm(hidden_states)).transpose(1, 2)
        x = self.dw_sep_conv_1d(x)[..., : hidden_states.shape[1]]
        return self.dropout(self.ext_pw_conv_1d(self.act(x)).transpose(1, 2))


class Phi4MultimodalAudioConformerEncoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.feed_forward_in = Phi4MultimodalAudioMLP(config)
        self.self_attn = Phi4MultimodalAudioAttention(config)
        self.conv = Phi4MultimodalAudioConvModule(config)
        self.feed_forward_out = Phi4MultimodalAudioMLP(config)
        self.layer_norm_att = nn.LayerNorm(config.hidden_size)
        self.layer_norm = nn.LayerNorm(config.hidden_size)

    def forward(self, hidden_states, attention_mask):
        x = hidden_states + 0.5 * self.feed_forward_in(hidden_states)
        x = x + self.self_attn(self.layer_norm_att(x), attention_mask)
        x = x + self.conv(x)
        return self.layer_norm(x + 0.5 * self.feed_forward_out(x))


class Phi4MultimodalAudioNemoConvSubsampling(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.subsampling_factor = config.time_reduction
        self.sampling_num = int(math.log2(self.subsampling_factor))
        self.act_fn = ACT2FN[config.nemo_activation]
        ch = config.nemo_conv_channels
        layers = [nn.Conv2d(1, ch, 3, 2, 1), self.act_fn]
        for _ in range(1, self.sampling_num):
            layers.extend((nn.Conv2d(ch, ch, 3, 2, 1, groups=ch), nn.Conv2d(ch, ch, 1), self.act_fn))
        self.conv = nn.Sequential(*layers)
        self.out = nn.Linear(ch * config.nemo_final_size, config.hidden_size)

    def forward(self, hidden_states, mask):
        x = self.conv(hidden_states.unsqueeze(1))
        x = self.out(x.transpose(1, 2).flatten(2))
        if mask is not None:
            lengths = (mask.long().sum(-1) + self.subsampling_factor - 1) // self.subsampling_factor
            mask = (torch.arange(x.size(1), device=x.device)[None, :] < lengths[:, None]).unsqueeze(1)
        return x, mask


class Phi4MultimodalAudioRelativeAttentionBias(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.max_distance = config.bias_max_distance
        self.symmetric = config.bias_symmetric
        self.num_buckets = self.max_distance if self.symmetric else 2 * self.max_distance
        self.bias_values = nn.Embedding(self.num_buckets, config.num_attention_heads)

    def forward(self, x):
        positions = torch.arange(x.shape[1], device=x.device)
        relative = positions[None, :] - positions[:, None]
        bucket = relative.abs() if self.symmetric else relative + self.max_distance
        return self.bias_values(bucket.clamp(0, self.num_buckets - 1)).permute(2, 0, 1)[None]


class Phi4MultimodalAudioMeanVarianceNormLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.register_buffer("global_mean", torch.zeros(config.input_size))
        self.register_buffer("global_invstd", torch.ones(config.input_size))

    def forward(self, x):
        return (x - self.global_mean) * self.global_invstd


class Phi4MultimodalAudioPreTrainedModel(NativePreTrainedModel):
    config_class = Phi4MultimodalAudioConfig
    _supports_sdpa = True
    _supports_flash_attn = True
    _supports_flex_attn = True
    _no_split_modules = ["Phi4MultimodalAudioConformerEncoderLayer"]
    supports_gradient_checkpointing = True


class Phi4MultimodalAudioModel(Phi4MultimodalAudioPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.encoder_embedding = Phi4MultimodalAudioMeanVarianceNormLayer(config)
        self.embed = Phi4MultimodalAudioNemoConvSubsampling(config)
        self.relative_attention_bias_layer = Phi4MultimodalAudioRelativeAttentionBias(config)
        self.encoders = nn.ModuleList(
            Phi4MultimodalAudioConformerEncoderLayer(config) for _ in range(config.layers_hidden)
        )
        self.gradient_checkpointing = False
        self.post_init()

    def _streaming_mask(self, seq_len, batch_size, chunk_size, left_chunk):
        starts = torch.arange(0, seq_len, chunk_size if chunk_size > 0 else max(seq_len, 1))
        mask = adaptive_enc_mask(seq_len, starts, left_window=left_chunk)
        return mask.unsqueeze(0).expand(batch_size, -1, -1)

    def calculate_hs_mask(self, hidden_states, device, mask):
        batch, length = hidden_states.shape[:2]
        allowed = self._streaming_mask(length, batch, self.config.chunk_size, self.config.left_chunk).to(device)
        if mask is not None:
            lengths = mask.long().sum(-1)
            allowed = allowed & (torch.arange(length, device=device)[None, None, :] < lengths[:, None, None])
        return allowed

    def forward_embeddings(self, hidden_states, masks):
        x, valid = self.embed(self.encoder_embedding(hidden_states), masks)
        allowed = self.calculate_hs_mask(x, x.device, valid.squeeze(1) if valid is not None else None)
        return x, allowed, valid

    def forward(self, hidden_states, mask, **kwargs):
        x, allowed, valid = self.forward_embeddings(hidden_states, mask)
        batch, length, width = x.shape
        block_size = 500
        if length > block_size:
            pad = (-length) % block_size
            x = unfold_tensor(F.pad(x, (0, 0, 0, pad)), block_size)
            if valid is not None:
                valid = F.pad(valid, (0, pad)).reshape(-1, block_size)
            allowed = self.calculate_hs_mask(x, x.device, valid)
        bias = self.relative_attention_bias_layer(x) + allowed.unsqueeze(1)
        for layer in self.encoders:
            x = layer(x, bias)
        if length > block_size:
            x = x.reshape(batch, -1, width)[:, :length]
        return x


class Phi4MultimodalAudioEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.layer_idx = config.audio_config.feature_layer
        self.drop = nn.Dropout(config.embd_pdrop)
        self.encoder = Phi4MultimodalAudioModel(config.audio_config)
        width = config.audio_config.hidden_size * config.audio_config.downsample_rate
        self.up_proj_for_speech = nn.Linear(width, config.hidden_size)
        self.down_proj_for_speech = nn.Linear(config.hidden_size, config.hidden_size)
        self.up_proj_for_vision_speech = nn.Linear(width, config.hidden_size)
        self.down_proj_for_vision_speech = nn.Linear(config.hidden_size, config.hidden_size)

    def forward(
        self,
        input_ids,
        inputs_embeds,
        audio_input_features,
        audio_embed_sizes=None,
        audio_attention_mask=None,
        audio_projection_mode="speech",
    ):
        content = self.encoder(audio_input_features.to(self.encoder.embed.conv[0].weight), audio_attention_mask)
        if audio_projection_mode == "speech":
            up, down = self.up_proj_for_speech, self.down_proj_for_speech
        else:
            up, down = self.up_proj_for_vision_speech, self.down_proj_for_vision_speech
        projected = down(F.gelu(up(content)))
        clips = [clip[:size] for clip, size in zip(projected, audio_embed_sizes)]
        slots = input_ids.eq(self.config.audio_config.audio_token_id).unsqueeze(-1)
        return self.drop(inputs_embeds.masked_scatter(slots, torch.cat(clips).to(inputs_embeds)))
