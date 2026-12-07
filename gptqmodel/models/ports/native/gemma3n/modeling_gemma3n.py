# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Gemma 3n multimodal models."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from gptqmodel_torch.activations import ACT2FN
from transformers.cache_utils import DynamicCache, KVSharingDict
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    BaseModelOutputWithPooling,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
)
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, slice_logits_to_keep
from transformers.utils import can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from ..auto import AutoModel, NativePreTrainedModel
from ..gemma3.modeling_gemma3 import (
    Gemma3ForCausalLM,
    Gemma3RotaryEmbedding,
    Gemma3TextScaledWordEmbedding,
    eager_attention_forward,
    rotate_half,
)
from .configuration_gemma3n import Gemma3nAudioConfig, Gemma3nConfig, Gemma3nTextConfig


class Gemma3nRMSNorm(nn.Module):
    def __init__(self, size, eps=1e-6, with_scale=True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(size)) if with_scale else None

    def forward(self, hidden_states):
        values = hidden_states.float()
        values = values * (values.square().mean(-1, keepdim=True) + self.eps).pow(-0.5)
        if self.weight is not None:
            values = values * self.weight.float()
        return values.to(hidden_states.dtype)


@dataclass
class Gemma3nAudioEncoderModelOutput(BaseModelOutputWithPooling):
    audio_mel_mask: torch.Tensor | None = None


class Gemma3nAudioCumulativeGroupNorm(nn.Module):
    def __init__(self, channels, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.eps = eps

    def forward(self, features):
        values = features.permute(0, 2, 3, 1).contiguous()
        count = torch.ones_like(values).sum((2, 3), keepdim=True).cumsum(1).clamp_min(1)
        mean = values.sum((2, 3), keepdim=True).cumsum(1) / count
        centered = values - mean
        variance = centered.square().sum((2, 3), keepdim=True).cumsum(1) / count
        scaled = centered * (variance + self.eps).rsqrt() * self.weight
        return scaled.permute(0, 3, 1, 2).contiguous()


class Gemma3nAudioSSCPConvBlock(nn.Module):
    def __init__(self, config, index, inputs):
        super().__init__()
        channels = config.sscp_conv_channel_size[index]
        self.conv = nn.Conv2d(
            inputs,
            channels,
            config.sscp_conv_kernel_size[index],
            stride=config.sscp_conv_stride_size[index],
            bias=False,
        )
        self.norm = Gemma3nAudioCumulativeGroupNorm(channels, config.sscp_conv_group_norm_eps)
        self.activation = nn.ReLU()

    def forward(self, features):
        time, frequency = self.conv.kernel_size
        padded = F.pad(features, ((frequency - 1) // 2, frequency // 2, 0, time - 1))
        return self.activation(self.norm(self.conv(padded)))


class Gemma3nAudioSubSampleConvProjection(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.conv_0 = Gemma3nAudioSSCPConvBlock(config, 0, 1)
        self.conv_1 = Gemma3nAudioSSCPConvBlock(config, 1, config.sscp_conv_channel_size[0])
        bins = config.input_feat_size
        for _, stride in config.sscp_conv_stride_size:
            bins = math.ceil(bins / stride)
        self.input_proj_linear = nn.Linear(bins * config.sscp_conv_channel_size[1], config.hidden_size, bias=False)

    def forward(self, mel):
        features = self.conv_1(self.conv_0(mel.unsqueeze(1)))
        return self.input_proj_linear(features.permute(0, 2, 3, 1).contiguous().flatten(2))


class _ClippedAudioModule(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.clip_value = config.gradient_clipping
        self.register_buffer("gradient_clipping", torch.tensor(self.clip_value), persistent=False)

    def clip(self, x):
        return x.clamp(-self.gradient_clipping, self.gradient_clipping)


class Gemma3nAudioConformerFeedForward(_ClippedAudioModule):
    def __init__(self, config):
        super().__init__(config)
        size = config.hidden_size
        self.pre_layer_norm = Gemma3nRMSNorm(size, config.rms_norm_eps)
        self.ffw_layer_1 = nn.Linear(size, 4 * size, bias=False)
        self.ffw_layer_2 = nn.Linear(4 * size, size, bias=False)
        self.post_layer_norm = Gemma3nRMSNorm(size, config.rms_norm_eps)
        self.residual_weight = config.conf_residual_weight

    def forward(self, x):
        branch = self.pre_layer_norm(self.clip(x))
        branch = self.ffw_layer_2(F.silu(self.ffw_layer_1(branch)))
        return x + self.post_layer_norm(self.clip(branch)) * self.residual_weight


class Gemma3nAudioRelativePositionEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.size = config.hidden_size
        self.pos_proj = nn.Linear(self.size, self.size, bias=False)
        self.register_buffer("inv_timescales", self.timescales(), persistent=False)

    def timescales(self, device=None):
        half = self.size // 2
        exponents = torch.arange(half, device=device) * (-math.log(10000.0) / max(1, half - 1))
        return exponents.exp().view(1, 1, half)

    def forward(self, positions):
        angles = positions.view(1, -1, 1) * self.inv_timescales
        return self.pos_proj(torch.cat((angles.sin(), angles.cos()), dim=-1))


class Gemma3nAudioAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.conf_num_attention_heads
        self.head_dim = config.hidden_size // self.heads
        self.chunk = config.conf_attention_chunk_size
        self.left = config.conf_attention_context_left - 1
        self.right = config.conf_attention_context_right
        self.cap = config.conf_attention_logit_cap
        self.per_dim_scale = nn.Parameter(torch.zeros(self.head_dim))
        self.relative_position_embedding = Gemma3nAudioRelativePositionEmbedding(config)
        for name in ("q_proj", "k_proj", "v_proj"):
            setattr(self, name, nn.Linear(config.hidden_size, config.hidden_size, bias=False))
        self.register_buffer("q_scale", torch.tensor(self.query_scale()), persistent=False)
        self.register_buffer("local_causal_valid_mask", self.window_mask(), persistent=False)
        self.register_buffer("softcap", torch.tensor(self.cap), persistent=False)

    def query_scale(self):
        return self.head_dim**-0.5 / math.log(2)

    def window_mask(self, device=None):
        offset = torch.arange(self.chunk + self.left + self.right, device=device)[None, :]
        relative = offset - torch.arange(self.chunk, device=device)[:, None]
        return (relative >= 0) & (relative <= self.left + self.right)

    def windows(self, tensor):
        batch, _, *channels = tensor.shape
        past = tensor.new_zeros((batch, self.left, *channels))
        future = tensor.new_zeros((batch, self.right + self.chunk - 1, *channels))
        padded = torch.cat((past, tensor, future), dim=1)
        return padded.unfold(1, self.chunk + self.left + self.right, self.chunk).movedim(-1, 2).contiguous()

    def forward(self, x, mask):
        batch, time, _ = x.shape
        q = self.q_proj(x).unflatten(-1, (self.heads, self.head_dim))
        q = q * self.q_scale * F.softplus(self.per_dim_scale)
        q = F.pad(q, (0, 0, 0, 0, 0, -time % self.chunk))
        q = q.unflatten(1, (-1, self.chunk)).permute(0, 3, 1, 2, 4)
        k = self.windows(self.k_proj(x).unflatten(-1, (self.heads, self.head_dim)))
        v = self.windows(self.v_proj(x).unflatten(-1, (self.heads, self.head_dim)))
        content = q @ k.permute(0, 3, 1, 4, 2)
        offsets = torch.arange(self.left, -self.right - 1, -1, device=x.device)
        relative = self.relative_position_embedding(offsets).reshape(-1, self.heads, self.head_dim)
        positional = (q.flatten(2, 3) @ relative.permute(1, 2, 0)).unflatten(2, q.shape[2:4])
        shifted = F.pad(positional, (0, self.chunk)).flatten(-2)[..., : self.chunk * k.shape[2]]
        logits = (content + shifted.reshape_as(content)) / self.softcap
        logits = logits.tanh() * self.softcap
        valid = self.windows(~mask)[:, None, :, None, :] & self.local_causal_valid_mask
        probs = logits.masked_fill(~valid, torch.finfo(logits.dtype).min).softmax(-1)
        context = probs.transpose(1, 2) @ v.permute(0, 1, 3, 2, 4)
        return context.transpose(2, 3).reshape(batch, -1, self.heads * self.head_dim)[:, :time]


class Gemma3nAudioConformerAttention(_ClippedAudioModule):
    def __init__(self, config):
        super().__init__(config)
        size = config.hidden_size
        self.pre_attn_norm = Gemma3nRMSNorm(size, config.rms_norm_eps)
        self.attn = Gemma3nAudioAttention(config)
        self.post = nn.Linear(size, size, bias=False)
        self.post_norm = Gemma3nRMSNorm(size, config.rms_norm_eps)

    def forward(self, x, mask):
        context = self.attn(self.pre_attn_norm(self.clip(x)), mask)
        return x + self.post_norm(self.clip(self.post(context)))


class Gemma3nAudioConformerLightConv1d(_ClippedAudioModule):
    def __init__(self, config):
        super().__init__(config)
        size = config.hidden_size
        self.pre_layer_norm = Gemma3nRMSNorm(size, config.rms_norm_eps)
        self.linear_start = nn.Linear(size, size * 2, bias=False)
        self.depthwise_conv1d = nn.Conv1d(size, size, config.conf_conv_kernel_size, groups=size, bias=False)
        self.conv_norm = Gemma3nRMSNorm(size, config.rms_norm_eps)
        self.linear_end = nn.Linear(size, size, bias=False)

    def forward(self, x):
        branch = F.glu(self.linear_start(self.pre_layer_norm(x)), dim=-1).transpose(1, 2)
        branch = self.depthwise_conv1d(F.pad(branch, (self.depthwise_conv1d.kernel_size[0] - 1, 0))).transpose(1, 2)
        return x + self.linear_end(F.silu(self.conv_norm(self.clip(branch))))


class Gemma3nAudioConformerBlock(_ClippedAudioModule):
    def __init__(self, config):
        super().__init__(config)
        self.ffw_layer_start = Gemma3nAudioConformerFeedForward(config)
        self.attention = Gemma3nAudioConformerAttention(config)
        self.lconv1d = Gemma3nAudioConformerLightConv1d(config)
        self.ffw_layer_end = Gemma3nAudioConformerFeedForward(config)
        self.norm = Gemma3nRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, x, mask):
        x = self.attention(self.ffw_layer_start(x), mask)
        x = self.lconv1d(x * (~mask).unsqueeze(-1).to(x.dtype))
        return self.norm(self.clip(self.ffw_layer_end(x)))


class Gemma3nPreTrainedModel(NativePreTrainedModel):
    config_class = Gemma3nConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _supports_sdpa = _supports_flash_attn = _supports_flex_attn = True
    _supports_attention_backend = _can_compile_fullgraph = True
    _no_split_modules = ["Gemma3nTextDecoderLayer"]
    input_modalities = ("image", "text", "audio")

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Gemma3nTextModel):
            module.per_layer_projection_scale.fill_(module.hidden_size**-0.5)
            module.per_layer_input_scale.fill_(2**-0.5)
        elif isinstance(module, Gemma3nTextMLP):
            module.std_multiplier.copy_(module.quantile(module.std_multiplier.device))
        elif isinstance(module, Gemma3nTextAltUp):
            module.correct_output_scale.zero_()
            module.router_input_scale.fill_(1 / module.config.hidden_size)
        elif isinstance(module, Gemma3TextScaledWordEmbedding):
            module.embed_scale.fill_(module.scalar_embed_scale)
        elif isinstance(module, Gemma3RotaryEmbedding):
            for kind in module.layer_types:
                target = getattr(module, kind + "_inv_freq")
                initialize = ROPE_INIT_FUNCTIONS.get(module.rope_type[kind], module.compute_default_rope_parameters)
                values, _ = initialize(module.config, device=target.device, layer_type=kind)
                target.copy_(values)
                getattr(module, kind + "_original_inv_freq").copy_(values)
        elif isinstance(module, _ClippedAudioModule):
            module.gradient_clipping.fill_(module.clip_value)
        elif isinstance(module, Gemma3nAudioAttention):
            module.per_dim_scale.zero_()
            module.q_scale.fill_(module.query_scale())
            module.softcap.fill_(module.cap)
            module.local_causal_valid_mask.copy_(module.window_mask(module.q_scale.device))
        elif isinstance(module, Gemma3nAudioRelativePositionEmbedding):
            module.inv_timescales.copy_(module.timescales(module.inv_timescales.device))


class Gemma3nTextAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.is_sliding = self.layer_type == "sliding_attention"
        self.sliding_window = config.sliding_window if self.is_sliding else None
        self.head_dim = config.head_dim
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = 1.0
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        first_shared = config.num_hidden_layers - config.num_kv_shared_layers
        self.is_kv_shared_layer = layer_idx >= first_shared
        self.store_full_length_kv = (
            not self.is_kv_shared_layer and self.layer_type not in config.layer_types[layer_idx + 1 : first_shared]
        )
        width = config.num_attention_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, width, bias=config.attention_bias)
        self.q_norm = Gemma3nRMSNorm(self.head_dim, config.rms_norm_eps)
        if not self.is_kv_shared_layer:
            kv_width = config.num_key_value_heads * self.head_dim
            self.k_proj = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
            self.v_proj = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
            self.k_norm = Gemma3nRMSNorm(self.head_dim, config.rms_norm_eps)
            self.v_norm = Gemma3nRMSNorm(self.head_dim, config.rms_norm_eps, with_scale=False)
        self.o_proj = nn.Linear(width, config.hidden_size, bias=config.attention_bias)

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    def forward(
        self, hidden_states, position_embeddings, attention_mask=None, cache=None, shared_kv_states=None, **kwargs
    ):
        def heads(x):
            return x.unflatten(-1, (-1, self.head_dim))

        cos, sin = (p.unsqueeze(2) for p in position_embeddings)

        def rotate(x):
            return (x * cos + rotate_half(x) * sin).transpose(1, 2)

        query = rotate(self.q_norm(heads(self.q_proj(hidden_states))))
        if self.is_kv_shared_layer:
            key, value = shared_kv_states[self.layer_type]
            key, value = key.to(query.device), value.to(query.device)
        else:
            key = rotate(self.k_norm(heads(self.k_proj(hidden_states))))
            value = self.v_norm(heads(self.v_proj(hidden_states))).transpose(1, 2)
            if cache is not None:
                key, value = cache.update(key, value, self.layer_idx)
            if self.store_full_length_kv and shared_kv_states is not None:
                shared_kv_states[self.layer_type] = key, value
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        context, weights = attention(
            self,
            query,
            key,
            value,
            attention_mask,
            scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0,
            sliding_window=self.sliding_window,
            **kwargs,
        )
        return self.o_proj(context.flatten(2)), weights


class Gemma3nTextMLP(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size[layer_idx]
        self.activation_sparsity = config.activation_sparsity_pattern[layer_idx]
        self.register_buffer("std_multiplier", self.quantile(), persistent=False)
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_activation]

    def quantile(self, device=None):
        return torch.special.ndtri(torch.tensor(self.activation_sparsity, device=device, dtype=torch.float32))

    def forward(self, hidden_states):
        gate = self.gate_proj(hidden_states)
        if self.activation_sparsity > 0:
            threshold = gate.mean(-1, keepdim=True) + gate.std(-1, correction=0, keepdim=True) * self.std_multiplier
            gate = (gate - threshold).relu()
        return self.down_proj(self.act_fn(gate) * self.up_proj(hidden_states))


class Gemma3nTextAltUp(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        count = config.altup_num_inputs
        self.correct_output_scale = nn.Parameter(torch.zeros(config.hidden_size))
        self.correction_coefs = nn.Linear(count, count, bias=False)
        self.prediction_coefs = nn.Linear(count, count * count, bias=False)
        self.modality_router = nn.Linear(config.hidden_size, count, bias=False)
        self.router_norm = Gemma3nRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.register_buffer("router_input_scale", torch.tensor(1 / config.hidden_size), persistent=False)

    def compute_router_modalities(self, x):
        return self.modality_router(self.router_norm(x) * self.router_input_scale).tanh()

    def predict(self, hidden_states):
        count = self.config.altup_num_inputs
        router = self.compute_router_modalities(hidden_states[self.config.altup_active_idx])
        if self.training and self.config.altup_coef_clip is not None:
            with torch.no_grad():
                self.prediction_coefs.weight.clamp_(-self.config.altup_coef_clip, self.config.altup_coef_clip)
        mixing = self.prediction_coefs(router).unflatten(-1, (count, count)).transpose(-1, -2)
        return (hidden_states.movedim(0, -1) @ mixing).movedim(-1, 0) + hidden_states

    def correct(self, predictions, activated):
        router = self.compute_router_modalities(activated)
        weights = self.correction_coefs.weight
        if self.training and self.config.altup_coef_clip is not None:
            weights = weights.clamp(-self.config.altup_coef_clip, self.config.altup_coef_clip)
        mixing = (F.linear(router, weights) + 1).movedim(-1, 0).unsqueeze(-1)
        return (activated - predictions[self.config.altup_active_idx]) * mixing + predictions

    def scale_corrected_output(self, corrected):
        return corrected * self.correct_output_scale

    def forward(self, corrected):
        return self.scale_corrected_output(corrected)


class Gemma3nTextLaurelBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.linear_left = nn.Linear(config.hidden_size, config.laurel_rank, bias=False)
        self.linear_right = nn.Linear(config.laurel_rank, config.hidden_size, bias=False)
        self.post_laurel_norm = Gemma3nRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, hidden_states):
        return hidden_states + self.post_laurel_norm(self.linear_right(self.linear_left(hidden_states)))


class Gemma3nTextDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.self_attn = Gemma3nTextAttention(config, layer_idx)
        self.mlp = Gemma3nTextMLP(config, layer_idx)
        size = config.hidden_size
        for name in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            setattr(self, name, Gemma3nRMSNorm(size, config.rms_norm_eps))
        self.act_fn = ACT2FN[config.hidden_activation]
        self.altup = Gemma3nTextAltUp(config)
        self.laurel = Gemma3nTextLaurelBlock(config)
        self.per_layer_input_gate = nn.Linear(size, config.hidden_size_per_layer_input, bias=False)
        self.per_layer_projection = nn.Linear(config.hidden_size_per_layer_input, size, bias=False)
        self.post_per_layer_input_norm = Gemma3nRMSNorm(size, config.rms_norm_eps)

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    def forward(
        self,
        hidden_states,
        position_embeddings=None,
        per_layer_input=None,
        shared_kv_states=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        **kwargs,
    ):
        predicted = self.altup.predict(hidden_states)
        active = predicted[self.config.altup_active_idx]
        normalized = self.input_layernorm(active)
        side = self.laurel(normalized)
        attention, _ = self.self_attn(
            normalized,
            position_embeddings,
            attention_mask=attention_mask,
            shared_kv_states=shared_kv_states,
            cache=cache,
            position_ids=position_ids,
            **kwargs,
        )
        active = (active + self.post_attention_layernorm(attention) + side) / math.sqrt(2)
        active = active + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(active)))
        corrected = self.altup.correct(predicted, active)
        branch = corrected[self.config.altup_active_idx]
        if self.config.altup_correct_scale:
            branch = self.altup.scale_corrected_output(branch)
        branch = self.act_fn(self.per_layer_input_gate(branch)) * per_layer_input
        addition = self.post_per_layer_input_norm(self.per_layer_projection(branch))
        return torch.cat((corrected[:1], corrected[1:] + addition), dim=0)


class Gemma3nAudioEncoder(Gemma3nPreTrainedModel):
    config_class = Gemma3nAudioConfig
    _can_record_outputs = {"hidden_states": Gemma3nTextDecoderLayer, "attentions": Gemma3nTextAttention}
    main_input_name = "audio_mel"
    input_modalities = "audio"

    def __init__(self, config):
        super().__init__(config)
        self.subsample_conv_projection = Gemma3nAudioSubSampleConvProjection(config)
        self.conformer = nn.ModuleList(
            Gemma3nAudioConformerBlock(config) for _ in range(config.conf_num_hidden_layers)
        )
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, audio_mel, audio_mel_mask, **kwargs):
        x = self.subsample_conv_projection(audio_mel)
        stride = math.prod(s[0] for s in self.config.sscp_conv_stride_size)
        indices = (torch.arange(x.shape[1], device=x.device) * stride).clamp_max(audio_mel_mask.shape[1] - 1)
        mask = audio_mel_mask.index_select(1, indices)
        for layer in self.conformer:
            x = layer(x, mask)
        step = self.config.conf_reduction_factor
        mask = mask[:, ::step]
        return Gemma3nAudioEncoderModelOutput(
            last_hidden_state=x[:, ::step].masked_fill(mask.unsqueeze(-1), 0), audio_mel_mask=mask
        )


class Gemma3nTextModel(Gemma3nPreTrainedModel):
    input_modalities = ("text",)
    config_class = Gemma3nTextConfig
    _can_record_outputs = {"hidden_states": Gemma3nTextDecoderLayer, "attentions": Gemma3nTextAttention}

    def __init__(self, config):
        super().__init__(config)
        size = self.hidden_size = config.hidden_size
        small = self.hidden_size_per_layer_input = config.hidden_size_per_layer_input
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = Gemma3TextScaledWordEmbedding(config.vocab_size, size, self.padding_idx, math.sqrt(size))
        self.layers = nn.ModuleList(Gemma3nTextDecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.norm = Gemma3nRMSNorm(size, config.rms_norm_eps)
        self.rotary_emb = Gemma3RotaryEmbedding(config)
        width = config.num_hidden_layers * small
        self.embed_tokens_per_layer = Gemma3TextScaledWordEmbedding(
            config.vocab_size_per_layer_input, width, self.padding_idx, math.sqrt(small)
        )
        self.per_layer_model_projection = nn.Linear(size, width, bias=False)
        self.per_layer_projection_norm = Gemma3nRMSNorm(small, config.rms_norm_eps)
        self.altup_projections = nn.ModuleList(
            nn.Linear(size, size, bias=False) for _ in range(config.altup_num_inputs - 1)
        )
        self.altup_unembed_projections = nn.ModuleList(
            nn.Linear(size, size, bias=False) for _ in self.altup_projections
        )
        self.register_buffer("per_layer_projection_scale", torch.tensor(size**-0.5), persistent=False)
        self.register_buffer("per_layer_input_scale", torch.tensor(2**-0.5), persistent=False)
        self.gradient_checkpointing = False
        self.post_init()

    def get_per_layer_inputs(self, input_ids):
        valid = (input_ids >= 0) & (input_ids < self.config.vocab_size_per_layer_input)
        tokens = torch.where(valid, input_ids, 0)
        return self.embed_tokens_per_layer(tokens).unflatten(-1, (-1, self.hidden_size_per_layer_input))

    def project_per_layer_inputs(self, inputs_embeds, per_layer_inputs=None):
        projected = self.per_layer_model_projection(inputs_embeds) * self.per_layer_projection_scale
        projected = self.per_layer_projection_norm(projected.unflatten(-1, (-1, self.hidden_size_per_layer_input)))
        return projected if per_layer_inputs is None else (projected + per_layer_inputs) * self.per_layer_input_scale

    @staticmethod
    def _match_magnitude(projection, reference):
        magnitude = reference.square().mean(-1, keepdim=True).pow(0.5)
        return projection * magnitude / projection.square().mean(-1, keepdim=True).clamp_min(1e-5).sqrt()

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    @merge_with_config_defaults
    @capture_outputs(tie_last_hidden_states=False)
    def forward(
        self,
        input_ids=None,
        per_layer_inputs=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
            if per_layer_inputs is None:
                per_layer_inputs = self.get_per_layer_inputs(input_ids)
        per_layer_inputs = self.project_per_layer_inputs(inputs_embeds, per_layer_inputs)
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(inputs_embeds.size(1), device=inputs_embeds.device) + offset).unsqueeze(0)
        masks = attention_mask
        if not isinstance(masks, dict):
            builders = {"full_attention": create_causal_mask, "sliding_attention": create_sliding_window_causal_mask}
            masks = {
                kind: builders[kind](self.config, inputs_embeds, attention_mask, cache, position_ids)
                for kind in set(self.config.layer_types)
            }
        states = torch.stack(
            [inputs_embeds]
            + [self._match_magnitude(layer(inputs_embeds), inputs_embeds) for layer in self.altup_projections]
        )
        positions = {kind: self.rotary_emb(inputs_embeds, position_ids, kind) for kind in masks}
        shared = KVSharingDict()
        for i, layer in enumerate(self.layers):
            kind = self.config.layer_types[i]
            states = layer(
                states,
                positions[kind],
                per_layer_inputs[:, :, i],
                shared_kv_states=shared,
                attention_mask=masks[kind],
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )
        decoded = [states[0]] + [
            self._match_magnitude(layer(states[i + 1]), states[0])
            for i, layer in enumerate(self.altup_unembed_projections)
        ]
        return BaseModelOutputWithPast(last_hidden_state=self.norm(torch.stack(decoded).mean(0)), cache=cache)


class Gemma3nForCausalLM(Gemma3nPreTrainedModel, GenerationMixin):
    config_class = Gemma3nTextConfig
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = Gemma3nTextModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    forward = Gemma3ForCausalLM.forward


class Gemma3nModelOutputWithPast(MultimodalBaseModelOutputWithPast):
    @property
    def image_hidden_states(self):
        return None if self.image_outputs is None else self.image_outputs.pooler_output

    @property
    def audio_hidden_states(self):
        return None if self.audio_outputs is None else self.audio_outputs.pooler_output


class Gemma3nCausalLMOutputWithPast(MultimodalCausalLMOutputWithPast):
    image_hidden_states = Gemma3nModelOutputWithPast.image_hidden_states
    audio_hidden_states = Gemma3nModelOutputWithPast.audio_hidden_states


class Gemma3nMultimodalEmbedder(nn.Module):
    def __init__(self, multimodal_config, text_config):
        super().__init__()
        self.vocab_offset = multimodal_config.vocab_offset
        self.vocab_size = multimodal_config.vocab_size
        size = multimodal_config.hidden_size
        eps = multimodal_config.rms_norm_eps
        self.embedding = nn.Embedding(self.vocab_size, size)
        self.hard_embedding_norm = Gemma3nRMSNorm(size, eps)
        self.soft_embedding_norm = Gemma3nRMSNorm(size, eps)
        self.embedding_projection = nn.Linear(size, text_config.hidden_size, bias=False)
        self.embedding_post_projection_norm = Gemma3nRMSNorm(text_config.hidden_size, text_config.rms_norm_eps, False)

    def forward(self, input_ids=None, inputs_embeds=None):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one input to the modality embedder")
        if input_ids is not None:
            normalized = self.hard_embedding_norm(self.embedding(input_ids - self.vocab_offset))
        else:
            normalized = self.soft_embedding_norm(inputs_embeds)
        return self.embedding_post_projection_norm(self.embedding_projection(normalized))


class Gemma3nModel(Gemma3nPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.vision_tower = AutoModel.from_config(config.vision_config)
        self.language_model = Gemma3nTextModel(config.text_config)
        self.audio_tower = Gemma3nAudioEncoder(config.audio_config)
        self.embed_vision = Gemma3nMultimodalEmbedder(config.vision_config, config.text_config)
        self.embed_audio = Gemma3nMultimodalEmbedder(config.audio_config, config.text_config)
        self.vocab_size = config.text_config.vocab_size
        self.vocab_size_per_layer_input = config.text_config.vocab_size_per_layer_input
        self.post_init()

    def get_per_layer_input_embeddings(self):
        return self.language_model.embed_tokens_per_layer

    def set_per_layer_input_embeddings(self, value):
        self.language_model.embed_tokens_per_layer = value

    @can_return_tuple
    def get_image_features(self, pixel_values, **kwargs):
        output = self.vision_tower(pixel_values=pixel_values, do_pooling=False, return_dict=True, **kwargs)
        size = self.config.vision_config.hidden_size
        features = output.last_hidden_state.reshape(
            pixel_values.shape[0], size, self.config.vision_soft_tokens_per_image
        )
        features = features.transpose(1, 2)
        features.mul_(math.sqrt(size))
        output.pooler_output = self.embed_vision(inputs_embeds=features)
        return output

    @can_return_tuple
    def get_audio_features(self, input_features, input_features_mask, **kwargs):
        output = self.audio_tower(input_features, input_features_mask, return_dict=True, **kwargs)
        output.pooler_output = self.embed_audio(inputs_embeds=output.last_hidden_state)
        return output

    def get_placeholder_mask(self, input_ids=None, inputs_embeds=None, image_features=None, audio_features=None):
        masks = []
        for token, features in (
            (self.config.image_token_id, image_features),
            (self.config.audio_token_id, audio_features),
        ):
            if input_ids is None:
                token_id = torch.tensor(token, device=inputs_embeds.device)
                mask = (inputs_embeds == self.get_input_embeddings()(token_id)).all(-1)
            else:
                mask = input_ids == token
            if features is not None and mask.sum() * features.shape[-1] != features.numel():
                raise ValueError("The number of placeholder tokens must match the modality features")
            masks.append(mask.unsqueeze(-1))
        return tuple(masks)

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        input_features=None,
        attention_mask=None,
        input_features_mask=None,
        position_ids=None,
        cache=None,
        token_type_ids=None,
        inputs_embeds=None,
        per_layer_inputs=None,
        use_cache=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
            if per_layer_inputs is None:
                per_layer_inputs = self.language_model.get_per_layer_inputs(input_ids)
            for embedder in (self.embed_vision, self.embed_audio):
                end = embedder.vocab_offset + embedder.vocab_size
                mask = (input_ids >= embedder.vocab_offset) & (input_ids < end)
                features = embedder(input_ids=torch.where(mask, input_ids, end - 1))
                inputs_embeds = torch.where(mask.unsqueeze(-1), features, inputs_embeds)
        encoded = mm_encoder_outputs or {}
        image = encoded.get("image")
        if image is None and pixel_values is not None:
            image = self.get_image_features(pixel_values)
        if image is not None:
            features = image.pooler_output.to(inputs_embeds)
            mask, _ = self.get_placeholder_mask(input_ids, inputs_embeds, image_features=features)
            inputs_embeds = inputs_embeds.masked_scatter(mask, features)
        audio = None
        if input_features is not None and input_features_mask is not None:
            audio = self.get_audio_features(input_features, ~input_features_mask)
        if audio is not None:
            features = audio.pooler_output.to(inputs_embeds)
            pad_id = torch.tensor(
                [[self.embed_audio.vocab_offset + self.embed_audio.vocab_size - 1]], device=inputs_embeds.device
            )
            padding = self.embed_audio(input_ids=pad_id)
            features = torch.where(audio.audio_mel_mask.unsqueeze(-1), padding, features)
            missing = self.config.audio_soft_tokens_per_image - features.shape[1]
            if missing > 0:
                features = torch.cat((features, padding.expand(features.shape[0], missing, -1)), dim=1)
            _, mask = self.get_placeholder_mask(input_ids, inputs_embeds, audio_features=features)
            inputs_embeds = inputs_embeds.masked_scatter(mask, features)
        text = self.language_model(
            inputs_embeds=inputs_embeds,
            per_layer_inputs=per_layer_inputs,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            return_dict=True,
            **kwargs,
        )
        return Gemma3nModelOutputWithPast(**text, image_outputs=image, audio_outputs=audio)


class Gemma3nForConditionalGeneration(Gemma3nPreTrainedModel, GenerationMixin):
    accepts_loss_kwargs = False
    _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = Gemma3nModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.post_init()

    def get_image_features(self, pixel_values, **kwargs):
        return self.model.get_image_features(pixel_values, **kwargs)

    def get_per_layer_input_embeddings(self):
        return self.model.get_per_layer_input_embeddings()

    def set_per_layer_input_embeddings(self, value):
        self.model.set_per_layer_input_embeddings(value)

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        input_features=None,
        attention_mask=None,
        input_features_mask=None,
        position_ids=None,
        cache=None,
        token_type_ids=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        per_layer_inputs=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        output = self.model(
            input_ids,
            pixel_values,
            input_features,
            attention_mask,
            input_features_mask,
            position_ids,
            cache,
            token_type_ids,
            inputs_embeds,
            per_layer_inputs,
            use_cache,
            mm_encoder_outputs,
            return_dict=True,
            **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(output.last_hidden_state, logits_to_keep))
        cap = self.config.text_config.final_logit_softcapping
        if cap is not None:
            logits = (logits / cap).tanh() * cap
        loss = (
            None
            if labels is None
            else self.loss_function(logits=logits, labels=labels, vocab_size=logits.shape[-1], **kwargs)
        )
        return Gemma3nCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            hidden_states=output.hidden_states,
            attentions=output.attentions,
            cache=output.cache,
            image_outputs=output.image_outputs,
            audio_outputs=output.audio_outputs,
        )


__all__ = [
    "Gemma3nAudioEncoder",
    "Gemma3nForCausalLM",
    "Gemma3nForConditionalGeneration",
    "Gemma3nModel",
    "Gemma3nPreTrainedModel",
    "Gemma3nTextModel",
]
