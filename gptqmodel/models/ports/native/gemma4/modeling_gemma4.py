# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Gemma 4 language, vision and audio networks."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from transformers import initialization as init
from gptqmodel_torch.activations import ACT2FN
from transformers.integrations.moe import use_experts_implementation
from transformers.modeling_outputs import BaseModelOutputWithPast, BaseModelOutputWithPooling
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils import can_return_tuple
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

from ..gemma3.modeling_gemma3 import Gemma3TextScaledWordEmbedding, eager_attention_forward, rotate_half
from ..gemma3n.modeling_gemma3n import Gemma3nRMSNorm


Gemma4RMSNorm = Gemma3nRMSNorm
from ..gemma4_unified.modeling_gemma4_unified import (
    Gemma4UnifiedAudioModelOutput,
    Gemma4UnifiedCausalLMOutputWithPast,
    Gemma4UnifiedForCausalLM,
    Gemma4UnifiedForConditionalGeneration,
    Gemma4UnifiedModel,
    Gemma4UnifiedModelOutputWithPast,
    Gemma4UnifiedMultimodalEmbedder,
    Gemma4UnifiedPreTrainedModel,
    Gemma4UnifiedTextAttention,
    Gemma4UnifiedTextDecoderLayer,
    Gemma4UnifiedTextModel,
    Gemma4UnifiedTextModelOutputWithPast,
)
from .configuration_gemma4 import Gemma4AudioConfig, Gemma4Config, Gemma4TextConfig, Gemma4VisionConfig


@dataclass
class Gemma4TextModelOutputWithPast(Gemma4UnifiedTextModelOutputWithPast):
    router_logits: tuple | None = None


@dataclass
class Gemma4ModelOutputWithPast(Gemma4UnifiedModelOutputWithPast):
    shared_kv_states: dict | None = None
    router_logits: tuple | None = None


@dataclass
class Gemma4CausalLMOutputWithPast(Gemma4UnifiedCausalLMOutputWithPast):
    shared_kv_states: dict | None = None
    router_logits: tuple | None = None


class Gemma4TextRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(config.hidden_size))
        self.per_expert_scale = nn.Parameter(torch.ones(config.num_experts))
        self.norm = Gemma3nRMSNorm(config.hidden_size, config.rms_norm_eps, False)
        self.proj = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.scalar_root_size = config.hidden_size**-0.5
        self.top_k = config.top_k_experts

    def forward(self, x):
        logits = self.proj(self.norm(x) * self.scale * self.scalar_root_size)
        probabilities = logits.softmax(-1)
        weights, indices = probabilities.topk(self.top_k)
        weights = weights / weights.sum(-1, keepdim=True) * self.per_expert_scale[indices]
        return probabilities, weights, indices


@use_experts_implementation
class Gemma4TextExperts(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_experts
        width = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * width, config.hidden_size))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, config.hidden_size, width))
        self.act_fn = ACT2FN[config.hidden_activation]

    def forward(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        for expert in range(self.num_experts):
            token, slot = torch.where(top_k_index == expert)
            gate, up = F.linear(hidden_states[token], self.gate_up_proj[expert]).chunk(2, -1)
            result = F.linear(self.act_fn(gate) * up, self.down_proj[expert])
            out.index_add_(0, token, result * top_k_weights[token, slot, None])
        return out


class Gemma4TextDecoderLayer(Gemma4UnifiedTextDecoderLayer):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        size = config.hidden_size
        self.hidden_size_per_layer_input = getattr(config, "hidden_size_per_layer_input", 0)
        if self.hidden_size_per_layer_input:
            self.act_fn = ACT2FN[config.hidden_activation]
            self.per_layer_input_gate = nn.Linear(size, self.hidden_size_per_layer_input, bias=False)
            self.per_layer_projection = nn.Linear(self.hidden_size_per_layer_input, size, bias=False)
            self.post_per_layer_input_norm = Gemma3nRMSNorm(size, config.rms_norm_eps)
        self.enable_moe_block = getattr(config, "enable_moe_block", False)
        if self.enable_moe_block:
            self.router = Gemma4TextRouter(config)
            self.experts = Gemma4TextExperts(config)
            for name in (
                "post_feedforward_layernorm_1",
                "post_feedforward_layernorm_2",
                "pre_feedforward_layernorm_2",
            ):
                setattr(self, name, Gemma3nRMSNorm(size, config.rms_norm_eps))

    def forward(
        self, hidden_states, per_layer_input=None, position_embeddings=None, attention_mask=None, cache=None, **kwargs
    ):
        attended, _ = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings, attention_mask, cache, **kwargs
        )
        residual = hidden_states + self.post_attention_layernorm(attended)
        dense = self.mlp(self.pre_feedforward_layernorm(residual))
        if self.enable_moe_block:
            flat = residual.flatten(0, 1)
            _, weights, indices = self.router(flat)
            moe = self.experts(self.pre_feedforward_layernorm_2(flat), indices, weights).reshape_as(dense)
            dense = self.post_feedforward_layernorm_1(dense) + self.post_feedforward_layernorm_2(moe)
        x = residual + self.post_feedforward_layernorm(dense)
        if self.hidden_size_per_layer_input:
            branch = self.act_fn(self.per_layer_input_gate(x)) * per_layer_input
            x = x + self.post_per_layer_input_norm(self.per_layer_projection(branch))
        return x * self.layer_scalar


class Gemma4PreTrainedModel(Gemma4UnifiedPreTrainedModel):
    @classmethod
    def _can_set_experts_implementation(cls):
        return True

    config_class = Gemma4Config
    _no_split_modules = ["Gemma4TextDecoderLayer", "Gemma4VisionEncoderLayer", "Gemma4AudioLayer"]

    @torch.no_grad()
    def _init_weights(self, module):
        if isinstance(module, Gemma4VisionRotaryEmbedding):
            module.reset_frequencies()
            return
        super()._init_weights(module)
        if isinstance(module, Gemma4TextRouter):
            init.ones_(module.scale)
            init.ones_(module.per_expert_scale)
        elif isinstance(module, Gemma4TextExperts):
            for weight in (module.gate_up_proj, module.down_proj):
                init.normal_(weight, std=self.config.initializer_range)
        elif isinstance(module, Gemma4AudioAttention):
            module.softcap.fill_(module.cap)
            init.zeros_(module.per_dim_scale)
        elif isinstance(module, Gemma4AudioRelPositionalEncoding):
            module.inv_timescales.copy_(module.timescales(module.inv_timescales.device))
        elif isinstance(module, Gemma4VisionPatchEmbedder):
            init.normal_(module.position_embedding_table, std=self.config.initializer_range)


class Gemma4TextModel(Gemma4UnifiedTextModel, Gemma4PreTrainedModel):
    config_class = Gemma4TextConfig
    layer_class = Gemma4TextDecoderLayer
    output_class = Gemma4TextModelOutputWithPast
    _can_record_outputs = {
        "hidden_states": Gemma4TextDecoderLayer,
        "attentions": Gemma4UnifiedTextAttention,
        "router_logits": OutputRecorder(Gemma4TextRouter, index=0),
    }

    def __init__(self, config):
        super().__init__(config)
        size = self.hidden_size_per_layer_input = config.hidden_size_per_layer_input
        if size:
            width = config.num_hidden_layers * size
            self.embed_tokens_per_layer = Gemma3TextScaledWordEmbedding(
                config.vocab_size_per_layer_input, width, config.pad_token_id, math.sqrt(size)
            )
            self.per_layer_model_projection = nn.Linear(config.hidden_size, width, bias=False)
            self.per_layer_projection_norm = Gemma3nRMSNorm(size, config.rms_norm_eps)
        self.post_init()

    def get_per_layer_input_embeddings(self):
        return self.embed_tokens_per_layer

    def set_per_layer_input_embeddings(self, value):
        self.embed_tokens_per_layer = value

    def get_per_layer_inputs(self, input_ids, inputs_embeds=None):
        if input_ids is None:
            if inputs_embeds is None:
                raise ValueError("Per-layer inputs require token ids or embeddings")
            # Use one coordinate to find candidate rows before comparing full embeddings.
            # Building a sequence-by-vocabulary-by-hidden tensor exhausts memory on full checkpoints.
            weight = self.embed_tokens.weight
            scale = self.embed_tokens.embed_scale.to(weight.dtype)
            sorted_values, order = (weight[:, 0] * scale).sort(stable=True)
            rows = inputs_embeds.reshape(-1, inputs_embeds.shape[-1])
            first_values = rows[:, 0].contiguous()
            starts = sorted_values.searchsorted(first_values).tolist()
            ends = sorted_values.searchsorted(first_values, right=True).tolist()
            token_ids = []
            for row, start, end in zip(rows, starts, ends):
                candidates = order[start:end]
                matches = (weight[candidates] * scale == row).all(-1)
                if not matches.any():
                    raise RuntimeError("Pass per_layer_inputs when using custom embeddings")
                token_ids.append(candidates[matches][0])
            input_ids = torch.stack(token_ids).reshape(inputs_embeds.shape[:-1])
        return self.embed_tokens_per_layer(input_ids).unflatten(-1, (-1, self.hidden_size_per_layer_input))

    def project_per_layer_inputs(self, inputs_embeds, per_layer_inputs=None):
        x = self.per_layer_model_projection(inputs_embeds) * self.config.hidden_size**-0.5
        x = self.per_layer_projection_norm(x.unflatten(-1, (-1, self.hidden_size_per_layer_input)))
        return x if per_layer_inputs is None else (x + per_layer_inputs) * 2**-0.5


class Gemma4ForCausalLM(Gemma4UnifiedForCausalLM, Gemma4PreTrainedModel):
    config_class = Gemma4TextConfig
    text_class = Gemma4TextModel
    output_class = Gemma4CausalLMOutputWithPast


class Gemma4ClippableLinear(nn.Module):
    def __init__(self, config, input_size, output_size):
        super().__init__()
        self.use_clipped_linears = config.use_clipped_linears
        if self.use_clipped_linears:
            for name in ("input_min", "input_max", "output_min", "output_max"):
                self.register_buffer(name, torch.tensor(-math.inf if name.endswith("min") else math.inf))
        self.linear = nn.Linear(input_size, output_size, bias=False)

    def forward(self, x):
        if self.use_clipped_linears:
            x = x.clamp(self.input_min, self.input_max)
        y = self.linear(x)
        return y.clamp(self.output_min, self.output_max) if self.use_clipped_linears else y


class Gemma4AudioSubSampleConvProjectionLayer(nn.Module):
    def __init__(self, config, inputs, outputs):
        super().__init__()
        self.conv = nn.Conv2d(inputs, outputs, 3, stride=2, padding=1, bias=False)
        self.norm = nn.LayerNorm(outputs, eps=config.rms_norm_eps, bias=False)
        self.act = nn.ReLU()

    def forward(self, x, mask):
        if mask is not None:
            x = x * mask[:, None, :, None]
        x = self.conv(x).permute(0, 2, 3, 1)
        x = self.act(self.norm(x).permute(0, 3, 1, 2))
        return x, None if mask is None else mask[:, ::2]


class Gemma4AudioSubSampleConvProjection(nn.Module):
    def __init__(self, config):
        super().__init__()
        first, last = config.subsampling_conv_channels
        self.layer0 = Gemma4AudioSubSampleConvProjectionLayer(config, 1, first)
        self.layer1 = Gemma4AudioSubSampleConvProjectionLayer(config, first, last)
        self.input_proj_linear = nn.Linear(first // 4 * last, config.hidden_size, bias=False)

    def forward(self, input_features, attention_mask):
        x, mask = self.layer0(input_features.unsqueeze(1), attention_mask)
        x, mask = self.layer1(x, mask)
        return self.input_proj_linear(x.permute(0, 2, 3, 1).reshape(*x.shape[0:1], x.shape[2], -1)), mask


class Gemma4AudioRelPositionalEncoding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.left = config.attention_context_left - 1
        self.right = config.attention_context_right
        self.register_buffer("inv_timescales", self.timescales(), persistent=False)

    def timescales(self, device=None):
        half = self.hidden_size // 2
        return (torch.arange(half, device=device) * (-math.log(10000) / max(1, half - 1))).exp().view(1, 1, -1)

    def forward(self, x):
        offsets = torch.arange(self.left, -self.right - 1, -1, device=x.device)
        pos = offsets[:, None] * self.inv_timescales
        return torch.cat((pos.sin(), pos.cos()), -1).to(x.dtype)


class Gemma4AudioAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.heads = config.num_attention_heads
        size = config.hidden_size
        self.head_dim = size // self.heads
        self.chunk = config.attention_chunk_size
        self.left = config.attention_context_left - 1
        self.right = config.attention_context_right
        self.cap = config.attention_logit_cap
        self.invalid = config.attention_invalid_logits_value
        self.per_dim_scale = nn.Parameter(torch.zeros(self.head_dim))
        self.register_buffer("softcap", torch.tensor(self.cap, device="cpu"), persistent=False)
        for name in ("q_proj", "k_proj", "v_proj", "post"):
            setattr(self, name, Gemma4ClippableLinear(config, size, size))
        self.relative_k_proj = nn.Linear(size, size, bias=False)

    def windows(self, x):
        padded = F.pad(x, (0, 0, 0, 0, self.left, self.right + self.chunk - 1))
        return padded.unfold(1, self.left + self.right + self.chunk, self.chunk).movedim(-1, 2)

    def forward(self, hidden_states, position_embeddings, attention_mask):
        batch, time, size = hidden_states.shape

        def heads(proj):
            return proj(hidden_states).unflatten(-1, (self.heads, self.head_dim))

        q = heads(self.q_proj) * (self.head_dim**-0.5 / math.log(2)) * F.softplus(self.per_dim_scale)
        k = self.windows(heads(self.k_proj) * 1.8946361239720115)
        v = self.windows(heads(self.v_proj))
        q = F.pad(q, (0, 0, 0, 0, 0, -time % self.chunk)).unflatten(1, (-1, self.chunk)).permute(0, 3, 1, 2, 4)
        content = q @ k.permute(0, 3, 1, 4, 2)
        rel = self.relative_k_proj(position_embeddings).reshape(-1, self.heads, self.head_dim)
        relative = (q.flatten(2, 3) @ rel.permute(1, 2, 0)).unflatten(2, q.shape[2:4])
        shifted = F.pad(relative, (0, self.chunk)).flatten(-2)[..., : self.chunk * k.shape[2]].reshape_as(content)
        scores = ((content + shifted) / self.softcap).tanh() * self.softcap
        probs = scores.masked_fill(~attention_mask, self.invalid).softmax(-1)
        context = (probs @ v.permute(0, 3, 1, 2, 4)).permute(0, 2, 3, 1, 4).reshape(batch, -1, size)[:, :time]
        return self.post(context), probs


class Gemma4AudioFeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        size = config.hidden_size
        self.clip = config.gradient_clipping
        self.scale = config.residual_weight
        self.ffw_layer_1 = Gemma4ClippableLinear(config, size, 4 * size)
        self.ffw_layer_2 = Gemma4ClippableLinear(config, 4 * size, size)
        self.pre_layer_norm = Gemma3nRMSNorm(size, config.rms_norm_eps)
        self.post_layer_norm = Gemma3nRMSNorm(size, config.rms_norm_eps)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        branch = self.pre_layer_norm(x.clamp(-self.clip, self.clip))
        branch = self.ffw_layer_2(self.act_fn(self.ffw_layer_1(branch)))
        return x + self.post_layer_norm(branch.clamp(-self.clip, self.clip)) * self.scale


class Gemma4AudioLightConv1d(nn.Module):
    def __init__(self, config):
        super().__init__()
        size = config.hidden_size
        self.linear_start = Gemma4ClippableLinear(config, size, 2 * size)
        self.linear_end = Gemma4ClippableLinear(config, size, size)
        self.depthwise_conv1d = nn.Conv1d(size, size, config.conv_kernel_size, groups=size, bias=False)
        self.pre_layer_norm = Gemma3nRMSNorm(size, config.rms_norm_eps)
        self.conv_norm = Gemma3nRMSNorm(size, config.rms_norm_eps)
        self.act_fn = ACT2FN[config.hidden_act]
        self.clip = config.gradient_clipping

    def forward(self, x):
        branch = F.glu(self.linear_start(self.pre_layer_norm(x)), dim=-1).transpose(1, 2)
        branch = self.depthwise_conv1d(F.pad(branch, (self.depthwise_conv1d.kernel_size[0] - 1, 0))).transpose(1, 2)
        return x + self.linear_end(self.act_fn(self.conv_norm(branch.clamp(-self.clip, self.clip))))


class Gemma4AudioLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.feed_forward1 = Gemma4AudioFeedForward(config)
        self.feed_forward2 = Gemma4AudioFeedForward(config)
        self.self_attn = Gemma4AudioAttention(config, layer_idx)
        self.lconv1d = Gemma4AudioLightConv1d(config)
        for name in ("norm_pre_attn", "norm_post_attn", "norm_out"):
            setattr(self, name, Gemma3nRMSNorm(config.hidden_size, config.rms_norm_eps))
        self.clip = config.gradient_clipping

    def forward(self, hidden_states, attention_mask, position_embeddings):
        x = self.feed_forward1(hidden_states)
        y, _ = self.self_attn(self.norm_pre_attn(x.clamp(-self.clip, self.clip)), position_embeddings, attention_mask)
        x = x + self.norm_post_attn(y.clamp(-self.clip, self.clip))
        return self.norm_out(self.feed_forward2(self.lconv1d(x)).clamp(-self.clip, self.clip))


class Gemma4AudioModelOutput(Gemma4UnifiedAudioModelOutput):
    pass


class Gemma4AudioModel(Gemma4PreTrainedModel):
    config_class = Gemma4AudioConfig
    base_model_prefix = "model.audio_tower"
    main_input_name = "input_features"
    _can_record_outputs = {"hidden_states": Gemma4AudioLayer, "attentions": Gemma4AudioAttention}

    def __init__(self, config):
        super().__init__(config)
        self.subsample_conv_projection = Gemma4AudioSubSampleConvProjection(config)
        self.rel_pos_enc = Gemma4AudioRelPositionalEncoding(config)
        self.layers = nn.ModuleList(Gemma4AudioLayer(config, i) for i in range(config.num_hidden_layers))
        self.output_proj = nn.Linear(config.hidden_size, config.output_proj_dims)
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_features, attention_mask=None, **kwargs):
        x, mask = self.subsample_conv_projection(input_features, attention_mask)
        batch, time, _ = x.shape
        chunk = self.config.attention_chunk_size
        left = self.config.attention_context_left - 1
        right = self.config.attention_context_right
        steps = torch.arange(math.ceil(time / chunk) * chunk, device=x.device).reshape(-1, chunk)
        keys = steps[:, :1] + torch.arange(-left, chunk + right, device=x.device)
        distance = steps[:, :, None] - keys[:, None, :]
        valid = ((distance >= 0) & (distance < left)) | ((distance < 0) & (-distance < right))
        valid = valid & (keys[:, None, :] >= 0) & (keys[:, None, :] < time) & (steps[:, :, None] < time)
        valid = valid[None, None, :, :, :]
        if mask is not None:
            valid = valid & mask[:, keys.clamp(0, time - 1)][:, None, :, None, :].bool()
        pos = self.rel_pos_enc(x)
        for layer in self.layers:
            x = layer(x, attention_mask=valid, position_embeddings=pos)
        return Gemma4AudioModelOutput(last_hidden_state=self.output_proj(x), attention_mask=mask)


class Gemma4VisionPatchEmbedder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.position_embedding_table = nn.Parameter(
            torch.empty(2, config.position_embedding_size, config.hidden_size)
        )
        self.input_proj = nn.Linear(3 * config.patch_size**2, config.hidden_size, bias=False)

    def forward(self, pixel_values, position_ids, padding):
        content = self.input_proj((pixel_values - 0.5) * 2)
        x, y = position_ids.clamp_min(0).unbind(-1)
        positions = F.embedding(x, self.position_embedding_table[0]) + F.embedding(y, self.position_embedding_table[1])
        return content + positions.masked_fill(padding.unsqueeze(-1), 0)


class Gemma4VisionRotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.register_buffer("inv_freq", self.frequencies(), persistent=False)
        self.register_buffer("original_inv_freq", self.inv_freq.clone(), persistent=False)

    def frequencies(self, device=None):
        half = self.config.head_dim // 2
        power = torch.arange(0, half, 2, device=device).float() / half
        return (self.config.rope_parameters["rope_theta"] ** power).reciprocal()

    def reset_frequencies(self):
        freq = self.frequencies(self.inv_freq.device)
        self.inv_freq.copy_(freq)
        self.original_inv_freq.copy_(freq)

    def forward(self, x, position_ids):
        angles = position_ids.unsqueeze(-1).float() * self.inv_freq

        def both_axes(t):
            horizontal, vertical = t.unbind(2)
            return torch.cat((horizontal, horizontal, vertical, vertical), -1).to(x.dtype)

        return both_axes(angles.cos()), both_axes(angles.sin())


class Gemma4VisionAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.is_causal = False
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.attention_dropout = config.attention_dropout
        size = config.hidden_size
        query = config.num_attention_heads * config.head_dim
        kv = config.num_key_value_heads * config.head_dim
        self.q_proj = Gemma4ClippableLinear(config, size, query)
        self.k_proj = Gemma4ClippableLinear(config, size, kv)
        self.v_proj = Gemma4ClippableLinear(config, size, kv)
        self.o_proj = Gemma4ClippableLinear(config, query, size)
        self.q_norm = Gemma3nRMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = Gemma3nRMSNorm(self.head_dim, config.rms_norm_eps)
        self.v_norm = Gemma3nRMSNorm(self.head_dim, config.rms_norm_eps, False)

    def forward(self, hidden_states, position_embeddings, attention_mask=None, **kwargs):
        cos, sin = (p.unsqueeze(2) for p in position_embeddings)

        def project(linear, norm, rotary):
            x = norm(linear(hidden_states).unflatten(-1, (-1, self.head_dim)))
            if rotary:
                rotated = torch.cat([rotate_half(axis) for axis in x.chunk(2, -1)], -1)
                x = x * cos + rotated * sin
            return x.transpose(1, 2)

        q = project(self.q_proj, self.q_norm, True)
        k = project(self.k_proj, self.k_norm, True)
        v = project(self.v_proj, self.v_norm, False)
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        out, weights = attend(
            self,
            q,
            k,
            v,
            attention_mask,
            scaling=1.0,
            dropout=self.attention_dropout if self.training else 0,
            **kwargs,
        )
        return self.o_proj(out.flatten(2)), weights


class Gemma4VisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        size, width = config.hidden_size, config.intermediate_size
        self.gate_proj = Gemma4ClippableLinear(config, size, width)
        self.up_proj = Gemma4ClippableLinear(config, size, width)
        self.down_proj = Gemma4ClippableLinear(config, width, size)
        self.act_fn = ACT2FN[config.hidden_activation]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Gemma4VisionEncoderLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = Gemma4VisionAttention(config, layer_idx)
        self.mlp = Gemma4VisionMLP(config)
        for name in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            setattr(self, name, Gemma3nRMSNorm(config.hidden_size, config.rms_norm_eps))

    def forward(self, x, position_embeddings, attention_mask=None, **kwargs):
        y, _ = self.self_attn(self.input_layernorm(x), position_embeddings, attention_mask, **kwargs)
        x = x + self.post_attention_layernorm(y)
        return x + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(x)))


class Gemma4VisionEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.rotary_emb = Gemma4VisionRotaryEmbedding(config)
        self.layers = nn.ModuleList(Gemma4VisionEncoderLayer(config, i) for i in range(config.num_hidden_layers))

    def forward(self, x, position_ids, valid, **kwargs):
        from transformers.masking_utils import create_bidirectional_mask

        mask = create_bidirectional_mask(self.config, x, valid)
        rotary = self.rotary_emb(x, position_ids)
        for layer in self.layers:
            x = layer(x, rotary, mask, **kwargs)
        return x


class Gemma4VisionPooler(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.size = config.pooling_kernel_size
        self.root_hidden_size = math.sqrt(config.hidden_size)

    def forward(self, x, position_ids, padding):
        size = self.size
        pos = position_ids.clamp_min(0)
        width = pos[..., 0].amax(-1, keepdim=True) + 1
        cell = pos // size
        ids = cell[..., 0] + (width // size) * cell[..., 1]
        num_cells = x.shape[1] // (size * size)
        weights = F.one_hot(ids, num_classes=num_cells).to(x.dtype) / (size * size)
        pooled = weights.transpose(1, 2) @ x.masked_fill(padding.unsqueeze(-1), 0)
        return pooled * self.root_hidden_size, weights.ne(0).any(1)


class Gemma4VisionModel(Gemma4PreTrainedModel):
    config_class = Gemma4VisionConfig
    main_input_name = "pixel_values"
    base_model_prefix = "model.vision_tower"
    _can_record_outputs = {"hidden_states": Gemma4VisionEncoderLayer, "attentions": Gemma4VisionAttention}

    def __init__(self, config):
        super().__init__(config)
        self.patch_embedder = Gemma4VisionPatchEmbedder(config)
        self.encoder = Gemma4VisionEncoder(config)
        self.pooler = Gemma4VisionPooler(config)
        if config.standardize:
            self.register_buffer("std_bias", torch.zeros(config.hidden_size))
            self.register_buffer("std_scale", torch.ones(config.hidden_size))
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, pixel_values, pixel_position_ids, **kwargs):
        padding = (pixel_position_ids == -1).all(-1)
        features = self.patch_embedder(pixel_values, pixel_position_ids, padding)
        x = self.encoder(features, pixel_position_ids, ~padding, **kwargs)
        pooled, valid = self.pooler(x, pixel_position_ids, padding)
        result = pooled[valid]
        if self.config.standardize:
            result = (result - self.std_bias) * self.std_scale
        return BaseModelOutputWithPooling(last_hidden_state=result)


class Gemma4Model(Gemma4UnifiedModel, Gemma4PreTrainedModel):
    config_class = Gemma4Config
    output_class = Gemma4ModelOutputWithPast

    def get_per_layer_input_embeddings(self):
        return self.language_model.get_per_layer_input_embeddings()

    def set_per_layer_input_embeddings(self, value):
        self.language_model.set_per_layer_input_embeddings(value)

    def __init__(self, config):
        Gemma4PreTrainedModel.__init__(self, config)
        if config.vision_config is not None:
            self.vision_tower = Gemma4VisionModel(config.vision_config)
        self.language_model = Gemma4TextModel(config.text_config)
        if config.audio_config is not None:
            self.audio_tower = Gemma4AudioModel(config.audio_config)
        if config.vision_config is not None:
            self.embed_vision = Gemma4UnifiedMultimodalEmbedder(
                config.vision_config.hidden_size, config.text_config.hidden_size, config.vision_config.rms_norm_eps
            )
        if config.audio_config is not None:
            self.embed_audio = Gemma4UnifiedMultimodalEmbedder(
                config.audio_config.output_proj_dims, config.text_config.hidden_size, config.audio_config.rms_norm_eps
            )
        self.post_init()

    @can_return_tuple
    def get_image_features(self, pixel_values, image_position_ids=None, **kwargs):
        out = self.vision_tower(pixel_values, image_position_ids, return_dict=True, **kwargs)
        projected = self.embed_vision(out.last_hidden_state)
        kernel = self.config.vision_config.pooling_kernel_size
        cells = image_position_ids.clamp_min(0) // kernel
        sizes = [row.unique(dim=0).size(0) for row in cells]
        out.pooler_output = projected.split(sizes)
        return out

    @can_return_tuple
    def get_audio_features(self, input_features, input_features_mask=None, **kwargs):
        out = self.audio_tower(input_features, input_features_mask, return_dict=True, **kwargs)
        out.pooler_output = self.embed_audio(out.last_hidden_state)
        return out


class Gemma4ForConditionalGeneration(Gemma4UnifiedForConditionalGeneration, Gemma4PreTrainedModel):
    config_class = Gemma4Config
    model_class = Gemma4Model

    def get_per_layer_input_embeddings(self):
        return self.model.get_per_layer_input_embeddings()

    def set_per_layer_input_embeddings(self, value):
        self.model.set_per_layer_input_embeddings(value)

    output_class = Gemma4CausalLMOutputWithPast


__all__ = [
    "Gemma4AudioModel",
    "Gemma4ForCausalLM",
    "Gemma4ForConditionalGeneration",
    "Gemma4Model",
    "Gemma4PreTrainedModel",
    "Gemma4TextModel",
    "Gemma4VisionModel",
]
