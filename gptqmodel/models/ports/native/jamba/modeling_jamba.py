# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Jamba decoder with interleaved selective state-space, attention and expert layers."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers import initialization as init
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
from ...runtime import GenericForSequenceClassification, merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

from gptqmodel_torch.activations import ACT2FN

from ...dbrx_ops import eager_attention_forward
from ...runtime import (
    ALL_ATTENTION_FUNCTIONS,
    GradientCheckpointingLayer,
    MoeModelOutputWithPast,
    merge_with_config_defaults,
)
from ..mistral import modeling_mistral as mistral
from ..mamba_scan import parallel_mamba_scan, should_parallel_mamba_scan
from ..mixtral import modeling_mixtral as mixtral
from .configuration_jamba import JambaConfig


def apply_mask_to_padding_states(hidden_states, attention_mask):
    if attention_mask is not None:
        hidden_states = hidden_states * attention_mask[:, -hidden_states.shape[1] :, None].to(hidden_states.dtype)
    return hidden_states


def causal_conv1d_forward(conv, signal, cache, layer_idx, activation="silu"):
    length = signal.size(-1)
    width = conv.kernel_size[0]
    previous = cache is not None and cache.has_previous_state(layer_idx)
    if cache is not None:
        signal = cache.update_conv_state(signal, layer_idx, conv_kernel_size=width)
    if previous and length == 1:
        filtered = F.conv1d(signal, conv.weight, conv.bias, groups=conv.groups)[..., -length:]
    else:
        filtered = conv(signal)[..., : signal.size(-1)][..., -length:]
    return ACT2FN[activation](filtered)


def selective_scan(signal, dt, spectrum, b, c, direct, gate, previous=None, *, use_associative_scan=False):
    if should_parallel_mamba_scan(signal, use_associative_scan):
        output, state = parallel_mamba_scan(signal, dt, spectrum, b, c, previous)
    else:
        # signal and dt are [batch, channels, time]. B/C carry a per-token state vector.
        decay = torch.exp(dt.unsqueeze(-1) * spectrum[:, None, :])
        drive = dt.unsqueeze(-1) * b.unsqueeze(1) * signal.unsqueeze(-1)
        state = torch.zeros_like(drive[:, :, 0]) if previous is None else previous
        outputs = []
        for step in range(signal.size(-1)):
            state = decay[:, :, step] * state + drive[:, :, step]
            outputs.append(torch.matmul(state, c[:, step, :, None]).squeeze(-1))
        output = torch.stack(outputs, dim=-1)
    values = output + signal * direct[:, None]
    return values * F.silu(gate), state


class JambaRMSNorm(mistral.MistralRMSNorm):
    pass


class JambaMambaMixer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.use_associative_scan = config.use_associative_scan
        mixer = config.mixer
        self.intermediate_size = inner = config.hidden_size * mixer.expand
        self.ssm_state_size = state = mixer.state_size
        self.time_step_rank = rank = mixer.time_step_rank
        self.activation = config.hidden_act
        self.conv1d = nn.Conv1d(
            inner,
            inner,
            mixer.conv_kernel,
            groups=inner,
            padding=mixer.conv_kernel - 1,
            bias=mixer.conv_bias,
        )
        self.act = ACT2FN[self.activation]
        self.in_proj = nn.Linear(config.hidden_size, 2 * inner, bias=mixer.projection_bias)
        self.x_proj = nn.Linear(inner, rank + 2 * state, bias=False)
        self.dt_proj = nn.Linear(rank, inner)
        self.out_proj = nn.Linear(inner, config.hidden_size, bias=mixer.projection_bias)
        self.A_log = nn.Parameter(torch.arange(1, state + 1, dtype=torch.float32).log().expand(inner, -1).clone())
        self.D = nn.Parameter(torch.ones(inner))
        self.dt_layernorm = JambaRMSNorm(rank, config.rms_norm_eps)
        self.b_layernorm = JambaRMSNorm(state, config.rms_norm_eps)
        self.c_layernorm = JambaRMSNorm(state, config.rms_norm_eps)

    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        x = apply_mask_to_padding_states(hidden_states, attention_mask)
        signal, gate = self.in_proj(x).transpose(1, 2).chunk(2, dim=1)
        previous = cache.get_recurrent_state(self.layer_idx) if cache is not None else None
        signal = causal_conv1d_forward(self.conv1d, signal, cache, self.layer_idx, self.activation)
        x = apply_mask_to_padding_states(signal.transpose(1, 2), attention_mask)
        dt, b, c = self.x_proj(x).split([self.time_step_rank, self.ssm_state_size, self.ssm_state_size], -1)
        dt = F.softplus(self.dt_proj(self.dt_layernorm(dt)).float()).transpose(1, 2)
        values, state = selective_scan(
            x.transpose(1, 2).float(),
            dt,
            -self.A_log.float().exp(),
            self.b_layernorm(b).float(),
            self.c_layernorm(c).float(),
            self.D.float(),
            gate,
            previous,
            use_associative_scan=self.use_associative_scan,
        )
        if cache is not None:
            cache.update_recurrent_state(state, self.layer_idx)
        return self.out_proj(values.transpose(1, 2).to(hidden_states.dtype))


class JambaMLP(mistral.MistralMLP):
    pass


class JambaExperts(mixtral.MixtralExperts):
    pass


class JambaTopKRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(config.experts, config.hidden_size))
        self.top_k = config.experts_per_token

    def forward(self, hidden_states):
        logits = F.linear(hidden_states.reshape(-1, self.weight.shape[1]), self.weight)
        weights, indices = logits.float().softmax(-1).topk(self.top_k)
        return logits, weights.to(hidden_states.dtype), indices


class JambaSparseMoeBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.router = JambaTopKRouter(config)
        self.experts = JambaExperts(config)

    def forward(self, hidden_states):
        _, weights, ids = self.router(hidden_states)
        return self.experts(hidden_states.flatten(0, 1), ids, weights).reshape_as(hidden_states)


class JambaAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_key_value_groups = config.attention_heads // config.key_value_heads
        self.head_dim = config.hidden_size // config.attention_heads
        self.scaling = self.head_dim**-0.5
        self.is_causal = True
        self.q = nn.Linear(config.hidden_size, config.attention_heads * self.head_dim, bias=False)
        self.k = nn.Linear(config.hidden_size, config.key_value_heads * self.head_dim, bias=False)
        self.v = nn.Linear(config.hidden_size, config.key_value_heads * self.head_dim, bias=False)
        self.out = nn.Linear(config.attention_heads * self.head_dim, config.hidden_size, bias=False)

    def forward(self, hidden_states, attention_mask=None, cache=None, **kwargs):
        batch, length = hidden_states.shape[:2]
        q, k, v = (
            proj(hidden_states).reshape(batch, length, -1, self.head_dim).transpose(1, 2)
            for proj in (self.q, self.k, self.v)
        )
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        result, weights = attend(
            self,
            q,
            k,
            v,
            attention_mask,
            scaling=self.scaling,
            dropout=self.config.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        return self.out(result.reshape(batch, length, -1)), weights


class JambaAttentionDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = JambaAttention(config, layer_idx)
        self.mlp = (
            JambaMLP(config) if config.layers_num_experts[layer_idx] == 1 else JambaSparseMoeBlock(config)
        )
        self.input_layernorm = JambaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.pre_ff_layernorm = JambaRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, hidden_states, attention_mask=None, cache=None, **kwargs):
        y, _ = self.self_attn(
            self.input_layernorm(hidden_states), attention_mask=attention_mask, cache=cache, **kwargs
        )
        x = hidden_states + y
        return x + self.mlp(self.pre_ff_layernorm(x))


class JambaMambaDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.mamba = JambaMambaMixer(config, layer_idx)
        self.mlp = (
            JambaMLP(config) if config.layers_num_experts[layer_idx] == 1 else JambaSparseMoeBlock(config)
        )
        self.input_layernorm = JambaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.pre_ff_layernorm = JambaRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, hidden_states, attention_mask=None, cache=None, **kwargs):
        x = hidden_states + self.mamba(self.input_layernorm(hidden_states), attention_mask=attention_mask, cache=cache)
        return x + self.mlp(self.pre_ff_layernorm(x))


class JambaPreTrainedModel(mistral.MistralPreTrainedModel):
    config_class = JambaConfig
    _can_set_experts_implementation_cached_value = True
    _no_split_modules = ["JambaAttentionDecoderLayer", "JambaMambaDecoderLayer"]
    _can_record_outputs = {
        "hidden_states": [JambaAttentionDecoderLayer, JambaMambaDecoderLayer],
        "attentions": JambaAttention,
        "router_logits": OutputRecorder(JambaTopKRouter, index=0),
    }

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, (JambaExperts, JambaTopKRouter)):
            for parameter in module.parameters(recurse=False):
                init.normal_(parameter, std=self.config.initializer_range)


class JambaModel(JambaPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(
            (JambaAttentionDecoderLayer if kind == "attention" else JambaMambaDecoderLayer)(config, idx)
            for idx, kind in enumerate(config.layers_block_type)
        )
        self.final_layernorm = JambaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.gradient_checkpointing = False
        self.post_init()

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
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        x = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        recurrent = create_recurrent_attention_mask(self.config, x, attention_mask, cache)
        causal = create_causal_mask(self.config, x, attention_mask, cache, position_ids)
        for layer in self.layers:
            mask = recurrent if isinstance(layer, JambaMambaDecoderLayer) else causal
            x = layer(x, attention_mask=mask, cache=cache, **kwargs)
        return MoeModelOutputWithPast(last_hidden_state=self.final_layernorm(x), cache=cache)


class JambaForCausalLM(JambaPreTrainedModel, mixtral.MixtralForCausalLM):
    decoder_class = JambaModel


class JambaForSequenceClassification(GenericForSequenceClassification, JambaPreTrainedModel):
    def __init__(self, config):
        JambaPreTrainedModel.__init__(self, config)
        self.num_labels = config.labels
        self.model = JambaModel(config)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=False)
        self.post_init()


load_balancing_loss_func = mixtral.load_balancing_loss_func
