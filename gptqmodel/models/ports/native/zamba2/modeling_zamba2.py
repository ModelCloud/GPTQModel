# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Zamba2 decoder with grouped state-space scans and shared attention adapters."""

import torch
from torch import nn

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.execution_traits import TOKEN_FORWARD, Objective
from gptqmodel_torch.mamba2_ops import selective_scan
from gptqmodel_torch.norm import gated_rms_norm, scan_gate_output
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...dbrx_ops import apply_rotary_pos_emb, eager_attn_forward
from ...runtime import GradientCheckpointingLayer
from ..jamba.modeling_jamba import apply_mask_to_padding_states, causal_conv1d_forward
from ..mistral import modeling_mistral as mistral
from ..zamba import modeling_zamba as zamba
from .configuration_zamba2 import Zamba2Config


class Zamba2RMSNorm(mistral.MistralRMSNorm):
    pass


class Zamba2RMSNormGated(Zamba2RMSNorm):
    def __init__(self, hidden_size, group_size, eps=1e-6):
        super().__init__(hidden_size, eps)
        self.group_size = group_size

    def forward(self, hidden_states, gate=None):
        return gated_rms_norm(
            hidden_states, gate, self.weight, self.group_size, self.variance_epsilon, round_before_weight=True
        )


class Zamba2MambaMixer(nn.Module):
    def __init__(self, config, layer_idx):
        self._init_mixer(
            layer_idx, config.mixer, hidden_size=config.hidden_size, inner=config.mamba_inner_size,
            head_dim=config.mamba_headdim, time_step_min=config.time_step_min, activation=config.hidden_mamba_act,
        )

    def _init_mixer(self, layer_idx, mixer, *, hidden_size, inner, head_dim, time_step_min, activation):
        nn.Module.__init__(self)
        self.layer_idx = layer_idx
        self.num_heads = mixer.heads
        self.ssm_state_size = mixer.state_size
        self.intermediate_size = inner
        self.conv_kernel_size = mixer.conv_kernel
        self.n_groups = mixer.groups
        self.head_dim = head_dim
        self.chunk_size = mixer.chunk_size
        self.time_step_limit = (time_step_min, float("inf"))
        self.activation = activation
        self.conv_dim = inner + 2 * mixer.state_channels
        self.dt_bias = nn.Parameter(torch.zeros(self.num_heads))
        self.A_log = nn.Parameter(torch.arange(1, self.num_heads + 1, dtype=torch.get_default_dtype()).log())
        self.D = nn.Parameter(torch.ones(self.num_heads))
        self.act = ACT2FN[self.activation]
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
            bias=mixer.conv_bias,
        )
        self.in_proj = nn.Linear(
            hidden_size, inner + self.conv_dim + self.num_heads, bias=mixer.projection_bias
        )
        self.norm = Zamba2RMSNormGated(inner, inner // self.n_groups, eps=1e-5)
        self.out_proj = nn.Linear(inner, hidden_size, bias=mixer.projection_bias)

    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        inputs = apply_mask_to_padding_states(hidden_states, attention_mask)
        gate, conv, dt = self.in_proj(inputs).split([self.intermediate_size, self.conv_dim, self.num_heads], -1)
        previous = cache.get_recurrent_state(self.layer_idx) if cache is not None else None
        conv = causal_conv1d_forward(self.conv1d, conv.transpose(1, 2), cache, self.layer_idx, self.activation)
        conv = apply_mask_to_padding_states(conv.transpose(1, 2), attention_mask)
        x, b, c = conv.split([self.intermediate_size] + [self.n_groups * self.ssm_state_size] * 2, -1)
        y, state = selective_scan(
            x, b, c, dt, self.dt_bias, self.A_log, self.D, self.num_heads, self.head_dim, self.n_groups,
            self.time_step_limit, self.chunk_size, previous,
        )
        if cache is not None:
            cache.update_recurrent_state(state, self.layer_idx)
        return self.out_proj(scan_gate_output(y, gate, self.norm, hidden_states.dtype))


class Zamba2RotaryEmbedding(mistral.MistralRotaryEmbedding):
    pass


def adapters(count, in_size, out_size, rank):
    return nn.ModuleList(
        nn.Sequential(nn.Linear(in_size, rank, bias=False), nn.Linear(rank, out_size, bias=False))
        for _ in range(count)
    )


class Zamba2Attn(zamba.ZambaAttn):
    def __init__(self, config, block_id=0):
        super().__init__(config)
        self.layer_dic = {idx: n for n, idx in enumerate(config.hybrid_layer_ids[block_id :: config.mem_blocks])}
        self.has_shared_attention_adapter = config.use_shared_attention_adapter
        if self.has_shared_attention_adapter:
            count = len(self.layer_dic)
            self.linear_q_adapter_list = adapters(count, self.q.in_features, self.q.out_features, config.adapter_rank)
            self.linear_k_adapter_list = adapters(count, self.k.in_features, self.k.out_features, config.adapter_rank)
            self.linear_v_adapter_list = adapters(count, self.v.in_features, self.v.out_features, config.adapter_rank)

    def forward(self, hidden_states, layer_idx, attention_mask=None, cache=None, position_embeddings=None, **kwargs):
        if not self.has_shared_attention_adapter:
            return super().forward(hidden_states, layer_idx, attention_mask, cache, position_embeddings, **kwargs)
        batch, length = hidden_states.shape[:2]
        adapter_index = self.layer_dic[layer_idx]
        projected = [
            (projection(hidden_states) + adapter_list[adapter_index](hidden_states)).reshape(
                batch, length, -1, self.head_dim
            ).transpose(1, 2)
            for projection, adapter_list in (
                (self.q, self.linear_q_adapter_list),
                (self.k, self.linear_k_adapter_list),
                (self.v, self.linear_v_adapter_list),
            )
        ]
        q, k, v = projected
        if position_embeddings is not None:
            q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        if cache is not None:
            k, v = cache.update(k, v, layer_idx)
        attend = self.config.attention_plan.kernel or eager_attn_forward
        y, weights = attend(
            self,
            q,
            k,
            v,
            attention_mask,
            scaling=self.scaling,
            dropout=self.config.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        return self.out(y.reshape(batch, length, -1)), weights


class Zamba2MLP(nn.Module):
    def __init__(self, config, num_fwd_mem_blocks=None, block_id=0):
        super().__init__()
        self.layer_dic = {idx: n for n, idx in enumerate(config.hybrid_layer_ids[block_id :: config.mem_blocks])}
        self.gate_up_proj = nn.Linear(config.hidden_size, 2 * config.intermediate_size, bias=False)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]
        self.gate_up_proj_adapter_list = adapters(
            num_fwd_mem_blocks or len(self.layer_dic),
            config.hidden_size,
            2 * config.intermediate_size,
            config.adapter_rank,
        )

    def forward(self, hidden_state, layer_idx=None):
        gate, value = (
            self.gate_up_proj(hidden_state) + self.gate_up_proj_adapter_list[self.layer_dic[layer_idx]](hidden_state)
        ).chunk(2, dim=-1)
        return self.down(self.act_fn(gate) * value)


class Zamba2AttnDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, block_id=0, layer_idx=None):
        super().__init__()
        self.self_attn = Zamba2Attn(config, block_id)
        self.mlp = Zamba2MLP(config, block_id=block_id)
        self.input_layernorm = Zamba2RMSNorm(config.attention_hidden_size, config.rms_norm_eps)
        self.pre_ff_layernorm = Zamba2RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, hidden_states, original_hidden_states, layer_idx, attention_mask=None, cache=None, **kwargs):
        inputs = torch.cat((hidden_states, original_hidden_states), -1)
        x, _ = self.self_attn(self.input_layernorm(inputs), layer_idx, attention_mask, cache, **kwargs)
        return self.mlp(self.pre_ff_layernorm(x), layer_idx)


class Zamba2MambaDecoderLayer(zamba.ZambaMambaDecoderLayer):
    mixer_class = Zamba2MambaMixer
    norm_class = Zamba2RMSNorm


class Zamba2HybridLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.linear = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.mamba_decoder = Zamba2MambaDecoderLayer(config, layer_idx)
        block_id = config.hybrid_layer_ids.index(layer_idx) % config.mem_blocks
        self.shared_transformer = Zamba2AttnDecoderLayer(config, block_id)

    def forward(
        self,
        hidden_states,
        original_hidden_states,
        layer_idx,
        attention_mask=None,
        causal_mask=None,
        cache=None,
        **kwargs,
    ):
        extra = self.shared_transformer(hidden_states, original_hidden_states, layer_idx, causal_mask, cache, **kwargs)
        return self.mamba_decoder(
            hidden_states, attention_mask=attention_mask, cache=cache, transformer_hidden_states=self.linear(extra)
        )


class Zamba2ModelBase(zamba.ZambaModelBase):
    config_class = Zamba2Config
    no_split_modules = ["Zamba2MambaDecoderLayer", "Zamba2HybridLayer"]
    _can_record_outputs = {"hidden_states": Zamba2MambaDecoderLayer, "attentions": Zamba2Attn}


class Zamba2Model(Zamba2ModelBase, zamba.ZambaModel):
    recurrent_class = Zamba2MambaDecoderLayer
    hybrid_class = Zamba2HybridLayer
    norm_class = Zamba2RMSNorm
    rotary_class = Zamba2RotaryEmbedding
    shared_name = "shared_transformer"


class Zamba2ForCausalLM(Zamba2ModelBase, zamba.ZambaForCausalLM):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    decoder_class = Zamba2Model


class Zamba2ForSequenceClassification(Zamba2ModelBase, zamba.ZambaForSequenceClassification):
    objective = Objective.SEQUENCE_CLASSIFICATION
    decoder_class = Zamba2Model
