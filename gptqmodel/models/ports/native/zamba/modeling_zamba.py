# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Zamba state-space decoder with shared transformer memory blocks."""

import torch
from torch import nn
from torch.nn import functional as F
from gptqmodel_torch.activations import ACT2FN
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from ...dbrx_ops import eager_attention_forward, repeat_kv
from ..jamba.modeling_jamba import apply_mask_to_padding_states, causal_conv1d_forward, selective_scan
from ..mistral import modeling_mistral as mistral
from .configuration_zamba import ZambaConfig


class ZambaRMSNorm(mistral.MistralRMSNorm):
    pass


class ZambaMambaMixer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_mamba_heads = heads = config.n_mamba_heads
        self.intermediate_size = inner = config.mamba_expand * config.hidden_size
        self.mamba_head_dim = dim = inner // heads
        self.time_step_rank = rank = config.mamba_dt_rank
        self.ssm_state_size = state = config.mamba_d_state
        self.activation = config.hidden_mamba_act
        self.x_proj_weight = nn.Parameter(torch.empty(heads, rank + state * 2, dim))
        self.dt_proj_weight = nn.Parameter(torch.empty(heads, dim, rank))
        self.dt_proj_bias = nn.Parameter(torch.zeros(heads, dim))
        self.A_log = nn.Parameter(torch.arange(1, state + 1).float().log().expand(heads, dim, -1).clone())
        self.D = nn.Parameter(torch.ones(heads, dim))
        self.conv1d = nn.Conv1d(
            inner,
            inner,
            config.mamba_d_conv,
            padding=config.mamba_d_conv - 1,
            groups=inner,
            bias=config.mamba_conv_bias,
        )
        self.act = ACT2FN[self.activation]
        self.in_proj = nn.Linear(config.hidden_size, 2 * inner, bias=config.mamba_proj_bias)
        self.out_proj = nn.Linear(inner, config.hidden_size, bias=config.mamba_proj_bias)
        nn.init.xavier_uniform_(self.x_proj_weight)
        nn.init.xavier_uniform_(self.dt_proj_weight)

    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        batch, length, _ = hidden_states.shape
        x = apply_mask_to_padding_states(hidden_states, attention_mask)
        signal, gate = self.in_proj(x).transpose(1, 2).unflatten(1, (-1, 2)).unbind(2)
        previous = cache.get_recurrent_state(self.layer_idx) if cache is not None else None
        signal = causal_conv1d_forward(self.conv1d, signal, cache, self.layer_idx, self.activation)
        signal = apply_mask_to_padding_states(signal.transpose(1, 2), attention_mask).transpose(1, 2)
        signal = signal.reshape(batch, self.n_mamba_heads, self.mamba_head_dim, length)
        gate = gate.reshape_as(signal)
        projected = torch.einsum("bhdt,hpd->bhtp", signal, self.x_proj_weight)
        dt, b, c = projected.split([self.time_step_rank, self.ssm_state_size, self.ssm_state_size], -1)
        dt = F.softplus(torch.einsum("bhtr,hdr->bhdt", dt, self.dt_proj_weight) + self.dt_proj_bias[..., None])
        outputs, states = [], []
        for h in range(self.n_mamba_heads):
            result, state = selective_scan(
                signal[:, h].float(),
                dt[:, h].float(),
                -self.A_log[h].float().exp(),
                b[:, h].float(),
                c[:, h].float(),
                self.D[h].float(),
                gate[:, h],
                None if previous is None else previous[:, h],
            )
            outputs.append(result)
            states.append(state)
        if cache is not None:
            cache.update_recurrent_state(torch.stack(states, 1), self.layer_idx)
        return self.out_proj(torch.cat(outputs, dim=1).transpose(1, 2).to(hidden_states.dtype))


class ZambaAttention(nn.Module):
    def __init__(self, config, layer_idx=None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.head_dim = config.attention_head_dim
        self.scaling = (self.head_dim / 2) ** -0.5
        self.is_causal = True
        size = config.attention_hidden_size
        self.q_proj = nn.Linear(size, config.num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(size, config.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(size, config.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=False)

    def forward(self, hidden_states, layer_idx, attention_mask=None, cache=None, position_embeddings=None, **kwargs):
        batch, length = hidden_states.shape[:2]
        q, k, v = (
            p(hidden_states).reshape(batch, length, -1, self.head_dim).transpose(1, 2)
            for p in (self.q_proj, self.k_proj, self.v_proj)
        )
        if position_embeddings is not None:
            q, k = mistral.apply_rotary_pos_emb(q, k, *position_embeddings)
        if cache is not None:
            k, v = cache.update(k, v, layer_idx)
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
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
        return self.o_proj(y.reshape(batch, length, -1)), weights


class ZambaMLP(mistral.MistralMLP):
    pass


class ZambaAttentionDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config):
        super().__init__()
        self.self_attn = ZambaAttention(config)
        self.feed_forward = ZambaMLP(config)
        self.input_layernorm = ZambaRMSNorm(config.attention_hidden_size, config.rms_norm_eps)
        self.pre_ff_layernorm = ZambaRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, hidden_states, layer_idx, attention_mask=None, cache=None, **kwargs):
        x, _ = self.self_attn(self.input_layernorm(hidden_states), layer_idx, attention_mask, cache, **kwargs)
        return self.feed_forward(self.pre_ff_layernorm(x))


class ZambaMambaDecoderLayer(GradientCheckpointingLayer):
    mixer_class = ZambaMambaMixer
    norm_class = ZambaRMSNorm

    def __init__(self, config, layer_idx):
        super().__init__()
        self.mamba = self.mixer_class(config, layer_idx)
        self.input_layernorm = self.norm_class(config.hidden_size, config.rms_norm_eps)

    def forward(self, hidden_states, attention_mask=None, cache=None, transformer_hidden_states=None, **kwargs):
        x = hidden_states if transformer_hidden_states is None else hidden_states + transformer_hidden_states
        y = self.mamba(self.input_layernorm(x), attention_mask=attention_mask, cache=cache)
        return hidden_states + y


class ZambaHybridLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.shared_transf = ZambaAttentionDecoderLayer(config)
        self.linear = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.mamba_decoder = ZambaMambaDecoderLayer(config, layer_idx)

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
        joined = torch.cat((hidden_states, original_hidden_states), -1)
        extra = self.shared_transf(joined, layer_idx, attention_mask=causal_mask, cache=cache, **kwargs)
        return self.mamba_decoder(
            hidden_states, attention_mask=attention_mask, cache=cache, transformer_hidden_states=self.linear(extra)
        )


class ZambaPreTrainedModel(mistral.MistralPreTrainedModel):
    # ``ZambaMambaMixer`` builds ``A_log`` from an explicit fp32 ``A`` and reads
    # it back as fp32; keep it fp32 under every half dtype (issue #6136).
    _keep_in_fp32_modules_strict = ["A_log"]

    config_class = ZambaConfig
    _no_split_modules = ["ZambaMambaDecoderLayer", "ZambaHybridLayer"]
    _can_record_outputs = {"hidden_states": ZambaMambaDecoderLayer, "attentions": ZambaAttention}


class ZambaModel(ZambaPreTrainedModel):
    recurrent_class = ZambaMambaDecoderLayer
    hybrid_class = ZambaHybridLayer
    norm_class = ZambaRMSNorm
    shared_name = "shared_transf"

    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList()
        hybrid = []
        for i, kind in enumerate(config.layers_block_type):
            if kind == "hybrid":
                self.layers.append(self.hybrid_class(config, i))
                hybrid.append(i)
            else:
                self.layers.append(self.recurrent_class(config, i))
        self.final_layernorm = self.norm_class(config.hidden_size, config.rms_norm_eps)
        if getattr(config, "use_mem_rope", False):
            self.rotary_emb = self.rotary_class(config)
        count = getattr(config, "num_mem_blocks", 1)
        self._tied_weights_keys = {
            f"layers.{i}.{self.shared_name}": f"layers.{hybrid[n % count]}.{self.shared_name}"
            for n, i in enumerate(hybrid)
            if n >= count
        }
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
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(x.size(1), device=x.device) + offset).unsqueeze(0)
        causal = create_causal_mask(self.config, x, attention_mask, cache, position_ids)
        recurrent = create_recurrent_attention_mask(self.config, x, attention_mask, cache)
        rotary = self.rotary_emb(x, position_ids) if hasattr(self, "rotary_emb") else None
        original = x
        for idx, layer in enumerate(self.layers):
            x = layer(
                x,
                original_hidden_states=original,
                attention_mask=recurrent,
                causal_mask=causal,
                layer_idx=idx,
                cache=cache,
                position_embeddings=rotary,
                **kwargs,
            )
        return BaseModelOutputWithPast(last_hidden_state=self.final_layernorm(x), cache=cache)


class ZambaForCausalLM(ZambaPreTrainedModel, mistral.MistralForCausalLM):
    decoder_class = ZambaModel


class ZambaForSequenceClassification(ZambaPreTrainedModel, mistral.MistralForSequenceClassification):
    decoder_class = ZambaModel
