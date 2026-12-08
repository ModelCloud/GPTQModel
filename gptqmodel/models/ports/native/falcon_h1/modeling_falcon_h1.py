# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Falcon H1 parallel attention and selective state-space decoder."""

import torch
from torch import nn
from torch.nn import functional as F
from gptqmodel_torch.activations import ACT2FN
from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import (
    create_causal_mask,
    create_recurrent_attention_mask,
)
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
)
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, slice_logits_to_keep
from transformers.utils import can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from ..auto import NativePreTrainedModel
from ..falcon_mamba.modeling_falcon_mamba import causal_conv1d_forward
from ..gpt_neox.modeling_gpt_neox import apply_rotary_pos_emb
from ..llama.modeling_llama import (
    LlamaAttention,
    LlamaMLP,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
    eager_attention_forward,
)
from .configuration_falcon_h1 import FalconH1Config


def compute_mup_vector(config):
    width = config.mamba_d_ssm or config.mamba_expand * config.hidden_size
    group_size = config.mamba_n_groups * config.mamba_d_state
    lengths = (width, width, group_size, group_size, config.mamba_n_heads)
    return torch.cat(
        [torch.full((length,), float(factor)) for factor, length in zip(config.ssm_multipliers, lengths)]
    ).reshape(1, 1, -1)


class FalconH1RotaryEmbedding(LlamaRotaryEmbedding):
    pass


class FalconH1RMSNorm(LlamaRMSNorm):
    pass


class FalconH1Attention(LlamaAttention):
    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        def heads(proj):
            return proj(hidden_states).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

        q, k = apply_rotary_pos_emb(
            heads(self.q_proj), heads(self.k_proj) * self.config.key_multiplier, *position_embeddings
        )
        v = heads(self.v_proj)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        backend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        context, probs = backend(
            self,
            q,
            k,
            v,
            attention_mask,
            scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        return self.o_proj(context.flatten(-2)), probs


class FalconH1MLP(LlamaMLP):
    def forward(self, x):
        gate, down = self.config.mlp_multipliers
        return self.down_proj(self.act_fn(self.gate_proj(x) * gate) * self.up_proj(x)) * down


class FalconH1RMSNormGated(nn.Module):
    def __init__(self, width, group_size, eps, before):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.group_size = group_size
        self.eps = eps
        self.before = before

    def forward(self, x, z):
        gate = F.silu(z.float())
        v = x.float() if self.before else x.float() * gate
        groups = v.unflatten(-1, (-1, self.group_size))
        norm = (groups * (groups.square().mean(-1, keepdim=True) + self.eps).rsqrt()).flatten(-2)
        return (self.weight * norm * (gate if self.before else 1)).to(x.dtype)


def _segment_sums(decay):
    n = decay.size(-1)
    matrix = decay[..., None].expand(*decay.shape, n).tril(-1).cumsum(-2)
    return matrix.masked_fill(torch.ones((n, n), device=decay.device, dtype=torch.bool).triu(1), -torch.inf)


def _scan(signal, dt, b, c, module, initial):
    batch, length, heads, head_dim = signal.shape
    width = module.chunk_size
    if length == 1 and initial is not None:
        delta = F.softplus(dt[:, 0, :, None].float().expand(-1, -1, head_dim) + module.dt_bias.float()[:, None]).clamp(
            *module.time_step_limit
        )
        x = signal[:, 0].float()
        b, c = (v[:, 0].float().repeat_interleave(heads // v.size(-2), dim=1) for v in (b, c))
        transition = (
            delta[..., None] * (-module.A_log.float().exp())[:, None, None].expand(-1, head_dim, module.ssm_state_size)
        ).exp()
        injection = delta[..., None] * b[:, :, None, :] * x[..., None]
        state = initial * transition + injection
        y = (state @ c[..., None]).squeeze(-1) + module.D[None, :, None] * x
        return y[:, None], state
    pad = (-length) % width
    steps = F.softplus(dt.float() + module.dt_bias.float()).clamp(*module.time_step_limit)
    steps = F.pad(steps, (0, 0, 0, pad)).reshape(batch, -1, width, heads)
    decay = (steps * -module.A_log.float().exp()).permute(0, 3, 1, 2)
    x = F.pad(signal.float(), (0, 0, 0, 0, 0, pad)).reshape(batch, -1, width, heads, head_dim)
    xdt = x * steps[..., None]
    groups = b.size(-2)
    b, c = (
        F.pad(v.float().repeat_interleave(heads // groups, dim=-2), (0, 0, 0, 0, 0, pad)).reshape(
            batch, -1, width, heads, v.size(-1)
        )
        for v in (b, c)
    )
    kernel = torch.einsum("bcthn,bcshn->bchts", c, b)
    transition = _segment_sums(decay).exp().permute(0, 2, 1, 3, 4)
    within = torch.einsum("bchts,bcshp->bcthp", kernel * transition, xdt)
    cumulative = decay.cumsum(-1)
    propagation = (cumulative[..., -1:] - cumulative).exp().permute(0, 2, 3, 1)
    ends = torch.einsum("bcshn,bcshp->bchpn", b * propagation[..., None], xdt)
    if initial is None:
        initial = torch.zeros_like(ends[:, :1])
    else:
        initial = initial[:, None]
    all_states = torch.cat((initial, ends), dim=1)
    bridges = _segment_sums(F.pad(cumulative[..., -1], (1, 0))).exp()
    boundary = torch.einsum("bhcs,bshpn->bchpn", bridges, all_states)
    across = torch.einsum("bcthn,bchpn->bcthp", c, boundary[:, :-1]) * cumulative.exp().permute(0, 2, 3, 1)[..., None]
    out = within + across + x * module.D.float()[None, None, None, :, None]
    return out.flatten(1, 2)[:, :length], boundary[:, -1]


class FalconH1Mixer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_heads = config.mamba_n_heads
        self.head_dim = config.mamba_d_head
        self.intermediate_size = self.num_heads * self.head_dim
        self.n_groups = config.mamba_n_groups
        self.ssm_state_size = config.mamba_d_state
        self.groups_time_state_size = self.n_groups * self.ssm_state_size
        self.conv_dim = self.intermediate_size + 2 * self.groups_time_state_size
        self.chunk_size = config.mamba_chunk_size
        self.time_step_limit = config.time_step_limit
        self.dt_bias = nn.Parameter(torch.ones(self.num_heads))
        self.A_log = nn.Parameter(torch.arange(1, self.num_heads + 1, dtype=torch.float32).log())
        self.D = nn.Parameter(torch.ones(self.num_heads))
        self.register_buffer("mup_vector", compute_mup_vector(config), persistent=False)
        self.act = ACT2FN[config.hidden_act]
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            config.mamba_d_conv,
            groups=self.conv_dim,
            padding=config.mamba_d_conv - 1,
            bias=config.mamba_conv_bias,
        )
        self.in_proj = nn.Linear(
            config.hidden_size, self.intermediate_size + self.conv_dim + self.num_heads, bias=config.mamba_proj_bias
        )
        self.norm = (
            FalconH1RMSNormGated(
                self.intermediate_size,
                self.intermediate_size // self.n_groups,
                config.rms_norm_eps,
                config.mamba_norm_before_gate,
            )
            if config.mamba_rms_norm
            else nn.Identity()
        )
        self.out_proj = nn.Linear(self.intermediate_size, config.hidden_size, bias=config.projectors_bias)

    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        x = hidden_states
        if attention_mask is not None:
            x = x * attention_mask[..., None].to(x.dtype)
        packed = self.in_proj(x * self.config.ssm_in_multiplier) * self.mup_vector.to(x.dtype)
        gate, source, dt = packed.split((self.intermediate_size, self.conv_dim, self.num_heads), -1)
        initial = cache.get_recurrent_state(self.layer_idx) if cache is not None else None
        conv = causal_conv1d_forward(
            self.conv1d, source.transpose(1, 2), cache, self.layer_idx, self.config.hidden_act
        ).transpose(1, 2)
        if attention_mask is not None:
            conv = conv * attention_mask[..., None].to(conv.dtype)
        signal, b, c = conv.split(
            (self.intermediate_size, self.groups_time_state_size, self.groups_time_state_size), -1
        )
        signal = signal.unflatten(-1, (self.num_heads, self.head_dim))
        b, c = (v.unflatten(-1, (self.n_groups, self.ssm_state_size)) for v in (b, c))
        y, state = _scan(signal, dt, b, c, self, initial)
        if cache is not None:
            cache.update_recurrent_state(state, self.layer_idx)
        y = y.flatten(-2).to(x.dtype)
        y = self.norm(y, gate) if self.config.mamba_rms_norm else y * F.silu(gate)
        return self.out_proj(y)


class FalconH1DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, index):
        super().__init__()
        self.config = config
        self.feed_forward = FalconH1MLP(config)
        self.mamba = FalconH1Mixer(config, index)
        self.self_attn = FalconH1Attention(config, index)
        self.input_layernorm = FalconH1RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.pre_ff_layernorm = FalconH1RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        mamba_attention_mask=None,
        position_ids=None,
        cache=None,
        use_cache=False,
        position_embeddings=None,
        **kwargs,
    ):
        x = self.input_layernorm(hidden_states)
        ssm = self.mamba(x, cache=cache, attention_mask=mamba_attention_mask)
        attn, _ = self.self_attn(
            x * self.config.attention_in_multiplier, position_embeddings, attention_mask, cache, **kwargs
        )
        residual = hidden_states + (ssm * self.config.ssm_out_multiplier + attn * self.config.attention_out_multiplier)
        return residual + self.feed_forward(self.pre_ff_layernorm(residual))


class FalconH1PreTrainedModel(NativePreTrainedModel):
    config_class = FalconH1Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["FalconH1DecoderLayer"]
    _keep_in_fp32_modules_strict = ["A_log"]
    _supports_sdpa = True
    _supports_attention_backend = True
    _can_record_outputs = {"hidden_states": FalconH1DecoderLayer, "attentions": FalconH1Attention}

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, FalconH1Mixer):
            with torch.no_grad():
                module.A_log.copy_(torch.arange(1, module.num_heads + 1, device=module.A_log.device).float().log())
                nn.init.ones_(module.D)
                nn.init.ones_(module.dt_bias)
                module.mup_vector.copy_(compute_mup_vector(module.config))


class FalconH1Model(FalconH1PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.layers = nn.ModuleList(FalconH1DecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.final_layernorm = FalconH1RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = FalconH1RotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()

    @deprecate_kwarg("past_key_values", version="5.30", new_name="cache")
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
            raise ValueError("Provide exactly one of input_ids and inputs_embeds.")
        x = (
            self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        ) * self.config.embedding_multiplier
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            position_ids = (
                torch.arange(x.size(1), device=x.device) + (cache.get_seq_length() if cache is not None else 0)
            ).unsqueeze(0)
        mask = create_causal_mask(self.config, x, attention_mask, cache, position_ids)
        ssm_mask = create_recurrent_attention_mask(self.config, x, attention_mask, cache)
        rotations = self.rotary_emb(x, position_ids)
        for layer in self.layers:
            x = layer(
                x,
                attention_mask=mask,
                mamba_attention_mask=ssm_mask,
                position_embeddings=rotations,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )
        return BaseModelOutputWithPast(last_hidden_state=self.final_layernorm(x), cache=cache)


class FalconH1ForCausalLM(FalconH1PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = FalconH1Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    @deprecate_kwarg("past_key_values", version="5.30", new_name="cache")
    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ):
        result = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        logits = (
            self.lm_head(slice_logits_to_keep(result.last_hidden_state, logits_to_keep))
            * self.config.lm_head_multiplier
        )
        loss = (
            None
            if labels is None
            else self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)
        )
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=result.cache,
            hidden_states=result.hidden_states,
            attentions=result.attentions,
        )


__all__ = ["FalconH1Model", "FalconH1ForCausalLM", "FalconH1PreTrainedModel"]
