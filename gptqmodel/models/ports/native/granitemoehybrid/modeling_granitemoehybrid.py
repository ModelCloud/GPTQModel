# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Granite hybrid decoder with shared and routed feed-forward branches."""


import torch
from torch import nn
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import MoeModelOutputWithPast
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.ssd_config import Zamba2MixerConfig

from ..granitemoe import modeling_granitemoe as granite
from ..zamba2.modeling_zamba2 import Zamba2MambaMixer, Zamba2RMSNormGated
from .configuration_granitemoehybrid import GraniteMoeHybridConfig


class GraniteMoeHybridRMSNorm(granite.GraniteMoeRMSNorm):
    pass


class GraniteMoeHybridRMSNormGated(Zamba2RMSNormGated):
    pass


class GraniteMoeHybridMambaLayer(Zamba2MambaMixer):
    def __init__(self, config, layer_idx):
        mixer = Zamba2MixerConfig(
            heads=config.mamba_n_heads, groups=config.mamba_n_groups, state_size=config.mamba_d_state,
            conv_kernel=config.mamba_d_conv, chunk_size=config.mamba_chunk_size,
            conv_bias=config.mamba_conv_bias, projection_bias=config.mamba_proj_bias,
        )
        self._init_mixer(layer_idx, mixer, hidden_size=config.hidden_size, inner=config.mamba_expand * config.hidden_size,
                         head_dim=config.mamba_d_head, time_step_min=0.0, activation=config.hidden_act)
        self.time_step_limit = tuple(config.time_step_limit or (0.0, float("inf")))
        self.norm = GraniteMoeHybridRMSNormGated(
            self.intermediate_size, self.intermediate_size // self.n_groups, eps=config.rms_norm_eps
        )


class GraniteMoeHybridAttention(granite.GraniteMoeAttention):
    pass


class GraniteMoeHybridRotaryEmbedding(granite.GraniteMoeRotaryEmbedding):
    pass


class GraniteMoeHybridTopKRouter(granite.GraniteMoeTopKRouter):
    pass


class GraniteMoeHybridExperts(granite.GraniteMoeExperts):
    pass


class GraniteMoeHybridMoE(granite.GraniteMoeMoE):
    experts_class = GraniteMoeHybridExperts
    router_class = GraniteMoeHybridTopKRouter


class GraniteMoeHybridMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.activation = ACT2FN[config.hidden_act]
        self.input_linear = nn.Linear(config.hidden_size, 2 * config.shared_intermediate_size, bias=False)
        self.output_linear = nn.Linear(config.shared_intermediate_size, config.hidden_size, bias=False)

    def forward(self, hidden_states):
        gate, value = self.input_linear(hidden_states).chunk(2, dim=-1)
        return self.output_linear(self.activation(gate) * value)


class GraniteMoeHybridDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.residual_multiplier = config.residual_multiplier
        self.input_layernorm = GraniteMoeHybridRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = GraniteMoeHybridRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.block_sparse_moe = GraniteMoeHybridMoE(config) if config.local_experts else None
        self.shared_mlp = GraniteMoeHybridMLP(config) if config.shared_intermediate_size else None
        if config.layer_types[layer_idx] == "full_attention":
            self.mamba = None
            self.self_attn = GraniteMoeHybridAttention(config, layer_idx)
        else:
            self.mamba = GraniteMoeHybridMambaLayer(config, layer_idx)

    def forward(self, hidden_states, attention_mask=None, position_embeddings=None, cache=None, **kwargs):
        x = self.input_layernorm(hidden_states)
        if self.mamba is not None:
            delta = self.mamba(x, cache=cache, attention_mask=attention_mask)
        else:
            delta, _ = self.self_attn(
                x, position_embeddings=position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs
            )
        residual = hidden_states + delta * self.residual_multiplier
        x = self.post_attention_layernorm(residual)
        update = self.block_sparse_moe(x) if self.block_sparse_moe is not None else 0
        if self.shared_mlp is not None:
            update = update + self.shared_mlp(x)
        return residual + update * self.residual_multiplier


class GraniteMoeHybridPreTrainedModel(granite.GraniteMoePreTrainedModel):
    config_class = GraniteMoeHybridConfig
    _no_split_modules = ["GraniteMoeHybridDecoderLayer"]
    _can_record_outputs = {
        "hidden_states": GraniteMoeHybridDecoderLayer,
        "attentions": GraniteMoeHybridAttention,
        "router_logits": OutputRecorder(GraniteMoeHybridTopKRouter, index=0),
    }


class GraniteMoeHybridModel(GraniteMoeHybridPreTrainedModel):
    output_class = MoeModelOutputWithPast

    def __init__(self, config):
        super().__init__(config)
        self.embedding_multiplier = config.embedding_multiplier
        self.embed_tokens = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(GraniteMoeHybridDecoderLayer(config, i) for i in range(config.layers_hidden))
        self.norm = GraniteMoeHybridRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = GraniteMoeHybridRotaryEmbedding(config) if config.position_embedding_type == "rope" else None
        self.gradient_checkpointing = False
        self.post_init()

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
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
        if (use_cache or cache is not None) and not getattr(self, "has_cache_layers", True):
            raise ValueError("get_seq_length requires an Attention or recurrent layer to track cached tokens")
        x = self.get_input_embeddings()(input_ids) if inputs_embeds is None else inputs_embeds
        x = x * getattr(self, "embedding_multiplier", 1.0)
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            start = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(x.size(1), device=x.device) + start).unsqueeze(0)
        rotations = self.rotary_emb(x, position_ids) if getattr(self, "rotary_emb", None) is not None else None
        masks = (
            attention_mask
            if isinstance(attention_mask, dict)
            else {
                "full_attention": create_causal_mask(self.config, x, attention_mask, cache, position_ids),
                "linear_attention": create_recurrent_attention_mask(self.config, x, attention_mask, cache),
            }
        )
        for idx, layer in enumerate(self.layers):
            x = layer(
                x,
                attention_mask=masks.get(self.config.layer_types[idx]),
                position_ids=position_ids,
                cache=cache,
                position_embeddings=rotations,
                use_cache=use_cache,
                **kwargs,
            )
        return self.output_class(last_hidden_state=self.norm(x), cache=cache)


class GraniteMoeHybridForCausalLM(GraniteMoeHybridPreTrainedModel, granite.GraniteMoeForCausalLM):
    model_class = GraniteMoeHybridModel


load_balancing_loss_func = granite.load_balancing_loss_func
