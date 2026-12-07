# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4 multi-stream decoder with compressed sparse attention."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin
from transformers.integrations.moe import use_experts_implementation
from transformers.masking_utils import (
    create_compression_mask,
    create_sliding_window_causal_mask,
)
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import (
    MoeCausalLMOutputWithPast,
    MoeModelOutputWithPast,
)
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, slice_logits_to_keep
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import can_return_tuple, merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

from gptqmodel_torch import deepseek_v4_ops as ops
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.deepseek_v4_ops import (
    DeepseekV4GroupedLinear as DeepseekV4GroupedLinear,
)
from gptqmodel_torch.deepseek_v4_ops import (
    DeepseekV4HashRouter as DeepseekV4HashRouter,
)
from gptqmodel_torch.deepseek_v4_ops import (
    DeepseekV4HyperConnection as DeepseekV4HyperConnection,
)
from gptqmodel_torch.deepseek_v4_ops import (
    DeepseekV4HyperHead as DeepseekV4HyperHead,
)
from gptqmodel_torch.deepseek_v4_ops import (
    DeepseekV4IndexerScorer as DeepseekV4IndexerScorer,
)
from gptqmodel_torch.deepseek_v4_ops import (
    DeepseekV4MLP as DeepseekV4MLP,
)
from gptqmodel_torch.deepseek_v4_ops import (
    DeepseekV4RMSNorm as DeepseekV4RMSNorm,
)
from gptqmodel_torch.deepseek_v4_ops import (
    DeepseekV4TopKRouter as DeepseekV4TopKRouter,
)
from gptqmodel_torch.deepseek_v4_ops import (
    DeepseekV4UnweightedRMSNorm as DeepseekV4UnweightedRMSNorm,
)
from gptqmodel_torch.deepseek_v4_ops import (
    _Compression as _Compression,
)
from gptqmodel_torch.deepseek_v4_ops import (
    _rotate as _rotate,
)
from gptqmodel_torch.deepseek_v4_ops import (
    _Router as _Router,
)
from gptqmodel_torch.deepseek_v4_ops import (
    eager_attention_forward as eager_attention_forward,
)

from ..auto import NativePreTrainedModel
from ..mixtral.modeling_mixtral import load_balancing_loss_func
from .configuration_deepseek_v4 import DeepseekV4Config


class DeepseekV4RotaryEmbedding(nn.Module):
    def __init__(self, config, device=None):
        super().__init__()
        self.config = config
        self.rope_type = {}
        self.max_seq_len_cached = self.original_max_seq_len = config.max_position_embeddings
        for layer_type, params in config.rope_parameters.items():
            self.rope_type[layer_type] = params["rope_type"]
            init = ROPE_INIT_FUNCTIONS.get(params["rope_type"], self.compute_default_rope_parameters)
            freq, scale = init(config, device=device, layer_type=layer_type)
            self.register_buffer(layer_type + "_inv_freq", freq, persistent=False)
            self.register_buffer(layer_type + "_original_inv_freq", freq.clone(), persistent=False)
            setattr(self, layer_type + "_attention_scaling", scale)

    @staticmethod
    def compute_default_rope_parameters(config, device=None, seq_len=None, layer_type=None):
        width = config.qk_rope_head_dim
        return 1 / config.rope_parameters[layer_type]["rope_theta"] ** (
            torch.arange(0, width, 2, device=device).float() / width
        ), 1.0

    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, x, position_ids, layer_type):
        freq = getattr(self, layer_type + "_inv_freq")
        scale = getattr(self, layer_type + "_attention_scaling")
        phase = position_ids.float().unsqueeze(-1) * freq.float()
        phase = phase.repeat_interleave(2, dim=-1)
        return (phase.cos() * scale).to(x.dtype), (phase.sin() * scale).to(x.dtype)


@use_experts_implementation
class DeepseekV4Experts(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.limit = config.swiglu_limit
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
        self.act_fn = ACT2FN[config.hidden_act]

    def _apply_gate(self, gate_up):
        gate, up = gate_up.chunk(2, dim=-1)
        return self.act_fn(gate.clamp(max=self.limit)) * up.clamp(-self.limit, self.limit)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        result = torch.zeros_like(hidden_states)
        for i in range(self.num_experts):
            slots, rows = torch.where(top_k_index.T == i)
            gate, up = F.linear(hidden_states[rows], self.gate_up_proj[i]).chunk(2, dim=-1)
            feed = self.act_fn(gate.clamp(max=self.limit)) * up.clamp(-self.limit, self.limit)
            out = F.linear(feed, self.down_proj[i]) * top_k_weights[rows, slots, None]
            result.index_add_(0, rows, out.to(result.dtype))
        return result


class DeepseekV4SparseMoeBlock(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.is_hash = config.mlp_layer_types[layer_idx] == "hash_moe"
        self.gate = (DeepseekV4HashRouter if self.is_hash else DeepseekV4TopKRouter)(config)
        self.experts = DeepseekV4Experts(config)
        self.shared_experts = DeepseekV4MLP(config)

    def forward(self, hidden_states, input_ids=None):
        logits, weights, ids = self.gate(hidden_states, input_ids) if self.is_hash else self.gate(hidden_states)
        selected = self.experts(hidden_states.flatten(0, 1), ids, weights)
        return self.shared_experts(hidden_states) + selected.reshape_as(hidden_states)


class DeepseekV4Indexer(ops.DeepseekV4Indexer):
    rotary_class = DeepseekV4RotaryEmbedding


class DeepseekV4Compressor(ops.DeepseekV4Compressor):
    rotary_class = DeepseekV4RotaryEmbedding
    indexer_class = DeepseekV4Indexer


class DeepseekV4Attention(ops.V4AttentionForward, nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.rope_layer_type = "main" if self.layer_type == "sliding_attention" else "compress"
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.scaling = self.head_dim**-0.5
        self.sinks = nn.Parameter(torch.zeros(self.num_heads))
        self.q_a_proj = nn.Linear(config.hidden_size, config.q_lora_rank, bias=config.attention_bias)
        self.q_a_norm = DeepseekV4RMSNorm(config.q_lora_rank, config.rms_norm_eps)
        self.q_b_proj = nn.Linear(config.q_lora_rank, self.num_heads * self.head_dim, bias=False)
        self.q_b_norm = DeepseekV4UnweightedRMSNorm(config.rms_norm_eps)
        self.kv_proj = nn.Linear(config.hidden_size, self.head_dim, bias=config.attention_bias)
        self.kv_norm = DeepseekV4RMSNorm(self.head_dim, config.rms_norm_eps)
        self.o_a_proj = DeepseekV4GroupedLinear(config)
        self.o_b_proj = nn.Linear(config.o_groups * config.o_lora_rank, config.hidden_size, bias=False)
        if self.layer_type != "sliding_attention":
            self.compressor = DeepseekV4Compressor(config, layer_idx)

    def get_attention(self):
        return ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)


class DeepseekV4DecoderLayer(ops.V4LayerForward, GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = DeepseekV4Attention(config, layer_idx)
        self.mlp = DeepseekV4SparseMoeBlock(config, layer_idx)
        self.input_layernorm = DeepseekV4RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = DeepseekV4RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attn_hc = DeepseekV4HyperConnection(config)
        self.ffn_hc = DeepseekV4HyperConnection(config)

class DeepseekV4PreTrainedModel(NativePreTrainedModel):
    _keep_in_fp32_modules = [
        "self_attn.compressor.kv_proj",
        "self_attn.compressor.gate_proj",
        "self_attn.compressor.indexer.kv_proj",
        "self_attn.compressor.indexer.gate_proj",
        "self_attn.compressor.indexer.scorer.weights_proj",
    ]
    _keep_in_fp32_modules_strict = [
        "attn_hc",
        "ffn_hc",
        "hc_head",
        "sinks",
        "position_bias",
        "e_score_correction_bias",
        "q_a_norm",
        "kv_norm",
        "input_layernorm",
        "post_attention_layernorm",
        "norm",
    ]
    config_class = DeepseekV4Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["DeepseekV4DecoderLayer"]
    _can_record_outputs = {
        "hidden_states": DeepseekV4DecoderLayer,
        "attentions": DeepseekV4Attention,
        "router_logits": OutputRecorder(DeepseekV4TopKRouter, index=0),
    }
    _can_set_experts_implementation_cached_value = True

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, DeepseekV4RotaryEmbedding):
            for kind, params in module.config.rope_parameters.items():
                buffer = getattr(module, kind + "_inv_freq")
                initialize = ROPE_INIT_FUNCTIONS.get(params["rope_type"], module.compute_default_rope_parameters)
                freq, _ = initialize(module.config, device=buffer.device, layer_type=kind)
                buffer.copy_(freq)
                getattr(module, kind + "_original_inv_freq").copy_(freq)
        if isinstance(
            module,
            (DeepseekV4Experts, _Router, DeepseekV4HyperHead, DeepseekV4HyperConnection, DeepseekV4GroupedLinear),
        ):
            for k, p in module.named_parameters(recurse=False):
                if k in {"scale", "hc_scale"}:
                    nn.init.ones_(p)
                elif k in {"base", "hc_base"}:
                    nn.init.zeros_(p)
                else:
                    nn.init.normal_(p, std=self.config.initializer_range)


class DeepseekV4Model(DeepseekV4PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.layers = nn.ModuleList(DeepseekV4DecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.norm = DeepseekV4RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = DeepseekV4RotaryEmbedding(config)
        self.hc_head = DeepseekV4HyperHead(config)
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
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            if isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2:
                position_ids = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)[:, -x.size(1) :]
            else:
                position_ids = (torch.arange(x.size(1), device=x.device) + offset).unsqueeze(0)
        if not isinstance(attention_mask, dict):
            masks = {
                "sliding_attention": create_sliding_window_causal_mask(
                    self.config, x, attention_mask, cache, position_ids
                )
            }
            if any(t != "sliding_attention" for t in self.config.layer_types):
                masks["compression"] = create_compression_mask(self.config, x, attention_mask, cache)
        else:
            masks = attention_mask
        angles = {kind: self.rotary_emb(x, position_ids, kind) for kind in self.config.rope_parameters}
        streams = x.unsqueeze(-2).expand(*x.shape[:2], self.config.hc_mult, x.size(-1))
        for layer in self.layers:
            streams = layer(
                streams,
                input_ids=input_ids,
                attention_mask=masks,
                position_ids=position_ids,
                cache=cache,
                position_embeddings=angles,
                **kwargs,
            )
        return MoeModelOutputWithPast(last_hidden_state=self.norm(self.hc_head(streams)), cache=cache)


class DeepseekV4ForCausalLM(DeepseekV4PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = DeepseekV4Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    @deprecate_kwarg("past_key_values", version="5.30", new_name="cache")
    @merge_with_config_defaults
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
        output_router_logits=None,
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
            output_router_logits=output_router_logits,
            **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(result.last_hidden_state, logits_to_keep))
        loss = (
            None
            if labels is None
            else self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)
        )
        aux = None
        if output_router_logits:
            aux = load_balancing_loss_func(
                result.router_logits, self.config.n_routed_experts, self.config.num_experts_per_tok, attention_mask
            )
            if loss is not None:
                loss = loss + aux * self.config.router_aux_loss_coef
        return MoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=aux,
            logits=logits,
            cache=result.cache,
            hidden_states=result.hidden_states,
            attentions=result.attentions,
            router_logits=result.router_logits,
        )


__all__ = ["DeepseekV4Model", "DeepseekV4PreTrainedModel", "DeepseekV4ForCausalLM"]
