# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import math
from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F
from transformers import initialization as init
from transformers.cache_utils import DynamicCache
from transformers.core_model_loading import Concatenate, MergeModulelist, WeightConverter
from transformers.generation import GenerationMixin
from transformers.integrations import use_experts_implementation
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import MoeCausalLMOutputWithPast, MoeModelOutputWithPast, TokenClassifierOutput
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from transformers.utils import can_return_tuple
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

from gptqmodel_torch.activations import ACT2FN

from ..native.lfm3.modeling_lfm3 import Lfm3RotaryEmbedding
from ..native.llama.modeling_llama import apply_rotary_pos_emb, eager_attention_forward
from .configuration import BeamConfig


class BeamRMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        value = x.float()
        normalized = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.eps)
        return (normalized * self.weight.float()).to(x.dtype)


class BeamAttention(nn.Module):
    def __init__(self, c, index):
        super().__init__()
        self.config = c
        self.layer_idx = index
        self.head_dim = c.head_dim
        self.num_key_value_groups = c.num_attention_heads // c.num_key_value_heads
        self.scaling = c.head_dim ** -0.5
        self.is_causal = True
        self.sliding_window = c.sliding_window if c.layer_types[index] == "sliding_attention" else None
        q_width = c.num_attention_heads * c.head_dim
        kv_width = c.num_key_value_heads * c.head_dim
        self.q_proj = nn.Linear(c.hidden_size, q_width, bias=c.attention_bias)
        self.k_proj = nn.Linear(c.hidden_size, kv_width, bias=c.attention_bias)
        self.v_proj = nn.Linear(c.hidden_size, kv_width, bias=c.attention_bias)
        self.o_proj = nn.Linear(q_width, c.hidden_size, bias=c.attention_bias)
        self.gate_proj = nn.Linear(c.hidden_size, q_width, bias=False)
        self.gate_bias = nn.Parameter(torch.zeros(c.num_attention_heads))
        self.q_norm = BeamRMSNorm(c.head_dim, eps=c.rms_norm_eps)
        self.k_norm = BeamRMSNorm(c.head_dim, eps=c.rms_norm_eps)

    def forward(self, x, attention_mask, positions, cache=None, **kwargs):
        b, t, _ = x.shape

        def heads(linear):
            return linear(x).view(b, t, -1, self.head_dim).transpose(1, 2)

        q = self.q_norm(heads(self.q_proj))
        k = self.k_norm(heads(self.k_proj))
        v = heads(self.v_proj)
        if isinstance(positions, tuple):
            q, k = apply_rotary_pos_emb(q.float(), k.float(), *positions)
            q, k = q.to(v.dtype), k.to(v.dtype)
        else:
            q = (q.float() * positions).to(v.dtype)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        fn = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        attended, weights = fn(self, q, k, v, attention_mask, scaling=self.scaling, sliding_window=self.sliding_window,
                               dropout=self.config.attention_dropout if self.training else 0.0, **kwargs)
        gate = self.gate_proj(x).view_as(attended) + self.gate_bias[:, None]
        return self.o_proj((attended * gate.sigmoid()).reshape(b, t, -1)), weights


class DenseMLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.up_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.down_proj = nn.Linear(c.intermediate_size, c.hidden_size, bias=False)
        self.act_fn = ACT2FN[c.hidden_act]

    def forward(self, x):
        product = self.act_fn(self.gate_proj(x).float()) * self.up_proj(x).float()
        return self.down_proj(product.to(x.dtype))


class Router(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.weight = nn.Parameter(torch.zeros(c.num_experts, c.hidden_size, dtype=torch.float32))
        self.register_buffer("e_score_correction_bias", torch.zeros(c.num_experts, dtype=torch.float32))

    def forward(self, x):
        c = self.config
        logits = F.linear(x.float(), self.weight.float())
        scores = logits.sigmoid()
        choices = (scores + self.e_score_correction_bias).reshape(x.size(0), c.n_group, -1)
        best = choices.topk(min(2, choices.size(-1)), dim=-1).values.sum(-1)
        groups = best.topk(c.topk_group, sorted=False).indices
        keep = torch.zeros_like(best, dtype=torch.bool).scatter_(1, groups, True)
        selected = choices.masked_fill(~keep.unsqueeze(-1), -torch.inf).flatten(1)
        indices = selected.topk(c.num_experts_per_tok, sorted=False).indices
        weights = scores.gather(1, indices)
        if c.norm_topk_prob:
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-20)
        return logits, weights, indices


@use_experts_implementation
class Experts(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.num_experts = c.num_experts
        self.gate_up_proj = nn.Parameter(torch.empty(c.num_experts, 2 * c.moe_intermediate_size, c.hidden_size))
        self.down_proj = nn.Parameter(torch.empty(c.num_experts, c.hidden_size, c.moe_intermediate_size))
        self.act_fn = ACT2FN[c.hidden_act]

    def _forward_routed(self, x, indices, weights):
        out = torch.zeros_like(x, dtype=torch.float32)
        for expert in indices.unique():
            token, slot = (indices == expert).nonzero(as_tuple=True)
            block = self._modules.get(str(expert.item()))
            if block is None:
                gate, up = F.linear(x[token], self.gate_up_proj[expert]).chunk(2, -1)
            else:
                gate, up = block.gate_proj(x[token]), block.up_proj(x[token])
            product = self.act_fn(gate.float()) * up.float()
            product = product.to(x.dtype)
            projected = F.linear(product, self.down_proj[expert]) if block is None else block.down_proj(product)
            out.index_add_(0, token, projected.float() * weights[token, slot, None])
        return out.to(x.dtype)


    forward = _forward_routed


class SparseMLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate = Router(c)
        self.experts = Experts(c)
        self.scale = c.routed_scaling_factor

    def forward(self, x):
        flat = x.reshape(-1, x.size(-1))
        _, weights, indices = self.gate(flat)
        # Beam accumulates contributions in FP32 in both fused and per-expert layouts.
        return self.experts._forward_routed(flat, indices, weights).reshape_as(x) * self.scale


class BeamLayer(GradientCheckpointingLayer):
    def __init__(self, c, index):
        super().__init__()
        self.index = index
        self.self_attn = BeamAttention(c, index)
        self.mlp = DenseMLP(c) if c.mlp_layer_types[index] == "dense" else SparseMLP(c)
        self.input_layernorm = BeamRMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.post_attention_layernorm = BeamRMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.pre_feedforward_layernorm = BeamRMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.post_feedforward_layernorm = BeamRMSNorm(c.hidden_size, eps=c.rms_norm_eps)

    @staticmethod
    def add_contribution(stream, update, count):
        return stream * math.sqrt((count - 1) / count) + update * (1 / math.sqrt(count))

    def forward(self, x, attention_mask, positions, cache=None, **kwargs):
        attn, _ = self.self_attn(self.input_layernorm(x), attention_mask, positions, cache, **kwargs)
        count = 2 + self.index * 2
        x = self.add_contribution(x, self.post_attention_layernorm(attn), count)
        update = self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(x)))
        return self.add_contribution(x, update, count + 1)


class BeamPreTrainedModel(PreTrainedModel):
    config_class = BeamConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _no_split_modules = ["BeamLayer"]
    _keep_in_fp32_modules_strict = ["mlp.gate.weight", "e_score_correction_bias"]
    _can_record_outputs = {"hidden_states": BeamLayer, "attentions": BeamAttention,
                           "router_logits": OutputRecorder(Router, index=0)}

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Experts):
            init.normal_(module.gate_up_proj, std=self.config.initializer_range)
            init.normal_(module.down_proj, std=self.config.initializer_range)
        elif isinstance(module, BeamRMSNorm):
            init.ones_(module.weight)
        elif isinstance(module, Router):
            init.normal_(module.weight, std=self.config.initializer_range)
            init.zeros_(module.e_score_correction_bias)
        elif isinstance(module, Lfm3RotaryEmbedding):
            # Frequencies are nonpersistent; reconstruct them when loading from meta.
            initialized = Lfm3RotaryEmbedding(module.config)
            for name, value in initialized.named_buffers():
                init.copy_(getattr(module, name), value)
        elif isinstance(module, BeamAttention):
            init.zeros_(module.gate_bias)

    @staticmethod
    def _load_pretrained_model(model, state_dict, checkpoint_files, load_config, expected_keys=None):
        # Iris stores separate expert projections. Pack experts in checkpoint index order.
        mappings = list(load_config.weight_mapping or [])
        mappings.extend([
            WeightConverter(
                source_patterns=["mlp.experts.*.gate_proj.weight", "mlp.experts.*.up_proj.weight"],
                target_patterns="mlp.experts.gate_up_proj",
                operations=[MergeModulelist(dim=0), Concatenate(dim=1)],
            ),
            WeightConverter(
                source_patterns="mlp.experts.*.down_proj.weight",
                target_patterns="mlp.experts.down_proj",
                operations=[MergeModulelist(dim=0)],
            ),
        ])
        return PreTrainedModel._load_pretrained_model(model, state_dict, checkpoint_files,
                                                     replace(load_config, weight_mapping=mappings), expected_keys)


class BeamModel(BeamPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(BeamLayer(config, i) for i in range(config.num_hidden_layers))
        self.norm = BeamRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Lfm3RotaryEmbedding(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                use_cache=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide exactly one of input_ids and inputs_embeds")
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(x.size(1), device=x.device) + offset).unsqueeze(0)
        masks = attention_mask
        if not isinstance(masks, dict):
            args = {"config": self.config, "inputs_embeds": x, "position_ids": position_ids,
                    "attention_mask": attention_mask, "cache": cache}
            creators = {"full_attention": create_causal_mask, "sliding_attention": create_sliding_window_causal_mask}
            masks = {kind: creators[kind](**args) for kind in set(self.config.layer_types)}
        positions = {}
        for kind in set(self.config.layer_types):
            if self.config.rope_parameters.get(kind):
                positions[kind] = self.rotary_emb(x, position_ids, kind)
            else:
                positions[kind] = (1 + (position_ids[:, None, :, None].float() + 1) / 2048) ** 0.1
        for layer, kind in zip(self.layers, self.config.layer_types, strict=True):
            x = layer(x, attention_mask=masks[kind], positions=positions[kind], cache=cache, **kwargs)
        return MoeModelOutputWithPast(last_hidden_state=self.norm(x), cache=cache)


class BeamForTokenClassification(BeamPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.model = BeamModel(config)
        dropout = getattr(config, "classifier_dropout", None)
        if dropout is None:
            dropout = getattr(config, "hidden_dropout", None)
        self.dropout = nn.Dropout(0.1 if dropout is None else dropout)
        self.score = nn.Linear(config.hidden_size, config.num_labels, bias=getattr(config, "token_classification_bias", True))
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                labels=None, use_cache=None, **kwargs):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                         cache=cache, inputs_embeds=inputs_embeds, use_cache=use_cache, return_dict=True, **kwargs)
        logits = self.score(self.dropout(out.last_hidden_state))
        loss = self.loss_function(logits, labels, self.config) if labels is not None else None
        return TokenClassifierOutput(logits=logits, loss=loss, hidden_states=out.hidden_states, attentions=out.attentions)


class BeamForCausalLM(BeamPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config):
        if config.architectures and "BeamForCausalLM" not in config.architectures:
            declared = ", ".join(config.architectures)
            raise ValueError(f"Beam causal loading requires a BeamForCausalLM checkpoint. This checkpoint declares {declared}.")
        super().__init__(config)
        self.model = BeamModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                labels=None, use_cache=None, logits_to_keep=0, **kwargs):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, cache=cache,
                         inputs_embeds=inputs_embeds, use_cache=use_cache, return_dict=True, **kwargs)
        rows = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(out.last_hidden_state[:, rows]).float()
        cap = self.config.final_logit_softcapping
        if cap:
            logits = (logits / cap).tanh() * cap
        loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size,
                                  **kwargs) if labels is not None else None
        return MoeCausalLMOutputWithPast(loss=loss, logits=logits, cache=out.cache, hidden_states=out.hidden_states,
                                         attentions=out.attentions, router_logits=out.router_logits)
