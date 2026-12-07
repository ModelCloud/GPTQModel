# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4 multi-stream decoder with compressed sparse attention."""

import torch
from torch import nn
from torch.nn import functional as F
from gptqmodel_torch.activations import ACT2FN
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

from ..auto import NativePreTrainedModel
from ..mixtral.modeling_mixtral import load_balancing_loss_func
from .configuration_deepseek_v4 import DeepseekV4Config


class DeepseekV4UnweightedRMSNorm(nn.Module):
    def __init__(self, eps):
        super().__init__()
        self.variance_epsilon = eps

    def forward(self, x):
        v = x.float()
        return (v * (v.square().mean(-1, keepdim=True) + self.variance_epsilon).rsqrt()).to(x.dtype)


class DeepseekV4RMSNorm(DeepseekV4UnweightedRMSNorm):
    def __init__(self, width, eps):
        super().__init__(eps)
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, hidden_states):
        return (self.weight * super().forward(hidden_states)).to(hidden_states.dtype)


class DeepseekV4HyperConnection(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hc_mult = m = config.hc_mult
        self.hc_eps = config.hc_eps
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.fn = nn.Parameter(torch.empty(m * (m + 2), m * config.hidden_size))
        self.base = nn.Parameter(torch.zeros(m * (m + 2)))
        self.scale = nn.Parameter(torch.ones(3))
        self.input_norm = DeepseekV4UnweightedRMSNorm(config.rms_norm_eps)

    def forward(self, hidden_streams):
        m = self.hc_mult
        mixes = F.linear(self.input_norm(hidden_streams.flatten(-2).float()), self.fn.float())
        pre, post, mix = mixes.split((m, m, m * m), -1)
        pre_b, post_b, mix_b = self.base.split((m, m, m * m))
        pre = (pre * self.scale[0] + pre_b).sigmoid() + self.hc_eps
        post = (post * self.scale[1] + post_b).sigmoid() * 2
        mix = (mix * self.scale[2] + mix_b).unflatten(-1, (m, m)).softmax(-1) + self.hc_eps
        mix = mix / (mix.sum(dim=-2, keepdim=True) + self.hc_eps)
        for _ in range(self.hc_sinkhorn_iters - 1):
            mix = mix / (mix.sum(dim=-1, keepdim=True) + self.hc_eps)
            mix = mix / (mix.sum(dim=-2, keepdim=True) + self.hc_eps)
        return post, mix, (pre[..., None] * hidden_streams).sum(-2).to(hidden_streams.dtype)

    @staticmethod
    def combine(residual, branch, post, mix):
        updated = post.unsqueeze(-1) * branch.unsqueeze(-2) + mix.transpose(-1, -2) @ residual.float()
        return updated.to(residual.dtype)


class DeepseekV4HyperHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hc_fn = nn.Parameter(torch.empty(config.hc_mult, config.hc_mult * config.hidden_size))
        self.hc_base = nn.Parameter(torch.zeros(config.hc_mult))
        self.hc_scale = nn.Parameter(torch.ones(1))
        self.eps = config.hc_eps
        self.input_norm = DeepseekV4UnweightedRMSNorm(config.rms_norm_eps)

    def forward(self, x):
        logits = F.linear(self.input_norm(x.flatten(-2).float()), self.hc_fn.float())
        pre = (logits * self.hc_scale + self.hc_base).sigmoid() + self.eps
        return (x * pre[..., None]).sum(-2).to(x.dtype)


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


def _rotate(x, angles, inverse=False):
    cos, sin = angles
    if x.ndim == 4:
        cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
    width = cos.shape[-1]
    vals = x[..., -width:]
    turn = torch.stack((-vals[..., 1::2], vals[..., 0::2]), dim=-1).flatten(-2)
    return torch.cat((x[..., :-width], vals * cos + turn * (-sin if inverse else sin)), dim=-1)


class DeepseekV4MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.n_shared_experts * config.moe_intermediate_size
        self.gate_proj = nn.Linear(config.hidden_size, d, bias=config.mlp_bias)
        self.up_proj = nn.Linear(config.hidden_size, d, bias=config.mlp_bias)
        self.down_proj = nn.Linear(d, config.hidden_size, bias=config.mlp_bias)
        self.act_fn = ACT2FN[config.hidden_act]
        self.limit = config.swiglu_limit

    def forward(self, x):
        return self.down_proj(
            self.act_fn(self.gate_proj(x).clamp(max=self.limit)) * self.up_proj(x).clamp(-self.limit, self.limit)
        )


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


class _Router(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(config.n_routed_experts, config.hidden_size))
        self.register_buffer("e_score_correction_bias", torch.zeros(config.n_routed_experts))
        self.score_fn = ACT2FN[config.scoring_func]
        self.hidden_dim = config.hidden_size
        self.num_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = config.routed_scaling_factor

    def forward(self, hidden_states, input_ids=None):
        logits = F.linear(hidden_states.reshape(-1, self.weight.size(1)).float(), self.weight.float())
        scores = self.score_fn(logits)
        if input_ids is None:
            ids = (scores + self.e_score_correction_bias).topk(self.top_k, sorted=False).indices
        else:
            ids = self.tid2eid[input_ids.flatten()].long()
        weights = scores.gather(-1, ids)
        weights = weights / weights.sum(-1, keepdim=True) * self.routed_scaling_factor
        return logits, weights, ids


class DeepseekV4TopKRouter(_Router):
    pass


class DeepseekV4HashRouter(_Router):
    def __init__(self, config):
        super().__init__(config)
        del self.e_score_correction_bias
        self.register_buffer("tid2eid", torch.zeros(config.vocab_size, self.top_k, dtype=torch.long))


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


class DeepseekV4GroupedLinear(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.groups = config.o_groups
        self.weight = nn.Parameter(
            torch.empty(self.groups * config.o_lora_rank, config.num_attention_heads * config.head_dim // self.groups)
        )

    def forward(self, x):
        return torch.einsum("bsgd,god->bsgo", x, self.weight.reshape(self.groups, -1, self.weight.shape[-1]))


class _Compression(nn.Module):
    def __init__(self, config, layer_idx, width, overlap):
        super().__init__()
        self.layer_idx = layer_idx
        self.compress_rate = config.compress_rates[config.layer_types[layer_idx]]
        self.head_dim = width
        self.overlap_groups = int(overlap)
        channels = width * (1 + self.overlap_groups)
        self.position_bias = nn.Parameter(torch.zeros(self.compress_rate, channels))
        self.kv_proj = nn.Linear(config.hidden_size, channels, bias=False)
        self.gate_proj = nn.Linear(config.hidden_size, channels, bias=False)
        self.kv_norm = DeepseekV4RMSNorm(width, config.rms_norm_eps)

    def _pool(self, x, counts, cache, name):
        batch, length, _ = x.shape
        r = self.compress_rate
        tail_len = r * (self.overlap_groups + 1)
        raw = torch.cat(
            (self.kv_proj(x.to(self.kv_proj.weight.dtype)), self.gate_proj(x.to(self.gate_proj.weight.dtype))), -1
        ).float()
        past = counts[:, -(length + 1)]
        offset = past.remainder(r)
        prefix = r * self.overlap_groups
        n = (
            (length + r - 1) // r
            if cache is None or cache.get_compression_tail(self.layer_idx, name) is None
            else (length + 2 * r - 2) // r
        )
        storage = raw.new_zeros(batch, prefix + n * r + r, raw.shape[-1])
        if cache is not None:
            old_tail = cache.get_compression_tail(self.layer_idx, name)
            if old_tail is not None:
                storage[:, :tail_len] = old_tail
        row = torch.arange(batch, device=x.device)[:, None]
        current = counts[:, -length:]
        valid = current > counts[:, -length - 1 : -1]
        slots = prefix + offset[:, None] + current - past[:, None] - 1
        storage[row.expand_as(slots)[valid], slots[valid]] = raw[valid]
        groups = storage.unfold(1, tail_len, r)[:, :n].transpose(-1, -2)
        values, gates = groups.chunk(2, -1)
        if self.overlap_groups:
            values = torch.cat((values[:, :, :r, : self.head_dim], values[:, :, r:, self.head_dim :]), dim=2)
            gates = torch.cat(
                (
                    gates[:, :, :r, : self.head_dim] + self.position_bias[:, : self.head_dim],
                    gates[:, :, r:, self.head_dim :] + self.position_bias[:, self.head_dim :],
                ),
                dim=2,
            )
            gates = gates.clone()
            gates[:, 0, :r] = gates[:, 0, :r].masked_fill((past < r)[:, None, None], -torch.inf)
        else:
            gates = gates + self.position_bias
        pooled = (values * gates.softmax(dim=2)).sum(dim=2)
        pooled = self.kv_norm(pooled.to(self.kv_norm.weight.dtype)).to(x.dtype)
        starts = (past[:, None] // r + torch.arange(n, device=x.device)) * r
        pooled = _rotate(pooled, self.rotary_emb(pooled, starts, "compress"))
        if cache is not None:
            end = (current[:, -1] // r - past // r) * r
            tail = storage[row, end[:, None] + torch.arange(tail_len, device=x.device)]
            pooled = cache.update_compressed_states(pooled, self.layer_idx, counts, length, r, name, tail, groups)
        visible = torch.arange(pooled.size(1), device=x.device)[None, None, :] < (current // r)[:, :, None]
        return pooled, visible & valid[:, :, None]


class DeepseekV4IndexerScorer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.weights_proj = nn.Linear(config.hidden_size, config.index_n_heads, bias=False)
        self.scaling = config.index_head_dim**-0.5
        self.weight_scale = config.index_n_heads**-0.5

    def forward(self, q, compressed_kv, hidden_states):
        similarities = torch.einsum("bshd,bkd->bshk", q.float(), compressed_kv.float()).relu()
        importance = (
            self.weights_proj(hidden_states.to(self.weights_proj.weight.dtype)).float()
            * self.weight_scale
            * self.scaling
        )
        return (similarities * importance[..., None]).sum(-2)


class DeepseekV4Indexer(_Compression):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx, config.index_head_dim, True)
        self.num_heads = config.index_n_heads
        self.index_topk = config.index_topk
        self.q_b_proj = nn.Linear(config.q_lora_rank, self.num_heads * self.head_dim, bias=False)
        self.rotary_emb = DeepseekV4RotaryEmbedding(config)
        self.scorer = DeepseekV4IndexerScorer(config)

    def forward(self, hidden_states, q_residual, position_ids, attention_mask, cache=None, **kwargs):
        keys, allowed = self._pool(hidden_states, attention_mask, cache, "indexer")
        q = self.q_b_proj(q_residual.to(self.q_b_proj.weight.dtype)).unflatten(-1, (self.num_heads, self.head_dim))
        q = _rotate(q, self.rotary_emb(hidden_states, position_ids, "compress"))
        scores = self.scorer(q, keys, hidden_states).masked_fill(~allowed, -torch.inf)
        values, selected = scores.topk(min(self.index_topk, keys.size(1)))
        return selected.masked_fill(values.isneginf(), -1)


class DeepseekV4Compressor(_Compression):
    def __init__(self, config, layer_idx):
        sparse = config.layer_types[layer_idx] == "compressed_sparse_attention"
        super().__init__(config, layer_idx, config.head_dim, sparse)
        self.rotary_emb = DeepseekV4RotaryEmbedding(config)
        if sparse:
            self.indexer = DeepseekV4Indexer(config, layer_idx)

    def forward(self, hidden_states, q_residual, position_ids, attention_mask, cache=None, **kwargs):
        keys, allowed = self._pool(hidden_states, attention_mask, cache, "compressor")
        if hasattr(self, "indexer"):
            indices = self.indexer(hidden_states, q_residual, position_ids, attention_mask, cache)
            accepted = allowed.new_zeros(*allowed.shape[:-1], allowed.size(-1) + 1)
            accepted.scatter_(-1, indices.masked_fill(indices < 0, allowed.size(-1)), True)
            allowed = accepted[..., :-1]
        return keys.unsqueeze(1), allowed


def eager_attention_forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    scores = (query @ key.transpose(-1, -2)) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask
    sinks = module.sinks[None, :, None, None].expand(*scores.shape[:-1], 1)
    weights = torch.cat((scores, sinks), -1).softmax(dim=-1, dtype=torch.float32)[..., :-1].to(query.dtype)
    weights = F.dropout(weights, dropout, module.training)
    return (weights @ value).transpose(1, 2), weights


class DeepseekV4Attention(nn.Module):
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

    def forward(self, hidden_states, position_embeddings, position_ids, attention_mask, cache=None, **kwargs):
        angles = position_embeddings[self.rope_layer_type]
        q_low = self.q_a_norm(self.q_a_proj(hidden_states))
        q = self.q_b_norm(self.q_b_proj(q_low).unflatten(-1, (self.num_heads, self.head_dim)))
        query = _rotate(q, angles).transpose(1, 2)
        kv = _rotate(self.kv_norm(self.kv_proj(hidden_states)), angles).unsqueeze(1)
        if cache is not None:
            kv, _ = cache.update(kv, kv, self.layer_idx)
        mask = attention_mask["sliding_attention"]
        if hasattr(self, "compressor"):
            extra, allowed = self.compressor(hidden_states, q_low, position_ids, attention_mask["compression"], cache)
            kv = torch.cat((kv, extra), dim=-2)
            bias = query.new_zeros(allowed.shape).masked_fill(~allowed, torch.finfo(query.dtype).min)
            mask = torch.cat((mask, bias[:, None]), dim=-1)
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        context, weights = attend(
            self,
            query,
            kv,
            kv,
            mask,
            scaling=self.scaling,
            dropout=self.config.attention_dropout if self.training else 0.0,
            s_aux=self.sinks,
            **kwargs,
        )
        grouped = _rotate(context, angles, inverse=True).reshape(*hidden_states.shape[:2], self.config.o_groups, -1)
        return self.o_b_proj(self.o_a_proj(grouped).flatten(-2)), weights


class DeepseekV4DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = DeepseekV4Attention(config, layer_idx)
        self.mlp = DeepseekV4SparseMoeBlock(config, layer_idx)
        self.input_layernorm = DeepseekV4RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = DeepseekV4RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attn_hc = DeepseekV4HyperConnection(config)
        self.ffn_hc = DeepseekV4HyperConnection(config)

    def forward(
        self,
        hidden_states,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        position_embeddings=None,
        **kwargs,
    ):
        post, mix, branch = self.attn_hc(hidden_states)
        attn, _ = self.self_attn(
            hidden_states=self.input_layernorm(branch),
            position_embeddings=position_embeddings,
            position_ids=position_ids,
            attention_mask=attention_mask,
            cache=cache,
            **kwargs,
        )
        hidden_states = self.attn_hc.combine(hidden_states, attn, post, mix)
        post, mix, branch = self.ffn_hc(hidden_states)
        feed = self.mlp(self.post_attention_layernorm(branch), input_ids)
        return self.ffn_hc.combine(hidden_states, feed, post, mix)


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
