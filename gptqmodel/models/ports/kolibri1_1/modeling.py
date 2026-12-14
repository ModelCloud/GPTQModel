# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.activations import ACT2FN

from ..native.auto import NativePreTrainedModel
from ..native.deepseek_v3.modeling_deepseek_v3 import DeepseekV3Experts
from ..native.qwen3.modeling_qwen3 import (
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
    apply_rotary_pos_emb,
    eager_attention_forward,
)
from ..runtime import (
    ALL_ATTENTION_FUNCTIONS,
    DynamicCache,
    GenerationMixin,
    GradientCheckpointingLayer,
    MoeCausalLMOutputWithPast,
    MoeModelOutputWithPast,
    OutputRecorder,
    can_return_tuple,
    capture_outputs,
    create_causal_mask,
    create_sliding_window_causal_mask,
    merge_with_config_defaults,
)
from .configuration import Kolibri1_1Config


def _round_nvfp4(x):
    # Each block has one FP8 E4M3 scale and sixteen E2M1 values.
    padded = F.pad(x, (0, (-x.shape[-1]) % 16))
    blocks = padded.float().unflatten(-1, (-1, 16))
    scale = (blocks.abs().amax(-1, keepdim=True) / 6).clamp(max=448).to(torch.float8_e4m3fn).float()
    unit = blocks.abs() / scale.clamp_min(torch.finfo(scale.dtype).tiny)
    levels = x.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
    midpoints = (levels[:-1] + levels[1:]) / 2
    idx = torch.bucketize(unit, midpoints)
    # Half-way values round to the even E2M1 encoding.
    idx = idx + ((idx % 2 == 1) & (unit == midpoints[idx.clamp(max=6)])).int()
    rounded = (blocks.sign() * levels[idx] * scale).flatten(-2)[..., : x.shape[-1]].to(x.dtype)
    return x + (rounded - x).detach() if x.requires_grad else rounded


class Router(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.weight = nn.Parameter(torch.empty(c.experts, c.hidden_size))
        self.register_buffer("e_score_correction_bias", torch.zeros(c.experts))

    def forward(self, x):
        logits = F.linear(x.float(), self.weight.float())
        scores = logits.sigmoid()
        ids = (scores + self.e_score_correction_bias).topk(self.config.experts_per_token, dim=-1).indices
        weights = scores.gather(-1, ids)
        if self.config.norm_topk_prob:
            weights = weights / weights.sum(-1, keepdim=True)
        return logits, weights.to(x.dtype), ids


class MLP(nn.Module):
    """Dense feed-forward with the checkpoint's ``gate_proj``/``up_proj``/``down_proj`` names."""

    def __init__(self, c, intermediate_size):
        super().__init__()
        width, inner = c.hidden_size, intermediate_size
        self.gate_proj = nn.Linear(width, inner, bias=c.mlp_bias)
        self.up_proj = nn.Linear(width, inner, bias=c.mlp_bias)
        self.down_proj = nn.Linear(inner, width, bias=c.mlp_bias)
        self.act_fn = ACT2FN[c.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Experts(DeepseekV3Experts):
    """Routed experts that keep the released ``*_proj`` projection spelling.

    The reference Transformers model and the published checkpoint use
    ``gate_proj``/``up_proj``/``down_proj``. Generic defusing canonicalizes to
    ``gate``/``up``/``down`` by default, so opt in to the released names and let
    the module tree and checkpoint loader address the same leaves.
    """

    expert_projection_names = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}


class Mixture(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate = Router(c)
        self.experts = Experts(c)
        self.shared_experts = MLP(c, c.shared_expert_intermediate_size)

    def forward(self, x):
        flat = x.flatten(0, -2)
        _, weights, indices = self.gate(flat)
        return self.shared_experts(x) + self.experts(flat, indices, weights).view_as(x)


def _scores(q, k):
    return (q.float() @ k.float().transpose(-1, -2)).relu().mean(1)


def _pick(scores, available, n):
    indices = scores.masked_fill(~available, -torch.inf).argsort(dim=-1, descending=True, stable=True)[..., :n]
    return torch.zeros_like(available).scatter_(-1, indices, True) & available


# Bound the transient per-head routing logits for long prefill. Only the two boolean
# masks (the chosen candidates and the final attention mask) span all query rows.
_MAX_INDEX_LOGITS = 16 * 1024 * 1024


@torch.no_grad()
def _sparse_mask(q, k, allowed, pool, c):
    length = k.shape[-2]
    if length <= min(c.index_topk, c.index_pool_size):
        return allowed.unsqueeze(1), allowed

    q = _round_nvfp4(q[:, : c.index_num_heads])
    k = k[:, :1]
    compressed = pool is None and length > c.index_pool_size
    if compressed:
        block = c.index_compression
        grouped = F.pad(k, (0, 0, 0, (-length) % block)).unflatten(-2, (-1, block)).mean(-2)
        grouped = _round_nvfp4(grouped)
        ends = (torch.arange(grouped.shape[-2], device=k.device) + 1) * block - 1
    k = _round_nvfp4(k)
    assigned_pool = pool if pool is not None else (torch.empty_like(allowed) if compressed else allowed)
    keep = torch.empty_like(allowed)
    chunk_size = max(1, _MAX_INDEX_LOGITS // (q.shape[0] * q.shape[1] * length))
    for start in range(0, q.shape[-2], chunk_size):
        rows = slice(start, start + chunk_size)
        queries, valid = q[:, :, rows], allowed[:, rows]
        ranks = valid.cumsum(-1)
        count = ranks[..., -1:]
        fixed = (ranks <= c.index_num_sink_tokens) | (ranks > count - c.index_num_local_tokens)
        if compressed:
            # A completed block becomes eligible only at its final key.
            complete = (ends < length) & valid[..., ends.clamp(max=length - 1)]
            chosen = _pick(_scores(queries, grouped), complete, c.index_pool_size // block)
            proposed = chosen.repeat_interleave(block, -1)[..., :length] & valid
            assigned_pool[:, rows] = torch.where(count <= c.index_pool_size, valid, proposed)
        choices = _pick(_scores(queries, k), assigned_pool[:, rows] & ~fixed, c.index_topk)
        keep[:, rows] = (fixed | choices) & valid
    return keep.unsqueeze(1), assigned_pool


class Attention(nn.Module):
    def __init__(self, c, i):
        super().__init__()
        self.config, self.layer_idx = c, i
        self.head_dim = c.head_dim
        self.scaling = c.head_dim**-0.5
        self.num_key_value_groups = c.attention_heads // c.key_value_heads
        self.indexed = c.layer_types[i] == "indexed_attention"
        self.apply_rope = c.layer_types[i] == "sliding_attention"
        self.source = c.kv_source_layers[i]
        self.q_proj = nn.Linear(c.hidden_size, c.attention_heads * c.head_dim, bias=False)
        self.q_norm = Qwen3RMSNorm(c.head_dim, c.rms_norm_eps)
        if self.source == i:
            self.k_proj = nn.Linear(c.hidden_size, c.key_value_heads * c.head_dim, bias=False)
            self.v_proj = nn.Linear(c.hidden_size, c.key_value_heads * c.head_dim, bias=False)
            self.k_norm = Qwen3RMSNorm(c.head_dim, c.rms_norm_eps)
        self.o_proj = nn.Linear(c.attention_heads * c.head_dim, c.hidden_size, bias=False)

    def forward(self, x, rope, mask, cache, shared, pools, **kwargs):
        c = self.config

        def heads(layer):
            return layer(x).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

        q = self.q_norm(heads(self.q_proj))
        if self.source == self.layer_idx:
            k, v = self.k_norm(heads(self.k_proj)), heads(self.v_proj)
            if self.apply_rope:
                q, k = apply_rotary_pos_emb(q, k, *rope)
            if cache is not None:
                k, v = cache.update(k, v, self.layer_idx)
            if self.indexed:
                shared[self.layer_idx] = k, v
        else:
            k, v = shared[self.source]
        if self.indexed:
            allowed = mask[:, 0] if mask.dtype == torch.bool else mask[:, 0] == 0
            keep, pool = _sparse_mask(
                q, k, allowed, None if self.layer_idx in c.index_layers else pools.get("latest"), c
            )
            if self.layer_idx in c.index_layers:
                pools["latest"] = pool
            mask = (
                keep
                if c._attn_implementation == "sdpa"
                else torch.zeros_like(keep, dtype=q.dtype).masked_fill_(~keep, torch.finfo(q.dtype).min)
            )
            k, v = _round_nvfp4(k), _round_nvfp4(v)
        elif mask.dtype == torch.bool and c._attn_implementation == "eager":
            mask = torch.zeros_like(mask, dtype=q.dtype).masked_fill_(~mask, torch.finfo(q.dtype).min)
        backend = ALL_ATTENTION_FUNCTIONS.get_interface(c._attn_implementation, eager_attention_forward)
        out, weights = backend(
            self, q, k, v, mask, scaling=self.scaling, dropout=c.attention_dropout if self.training else 0.0, **kwargs
        )
        return self.o_proj(out.flatten(-2)), weights


class Layer(GradientCheckpointingLayer):
    def __init__(self, c, i):
        super().__init__()
        self.self_attn = Attention(c, i)
        self.mlp = MLP(c, c.mlp_only_intermediate_size) if i in c.mlp_only_layers else Mixture(c)
        for name in ("input_layernorm", "post_attention_layernorm", "post_self_attn_layernorm", "post_mlp_layernorm"):
            setattr(self, name, Qwen3RMSNorm(c.hidden_size, c.rms_norm_eps))

    def forward(self, x, attention_mask, position_embeddings, shared, pools, cache=None, **kwargs):
        attended, _ = self.self_attn(
            self.input_layernorm(x), position_embeddings, attention_mask, cache, shared, pools, **kwargs
        )
        x = x + self.post_self_attn_layernorm(attended)
        return x + self.post_mlp_layernorm(self.mlp(self.post_attention_layernorm(x)))


class KolibriPreTrainedModel(NativePreTrainedModel):
    config_class = Kolibri1_1Config
    base_model_prefix = "model"
    _supports_sdpa = True
    _keep_in_fp32_modules_strict = ["e_score_correction_bias"]
    _no_split_modules = ["Layer"]
    _can_record_outputs = {
        "hidden_states": Layer,
        "attentions": OutputRecorder(Attention, index=1),
        "router_logits": OutputRecorder(Router, index=0),
    }

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Router):
            nn.init.normal_(module.weight, std=self.config.initializer_range)
            nn.init.zeros_(module.e_score_correction_bias)
        elif isinstance(module, DeepseekV3Experts):
            nn.init.normal_(module.gate_up_proj, std=self.config.initializer_range)
            nn.init.normal_(module.down, std=self.config.initializer_range)


class Kolibri1_1Model(KolibriPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        c = config
        self.embed_tokens = nn.Embedding(c.vocab, c.hidden_size, padding_idx=c.pad_token_id)
        self.layers = nn.ModuleList([Layer(c, i) for i in range(c.layers_hidden)])
        self.rotary_emb = Qwen3RotaryEmbedding(c)
        self.norm = Qwen3RMSNorm(c.hidden_size, c.rms_norm_eps)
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
            raise ValueError("Pass one of input_ids and inputs_embeds")
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            past = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(x.size(1), device=x.device) + past)[None, :]
        rope = self.rotary_emb(x, position_ids)
        if isinstance(attention_mask, dict):
            masks = attention_mask
        else:
            args = {
                "config": self.config,
                "inputs_embeds": x,
                "attention_mask": attention_mask,
                "cache": cache,
                "position_ids": position_ids,
                "allow_is_causal_skip": False,
            }
            masks = {
                "indexed_attention": create_causal_mask(**args),
                "sliding_attention": create_sliding_window_causal_mask(**args),
            }
            if "full_attention" in self.config.layer_types:
                masks["full_attention"] = masks["indexed_attention"]
        shared, pools = {}, {}
        for i, layer in enumerate(self.layers):
            x = layer(
                x,
                position_embeddings=rope,
                attention_mask=masks[self.config.layer_types[i]],
                cache=cache,
                shared=shared,
                pools=pools,
                **kwargs,
            )
        return MoeModelOutputWithPast(last_hidden_state=self.norm(x), cache=cache)


class Kolibri1_1ForCausalLM(KolibriPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = Kolibri1_1Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        cache=None,
        inputs_embeds=None,
        position_ids=None,
        use_cache=None,
        labels=None,
        logits_to_keep=0,
        **kwargs,
    ):
        encoded = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            cache=cache,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            use_cache=use_cache,
            return_dict=True,
            **kwargs,
        )
        selection = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(encoded.last_hidden_state[:, selection])
        loss = (
            self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab, **kwargs)
            if labels is not None
            else None
        )
        return MoeCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=encoded.cache,
            hidden_states=encoded.hidden_states,
            attentions=encoded.attentions,
            router_logits=encoded.router_logits,
        )
