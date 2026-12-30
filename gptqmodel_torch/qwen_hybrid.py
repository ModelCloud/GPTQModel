# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen hybrid text decoders with checkpoint-native attention and gated-delta projections."""

from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from .attention import repeat_kv, split_gated_query
from .llama import _MLP, _rotary_inv_freq, packed_group_size, packed_linear
from .mixtral import normalize_expert_index
from .nn import apply_rotary_prefix, rotary_cos_sin
from .outputs import DecoderOutput
from .qwen2_moe import _SharedExpertMLP
from .qwen3_vl_ops import interleaved_multimodal_rotary
from .qwen_config import qwen_hybrid_config
from .qwen_delta import GatedDeltaNet, OffsetRMSNorm
from .recurrent import RecurrentDecoder, _RecurrentCache


def _causal_mask(length, past, device):
    slots = torch.arange(past + length, device=device)
    return slots <= slots[past:, None]


class _HybridCache(_RecurrentCache):
    def __init__(self):
        super().__init__()
        self.kv = {}
        self.convolution = {}

    def has_previous_state(self, index, state_idx=0):
        return (index, state_idx) in self.layers

    def get_conv_state(self, index, state_idx=0):
        return self.convolution.get((index, state_idx))

    def update_conv_state(self, x, index, state_idx=0, *, conv_kernel_size):
        previous = self.get_conv_state(index, state_idx)
        joined = (
            F.pad(x, (max(0, conv_kernel_size - x.size(-1)), 0)) if previous is None else torch.cat((previous, x), -1)
        )
        self.convolution[index, state_idx] = joined[..., -conv_kernel_size:].clone()
        return joined

    def update(self, key, value, index):
        if index in self.kv:
            old_k, old_v = self.kv[index]
            key, value = torch.cat((old_k, key), dim=2), torch.cat((old_v, value), dim=2)
        self.kv[index] = key, value
        return key, value


class _Attn(nn.Module):
    def __init__(self, config, index, group):
        super().__init__()
        self.index = index
        width, self.head_dim = config["hidden_size"], config["head_dim"]
        heads, kv_heads = config["attn_heads"], config["kv_heads"]
        self.kv_groups = heads // kv_heads
        query, kv = heads * self.head_dim, kv_heads * self.head_dim
        bias = config["attention_bias"]
        self.q = packed_linear(config, width, query * 2, group, bias)
        self.k = packed_linear(config, width, kv, group, bias)
        self.v = packed_linear(config, width, kv, group, bias)
        self.out = packed_linear(config, query, width, group, bias)
        self.q_norm = OffsetRMSNorm(self.head_dim, config["rms_norm_eps"])
        self.k_norm = OffsetRMSNorm(self.head_dim, config["rms_norm_eps"])

    def forward(self, x, rotary, mask, cache, *, cache_index=None):
        q, gate = split_gated_query(self.q(x), self.head_dim)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(self.k(x).reshape(*x.shape[:2], -1, self.head_dim)).transpose(1, 2)
        v = self.v(x).reshape(*x.shape[:2], -1, self.head_dim).transpose(1, 2)
        cos, sin = rotary
        q, k = apply_rotary_prefix(q, cos, sin), apply_rotary_prefix(k, cos, sin)
        if cache is not None:
            k, v = cache.update(k, v, self.index if cache_index is None else cache_index)
        k, v = repeat_kv(k, self.kv_groups), repeat_kv(v, self.kv_groups)
        scores = (q @ k.transpose(-1, -2)) * self.head_dim**-0.5
        if mask is None:
            mask = _causal_mask(x.size(1), 0, x.device)
        if mask.dtype == torch.bool:
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        else:
            scores = scores + mask
        y = scores.softmax(-1, dtype=torch.float32).to(v.dtype) @ v
        return self.out(y.transpose(1, 2).reshape(*x.shape[:2], -1) * gate.reshape(*x.shape[:2], -1).sigmoid())


class _CombinedDelta(GatedDeltaNet):
    combined_projections = True


def packed_gated_delta(config, index, group, *, delta=GatedDeltaNet):
    def projection(name, inputs, outputs):
        size = None if name in ("in_proj_b", "in_proj_a", "in_proj_ba") else group
        return packed_linear(config, inputs, outputs, size, False)

    return delta(SimpleNamespace(**config), index, projection_factory=projection)


class _Layer(nn.Module):
    recurrent_attn_name = "linear_attn"
    global_attn_name = "self_attn"
    delta_class = None

    def __init__(self, config, index, group):
        super().__init__()
        width, eps = config["hidden_size"], config["rms_norm_eps"]
        self.input_layernorm = OffsetRMSNorm(width, eps)
        self.post_attn_layernorm = OffsetRMSNorm(width, eps)
        self.linear = config["layer_types"][index] == "linear_attention"
        if self.linear:
            delta = self.delta_class or (_CombinedDelta if config["model_type"] == "qwen3_next" else GatedDeltaNet)
            self.add_module(self.recurrent_attn_name, packed_gated_delta(config, index, group, delta=delta))
        else:
            self.add_module(self.global_attn_name, _Attn(config, index, group))
        self.mlp = self.create_mlp(config, index, group)

    @staticmethod
    def create_mlp(config, index, group):
        if (
            config["experts"]
            and index not in config["mlp_only_layers"]
            and (index + 1) % config["decoder_sparse_step"] == 0
        ):
            expert = dict(
                config, intermediate_size=config["moe_intermediate_size"], local_experts=config["experts"]
            )
            return _SharedExpertMLP(
                expert,
                group,
                renormalize=config["norm_topk_prob"],
                stable_routing=config["model_type"] != "qwen3_5_moe_text",
            )
        return _MLP(config, group)

    def feed_forward(self, x):
        return self.mlp(x)

    def attn_branch(self, x, rotary, mask, recurrent_mask, cache, *, cache_index=None):
        normalized = self.input_layernorm(x)
        if self.linear:
            attn = getattr(self, self.recurrent_attn_name)
            return attn(normalized, cache=cache, attention_mask=recurrent_mask, cache_index=cache_index)
        attn = getattr(self, self.global_attn_name)
        return attn(normalized, rotary, mask, cache, cache_index=cache_index)

    def forward(self, x, rotary, mask, recurrent_mask, cache, *, cache_index=None):
        x = x + self.attn_branch(x, rotary, mask, recurrent_mask, cache, cache_index=cache_index)
        return x + self.feed_forward(self.post_attn_layernorm(x))


class _QwenHybridDecoder(RecurrentDecoder):
    checkpoint_attn_aliases = None

    def get_input_embeddings(self):
        return self.model.token_embedding

    def get_blocks(self):
        return self.model.layers

    def rotary_embeddings(self, positions, dtype):
        frequency = _rotary_inv_freq(self.rotary_dim, self.rotary, positions.device)
        cos, sin = rotary_cos_sin(positions, frequency, dtype, self.rotary.get("attention_factor", 1.0))
        if positions.ndim == 3:
            cos, sin = (interleaved_multimodal_rotary(v, self.sections) for v in (cos, sin))
        return cos.unsqueeze(1), sin.unsqueeze(1)


class StandaloneQwenHybrid(_QwenHybridDecoder):
    layer_class = _Layer
    has_language_head = True
    causal_full_attention = True
    architectures = {
        "qwen3_next": "Qwen3NextForCausalLM",
        "qwen3_5_text": "Qwen3_5ForCausalLM",
        "qwen3_5_moe_text": "Qwen3_5MoeForCausalLM",
    }

    def __init__(self, config):
        super().__init__()
        config, self.rotary_dim, self.sections, self.rotary = qwen_hybrid_config(config, self.architectures)
        self.config = config
        group = packed_group_size(config) if config.get("quantization_config") is not None else None
        self.model = nn.Module()
        self.model.token_embedding = nn.Embedding(config["vocab"], config["hidden_size"])
        self.model.layers = nn.ModuleList(self.layer_class(config, i, group) for i in range(config["layers_hidden"]))
        self.layer_windows = (None,) * len(self.model.layers)
        self.model.norm = OffsetRMSNorm(config["hidden_size"], config["rms_norm_eps"])
        self.lm_head = (
            nn.Linear(config["hidden_size"], config["vocab"], bias=False) if self.has_language_head else nn.Identity()
        )
        if self.has_language_head and config["tie_word_embeddings"]:
            self.lm_head.weight = self.model.token_embedding.weight
        self.eval()

    @classmethod
    def from_packed_index(cls, config, index):
        model = cls(config)
        # Qwen3-Next production AWQ exporters can quantize the router.
        # Other exports keep its probability calculation on the dense map.
        if config["model_type"] == "qwen3_next":
            group = packed_group_size(config)
            for i, layer in enumerate(model.model.layers):
                if isinstance(layer.mlp, _SharedExpertMLP) and any(
                    f"model.layers.{i}.mlp.{name}.qweight" in index.refs for name in ("router", "gate")
                ):
                    router = layer.mlp.router
                    layer.mlp.router = packed_linear(config, router.in_features, router.out_features, group, False)
        return model

    def normalize_checkpoint_index(self, index):
        if not self.config["experts"]:
            return index
        return normalize_expert_index(
            index,
            self.config["experts"],
            self.config["hidden_size"],
            self.config["moe_intermediate_size"],
            self.config["model_type"],
        )

    def full_attn_mask(self, length, past, device):
        if self.causal_full_attention:
            return _causal_mask(length, past, device)
        return torch.ones((1, past + length), device=device, dtype=torch.bool)

    @staticmethod
    def _recurrent_padding_mask(attention_mask, length, past):
        return attention_mask if not past else None

    def forward(
        self,
        input_ids=None,
        position_ids=None,
        attention_mask=None,
        cache=None,
        use_cache=False,
        *,
        inputs_embeds=None,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids or inputs_embeds")
        x = self.get_input_embeddings()(input_ids) if input_ids is not None else inputs_embeds
        if x.ndim != 3 or not x.size(1) or x.size(-1) != self.config["hidden_size"]:
            raise ValueError("Expected nonempty [batch, sequence, hidden] embeddings")
        if cache is None and use_cache:
            cache = _HybridCache()
        past = cache.get_seq_length() if cache is not None else 0
        batch, length = x.shape[:2]
        end = past + length
        if position_ids is None:
            position_ids = torch.arange(past, end, device=x.device)[None, :]
        if position_ids.ndim == 3 and self.config["model_type"] != "qwen3_next" and position_ids.size(0) in (3, 4):
            position_ids = position_ids[-3:]
        elif position_ids.ndim != 2:
            raise ValueError("Expected text positions or three Qwen3.5 spatial axes")
        if position_ids.shape[-1] != length or position_ids.shape[-2] not in (1, batch):
            raise ValueError("Position IDs must match the current tokens")
        rotary = self.rotary_embeddings(position_ids, x.dtype)
        mask = self.full_attn_mask(length, past, x.device)
        recurrent_mask = None
        if attention_mask is not None:
            if attention_mask.shape != (batch, end):
                raise ValueError("Padding mask must cover the entire cached prefix and current tokens")
            mask = mask & attention_mask[:, None, None, :].bool()
            recurrent_mask = self._recurrent_padding_mask(attention_mask, length, past)
        x = self.run_visits(x, rotary, mask, recurrent_mask, cache)
        if isinstance(cache, _HybridCache):
            cache.length = end
        return DecoderOutput(self.lm_head(self.model.norm(x)), cache)

    def run_visits(self, hidden, rotary, mask, recurrent_mask, cache):
        for layer in self.model.layers:
            hidden = layer(hidden, rotary, mask, recurrent_mask, cache)
        return hidden
