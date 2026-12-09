# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Ling 2.6 causal decoding with Lightning state and paged latent attention."""

import torch
from torch import nn

from .bailing import _BailingAttention, _BailingMoE, _validate_routing
from .decoder_variants import _partial_rotary_width
from .deepseek import _LatentAttention
from .hybrid_decoder import HybridDecoder
from .llama import _MLP, _Layer, _positive_int, _rotary, packed_linear
from .mixtral import normalize_expert_index
from .nn import rms_norm


class _GroupedNorm(nn.Module):
    def __init__(self, width, groups, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.groups = groups
        self.eps = eps

    def forward(self, x):
        grouped = x.unflatten(-1, (self.groups, -1))
        return rms_norm(grouped, self.eps).flatten(-2) * self.weight


def _lightning_decay(heads, index, layers):
    base = 1 << (heads.bit_length() - 1)
    regular = [8 * head / base for head in range(1, base + 1)]
    additional = [4 * (2 * head + 1) / base for head in range(heads - base)]
    levels = torch.tensor(regular + additional, dtype=torch.float32, device="cpu")
    return (-torch.exp2(-levels) * (1 - (index - 1) / max(layers - 1, 1) + 1e-5)).exp()


class _LightningAttention(_BailingAttention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, heads, head_dim, group)
        channels = heads * head_dim
        self.g_proj = packed_linear(config, config["hidden_size"], channels, group, False)
        self.g_norm = _GroupedNorm(channels, config["group_norm_size"], config["rms_norm_eps"])
        decay = _lightning_decay(heads, index, config["num_hidden_layers"])
        self.register_buffer("decay_bits", decay.view(torch.int32), persistent=False)

    def forward(self, x, rotations, mask, cache, *, cache_slot=None, recurrent_mask=None):
        q, k, v = self.project_heads(x)
        q, k = self.position_qk(q, k, rotations)
        values = v.float()
        if recurrent_mask is not None:
            values = values * recurrent_mask[:, None].float()
        slot = self.index if cache_slot is None else cache_slot
        state = cache.get_recurrent_state(slot) if cache is not None else None
        if state is None:
            state = torch.zeros(*q.shape[:2], self.head_dim, self.head_dim, dtype=torch.float32, device=q.device)
        decay = self.decay_bits.to(x.device).view(torch.float32)[None, :, None, None]
        outputs = []
        for query, key, value in zip(q.float().unbind(2), k.float().unbind(2), values.unbind(2), strict=True):
            state = state * decay + key.unsqueeze(-1) * value.unsqueeze(-2)
            outputs.append(torch.einsum("bhd,bhdv->bhv", query, state) * self.scale)
        if cache is not None:
            cache.update_recurrent_state(state, slot)
        context = torch.stack(outputs, dim=1).flatten(-2).to(x.dtype)
        return self.dense(self.g_norm(context) * self.g_proj(x).sigmoid())


class _BailingLatentAttention(_LatentAttention):
    output_projection_name = "dense"


class _BailingHybridDecoder(HybridDecoder):
    family = "bailing_hybrid"
    token_embedding_name = "word_embeddings"
    tied_embedding_key = "model.word_embeddings.weight"
    final_norm_name = "norm"
    keep_in_fp32 = ("expert_bias",)

    def normalize_checkpoint_index(self, index):
        config = self.config
        return normalize_expert_index(
            index, config["num_experts"], config["hidden_size"], config["moe_intermediate_size"], self.checkpoint_label,
        )


class _BailingHybridLayer(_Layer):
    attention_name = "attention"

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        period, layers = config["layer_group_size"], config["num_hidden_layers"]
        self.lightning = _periodic_recurrent(index, period, layers)
        attention = _LightningAttention if self.lightning else _BailingLatentAttention
        mlp = _BailingMoE if index >= config["first_k_dense_replace"] else _MLP
        super().__init__(config, index, heads, kv_heads, head_dim, group, attention_class=attention, mlp_class=mlp)

    def forward(self, x, rotations, mask, cache, *, recurrent_mask=None, **attention_inputs):
        lightning, latent = rotations
        if self.lightning:
            return super().forward(x, lightning, mask, cache, recurrent_mask=recurrent_mask, **attention_inputs)
        return super().forward(x, latent, mask, cache, **attention_inputs)


class StandaloneBailingHybrid(_BailingHybridDecoder):
    checkpoint_label = "Bailing 2.6"
    layer_class = _BailingHybridLayer
    mask_single_recurrent_token = True

    def __init__(self, config):
        architectures = config.get("architectures")
        if architectures not in (None, [], ["BailingMoeV2_5ForCausalLM"], ["BailingForCausalLM"]):
            raise ValueError("Expected a Bailing 2.6 Lightning and MLA text checkpoint")
        settings = {
            "head_dim": 128, "rms_norm_eps": 1e-6, "rope_theta": 6000000, "partial_rotary_factor": 0.5,
            "group_norm_size": 4, "layer_group_size": 8, "use_qk_norm": True, "use_qkv_bias": False, "use_bias": False,
            "num_experts": 256, "num_experts_per_tok": 8, "num_shared_experts": 1, "moe_intermediate_size": 1024,
            "first_k_dense_replace": 1, "n_group": 8, "topk_group": 4, "routed_scaling_factor": 2.5,
            "norm_topk_prob": True, "q_lora_rank": 1536, "kv_lora_rank": 512, "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64, "v_head_dim": 128, "rope_interleave": True, "num_nextn_predict_layers": 0,
            **config, "architectures": None, "legacy_gqa": False,
        }
        heads = _positive_int(settings.get("num_attention_heads"), "num_attention_heads")
        head_dim = _positive_int(settings["head_dim"], "head_dim")
        groups = _positive_int(settings["group_norm_size"], "group_norm_size")
        _positive_int(settings["layer_group_size"], "layer_group_size")
        layers = _positive_int(settings.get("num_hidden_layers"), "num_hidden_layers")
        dense = settings["first_k_dense_replace"]
        mtp = settings["num_nextn_predict_layers"]
        if (
            type(dense) is not int or not 0 <= dense <= layers or type(mtp) is not int or not 0 <= mtp <= 1
            or heads * head_dim % groups or settings.get("num_kv_heads_for_linear_attn", heads) != heads
            or settings.get("num_key_value_heads", heads) != heads
        ):
            raise ValueError("Invalid Bailing 2.6 layer or attention geometry")
        if any(settings.get(key) for key in (
            "attention_bias", "mlp_bias", "use_bias", "use_qkv_bias", "linear_silu", "norm_head", "kda_safe_gate",
        )) or settings.get("sliding_window") is not None:
            raise ValueError("Expected Bailing 2.6 bias-free Lightning and full causal MLA")
        for key in ("q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim"):
            _positive_int(settings[key], key)
        self.mla_rotary_width = settings["qk_rope_head_dim"]
        self.lightning_rotary_width = _partial_rotary_width(settings, head_dim, 0.5)
        if self.mla_rotary_width % 2 or settings.get("rotary_dim", self.lightning_rotary_width) != self.lightning_rotary_width:
            raise ValueError("Invalid Bailing 2.6 rotary widths")
        _validate_routing(settings)
        super().__init__(settings)
        if self.rope["type"] != "default":
            raise ValueError("Bailing 2.6 supports standard rotary embeddings")
        self.config["architectures"] = architectures
        self.auxiliary_tensor_prefixes = (f"model.layers.{layers}.",) if mtp else ()

    def rotary_embeddings(self, position_ids, dtype):
        return tuple(_rotary(position_ids, width, self.rope, dtype) for width in (self.lightning_rotary_width, self.mla_rotary_width))

    def run_layer(self, layer, x, context, mask, recurrent_mask, cache):
        return layer(x, context, mask, cache, recurrent_mask=recurrent_mask)

    def initialize_runtime_buffers(self, device):
        for layer in self.model.layers:
            if layer.lightning:
                layer.attention.decay_bits = layer.attention.decay_bits.to(device)


def _periodic_recurrent(index, period, layers):
    return index < layers // period * period and (index + 1) % period != 0


def bailing_hybrid_decoder_class(config):
    architectures = config.get("architectures") or ()
    if (
        "bailing_v3_profile" in config
        or "BailingMoeV3ForCausalLM" in architectures
        or (not architectures and "gated_attention_proj_granularity_type" in config)
    ):
        from .bailing_v3 import StandaloneBailingV3

        return StandaloneBailingV3
    return StandaloneBailingHybrid
