# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed DeepSeek decoders with multi-head latent attention and routed experts."""

import math
import re

import torch
from torch import nn
from torch.nn import functional as F

from .attention import eager_gqa, split_heads
from .checkpoint import CheckpointIndexView
from .llama import _MLP, _Layer, _positive_int, _RMSNorm, _StandaloneDecoder, packed_linear
from .mixtral import apply_experts, normalize_expert_index
from .mla import deepseek_v2_topk, deepseek_v3_topk, expand_mla_key_value, rotate_complex_pairs
from .nn import apply_rotary_prefix


class _LatentAttention(nn.Module):
    output_projection_name = "o_proj"
    query_expansion_name = "q_b_proj"
    fused_query_gate = False
    norm_class = _RMSNorm
    indexed_attention = False
    query_lora_scale = kv_lora_scale = 1.0

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        width = config["hidden_size"]
        self.index = index
        self.heads = heads
        self.rope_width = config["qk_rope_head_dim"]
        self.key_width = config["qk_nope_head_dim"]
        self.value_width = config["v_head_dim"]
        self.latent_width = config["kv_lora_rank"]
        query_width = heads * (self.key_width + self.rope_width)
        bias = config.get("attention_bias", False)
        rank = config["q_lora_rank"]
        if rank is None:
            self.q_proj = packed_linear(config, width, query_width, group, False)
        else:
            self.q_a_proj = packed_linear(config, width, rank, group, bias)
            self.q_a_layernorm = self.norm_class(rank, config.get("projection_norm_eps", 1e-6))
            if self.fused_query_gate:
                rank *= 2
                query_width += heads * self.value_width
            self.add_module(self.query_expansion_name, packed_linear(config, rank, query_width, group, False))
        self.kv_a_proj_with_mqa = packed_linear(config, width, self.latent_width + self.rope_width, group, bias)
        self.kv_a_layernorm = self.norm_class(self.latent_width, config.get("projection_norm_eps", 1e-6))
        self.kv_b_proj = packed_linear(
            config, self.latent_width, heads * (self.key_width + self.value_width), group, False
        )
        self.add_module(self.output_projection_name, packed_linear(config, heads * self.value_width, width, group, bias))
        self.v2 = config["model_type"] == "deepseek_v2"
        self.interleave = config.get("rope_interleave", True)
        self.scale = (self.key_width + self.rope_width) ** -0.5
        rope = config.get("rope_parameters") or config.get("rope_scaling") or {}
        if rope.get("rope_type", rope.get("type")) == "yarn" and rope.get("factor", 1) > 1:
            self.scale *= (1 + 0.1 * rope.get("mscale_all_dim", 0) * math.log(rope["factor"])) ** 2

    def rotate(self, tensor, rotations):
        cos, sin = rotations
        if self.v2:
            half = self.rope_width // 2
            return rotate_complex_pairs(tensor, torch.complex(cos[..., :half], sin[..., :half]))
        return apply_rotary_prefix(tensor, cos, sin, input_interleaved=self.interleave)

    def _cache_and_select(self, x, query_residual, rotations, latent, kr, mask, cache, index_selection):
        if cache is not None:
            latent, kr = cache.update(latent, kr, self.index)
        return latent, kr, mask

    def expand_query(self, normalized, compressed):
        return split_heads(self.q_b_proj(normalized), self.key_width + self.rope_width), None

    def prepare_rotary_key(self, key):
        return key

    def forward(self, x, rotations, mask, cache, *, index_selection=None):
        query_residual = gate = None
        if hasattr(self, "q_proj"):
            query = split_heads(self.q_proj(x), self.key_width + self.rope_width)
        else:
            compressed = self.q_a_proj(x)
            query_residual = self.q_a_layernorm(compressed)
            query, gate = self.expand_query(query_residual, compressed)
        query = query.transpose(1, 2)
        q, qr = query.split((self.key_width, self.rope_width), dim=-1)
        if self.query_lora_scale != 1.0:
            q, qr = q * self.query_lora_scale, qr * self.query_lora_scale
        latent, kr = self.kv_a_proj_with_mqa(x).unsqueeze(1).split((self.latent_width, self.rope_width), dim=-1)
        qr, kr = self.rotate(qr, rotations), self.rotate(self.prepare_rotary_key(kr), rotations)
        latent = self.kv_a_layernorm(latent)
        if self.kv_lora_scale != 1.0:
            latent = latent * self.kv_lora_scale
        latent, kr, mask = self._cache_and_select(x, query_residual, rotations, latent, kr, mask, cache, index_selection)
        context = self.attend(torch.cat((q, qr), dim=-1), latent, kr, mask, index_selection)
        return self.project_context(x, context if gate is None else context * gate.sigmoid())

    def attend(self, query, latent, kr, mask, index_selection):
        # Cache one latent vector and one position key per token; only expand for attention.
        key, value = expand_mla_key_value(
            self.kv_b_proj(latent.squeeze(1)), kr, self.heads, self.key_width, self.value_width
        )
        if self.indexed_attention:
            context, _ = eager_gqa(query, key, value, mask, self.scale, 1, 0.0, False)
            return context
        return F.scaled_dot_product_attention(
            query, key, value, attn_mask=mask, scale=self.scale, is_causal=mask is None and query.size(2) > 1
        ).transpose(1, 2)

    def project_context(self, x, context):
        return getattr(self, self.output_projection_name)(context.flatten(2))


class _RoutedMLP(nn.Module):
    expert_class = _MLP
    shared_expert_class = None
    wide_expert_sum = False
    inactive_router_score = 0
    router_bias_path = "gate.e_score_correction_bias"
    stable_routing = False

    def __init__(self, config, group):
        super().__init__()
        self.config = config
        count = config["n_routed_experts"]
        self.v2 = config["model_type"] == "deepseek_v2"
        self.gate = nn.Linear(config["hidden_size"], count, bias=False)
        if not self.v2:
            module, _, name = self.router_bias_path.rpartition(".")
            self.get_submodule(module).register_buffer(name, torch.zeros(count))
        expert = dict(config, intermediate_size=config["moe_intermediate_size"])
        self.experts = nn.ModuleList(self.expert_class(expert, group) for _ in range(count))
        shared = config["n_shared_experts"]
        shared_width = config.get("shared_experts_intermediate_size", expert["intermediate_size"])
        self.shared_experts = (
            (self.shared_expert_class or self.expert_class)(
                dict(expert, intermediate_size=shared * shared_width), group
            )
            if shared else None
        )

    def route(self, logits, *, corrected_weights=False):
        config = self.config
        top_k = config["num_experts_per_tok"]
        routing = (
            config["n_group"],
            config["topk_group"],
            top_k,
            config["norm_topk_prob"] and (not corrected_weights or top_k > 1),
            config["routed_scaling_factor"],
        )
        if self.v2:
            return deepseek_v2_topk(logits, config.get("topk_method", "greedy"), *routing)
        return deepseek_v3_topk(
            logits, self.get_buffer(self.router_bias_path), *routing,
            inactive_score=self.inactive_router_score, corrected_weights=corrected_weights, stable=self.stable_routing,
        )

    def router_logits(self, tokens):
        return F.linear(tokens.float(), self.gate.weight.float())

    def forward(self, hidden):
        tokens = hidden.flatten(0, 1)
        logits = self.router_logits(tokens)
        weights, selected = self.route(logits)
        accumulation_dtype = weights.dtype if self.wide_expert_sum else None
        result = apply_experts(tokens, self.experts, selected, weights, accumulation_dtype=accumulation_dtype)
        result = result.to(tokens.dtype).reshape_as(hidden)
        return result if self.shared_experts is None else result + self.shared_experts(hidden)


def _fp32_router_keys(model, *, layers="model.layers"):
    return {"e_score_correction_bias"} | {
        f"{layers}.{i}.mlp.gate.weight" for i, layer in enumerate(model.get_submodule(layers))
        if isinstance(layer.mlp, _RoutedMLP)
    }


class _DeepseekLayer(_Layer):
    attention_class = _LatentAttention
    routed_mlp_class = _RoutedMLP

    def __init__(self, config, index, heads, kv_heads, head_dim, group, *, attention=None):
        nn.Module.__init__(self)
        self.self_attn = (
            self.attention_class(config, index, heads, kv_heads, head_dim, group) if attention is None else attention
        )
        schedule = config.get("mlp_layer_types")
        sparse = schedule[index] != "dense" if schedule else index >= config["first_k_dense_replace"]
        if config["model_type"] == "deepseek_v2":
            sparse = index >= config["first_k_dense_replace"] and index % config.get("moe_layer_freq", 1) == 0
        self.mlp = self.routed_mlp_class(config, group) if sparse and config["n_routed_experts"] else _MLP(config, group)
        self.input_layernorm = self.norm_class(config["hidden_size"], config.get("rms_norm_eps", 1e-6))
        self.post_attention_layernorm = self.norm_class(config["hidden_size"], config.get("rms_norm_eps", 1e-6))


def _validate_groups(settings, v2=False):
    count = settings["n_routed_experts"]
    if count is not None:
        _positive_int(count, "n_routed_experts")
        top_k = _positive_int(settings["num_experts_per_tok"], "num_experts_per_tok")
        if top_k > count:
            raise ValueError("num_experts_per_tok exceeds n_routed_experts")
        if not v2 or settings.get("topk_method") == "group_limited_greedy":
            groups = _positive_int(settings["n_group"], "n_group")
            keep = _positive_int(settings["topk_group"], "topk_group")
            if (
                count % groups
                or keep > groups
                or top_k > keep * (count // groups)
                or (not v2 and count // groups < 2)
            ):
                raise ValueError("Invalid DeepSeek expert group sizes")


class _GroupedExpertDecoder(_StandaloneDecoder):
    preserve_mtp = False

    def normalize_checkpoint_index(self, index):
        # Published MTP weights follow the numbered causal decoder layers.
        extra = self.config.get("num_nextn_predict_layers", 0)
        if extra and self.family != "deepseek_v2" and not self.preserve_mtp:
            start = self.config["num_hidden_layers"]
            def is_mtp(name):
                layer = re.match(r"model\.layers\.(0|[1-9][0-9]*)\.", name)
                return layer is not None and start <= int(layer[1]) < start + extra

            index = CheckpointIndexView({name: ref for name, ref in index.refs.items() if not is_mtp(name)})
        return normalize_expert_index(
            index,
            self.config["n_routed_experts"],
            self.config["hidden_size"],
            self.config["moe_intermediate_size"],
            self.family,
        )


class StandaloneDeepseekV3(_GroupedExpertDecoder):
    family = "deepseek_v3"
    layer_class = _DeepseekLayer

    def __init__(self, config):
        v2 = self.family == "deepseek_v2"
        settings = {
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "q_lora_rank": 1536,
            "kv_lora_rank": 512,
            "n_routed_experts": 64 if v2 else 256,
            "n_shared_experts": 2 if v2 else 1,
            "num_experts_per_tok": 6 if v2 else 8,
            "first_k_dense_replace": 0 if v2 else 3,
            "moe_intermediate_size": 1407 if v2 else 2048,
            "routed_scaling_factor": 1.0 if v2 else 2.5,
            "norm_topk_prob": not v2,
            "n_group": None if v2 else 8,
            "topk_group": None if v2 else 4,
            **config,
        }
        if (
            "kimi_k2" in (self.family, config.get("source_model_type"))
            and settings["n_group"] != settings["topk_group"]
        ):
            raise ValueError("Kimi-K2 requires n_group == topk_group")
        if config.get("sliding_window") is not None:
            raise ValueError("DeepSeek MLA requires full causal attention")
        if v2 and (settings.get("ep_size", 1) != 1 or settings.get("scoring_func", "softmax") != "softmax"):
            raise ValueError("DeepSeek V2 requires local experts with softmax routing")
        if v2 and settings.get("topk_method", "greedy") not in ("greedy", "group_limited_greedy"):
            raise ValueError("Unsupported DeepSeek V2 expert routing method")
        if v2:
            _positive_int(settings.get("moe_layer_freq", 1), "moe_layer_freq")
        _validate_groups(settings, v2)
        settings["head_dim"] = settings["qk_rope_head_dim"]
        super().__init__(settings)

    def rotary_embeddings(self, position_ids, dtype):
        return super().rotary_embeddings(position_ids, torch.float32 if self.family == "deepseek_v2" else dtype)



class StandaloneDeepseekV2(StandaloneDeepseekV3):
    family = "deepseek_v2"


class StandaloneKimiK2(StandaloneDeepseekV3):
    family = "kimi_k2"

    def normalize_checkpoint_index(self, index):
        index = super().normalize_checkpoint_index(index)
        # The runtime constructs its nonpersistent RoPE frequencies from config.
        # K2 also published a table sized for the full hidden width per query head.
        full_head = self.config["hidden_size"] // self.config["num_attention_heads"]
        frequency_shapes = {(self.head_dim // 2,), (full_head // 2,)}
        rotary = set()
        for i in range(self.config["num_hidden_layers"]):
            name = f"model.layers.{i}.self_attn.rotary_emb.inv_freq"
            ref = index.refs.get(name)
            if ref is not None:
                if ref.shape not in frequency_shapes or ref.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                    raise ValueError(f"Invalid Kimi K2 rotary frequency buffer: {name}")
                rotary.add(name)
        if rotary:
            return CheckpointIndexView({name: ref for name, ref in index.refs.items() if name not in rotary})
        return index


class StandaloneYoutu(StandaloneDeepseekV3):
    """Youtu uses dense feed-forward blocks and low-rank MLA projections."""

    family = "youtu"

    def __init__(self, config):
        if config.get("num_mtp_layers") or config.get("num_nextn_predict_layers") or config.get("n_routed_experts"):
            raise ValueError("Youtu requires dense decoder layers without auxiliary prediction blocks")
        count = _positive_int(config.get("num_hidden_layers"), "num_hidden_layers")
        _positive_int(config.get("q_lora_rank", 1536), "q_lora_rank")
        super().__init__({
            "tie_word_embeddings": True,
            **config,
            "n_routed_experts": None,
            "first_k_dense_replace": count,
        })


class StandaloneSarvamMLA(StandaloneDeepseekV3):
    """Sarvam-105B uses DeepSeek V3 with direct queries and a single routing group."""

    def __init__(self, config):
        if config.get("model_type") != "sarvam_mla" or config.get("architectures") not in (
            None, [], ["SarvamMLAForCausalLM"], ["DeepseekV3ForCausalLM"]
        ):
            raise ValueError("Expected a SarvamMLAForCausalLM checkpoint")
        if (
            config.get("num_mtp_layers") or config.get("num_nextn_predict_layers")
            or not config.get("moe_router_enable_expert_bias", True)
        ):
            raise ValueError("Sarvam MLA requires a bias-corrected expert router and no MTP layers")
        settings = {
            "vocab_size": 262144, "hidden_size": 4096, "intermediate_size": 16384,
            "num_hidden_layers": 32, "num_attention_heads": 64, "q_lora_rank": None,
            "n_group": 1, "topk_group": 1, "first_k_dense_replace": 1, **config,
            "model_type": "deepseek_v3", "architectures": ["DeepseekV3ForCausalLM"],
        }
        for alias, target, default in (("num_experts", "n_routed_experts", 128),
                                       ("num_shared_experts", "n_shared_experts", 1)):
            if alias in config and target in config and config[alias] != config[target]:
                raise ValueError(f"Conflicting Sarvam MLA expert settings {alias} and {target}")
            settings[target] = config.get(alias, config.get(target, default))
        # The released config declares use_qk_norm alongside ordinary MLA latent norms, with no per-head gains.
        settings.pop("use_qk_norm", None)
        scaling = config.get("rope_scaling")
        if scaling and scaling.get("type") == "deepseek_yarn":
            settings["rope_scaling"] = {k: v for k, v in scaling.items() if k != "type"}
            settings["rope_scaling"]["rope_type"] = "yarn"
        super().__init__(settings)
        self.config.update(model_type="sarvam_mla", architectures=config.get("architectures"))
