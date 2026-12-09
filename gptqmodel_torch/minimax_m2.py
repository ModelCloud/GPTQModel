# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed MiniMax M2 text generation with projected Q/K norms and sigmoid routing."""

import torch

from .decoder_variants import _partial_rotary_width, _PartialRotaryAttention
from .llama import _positive_int, _ProjectedNormAttention, _rotary
from .mixtral import SparseExpertMLP, StandaloneMixtral, _MixtralLayer


class _MiniMaxAttention(_PartialRotaryAttention, _ProjectedNormAttention):
    pass


class _MiniMaxExperts(SparseExpertMLP):
    def __init__(self, config, group):
        super().__init__(config, group)
        self.register_buffer("e_score_correction_bias", torch.zeros(config["num_local_experts"]))

    def route(self, logits):
        scores = logits.float().sigmoid()
        selected = (scores + self.e_score_correction_bias).argsort(dim=-1, descending=True, stable=True)[:, :self.top_k]
        weights = scores.gather(-1, selected)
        return weights / weights.sum(dim=-1, keepdim=True), selected


class _MiniMaxLayer(_MixtralLayer):
    attention_class = _MiniMaxAttention
    mlp_class = _MiniMaxExperts


class StandaloneMiniMaxM2(StandaloneMixtral):
    """MiniMax M2's full causal text decoder in the standalone packed runtime."""

    family = "minimax_m2"
    layer_class = _MiniMaxLayer
    expert_checkpoint_family = "MiniMax M2"
    keep_in_fp32 = ("e_score_correction_bias",)

    def __init__(self, config):
        settings = {
            "head_dim": 128, "num_attention_heads": 48, "num_key_value_heads": 8, "num_local_experts": 256,
            "num_experts_per_tok": 8, "rope_theta": 5e6, "rms_norm_eps": 1e-6, **config,
        }
        schedule = settings.get("attn_type_list")
        if schedule is not None and (
            not isinstance(schedule, list) or len(schedule) != settings.get("num_hidden_layers")
            or any(type(kind) is not int or kind != 1 for kind in schedule)
        ):
            raise ValueError("MiniMax M2 requires full attention on every text layer")
        if (
            settings.get("scoring_func", "sigmoid") != "sigmoid" or settings.get("qk_norm_type", "per_layer") != "per_layer"
            or settings.get("use_qk_norm", True) is not True or settings.get("use_routing_bias", True) is not True
            or settings.get("shared_intermediate_size", 0) != 0 or settings.get("sliding_window") is not None
        ):
            raise ValueError("Expected MiniMax M2 projected Q/K norms and biased sigmoid routing without shared experts")

        head_dim = _positive_int(settings["head_dim"], "head_dim")
        rope = settings.get("rope_parameters")
        if rope is None:
            rope = {}
        if not isinstance(rope, dict) or rope.get("rope_type", rope.get("type", "default")) != "default":
            raise ValueError("MiniMax M2 requires default rotary frequencies")
        rope = dict(rope)
        legacy = settings.get("rotary_dim")
        if legacy is not None:
            _positive_int(legacy, "rotary_dim")
            factor = legacy / head_dim
            if rope.setdefault("partial_rotary_factor", factor) != factor:
                raise ValueError("Conflicting MiniMax M2 rotary dimensions")
        settings["rope_parameters"] = rope
        self.rotary_width = _partial_rotary_width(settings, head_dim, 0.5)
        super().__init__(settings)

    def rotary_embeddings(self, position_ids, dtype):
        return _rotary(position_ids, self.rotary_width, self.rope, dtype)
