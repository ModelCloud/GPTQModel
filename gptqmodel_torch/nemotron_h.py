# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Nemotron-H hybrid decoder with independent SSM, attention, MLP and MoE blocks."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import rename_checkpoint_prefixes
from .decoder_variants import _TwoProjectionMLP
from .hybrid_decoder import HybridDecoder
from .llama import _Attention, _positive_int, _RMSNorm, packed_linear
from .mamba2 import _Mixer
from .mixtral import apply_experts, normalize_expert_index
from .mla import deepseek_v3_topk


_MOE_BLOCK_FIELDS = ("moe_intermediate_size", "num_experts_per_tok")


def _mlp(config, group, width, intermediate, bias):
    return _TwoProjectionMLP(
        dict(
            config,
            hidden_size=width,
            intermediate_size=intermediate,
            mlp_bias=bias,
            hidden_act=config.get("mlp_hidden_act", "relu2"),
        ),
        group,
    )


class _MoE(nn.Module):
    preserve_expert_bias = False
    wide_expert_sum = False

    def __init__(self, c, group):
        super().__init__()
        width = c["hidden_size"]
        latent = c.get("moe_latent_size") or width
        bias = c["mlp_bias"]
        count = _positive_int(c["n_routed_experts"], "n_routed_experts")
        groups = _positive_int(c["n_group"], "n_group")
        keep = _positive_int(c["topk_group"], "topk_group")
        top_k = _positive_int(c["num_experts_per_tok"], "num_experts_per_tok")
        if count % groups or count // groups < 2 or keep > groups or top_k > keep * (count // groups):
            raise ValueError("Nemotron-H MoE router group sizes are inconsistent")
        self.routing = (groups, keep, top_k, c["norm_topk_prob"], c["routed_scaling_factor"])
        self.gate = nn.Linear(width, count, bias=False)
        self.gate.register_buffer("e_score_correction_bias", torch.zeros(count))
        self.experts = nn.ModuleList(
            _mlp(c, group, latent, c["moe_intermediate_size"], bias and self.preserve_expert_bias) for _ in range(count)
        )
        self.shared_experts = _mlp(c, group, width, c["moe_shared_expert_intermediate_size"], bias)
        self.fc1_latent_proj = self.fc2_latent_proj = nn.Identity()
        if c.get("moe_latent_size") is not None:
            self.fc1_latent_proj = packed_linear(c, width, latent, group, bias)
            self.fc2_latent_proj = packed_linear(c, latent, width, group, bias)

    def forward(self, hidden):
        tokens = hidden.flatten(0, 1)
        weights, indices = deepseek_v3_topk(
            F.linear(tokens.float(), self.gate.weight.float()), self.gate.e_score_correction_bias, *self.routing
        )
        latent = self.fc1_latent_proj(tokens)
        accumulation_dtype = weights.dtype if self.wide_expert_sum else None
        routed = apply_experts(latent, self.experts, indices, weights, accumulation_dtype=accumulation_dtype)
        routed = routed.to(latent.dtype)
        return self.shared_experts(hidden) + self.fc2_latent_proj(routed).reshape_as(hidden)


class _Block(nn.Module):
    moe_class = _MoE

    def __init__(self, c, index, heads, kv_heads, head_dim, group):
        super().__init__()
        self.block_type = c["layers_block_type"][index]
        self.norm = _RMSNorm(c["hidden_size"], c["rms_norm_eps"])
        self.residual_in_fp32 = c.get("residual_in_fp32", False)
        if self.block_type == "linear_attention":
            self.mixer = _Mixer(
                dict(
                    c,
                    intermediate_size=c["mamba_num_heads"] * c["mamba_head_dim"],
                    num_heads=c["mamba_num_heads"],
                    head_dim=c["mamba_head_dim"],
                    state_size=c["ssm_state_size"],
                    use_bias=c.get("mamba_proj_bias", False),
                ),
                index,
                group,
            )
        elif self.block_type == "full_attention":
            self.mixer = _Attention(c, index, heads, kv_heads, head_dim, group)
        elif self.block_type == "moe":
            self.mixer = self.moe_class(c, group)
        else:
            self.mixer = _mlp(c, group, c["hidden_size"], c["intermediate_size"], c["mlp_bias"])

    def forward(self, hidden, rotations, mask, recurrent_mask, cache):
        x = self.norm(hidden.to(self.norm.weight.dtype))
        if self.block_type == "linear_attention":
            update = self.mixer(x, recurrent_mask, cache)
        elif self.block_type == "full_attention":
            update = self.mixer(x, None, mask, cache)
        else:
            update = self.mixer(x)
        return (hidden.float() if self.residual_in_fp32 else hidden) + update


class StandaloneNemotronH(HybridDecoder):
    family = "nemotron_h"
    layer_class = _Block
    final_norm_name = "norm_f"
    token_embedding_name = "embeddings"
    tied_embedding_key = "model.embeddings.weight"
    keep_in_fp32 = ("e_score_correction_bias",)
    expert_widths_by_layer = None

    def __init__(self, config):
        cfg = {
            "vocab_size": 131072,
            "hidden_size": 4096,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "intermediate_size": 21504,
            "ssm_state_size": 128,
            "mamba_num_heads": 128,
            "mamba_head_dim": 64,
            "n_groups": 8,
            "conv_kernel": 4,
            "chunk_size": 128,
            "layer_norm_epsilon": 1e-5,
            "mlp_bias": False,
            "time_step_limit": (0.0, math.inf),
            "use_conv_bias": True,
            "n_routed_experts": 8,
            "num_experts_per_tok": 2,
            "n_group": 1,
            "topk_group": 1,
            "norm_topk_prob": True,
            "routed_scaling_factor": 1.0,
            "moe_intermediate_size": 7688,
            "moe_shared_expert_intermediate_size": 7688,
        }
        cfg.update(config)
        for old, new in (
            ("mamba_n_groups", "n_groups"),
            ("mamba_d_conv", "conv_kernel"),
            ("mamba_dt_limit", "time_step_limit"),
            ("mamba_conv_bias", "use_conv_bias"),
            ("mamba_chunk_size", "chunk_size"),
        ):
            if old in cfg:
                cfg[new] = cfg[old]
        aliases = {
            "M": "linear_attention",
            "E": "moe",
            "*": "full_attention",
            "-": "mlp",
            "mamba": "linear_attention",
            "attention": "full_attention",
        }
        schedule = cfg.pop("layer_types", None)
        if schedule is None:
            schedule = cfg.get("layers_block_type")
        if schedule is None:
            schedule = cfg.get("hybrid_override_pattern", "ME*-")
        if not isinstance(schedule, (str, list, tuple)):
            raise ValueError("Invalid Nemotron-H layer schedule")
        schedule = [aliases.get(kind, kind) for kind in schedule]
        if not schedule or set(schedule) - {"linear_attention", "full_attention", "mlp", "moe"}:
            raise ValueError("Invalid Nemotron-H layer schedule")
        if (
            cfg.get("sliding_window")
            or cfg.get("num_nextn_predict_layers")
            or cfg.get("mamba_hidden_act", "silu") != "silu"
        ):
            raise ValueError(
                "Nemotron-H standalone requires full attention, SiLU SSM and a checkpoint without MTP blocks"
            )
        super().__init__(
            dict(
                cfg,
                num_hidden_layers=len(schedule),
                layers_block_type=schedule,
                rms_norm_eps=cfg["layer_norm_epsilon"],
                head_dim=cfg.get("head_dim", cfg.get("attention_head_dim", 128)),
                attention_bias=cfg.get("use_bias", False),
            )
        )

    def project_logits(self, hidden):
        # A float32 residual may reach the final normalization when projections are in fp16 or bf16.
        return self.lm_head(hidden.to(self.lm_head.weight.dtype))

    def rotary_embeddings(self, position_ids, dtype):
        return None

    def normalize_checkpoint_index(self, index):
        index = rename_checkpoint_prefixes(index, (("backbone.", "model."),), "Nemotron-H")
        c = self.config
        return normalize_expert_index(
            index,
            c["n_routed_experts"],
            c.get("moe_latent_size") or c["hidden_size"],
            c["moe_intermediate_size"],
            "Nemotron-H",
            module="mixer",
            gated=False,
            inner_by_layer=self.expert_widths_by_layer,
        )


class _PuzzleMoE(_MoE):
    preserve_expert_bias = True
    wide_expert_sum = True


class _PuzzleBlock(_Block):
    moe_class = _PuzzleMoE

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        blocks = config.get("block_configs")
        block = blocks[index] if blocks is not None else None
        if block is not None and block["block_type"] == "moe":
            config = dict(config, **{key: block[key] for key in _MOE_BLOCK_FIELDS if block.get(key) is not None})
        super().__init__(config, index, heads, kv_heads, head_dim, group)


class StandaloneNemotronHPuzzle(StandaloneNemotronH):
    family = "nemotron_h_puzzle"
    layer_class = _PuzzleBlock

    def __init__(self, config):
        blocks = config.get("block_configs")
        draft = config.get("mtp_block_configs")
        mtp = config.get("num_nextn_predict_layers", int(bool(draft)))
        if type(mtp) is not int or mtp not in (0, 1):
            raise ValueError("Nemotron-H Puzzle expects at most one draft predictor")
        if draft and (not mtp or not isinstance(draft, list) or len(draft) != 2 or any(
            not isinstance(block, dict) or block.get("block_type") != kind
            for block, kind in zip(draft, ("attention", "moe"))
        )):
            raise ValueError("Nemotron-H Puzzle expects draft attention followed by MoE")
        settings = dict(
            config, num_nextn_predict_layers=0, use_bias=config.get("attention_bias", config.get("use_bias", False)),
        )
        if blocks is not None:
            kinds = ("mamba", "attention", "moe")
            if not isinstance(blocks, list) or not blocks or any(
                not isinstance(block, dict) or block.get("block_type") not in kinds for block in blocks
            ):
                raise ValueError("Nemotron-H Puzzle requires an ordered list of Mamba, attention or MoE blocks")
            for block in blocks:
                allowed = {"block_type", *_MOE_BLOCK_FIELDS} if block["block_type"] == "moe" else {"block_type"}
                if block.keys() - allowed:
                    raise ValueError("Unsupported Nemotron-H Puzzle block options")
                for field in _MOE_BLOCK_FIELDS:
                    if block.get(field) is not None:
                        _positive_int(block[field], field)
            settings.pop("layer_types", None)
            settings["layers_block_type"] = [block["block_type"] for block in blocks]
            self.expert_widths_by_layer = {
                index: block["moe_intermediate_size"] for index, block in enumerate(blocks)
                if block.get("moe_intermediate_size") is not None
            }
        super().__init__(settings)
        self.auxiliary_tensor_prefixes = ("mtp.",) if mtp else ()
