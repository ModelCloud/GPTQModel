# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Kimi Linear 48B attention and routed checkpoint layouts."""

import re

from .checkpoint import CheckpointIndexView, rename_checkpoint_keys, split_checkpoint_rows
from .deepseek import _LatentAttention, _RoutedMLP
from .kda import _KDADecoder, _KDALayer
from .llama import _positive_int
from .model_config import mla_config


class _KimiLatentAttention(_LatentAttention):
    def rotate(self, tensor, rotations):
        return tensor


class _KimiRoutedMLP(_RoutedMLP):
    def __init__(self, config, group):
        super().__init__(config, group)
        self.wide_expert_sum = config["kimi_release_layout"]

    def route(self, logits):
        # The released remote-code router adds its correction to the score
        # tensor in place. The native checkpoint path uses it for selection.
        return super().route(logits, corrected_weights=self.wide_expert_sum)


class _KimiLinearLayer(_KDALayer):
    attention_class = _KimiLatentAttention
    routed_mlp_class = _KimiRoutedMLP


def _rename_key(name):
    if ".block_sparse_moe." in name:
        name = name.replace(".block_sparse_moe.", ".mlp.")
        name = re.sub(
            r"(\.mlp\.experts\.\d+)\.w([123])\.",
            lambda match: f"{match[1]}.{('gate_proj', 'down_proj', 'up_proj')[int(match[2]) - 1]}.",
            name,
        )
    return name.replace(".self_attn.forget_gate.", ".self_attn.")


class StandaloneKimiLinear(_KDADecoder):
    family = "kimi_linear"
    layer_class = _KimiLinearLayer

    def __init__(self, config):
        if (
            config.get("use_attn_residuals") or config.get("attn_res_block_size") is not None
            or not config.get("mla_use_nope", True) or config.get("moe_router_activation_func", "sigmoid") != "sigmoid"
            or config.get("moe_layer_freq", 1) != 1 or config.get("use_grouped_topk", True) is not True
        ):
            raise ValueError("Standalone Kimi Linear requires the NoPE MLA and grouped sigmoid routing layout")
        settings = {
            "rms_norm_eps": 1e-5,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "q_lora_rank": None,
            "kv_lora_rank": 512,
            "n_routed_experts": config.get("num_experts", config.get("num_local_experts", 256)),
            "n_shared_experts": config.get("num_shared_experts", 1),
            "num_experts_per_tok": config.get("num_experts_per_token", 8),
            "first_k_dense_replace": 1,
            "moe_intermediate_size": 1024,
            "routed_scaling_factor": 2.446,
            "norm_topk_prob": config.get("moe_renormalize", True),
            "n_group": config.get("num_expert_group", 1),
            "topk_group": 1,
            "kimi_release_layout": False,
            **config,
        }
        for field in ("qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim", "kv_lora_rank"):
            _positive_int(settings[field], field)
        if settings["q_lora_rank"] is not None:
            _positive_int(settings["q_lora_rank"], "q_lora_rank")
        # The release's generic head_dim is unrelated to either attention layout.
        settings["head_dim"] = settings["qk_rope_head_dim"]
        count = _positive_int(settings.get("num_hidden_layers"), "num_hidden_layers")
        linear = {
            "short_conv_kernel_size": settings.get("linear_conv_kernel_dim", 4),
            "head_dim": settings.get("linear_head_dim", 128),
            "num_heads": settings.get("linear_num_heads", 32),
            **(settings.get("linear_attn_config") or {}),
        }
        linear["num_kv_heads"] = linear["num_heads"]
        settings["linear_attn_config"] = linear
        if settings.get("layer_types") is None:
            full = linear.get("full_attn_layers")
            kda = linear.get("kda_layers")
            if full is not None or kda is not None:
                if full is None or kda is None or any(type(i) is not int for i in (*full, *kda)) or (
                    sorted([*full, *kda]) != list(range(1, count + 1))
                ):
                    raise ValueError("Kimi Linear one-based attention schedules must cover each layer once")
                settings["layer_types"] = ["full_attention" if i in full else "linear_attention" for i in range(1, count + 1)]
            else:
                settings["layer_types"] = [
                    "full_attention" if i and i % 4 == 0 else "linear_attention" for i in range(count)
                ]
        schedule = settings.get("mlp_layer_types")
        if schedule is not None and (len(schedule) != count or any(kind not in ("dense", "sparse") for kind in schedule)):
            raise ValueError("mlp_layer_types must declare dense or sparse MLPs for each Kimi Linear layer")
        super().__init__(mla_config(settings))

    @classmethod
    def from_dense_index(cls, config, index):
        released = config.get("kimi_release_layout")
        if released is None:
            released = any(".block_sparse_moe." in name or name.endswith(".q_conv1d.weight") for name in index.keys())
        if type(released) is not bool:
            raise ValueError("kimi_release_layout must be a boolean")
        model = cls(dict(config, kimi_release_layout=released))
        model.packed_config = dict(config, kimi_release_layout=released)
        return model

    from_packed_index = from_dense_index

    def normalize_checkpoint_index(self, index):
        index = super().normalize_checkpoint_index(rename_checkpoint_keys(index, _rename_key, "Kimi Linear"))
        refs = dict(index.refs)
        for i, layer in enumerate(self.model.layers):
            if not layer.linear:
                continue
            prefix = f"model.layers.{i}.self_attn"
            attention = layer.self_attn
            split_checkpoint_rows(
                refs, f"{prefix}.conv1d.weight",
                [(f"{prefix}.{part}_conv1d.weight", attention.heads * attention.dim) for part in "qkv"],
                (1, attention.kernel),
            )
        return CheckpointIndexView(refs) if refs.keys() != index.refs.keys() else index
