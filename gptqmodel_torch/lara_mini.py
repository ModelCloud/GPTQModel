# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Lara Mini with Gated DeltaNet, local RoPE, and global NoPE."""

from torch import nn
from torch.nn import functional as F

from .checkpoint import CheckpointIndexView, rename_checkpoint_keys, split_checkpoint_rows
from .hybrid_decoder import HybridDecoder
from .llama import _MLP, _Attention, _positive_int
from .mixtral import SparseExpertMLP, normalize_expert_index
from .olmo2 import _Olmo2Norm
from .qwen_hybrid import packed_gated_delta


_LAYER_PATTERN = ("linear_attention", "sliding_attention", "linear_attention", "full_attention", "sliding_attention")


class _LaraAttention(_Attention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.per_head_qk_norm = True
        eps = config["rms_norm_eps"]
        self.q_norm = _Olmo2Norm(head_dim, eps)
        self.k_norm = _Olmo2Norm(head_dim, eps)


class _LaraExperts(SparseExpertMLP):
    def __init__(self, config, group):
        super().__init__(config, group, renormalize=config["norm_topk_prob"])
        self.shared_expert = _MLP(dict(config, intermediate_size=config["shared_expert_intermediate_size"]), group)

    def router_logits(self, tokens):
        return F.linear(tokens.float(), self.gate.weight.float())

    def forward(self, hidden):
        return super().forward(hidden) + self.shared_expert(hidden)


class _LaraLayer(nn.Module):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        self.kind = config["layer_types"][index]
        if self.kind == "linear_attention":
            self.linear_attn = packed_gated_delta(config, index, group)
        else:
            self.self_attn = _LaraAttention(config, index, heads, kv_heads, head_dim, group)
        width, eps = config["hidden_size"], config["rms_norm_eps"]
        self.input_layernorm = _Olmo2Norm(width, eps)
        self.post_attention_layernorm = _Olmo2Norm(width, eps)
        self.mlp = _LaraExperts(config, group)

    def forward(self, hidden, rotations, mask, recurrent_mask, cache):
        normalized = self.input_layernorm(hidden)
        if self.kind == "linear_attention":
            padding = None if recurrent_mask is None else recurrent_mask.squeeze(-1)
            update = self.linear_attn(normalized, cache=cache, attention_mask=padding)
        else:
            positions = rotations if self.kind == "sliding_attention" else None
            update = self.self_attn(normalized, positions, mask, cache)
        hidden = hidden + update
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class StandaloneLaraMini(HybridDecoder):
    family = "lara_mini"
    layer_class = _LaraLayer
    final_norm_name = "norm"
    norm_class = _Olmo2Norm

    def __init__(self, config):
        settings = {
            "vocab_size": 151936, "hidden_size": 1024, "num_hidden_layers": 34, "num_attention_heads": 16,
            "num_key_value_heads": 4, "head_dim": 128, "rms_norm_eps": 1e-6, "tie_word_embeddings": True,
            "sliding_window": 512, "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128,
            "linear_value_head_dim": 128, "linear_num_key_heads": 8, "linear_num_value_heads": 16,
            "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512, "num_experts": 128,
            "num_experts_per_tok": 4, "norm_topk_prob": True,
            **config,
        }
        count = _positive_int(settings["num_hidden_layers"], "num_hidden_layers")
        kinds = settings.get("layer_types")
        if kinds is None:
            kinds = [_LAYER_PATTERN[i % len(_LAYER_PATTERN)] for i in range(count)]
        if not isinstance(kinds, list) or len(kinds) != count or any(kind not in _LAYER_PATTERN for kind in kinds):
            raise ValueError("Lara Mini layer_types must declare linear, sliding, or full attention for every layer")
        if "sliding_attention" in kinds:
            _positive_int(settings["sliding_window"], "sliding_window")
        for name in (
            "linear_conv_kernel_dim", "linear_key_head_dim", "linear_value_head_dim", "linear_num_key_heads",
            "linear_num_value_heads", "moe_intermediate_size", "shared_expert_intermediate_size", "num_experts",
            "num_experts_per_tok",
        ):
            _positive_int(settings[name], name)
        if settings["linear_num_value_heads"] % settings["linear_num_key_heads"]:
            raise ValueError("Lara Mini DeltaNet value heads must be a multiple of its key heads")
        if settings["num_experts_per_tok"] > settings["num_experts"]:
            raise ValueError("Lara Mini num_experts_per_tok exceeds num_experts")
        if type(settings["norm_topk_prob"]) is not bool or settings.get("mlp_bias"):
            raise ValueError("Lara Mini requires a boolean norm_topk_prob and bias-free expert projections")

        settings.update(
            layer_types=kinds, intermediate_size=settings["moe_intermediate_size"], num_local_experts=settings["num_experts"],
        )
        super().__init__(settings)
        self.keep_in_fp32 = {"A_log", "dt_bias"} | {f"model.layers.{i}.mlp.gate.weight" for i in range(count)}

    def normalize_checkpoint_index(self, index):
        index = rename_checkpoint_keys(
            index, lambda name: name.replace(".linear_attn.out_norm.", ".linear_attn.norm."), "Lara Mini",
        )
        config = self.config
        index = normalize_expert_index(
            index, config["num_experts"], config["hidden_size"], config["moe_intermediate_size"], "Lara Mini",
        )
        refs = dict(index.refs)
        for layer, block in enumerate(self.model.layers):
            if block.kind != "linear_attention":
                continue
            mixer = block.linear_attn
            prefix = f"model.layers.{layer}.linear_attn.in_proj"
            sections = (("qkv", mixer.conv_dim), ("z", mixer.value_dim), ("b", mixer.num_v_heads), ("a", mixer.num_v_heads))
            names = tuple((f"{prefix}_{name}.weight", rows) for name, rows in sections)
            split_checkpoint_rows(refs, f"{prefix}.weight", names, (mixer.hidden_size,))
        return index if refs.keys() == index.refs.keys() else CheckpointIndexView(refs)
