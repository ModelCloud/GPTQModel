# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Zamba2 text decoding with grouped Mamba2 and repeated transformer memory."""

import math

from torch import nn

from .activations import ACT2FN
from .checkpoint import rename_checkpoint_prefixes
from .llama import _positive_int, _rotary
from .mamba2 import _Mixer
from .zamba import _Hybrid, _Memory, _MemoryAttention, _Recurrent, _SharedMemoryDecoder


def _adapters(ids, inputs, outputs, rank):
    return nn.ModuleDict({
        str(index): nn.Sequential(nn.Linear(inputs, rank, bias=False), nn.Linear(rank, outputs, bias=False))
        for index in ids
    })


class _AdaptedAttention(_MemoryAttention):
    def __init__(self, config, ids):
        super().__init__(config)
        self.hybrid_ordinals = config["hybrid_ordinals"]
        for name in ("q", "k", "v"):
            linear = getattr(self, f"{name}_proj")
            self.add_module(f"linear_{name}_adapter_list", _adapters(
                ids, linear.in_features, linear.out_features, config["adapter_rank"],
            ))

    def project_qkv(self, x, index):
        base = super().project_qkv(x, index)
        slot = str(self.hybrid_ordinals[index])
        adapters = (self.linear_q_adapter_list, self.linear_k_adapter_list, self.linear_v_adapter_list)
        return tuple(value + bank[slot](x) for value, bank in zip(base, adapters, strict=True))


class _AdaptedMLP(nn.Module):
    def __init__(self, config, ids):
        super().__init__()
        hidden, inner = config["hidden_size"], config["intermediate_size"]
        self.gate_up_proj = nn.Linear(hidden, 2 * inner, bias=False)
        self.down_proj = nn.Linear(inner, hidden, bias=False)
        self.gate_up_proj_adapter_list = _adapters(ids, hidden, 2 * inner, config["adapter_rank"])
        self.activation = ACT2FN[config["hidden_act"]]

    def forward(self, x, slot):
        gate, up = (self.gate_up_proj(x) + self.gate_up_proj_adapter_list[slot](x)).chunk(2, dim=-1)
        return self.down_proj(self.activation(gate) * up)


class _AdaptedMemory(_Memory):
    def __init__(self, config, memory_slot):
        ordinals = config["hybrid_ordinals"]
        ids = tuple(range(memory_slot, len(ordinals), config["num_mem_blocks"]))
        attention = _AdaptedAttention(config, ids) if config["use_shared_attention_adapter"] else _MemoryAttention(config)
        super().__init__(config, attention=attention, feed_forward=_AdaptedMLP(config, ids))
        self.hybrid_ordinals = ordinals

    def project_output(self, x, index):
        return self.feed_forward(x, str(self.hybrid_ordinals[index]))


class _Zamba2Hybrid(_Hybrid):
    shared_name = "shared_transformer"


def _mamba2(config, index, group):
    return _Mixer(config["mamba_settings"], index, group)


class StandaloneZamba2(_SharedMemoryDecoder):
    family = "zamba2"
    shared_name = _Zamba2Hybrid.shared_name

    @staticmethod
    def layer_class(config, index, heads, kv_heads, head_dim, group):
        ordinal = config["hybrid_ordinals"].get(index)
        if ordinal is None:
            return _Recurrent(config, index, group, mixer_class=_mamba2)
        slot = ordinal % config["num_mem_blocks"]
        memory = _AdaptedMemory(config, slot) if index in config["memory_owners"] else None
        return _Zamba2Hybrid(config, index, group, mixer_class=_mamba2, memory=memory, memory_slot=slot)

    def __init__(self, config):
        cfg = {
            "rms_norm_eps": 1e-5, "tie_word_embeddings": True, "hidden_act": "gelu", "adapter_rank": 128,
            "use_shared_attention_adapter": False, "use_mem_rope": False, "num_mem_blocks": 1, **config,
        }
        width = _positive_int(cfg.get("hidden_size"), "hidden_size")
        heads = _positive_int(cfg.get("num_attention_heads", 32), "num_attention_heads")
        count = _positive_int(cfg.get("num_hidden_layers"), "num_hidden_layers")
        memories = _positive_int(cfg["num_mem_blocks"], "num_mem_blocks")
        _positive_int(cfg["adapter_rank"], "adapter_rank")
        if (
            cfg.get("attention_hidden_size", 2 * width) != 2 * width or 2 * width % heads
            or cfg.get("hidden_mamba_act", "silu") != "silu" or cfg["hidden_act"] not in ("gelu", "silu")
            or cfg.get("sliding_window") is not None or cfg.get("attention_bias") or cfg.get("mlp_bias")
            or cfg.get("use_shared_mlp_adapter", True) is not True
        ):
            raise ValueError("Unsupported Zamba2 transformer memory or Mamba configuration")
        dim = 2 * width // heads
        if any(cfg.get(key) not in (None, dim) for key in ("attention_head_dim", "head_dim")):
            raise ValueError("Zamba2 attention heads must span the concatenated hidden width")
        schedule = cfg.pop("layer_types", None)
        if schedule is None:
            schedule = cfg.get("layers_block_type")
        if not isinstance(schedule, (tuple, list)) or len(schedule) != count or any(
            kind not in ("mamba", "linear_attention", "hybrid") for kind in schedule
        ):
            raise ValueError("Zamba2 requires a Mamba2 or hybrid designation for each layer")
        hybrid = tuple(i for i, kind in enumerate(schedule) if kind == "hybrid")
        declared_hybrids = cfg.get("hybrid_layer_ids")
        if (hybrid and len(hybrid) < memories) or (declared_hybrids is not None and (
            not isinstance(declared_hybrids, (list, tuple)) or tuple(declared_hybrids) != hybrid
        )):
            raise ValueError("Zamba2 memory owners must match the hybrid layer schedule")
        inner = width * _positive_int(cfg.get("mamba_expand", 2), "mamba_expand")
        mamba_heads = _positive_int(cfg.get("n_mamba_heads", 8), "n_mamba_heads")
        if inner % mamba_heads or cfg.get("mamba_headdim", inner // mamba_heads) != inner // mamba_heads:
            raise ValueError("Zamba2 SSM heads must span the Mamba2 inner width")
        kv_heads = cfg.get("num_key_value_heads")
        cfg.update(
            num_attention_heads=heads, head_dim=dim, attention_head_dim=dim,
            num_key_value_heads=heads if kv_heads is None else kv_heads,
            intermediate_size=cfg.get("intermediate_size") or 4 * width,
            memory_owners=hybrid[:memories], hybrid_ordinals={index: n for n, index in enumerate(hybrid)},
        )
        cfg["mamba_settings"] = dict(
            cfg, intermediate_size=inner, num_heads=mamba_heads, head_dim=inner // mamba_heads,
            state_size=_positive_int(cfg.get("mamba_d_state", 64), "mamba_d_state"),
            conv_kernel=_positive_int(cfg.get("mamba_d_conv", 4), "mamba_d_conv"),
            n_groups=cfg.get("mamba_ngroups", 1), chunk_size=cfg.get("chunk_size", 256),
            time_step_limit=(cfg.get("time_step_min", 0.001), math.inf), layer_norm_epsilon=1e-5,
            use_bias=cfg.get("add_bias_linear", False), use_conv_bias=cfg.get("use_conv_bias", True),
        )
        super().__init__(cfg)

    def rotary_embeddings(self, position_ids, dtype):
        return _rotary(position_ids, self.head_dim, self.rope, dtype) if self.config["use_mem_rope"] else None

    def normalize_checkpoint_index(self, index):
        # Published owners retain global hybrid ordinals as sparse adapter keys.
        # Local native exports can instead number each owner's adapters from zero.
        aliases = []
        for slot, owner in enumerate(self.config["memory_owners"]):
            path = f"model.layers.{owner}.{self.shared_name}."
            memory = getattr(self.text_backbone.layers[owner], self.shared_name)
            banks = [("feed_forward.gate_up_proj_adapter_list", memory.feed_forward.gate_up_proj_adapter_list)]
            if self.config["use_shared_attention_adapter"]:
                banks.extend((f"self_attn.linear_{kind}_adapter_list", getattr(memory.self_attn, f"linear_{kind}_adapter_list"))
                             for kind in ("q", "k", "v"))
            for name, bank in banks:
                prefix = path + name + "."
                local = {prefix + str(i) + f".{stage}.weight" for i in range(len(bank)) for stage in (0, 1)}
                present = {key for key in index.keys() if key.startswith(prefix)}
                if local == present:
                    aliases.extend((prefix + str(i) + ".", prefix + key + ".")
                                   for i, key in enumerate(bank.keys()) if str(i) != key)
        return rename_checkpoint_prefixes(index, aliases, "Zamba2") if aliases else index
