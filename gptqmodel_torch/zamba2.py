# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Zamba2 text decoding with grouped Mamba2 and repeated transformer memory."""


from torch import nn

from .activations import ACT2FN
from .checkpoint import rename_checkpoint_keys, rename_checkpoint_prefixes
from .hybrid_config import zamba2_config
from .llama import _rotary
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
        self.linear_q_adapter_list = _adapters(ids, self.q.in_features, self.q.out_features, config["adapter_rank"])
        self.linear_k_adapter_list = _adapters(ids, self.k.in_features, self.k.out_features, config["adapter_rank"])
        self.linear_v_adapter_list = _adapters(ids, self.v.in_features, self.v.out_features, config["adapter_rank"])

    def project_qkv(self, x, index):
        base = super().project_qkv(x, index)
        slot = str(self.hybrid_ordinals[index])
        adapters = (self.linear_q_adapter_list, self.linear_k_adapter_list, self.linear_v_adapter_list)
        return tuple(value + bank[slot](x) for value, bank in zip(base, adapters, strict=True))


class _AdaptedMLP(nn.Module):
    def __init__(self, config, ids):
        super().__init__()
        hidden, inner = config["hidden_size"], config["intermediate_size"]
        self.fused_gate_up = nn.Linear(hidden, 2 * inner, bias=False)
        self.down = nn.Linear(inner, hidden, bias=False)
        self.gate_up_proj_adapter_list = _adapters(ids, hidden, 2 * inner, config["adapter_rank"])
        self.activation = ACT2FN[config["hidden_act"]]

    def forward(self, x, slot):
        gate, up = (self.fused_gate_up(x) + self.gate_up_proj_adapter_list[slot](x)).chunk(2, dim=-1)
        return self.down(self.activation(gate) * up)


class _AdaptedMemory(_Memory):
    def __init__(self, config, memory_slot):
        ordinals = config["hybrid_ordinals"]
        ids = tuple(range(memory_slot, len(ordinals), config["mem_blocks"]))
        attention = _AdaptedAttention(config, ids) if config["use_shared_attention_adapter"] else _MemoryAttention(config)
        super().__init__(config, attention=attention, mlp=_AdaptedMLP(config, ids))
        self.hybrid_ordinals = ordinals

    def project_output(self, x, index):
        return self.mlp(x, str(self.hybrid_ordinals[index]))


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
        slot = ordinal % config["mem_blocks"]
        memory = _AdaptedMemory(config, slot) if index in config["memory_owners"] else None
        return _Zamba2Hybrid(config, index, group, mixer_class=_mamba2, memory=memory, memory_slot=slot)

    def __init__(self, config):
        super().__init__(zamba2_config(config))

    def rotary_embeddings(self, position_ids, dtype):
        return _rotary(position_ids, self.head_dim, self.rope, dtype) if self.config["use_mem_rope"] else None

    def normalize_checkpoint_index(self, index):
        def canonical(name):
            return name.replace(".feed_forward.", ".mlp.").replace(".mlp.gate_up_proj.", ".mlp.fused_gate_up.")

        index = rename_checkpoint_keys(
            index,
            canonical,
            "Zamba2",
        )
        # Published owners retain global hybrid ordinals as sparse adapter keys.
        # Local native exports can instead number each owner's adapters from zero.
        aliases = []
        for slot, owner in enumerate(self.config["memory_owners"]):
            path = f"model.layers.{owner}.{self.shared_name}."
            memory = self.text_backbone.layers[owner].shared_transformer
            banks = [("mlp.gate_up_proj_adapter_list", memory.mlp.gate_up_proj_adapter_list)]
            if self.config["use_shared_attention_adapter"]:
                attention = memory.self_attn
                banks.extend((
                    ("self_attn.linear_q_adapter_list", attention.linear_q_adapter_list),
                    ("self_attn.linear_k_adapter_list", attention.linear_k_adapter_list),
                    ("self_attn.linear_v_adapter_list", attention.linear_v_adapter_list),
                ))
            for name, bank in banks:
                prefix = path + name + "."
                local = {prefix + str(i) + f".{stage}.weight" for i in range(len(bank)) for stage in (0, 1)}
                present = {key for key in index.keys() if key.startswith(prefix)}
                if local == present:
                    aliases.extend((prefix + str(i) + ".", prefix + key + ".")
                                   for i, key in enumerate(bank.keys()) if str(i) != key)
        return rename_checkpoint_prefixes(index, aliases, "Zamba2") if aliases else index

    @staticmethod
    def checkpoint_export_key(name):
        """Publish the released fused-MLP spelling."""
        return name.replace(".mlp.", ".feed_forward.").replace(".fused_gate_up.", ".gate_up_proj.")
