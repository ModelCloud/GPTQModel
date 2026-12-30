# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Kimi Linear 48B attention and routed checkpoint layouts."""

import pcre

from .checkpoint import CheckpointIndexView, rename_checkpoint_keys, split_checkpoint_rows
from .deepseek import _LatentAttn, _RoutedMLP
from .hybrid_config import kimi_linear_config
from .kda import _KDADecoder, _KDALayer


class _KimiLatentAttn(_LatentAttn):
    def rotate(self, tensor, rotations):
        return tensor


class _KimiRoutedMLP(_RoutedMLP):
    def __init__(self, config, group):
        super().__init__(config, group)
        self.wide_expert_sum = config["kimi_release_layout"]
        if self.wide_expert_sum:
            self.inactive_router_score = 0

    def route(self, logits):
        # The released remote-code router adds its correction to the score
        # tensor in place. The native checkpoint path uses it for selection.
        return super().route(logits, corrected_weights=self.wide_expert_sum)


class _KimiLinearLayer(_KDALayer):
    attn_class = _KimiLatentAttn
    routed_mlp_class = _KimiRoutedMLP


def _rename_key(name):
    name = name.replace(".self_attention_res_", ".self_attn_res_")
    if ".block_sparse_moe." in name:
        name = name.replace(".block_sparse_moe.", ".mlp.")
        name = pcre.sub(
            r"(\.mlp\.experts\.\d+)\.w([123])\.",
            lambda match: f"{match[1]}.{('gate', 'down', 'up')[int(match[2]) - 1]}.",
            name,
        )
    return name.replace(".self_attn.forget_gate.", ".self_attn.")


class StandaloneKimiLinear(_KDADecoder):
    family = "kimi_linear"
    layer_class = _KimiLinearLayer

    def __init__(self, config):
        super().__init__(kimi_linear_config(config))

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
            attn = layer.self_attn
            split_checkpoint_rows(
                refs, f"{prefix}.conv1d.weight",
                [(f"{prefix}.{part}_conv1d.weight", attn.attn_heads * attn.head_dim) for part in "qkv"],
                (1, attn.kernel),
            )
        return CheckpointIndexView(refs) if refs.keys() != index.refs.keys() else index
