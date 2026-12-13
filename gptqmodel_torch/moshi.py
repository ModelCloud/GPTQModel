# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed Moshi temporal decoding with private fused prompts and sliding KV."""

from functools import partial

import torch
from torch import nn

from .checkpoint import CheckpointIndexView
from .llama import _Attention, _Layer, _positive_int, _StandaloneDecoder, packed_linear
from .llama_layers import FusedSwiGLU
from .llava import _ModalPrefill


def moshi_temporal_index(index):
    return CheckpointIndexView({
        name.removeprefix("decoder."): ref for name, ref in index.refs.items() if name.startswith("decoder.")
    })


class MoshiProjection(nn.Module):
    """Keep the released projection tensor under its linear child."""

    def __init__(self, linear):
        super().__init__()
        self.linear = linear

    def forward(self, x):
        return self.linear(x)


class _MoshiAttention(_Attention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        for name in ("q", "k", "v", "out"):
            setattr(self, name, MoshiProjection(getattr(self, name)))


class _MoshiMLP(FusedSwiGLU):
    def __init__(self, config, group):
        super().__init__(
            config["hidden_size"], config["intermediate_size"], bias=False,
            linear=partial(packed_linear, config, group_size=group),
        )


class _MoshiLayer(_Layer):
    attention_class = _MoshiAttention
    mlp_class = _MoshiMLP


class _MoshiPrefill(_ModalPrefill):
    def decode_step(self, input_ids, cache, context, values):
        embeddings = values.get("inputs_embeds")
        if embeddings is None:
            return super().decode_step(input_ids, cache, context, values)
        mask = context.attention_mask
        return self.model(
            inputs_embeds=self.model.fused_embeddings(input_ids, embeddings),
            attention_mask=mask, position_ids=self.position_ids(mask, input_ids.size(1)), cache=cache, use_cache=True,
        ).logits[:, -1]


class StandaloneMoshi(_StandaloneDecoder):
    """Moshi's temporal text head, with optional fused embeddings from the caller."""

    family = "moshi"
    extra_input_tokens = 1
    layer_class = _MoshiLayer
    processor_options = frozenset({"inputs_embeds"})

    def __init__(self, config):
        if config.get("architectures") == ["MoshiForConditionalGeneration"]:
            raise ValueError("Extract the temporal decoder with quantize_moshi_temporal_checkpoint")
        if config.get("mlp_bias") or config.get("attention_bias") or config.get("tie_word_embeddings"):
            raise ValueError("Moshi temporal weights require bias-free projections and an untied text head")
        ffn = _positive_int(config.get("ffn_dim", 22528), "ffn_dim")
        if ffn % 2:
            raise ValueError("Moshi ffn_dim must contain two equal-width projections")
        super().__init__({"rms_norm_eps": 1e-8, "sliding_window": 3000, **config, "intermediate_size": ffn // 2})

    def normalize_checkpoint_index(self, index):
        from .checkpoint import rename_checkpoint_keys

        return rename_checkpoint_keys(
            index,
            lambda name: name.replace(".mlp.fc1.", ".mlp.fused_gate_up.")
            .replace(".mlp.up.", ".mlp.fused_gate_up."),
            "Moshi",
        )

    @staticmethod
    def checkpoint_export_key(name):
        """Publish the released ``fc1``/``fc2`` feed-forward leaves."""
        return name.replace(".mlp.fused_gate_up.", ".mlp.fc1.").replace(".mlp.down.", ".mlp.fc2.")

    def fused_embeddings(self, input_ids, inputs_embeds):
        if (
            not isinstance(inputs_embeds, torch.Tensor) or not inputs_embeds.is_floating_point()
            or inputs_embeds.shape != (*input_ids.shape, self.config["hidden_size"])
        ):
            raise ValueError("Moshi fused embeddings must match the submitted prompt and hidden width")
        return inputs_embeds.to(device=self.device, dtype=self.dtype)

    def media_embeddings(self, input_ids, _pixel_values, *, inputs_embeds):
        return self.fused_embeddings(input_ids, inputs_embeds)

    def continuous_dispatch(self, **kwargs):
        dispatcher = super().continuous_dispatch(**kwargs)
        dispatcher.conditional = _MoshiPrefill(self)
        return dispatcher
