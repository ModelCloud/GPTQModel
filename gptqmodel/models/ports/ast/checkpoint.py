# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Resolve released AudioSet and newer flat-layer checkpoints."""

from ..depth_anything.checkpoint import checkpoint_key as vision_key


def checkpoint_key(name):
    name = name.removeprefix("audio_spectrogram_transformer.")
    if name.startswith("layers."):
        name = "encoder.layer." + name.removeprefix("layers.")
    if name.startswith(("embeddings.", "encoder.layer.", "layernorm.")):
        name = vision_key("backbone." + name).removeprefix("backbone.")
    return (
        name.replace(".distillation_token", ".distillation_embedding")
        .replace(".layernorm_before.", ".input_layernorm.")
        .replace(".layernorm_after.", ".post_attention_layernorm.")
        .replace(".intermediate.dense.", ".mlp.up.")
        .replace(".output.dense.", ".mlp.down.")
    )


def normalize_checkpoint_state(state):
    normalized = {}
    for source, value in state.items():
        owner = checkpoint_key(source)
        if owner in normalized:
            raise ValueError(f"Multiple AST tensors resolve to {owner!r}")
        normalized[owner] = value
    return normalized
