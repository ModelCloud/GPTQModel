# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Resolve published VibeVoice ASR owners to the native audio and decoder trees."""

from gptqmodel_torch.attention_keys import canonicalize_attention_key
from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_leaf


_AUDIO_BLOCK_OWNERS = {
    "norm": "input_layernorm", "ffn_norm": "pre_feedforward_layernorm",
    "ffn": "mlp", "linear1": "up", "linear2": "down",
    "gamma": "mixer_scale", "ffn_gamma": "mlp_scale",
}
_PROJECTOR_OWNERS = {"linear_1": "up", "linear_2": "down", "norm": "norm"}


def _encoder_key(path):
    if path.startswith("stem."):
        path = "stages.0." + path.removeprefix("stem.")
    elif path.startswith("conv_layers."):
        index, _, path = path.removeprefix("conv_layers.").partition(".")
        path = f"stages.{int(index) + 1}.{path}"
    elif path.startswith("head."):
        path = "projection." + path.removeprefix("head.conv.")
    path = path.replace(".stage.", ".layers.").replace(".conv.conv.", ".conv.").replace(".mixer.conv.", ".mixer.")
    return ".".join(_AUDIO_BLOCK_OWNERS.get(part, part) for part in path.split("."))


def checkpoint_key(key):
    if key == "language_model.lm_head.weight":
        return "lm_head.weight"
    if key.startswith("language_model.model."):
        key = "model.language_model." + key.removeprefix("language_model.model.")
    if key.startswith("model."):
        legacy = key.removeprefix("model.")
    else:
        legacy = key
    for stream in ("acoustic", "semantic"):
        prefix = f"{stream}_tokenizer_encoder."
        if legacy.startswith(prefix):
            return f"model.audio_tower.{stream}_encoder.{_encoder_key(legacy.removeprefix(prefix))}"
        prefix = f"multi_modal_projector.{stream}_"
        if legacy.startswith(prefix):
            owner, _, parameter = legacy.removeprefix(prefix).partition(".")
            if owner in _PROJECTOR_OWNERS:
                return f"model.audio_tower.{stream}_projector.{_PROJECTOR_OWNERS[owner]}.{parameter}"
    return canonicalize_checkpoint_leaf(canonicalize_attention_key(key))
