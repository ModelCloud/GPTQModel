# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Resolve published UDOP spatial and T5 checkpoint owners."""

from ..t5.checkpoint import LAZY_CHECKPOINT_ALIASES as T5_LAZY_ALIASES
from ..t5.checkpoint import checkpoint_key as t5_key
from ..t5.checkpoint import checkpoint_key_for_lazy_load as t5_lazy_key


_PATCH_OWNERS = ("patch_embed.proj", "encoder.embed_patches.proj")
_SEQUENCE_BIAS_ALIASES = tuple(
    f"{stack}.relative_bias.biases.0.relative_attention_bias" for stack in ("encoder", "decoder")
)
_LAZY_FALLBACKS = (*_PATCH_OWNERS[1:], *_SEQUENCE_BIAS_ALIASES)
_LAYOUT = {
    **dict.fromkeys(_PATCH_OWNERS, "encoder.patch_embedding"),
    **dict.fromkeys(_SEQUENCE_BIAS_ALIASES, "encoder.layers.0.self_attn.relative_attn_bias"),
    "encoder.cell_2d_embedding.x_position_embeddings": "encoder.x_position_embedding",
    "encoder.cell_2d_embedding.y_position_embeddings": "encoder.y_position_embedding",
    **{
        f"{stack}.relative_bias.biases.{index}.relative_attention_bias": f"{stack}.layout_bias.{axis}"
        for stack in ("encoder", "decoder") for index, axis in ((1, "horizontal"), (2, "vertical"))
    },
}

def _lazy_aliases(keys):
    return (*T5_LAZY_ALIASES, *(("^" + _LAYOUT[key].replace(".", r"\.") + r"(?=\.|$)", key) for key in keys))


LAZY_CHECKPOINT_ALIASES = _lazy_aliases(_LAZY_FALLBACKS)
FEATURE_LAZY_ALIASES = _lazy_aliases(_PATCH_OWNERS[1:])


def checkpoint_key(name):
    module, _, leaf = name.rpartition(".")
    owner = _LAYOUT.get(module)
    return t5_key(name) if owner is None else f"{owner}.{leaf}"


def checkpoint_key_for_lazy_load(name):
    module = name.rpartition(".")[0]
    if module in _LAZY_FALLBACKS:
        return name
    return checkpoint_key(name) if module in _LAYOUT else t5_lazy_key(name)


def feature_checkpoint_key(name):
    module, _, leaf = name.rpartition(".")
    if module == "decoder.embed_patches.proj":
        return f"decoder.patch_embedding.{leaf}"
    if module in _SEQUENCE_BIAS_ALIASES:
        return f"{module.partition('.')[0]}.layout_bias.sequence.{leaf}"
    return checkpoint_key(name)


def feature_lazy_key(name):
    module = name.rpartition(".")[0]
    if module in _SEQUENCE_BIAS_ALIASES or module == "decoder.embed_patches.proj":
        return feature_checkpoint_key(name)
    return checkpoint_key_for_lazy_load(name)
