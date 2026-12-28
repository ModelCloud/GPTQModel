# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Translate BLIP-2 released tensor namespaces at checkpoint ingress."""

from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key

from ..blip.checkpoint import checkpoint_key as blip_checkpoint_key
from ..t5.checkpoint import (
    LAZY_CHECKPOINT_ALIASES as T5_LAZY_CHECKPOINT_ALIASES,
)
from ..t5.checkpoint import (
    checkpoint_key as t5_checkpoint_key,
)
from ..t5.checkpoint import (
    checkpoint_key_for_lazy_load as t5_checkpoint_key_for_lazy_load,
)


_QUERY_NAMES = {
    "query": "q",
    "key": "k",
    "value": "v",
}
_LANGUAGE_PREFIX = "language_model."

LAZY_CHECKPOINT_ALIASES = tuple(
    (r"^language_model\." + pattern.removeprefix("^"), _LANGUAGE_PREFIX + target)
    for pattern, target in T5_LAZY_CHECKPOINT_ALIASES
)


def checkpoint_key(name):
    if name == "query_tokens":
        return "qformer.query_tokens"
    if name.startswith("vision_model."):
        return blip_checkpoint_key(name)
    if name.startswith("qformer.encoder.layer."):
        name = name.replace("qformer.encoder.layer.", "qformer.layers.")
        name = name.replace(".crossattention.attention.", ".cross_attn.self.")
        name = name.replace(".attention.attention.", ".self_attn.self.")
        name = name.replace(".crossattention.output.", ".cross_attn.output.")
        name = name.replace(".attention.output.", ".self_attn.output.")
        name = name.replace(".output.dense.", ".output.out.")
        name = name.replace(".intermediate_query.dense.", ".mlp.up.")
        name = name.replace(".output_query.dense.", ".mlp.down.")
        name = name.replace(".output_query.LayerNorm.", ".final_layernorm.")
        return ".".join(_QUERY_NAMES.get(part, part) for part in name.split("."))
    if name.startswith("language_model.model.decoder."):
        return canonicalize_checkpoint_key(
            name.replace(".fc1.", ".up.").replace(".fc2.", ".down.")
        )
    if name.startswith(("language_model.encoder.", "language_model.decoder.", "language_model.shared.")):
        return _LANGUAGE_PREFIX + t5_checkpoint_key(name.removeprefix(_LANGUAGE_PREFIX))
    return name


def checkpoint_key_for_lazy_load(name):
    if name.startswith(("language_model.encoder.", "language_model.decoder.", "language_model.shared.")):
        return _LANGUAGE_PREFIX + t5_checkpoint_key_for_lazy_load(name.removeprefix(_LANGUAGE_PREFIX))
    return checkpoint_key(name)
