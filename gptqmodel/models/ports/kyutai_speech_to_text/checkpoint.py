# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Resolve the released joint embedding and Mimi checkpoint names."""

import pcre

from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key

from ..inkling2_loop.conversion import CheckpointRename
from ..runtime import register_checkpoint_conversion_mapping


_ALIASES = [
    (r"^model\.embed_tokens\.embed_tokens\.", "model.token_embedding."),
    (r"^model\.layers\.(\d+)\.mlp\.fc1\.", r"model.layers.\1.mlp.fused_gate_up."),
    (r"^model\.layers\.(\d+)\.mlp\.fc2\.", r"model.layers.\1.mlp.down."),
]
for _source, _runtime in (("q", "q"), ("k", "k"), ("v", "v"), ("o", "out")):
    _ALIASES.append((
        rf"^model\.layers\.(\d+)\.self_attn\.{_source}_proj\.linear\.",
        rf"model.layers.\1.self_attn.{_runtime}.",
    ))
for _stack in ("encoder", "decoder"):
    _ALIASES.extend((
        (rf"^codec_model\.{_stack}_transformer\.layers\.(\d+)\.mlp\.fc1\.",
         rf"codec_model.{_stack}_transformer.layers.\1.mlp.up."),
        (rf"^codec_model\.{_stack}_transformer\.layers\.(\d+)\.mlp\.fc2\.",
         rf"codec_model.{_stack}_transformer.layers.\1.mlp.down."),
    ))
for _domain in ("semantic", "acoustic"):
    _branch = f"{_domain}_residual_vector_quantizer"
    _ALIASES.extend((
        (rf"^codec_model\.quantizer\.{_branch}\.input_proj\.",
         f"codec_model.quantizer.{_branch}.input_projection."),
        (rf"^codec_model\.quantizer\.{_branch}\.output_proj\.",
         f"codec_model.quantizer.{_branch}.output_projection."),
    ))
_ALIASES.append((r"^codec_model\.", "audio_codec."))
_RULES = tuple((pcre.compile(pattern), replacement) for pattern, replacement in _ALIASES)


def checkpoint_key(name):
    for rule, replacement in _RULES:
        name = rule.sub(replacement, name, count=1)
    return canonicalize_checkpoint_key(name)


def register_mapping():
    register_checkpoint_conversion_mapping(
        "kyutai_speech_to_text", [CheckpointRename(source, target) for source, target in _ALIASES]
    )
