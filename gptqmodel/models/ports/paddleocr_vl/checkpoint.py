# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""PaddleOCR-VL released checkpoint keys and canonical runtime names."""

from __future__ import annotations

import pcre

from ..inkling2_loop.conversion import CheckpointRename
from ..runtime import register_checkpoint_conversion_mapping


_LOAD_PREFIXES = (
    ("model.visual.", "visual."),
    ("model.projector.", "modality_projector."),
    ("model.language_model.", "model."),
)


def _escape(text: str) -> str:
    return pcre.escape(text)


def _sub(prefix: str, leaf: str, target_leaf: str):
    source = r"^" + _escape(prefix) + r"\." + _escape(leaf) + r"\."
    target = prefix + "." + target_leaf + "."
    return source, target


def _indexed(prefix: str, leaf: str, target_leaf: str):
    source = r"^" + _escape(prefix) + r"\.(\d+)\." + _escape(leaf) + r"\."
    target = prefix + r".\1." + target_leaf + "."
    return source, target


def _exact(source: str, target: str):
    return r"^" + _escape(source) + "$", target


def _prefix(source: str, target: str):
    return r"^" + _escape(source) + r"\.", target + "."


_VISION_LAYERS = "visual.vision_model.encoder.layers"
_TEXT_LAYERS = "model.layers"
_HEAD = "visual.vision_model.head"

_rules = [
    _prefix("mlp_AR", "modality_projector"),
    _sub("model", "embed_tokens", "token_embedding"),
    _sub("visual.vision_model", "post_layernorm", "final_layernorm"),
    _indexed(_VISION_LAYERS, "layer_norm1", "input_layernorm"),
    _indexed(_VISION_LAYERS, "layer_norm2", "post_attn_layernorm"),
]
for _role in ("q", "k", "v"):
    _rules.append(_indexed(_VISION_LAYERS, f"self_attn.{_role}_proj", f"self_attn.{_role}"))
_rules.append(_indexed(_VISION_LAYERS, "self_attn.out_proj", "self_attn.out"))
for _old, _new in (("fc1", "up"), ("fc2", "down")):
    _rules.append(_indexed(_VISION_LAYERS, f"mlp.{_old}", f"mlp.{_new}"))
_rules.extend([
    _prefix(_HEAD + ".attention", _HEAD + ".self_attn"),
    _exact(_HEAD + ".self_attn.in_proj_weight", _HEAD + ".self_attn.fused_qkv.weight"),
    _exact(_HEAD + ".self_attn.in_proj_bias", _HEAD + ".self_attn.fused_qkv.bias"),
    _sub(_HEAD + ".self_attn", "out_proj", "out"),
])
for _old, _new in (("fc1", "up"), ("fc2", "down")):
    _rules.append(_sub(_HEAD + ".mlp", _old, _new))
for _role in ("q", "k", "v"):
    _rules.append(_indexed(_TEXT_LAYERS, f"self_attn.{_role}_proj", f"self_attn.{_role}"))
_rules.append(_indexed(_TEXT_LAYERS, "self_attn.o_proj", "self_attn.out"))
_rules.append(_indexed(_TEXT_LAYERS, "post_attention_layernorm", "post_attn_layernorm"))
for _role in ("gate", "up", "down"):
    _rules.append(_indexed(_TEXT_LAYERS, f"mlp.{_role}_proj", f"mlp.{_role}"))
_LOAD_RULE_TEXTS = tuple(_rules)

_LOAD_RULES = tuple((pcre.compile(pattern), replacement) for pattern, replacement in _LOAD_RULE_TEXTS)
_CHECKPOINT_RENAMES = tuple(
    CheckpointRename(source_patterns=pattern, target_patterns=replacement)
    for pattern, replacement in _LOAD_RULE_TEXTS
)
_REVERSE_RULES = tuple(
    (pcre.compile(rule.reverse_transform().source_patterns[0]), rule.reverse_transform().target_patterns[0])
    for rule in reversed(_CHECKPOINT_RENAMES)
)


def _apply(name: str, rules) -> str:
    for pattern, replacement in rules:
        name = pattern.sub(replacement, name, count=1)
    return name


def checkpoint_key_for_load(name: str) -> str:
    for source, target in _LOAD_PREFIXES:
        if name.startswith(source):
            name = target + name[len(source) :]
            break
    return _apply(name, _LOAD_RULES)


def released_checkpoint_key(name: str) -> str:
    return _apply(name, _REVERSE_RULES)


def register_mapping() -> None:
    register_checkpoint_conversion_mapping("paddleocr_vl", list(_CHECKPOINT_RENAMES))


__all__ = ["checkpoint_key_for_load", "released_checkpoint_key", "register_mapping"]
