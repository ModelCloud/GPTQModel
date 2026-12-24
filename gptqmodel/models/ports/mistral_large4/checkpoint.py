# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Released Mistral-Large-4 tensor names and canonical runtime names."""

from __future__ import annotations

import pcre

from ..inkling2_loop.conversion import CheckpointRename as _CheckpointRename
from ..runtime import (
    Concatenate,
    MergeModulelist,
    WeightConverter,
    register_checkpoint_conversion_mapping,
)


class CheckpointRename(_CheckpointRename):
    def reverse_transform(self):
        result = super().reverse_transform()
        result.scope_prefix = self.scope_prefix
        result.base_model_prefix = self.base_model_prefix
        return result


def _root_mapping() -> list:
    return [
        CheckpointRename(r"^vision_encoder\.", "model.vision_tower."),
        CheckpointRename(r"^tok_embeddings\.", "model.language_model.token_embedding."),
        CheckpointRename(r"^lerope\.alpha$", "model.language_model.rotary_emb.alpha"),
        CheckpointRename(r"^layers\.", "model.language_model.layers."),
        CheckpointRename(r"^norm\.", "model.language_model.norm."),
        CheckpointRename(r"^output\.", "lm_head."),
        CheckpointRename(r"^pre_mm_projector_norm\.", "model.multi_modal_projector.norm."),
        CheckpointRename(r"^patch_merger\.", "model.multi_modal_projector.patch_merger."),
        CheckpointRename(r"^vision_language_adapter\.w_in\.", "model.multi_modal_projector.linear_1."),
        CheckpointRename(r"^vision_language_adapter\.w_out\.", "model.multi_modal_projector.linear_2."),
    ]


def _text_mapping() -> list:
    return [
        CheckpointRename(r"\.attention_norm\.", ".input_layernorm."),
        CheckpointRename(r"\.ffn_norm\.", ".post_attention_layernorm."),
        CheckpointRename(r"\.attention\.", ".self_attn."),
        CheckpointRename(r"\.self_attn\.wq\.", ".self_attn.q."),
        CheckpointRename(r"\.self_attn\.wkv_a_with_mqa\.", ".self_attn.kv_a_proj_with_mqa."),
        CheckpointRename(r"\.self_attn\.wkv_b\.", ".self_attn.kv_b_proj."),
        CheckpointRename(r"\.self_attn\.kv_a_norm\.", ".self_attn.kv_a_layernorm."),
        CheckpointRename(r"\.self_attn\.wo\.", ".self_attn.out."),
        CheckpointRename(r"\.indexer\.wq_b\.", ".indexer.q."),
        CheckpointRename(r"\.indexer\.wk\.", ".indexer.k."),
        CheckpointRename(r"\.ssmax_scaling\.s$", ".softmax_scaling.scale"),
        CheckpointRename(r"\.ssmax_scaling\.b$", ".softmax_scaling.bias"),
        CheckpointRename(r"\.gate\.", ".mlp.router."),
        CheckpointRename(r"\.experts\.", ".mlp.experts."),
        CheckpointRename(r"\.shared_experts\.w1\.", ".mlp.shared_experts.gate."),
        CheckpointRename(r"\.shared_experts\.w3\.", ".mlp.shared_experts.up."),
        CheckpointRename(r"\.shared_experts\.w2\.", ".mlp.shared_experts.down."),
        CheckpointRename(r"\.feed_forward\.w1\.", ".mlp.gate."),
        CheckpointRename(r"\.feed_forward\.w3\.", ".mlp.up."),
        CheckpointRename(r"\.feed_forward\.w2\.", ".mlp.down."),
        WeightConverter(
            source_patterns=[
                r"\.mlp\.experts.*.w1.weight",
                r"\.mlp\.experts.*.w3.weight",
            ],
            target_patterns=r"\.mlp\.experts\.gate_up_proj",
            operations=[MergeModulelist(dim=0), Concatenate(dim=1)],
        ),
        WeightConverter(
            source_patterns=r"\.mlp\.experts.*.w2.weight",
            target_patterns=r"\.mlp\.experts\.down_proj",
            operations=[MergeModulelist(dim=0)],
        ),
    ]


def _vision_mapping() -> list:
    return [
        CheckpointRename(r"^patch_conv\.", "patch_embedding."),
        CheckpointRename(r"^ln_pre\.", "input_layernorm."),
        CheckpointRename(r"^transformer\.layers\.", "layers."),
        CheckpointRename(r"\.attention_norm\.", ".input_layernorm."),
        CheckpointRename(r"\.ffn_norm\.", ".post_attention_layernorm."),
        CheckpointRename(r"\.attention\.", ".self_attn."),
        CheckpointRename(r"\.self_attn\.wv\.", ".self_attn.v."),
        CheckpointRename(r"\.self_attn\.wo\.", ".self_attn.out."),
        CheckpointRename(r"\.feed_forward\.w1\.", ".mlp.gate."),
        CheckpointRename(r"\.feed_forward\.w3\.", ".mlp.up."),
        CheckpointRename(r"\.feed_forward\.w2\.", ".mlp.down."),
        CheckpointRename(r"\.self_attn\.wq\.", ".self_attn.q."),
        CheckpointRename(r"\.self_attn\.wk\.", ".self_attn.k."),
    ]


def _compile_renames(mapping):
    return tuple(
        (pcre.compile(rule.source_patterns[0]), rule.target_patterns[0])
        for rule in mapping if isinstance(rule, CheckpointRename)
    )


_ROOT_RENAMES = _compile_renames(_root_mapping())
_TEXT_RENAMES = _compile_renames(_text_mapping()) + (
    (pcre.compile(r"\.experts\.(\d+)\.w1\."), r".experts.\1.gate."),
    (pcre.compile(r"\.experts\.(\d+)\.w2\."), r".experts.\1.down."),
    (pcre.compile(r"\.experts\.(\d+)\.w3\."), r".experts.\1.up."),
)
_VISION_RENAMES = _compile_renames(_vision_mapping())
_TEXT_PREFIX = "model.language_model."
_VISION_PREFIX = "model.vision_tower."


def _apply_renames(name, rules):
    for pattern, replacement in rules:
        name = pattern.sub(replacement, name, count=1)
    return name


def checkpoint_key_for_load(name):
    """Map publisher tensors to an inference shell with defused experts."""
    source = name
    name = _apply_renames(name, _ROOT_RENAMES)
    if name == source:
        return name
    if name.startswith(_TEXT_PREFIX):
        # Text rules also match the top-level layer container.
        name = _apply_renames(name, _TEXT_RENAMES)
        if name.endswith(".qscale_weight"):
            name = name.removesuffix(".qscale_weight") + ".weight_scale_inv"
    elif name.startswith(_VISION_PREFIX):
        name = _VISION_PREFIX + _apply_renames(name.removeprefix(_VISION_PREFIX), _VISION_RENAMES)
    return name


def register_mappings() -> None:
    register_checkpoint_conversion_mapping("mistral_large4", _root_mapping(), overwrite=True)
    register_checkpoint_conversion_mapping("mistral_large4_text", _text_mapping(), overwrite=True)
    register_checkpoint_conversion_mapping(
        "MistralLarge4VisionModel", _vision_mapping(), overwrite=True
    )


__all__ = ["register_mappings"]
