# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Released <-> canonical checkpoint key bijection for Step-5 Preview."""

from __future__ import annotations


_PREFIX = "model.layers."
_ATT = "self_attn."
_INDEX = "self_attn.indexer."
_SPARSE = "self_attn.sparse_indexer_"
_MLP = "mlp."


def _layer(name: str):
    if not name.startswith(_PREFIX):
        return None
    index, sep, suffix = name[len(_PREFIX) :].partition(".")
    if not sep or not index.isdigit():
        return None
    return int(index), suffix


def _replace(text: str, pairs) -> str:
    for source, target in pairs:
        if text == source or text.startswith(source):
            return target + text[len(source) :]
    return text


def _load_suffix(suffix: str) -> str:
    if suffix == "post_attention_layernorm.weight":
        return "post_attn_layernorm.weight"
    pairs = [
        (_ATT + source + ".", _ATT + target + ".")
        for source, target in (
            ("q_proj", "q"),
            ("k_proj", "k"),
            ("v_proj", "v"),
            ("o_proj", "out"),
            ("g_proj", "gate"),
        )
    ]
    pairs += [
        (_SPARSE + name + ".", _INDEX + name + ".")
        for name in ("q_norm", "k_norm", "q", "k", "z", "w")
    ]
    pairs += [
        ("moe.gate.weight", _MLP + "router.weight"),
        ("moe.router_bias", _MLP + "router.bias"),
        ("moe.gate_proj.weight", _MLP + "experts.gate"),
        ("moe.up_proj.weight", _MLP + "experts.up"),
        ("moe.down_proj.weight", _MLP + "experts.down"),
    ]
    pairs += [
        (f"share_expert.{name}_proj.", _MLP + f"shared_experts.{name}.")
        for name in ("gate", "up", "down")
    ]
    pairs += [
        (_MLP + f"{name}_proj.", _MLP + f"{name}.")
        for name in ("gate", "up", "down")
    ]
    return _replace(suffix, pairs)


def _save_suffix(suffix: str) -> str:
    if suffix == "post_attn_layernorm.weight":
        return "post_attention_layernorm.weight"
    pairs = [
        (_INDEX + name + ".", _SPARSE + name + ".")
        for name in ("q_norm", "k_norm", "q", "k", "z", "w")
    ]
    pairs += [
        (_ATT + source + ".weight", _ATT + target + "_proj.weight")
        for source, target in (
            ("q", "q"),
            ("k", "k"),
            ("v", "v"),
            ("out", "o"),
            ("gate", "g"),
        )
    ]
    pairs += [
        (_MLP + "router.weight", "moe.gate.weight"),
        (_MLP + "router.bias", "moe.router_bias"),
    ]
    pairs += [
        (_MLP + f"experts.{name}", f"moe.{name}_proj.weight")
        for name in ("gate", "up", "down")
    ]
    pairs += [
        (_MLP + f"shared_experts.{name}.weight", f"share_expert.{name}_proj.weight")
        for name in ("gate", "up", "down")
    ]
    pairs += [
        (_MLP + f"{name}.weight", _MLP + f"{name}_proj.weight")
        for name in ("gate", "up", "down")
    ]
    return _replace(suffix, pairs)


def _load_vision(name: str) -> str:
    for old, new in (
        ("vision_model.conv1.", "vision_model.patch_embedding."),
        ("vision_model.ln_pre.", "vision_model.patch_layernorm."),
        ("vision_model.ln_post.", "vision_model.final_layernorm."),
        ("vision_model.vit_downsampler1.", "vision_model.downsample.0."),
        ("vision_model.vit_downsampler2.", "vision_model.downsample.1."),
        ("vit_large_projector.", "modality_projector."),
    ):
        if name.startswith(old):
            return new + name[len(old) :]
    if name == "vision_model.positional_embedding":
        return "vision_model.position_embedding"
    prefix = "vision_model.transformer.resblocks."
    if name.startswith(prefix):
        index, sep, suffix = name[len(prefix) :].partition(".")
        if sep and index.isdigit():
            suffix = _replace(
                suffix,
                (
                    ("attn.in_proj_", "self_attn.fused_qkv."),
                    ("attn.out_proj.", "self_attn.out."),
                    ("ln_1.", "input_layernorm."),
                    ("ln_2.", "post_attn_layernorm."),
                    ("ls_1.gamma", "layer_scale_1.gamma"),
                    ("ls_2.gamma", "layer_scale_2.gamma"),
                    ("mlp.c_fc.", "mlp.up."),
                    ("mlp.c_proj.", "mlp.down."),
                ),
            )
            return f"vision_model.layers.{index}.{suffix}"
    return name


def _save_vision(name: str) -> str:
    for old, new in (
        ("vision_model.patch_embedding.", "vision_model.conv1."),
        ("vision_model.patch_layernorm.", "vision_model.ln_pre."),
        ("vision_model.final_layernorm.", "vision_model.ln_post."),
        ("vision_model.downsample.0.", "vision_model.vit_downsampler1."),
        ("vision_model.downsample.1.", "vision_model.vit_downsampler2."),
        ("modality_projector.", "vit_large_projector."),
    ):
        if name.startswith(old):
            return new + name[len(old) :]
    if name == "vision_model.position_embedding":
        return "vision_model.positional_embedding"
    prefix = "vision_model.layers."
    if name.startswith(prefix):
        index, sep, suffix = name[len(prefix) :].partition(".")
        if sep and index.isdigit():
            suffix = _replace(
                suffix,
                (
                    ("self_attn.fused_qkv.", "transformer.resblocks.{index}.attn.in_proj_"),
                    ("self_attn.out.", "transformer.resblocks.{index}.attn.out_proj."),
                    ("input_layernorm.", "transformer.resblocks.{index}.ln_1."),
                    ("post_attn_layernorm.", "transformer.resblocks.{index}.ln_2."),
                    ("layer_scale_1.gamma", "transformer.resblocks.{index}.ls_1.gamma"),
                    ("layer_scale_2.gamma", "transformer.resblocks.{index}.ls_2.gamma"),
                    ("mlp.up.", "transformer.resblocks.{index}.mlp.c_fc."),
                    ("mlp.down.", "transformer.resblocks.{index}.mlp.c_proj."),
                ),
            ).format(index=index)
            return f"vision_model.{suffix}"
    return name


def step5_checkpoint_key_for_load(name: str) -> str:
    if name.startswith("model.embed_tokens."):
        return "model.token_embedding." + name.removeprefix("model.embed_tokens.")
    if name == "model.norm.weight":
        return "model.final_layernorm.weight"
    layer = _layer(name)
    if layer is not None:
        index, suffix = layer
        return f"{_PREFIX}{index}.{_load_suffix(suffix)}"
    return _load_vision(name)


def step5_checkpoint_key_for_save(name: str) -> str:
    if name == "model.token_embedding.weight":
        return "model.embed_tokens.weight"
    if name == "model.final_layernorm.weight":
        return "model.norm.weight"
    layer = _layer(name)
    if layer is not None:
        index, suffix = layer
        return f"{_PREFIX}{index}.{_save_suffix(suffix)}"
    return _save_vision(name)


__all__ = ["step5_checkpoint_key_for_load", "step5_checkpoint_key_for_save"]
