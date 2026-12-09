# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""LLaVA-Qwen2 checkpoint options shared by the packed and local decoders."""

from types import SimpleNamespace


VISION_DEFAULTS = {
    "image_aspect_ratio": "square",
    "s2": False,
    "s2_scales": "336,672,1008",
    "tune_mm_mlp_adapter": False,
    "mm_use_im_start_end": False,
    "tokenizer_model_max_length": None,
    "unfreeze_mm_vision_tower": False,
}


def multimodal_config(config):
    return SimpleNamespace(**{
        **VISION_DEFAULTS,
        "mm_vision_tower": config.get("vision_tower", "mobileclip_l_1024"),
        "mm_hidden_size": 3072,
        "mm_projector_type": "mlp2x_gelu",
        "mm_patch_merge_type": "flat",
        "mm_vision_select_layer": -2,
        "mm_vision_select_feature": "patch",
        "vision_config": None,
        "tokenizer_padding_side": "right",
        **config,
    })
