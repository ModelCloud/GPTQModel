# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""LLaVA configuration shared by prompt preparation and inference."""


def llava_image_token_count(height, width, patch_size, additional_tokens, strategy):
    """Number of LLaVA placeholders for the processed CLIP patch grid."""
    return (height // patch_size) * (width // patch_size) + additional_tokens - (strategy == "default")


def llava_image_token_id(config):
    return config.get("image_token_id", config.get("image_token_index", 32000))


def llava_vision_config(config):
    vision = config.get("vision_config")
    if vision is None:
        vision = {
            "hidden_size": 1024,
            "intermediate_size": 4096,
            "patch_size": 14,
            "image_size": 336,
            "num_attention_heads": 16,
            "num_hidden_layers": 24,
        }
    if vision.get("model_type", "clip_vision_model") != "clip_vision_model":
        raise ValueError("Standalone LLaVA requires a CLIP vision tower")
    return clip_vision_config(vision)


def clip_vision_config(vision):
    """Fill the shared CLIP tower defaults for an explicit vision configuration."""
    return {
        "hidden_size": 768,
        "intermediate_size": 3072,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "num_channels": 3,
        "image_size": 224,
        "patch_size": 32,
        "hidden_act": "quick_gelu",
        "layer_norm_eps": 1e-5,
        **vision,
    }
