# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Projection geometry shared by latent attention layers."""

from dataclasses import dataclass

from .config_group import FlatConfigGroup


LATENT_PROJECTION_FAMILIES = frozenset({
    "axk1", "axk2", "bailing_hybrid", "deepseek_v2", "deepseek_v3", "deepseek_v32", "dots3_note_text",
    "glm4_moe_lite", "glm5_next_text", "glm_moe_dsa", "hy_v4", "kimi_k2", "kimi_linear", "longcat_flash",
    "minicpm3", "sarvam_mla", "xing4_0", "youtu",
})


@dataclass(frozen=True)
class LatentProjectionConfig(FlatConfigGroup):
    rotary_dim: int
    content_dim: int
    value_dim: int
    key_value_rank: int
    query_rank: int | None

    wire_fields = {
        "qk_rope_head_dim": "rotary_dim",
        "qk_nope_head_dim": "content_dim",
        "v_head_dim": "value_dim",
        "kv_lora_rank": "key_value_rank",
        "q_lora_rank": "query_rank",
    }


def typed_projection(config):
    """Read a DeepSeek projection or adapt another architecture using its attention block."""
    if "latent_projection" in vars(config):
        return config.latent_projection
    return LatentProjectionConfig(config.qk_rope_head_dim, config.qk_nope_head_dim, config.v_head_dim,
                                 config.kv_lora_rank, config.q_lora_rank)
