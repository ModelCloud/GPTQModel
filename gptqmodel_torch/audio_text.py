# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared conventions for audio-conditioned language models."""

def normalize_audio_checkpoint(index, family):
    from .checkpoint import rename_checkpoint_prefixes

    aliases = (
        ("language_model.model.", "model.language_model."),
        ("language_model.lm_head.", "lm_head."),
        ("multi_modal_projector.", "model.multi_modal_projector."),
        ("audio_tower.", "model.audio_tower."),
    )
    return rename_checkpoint_prefixes(index, aliases, family)


def suppress_lfm3_speech_tokens(logits, config):
    """Apply LFM3 Omni's explicit text-mode constraints before token selection."""
    forbidden = (
        config.audio_token_id,
        config.audio_out_token_id,
        config.image_token_id,
        config.video_token_id,
        config.mixed_start_token_id,
        config.audio_start_token_id,
    )
    logits[..., list(forbidden)] = float("-inf")
    return logits
