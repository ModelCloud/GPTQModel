# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Greedy text generation constraints for audio-conditioned language models."""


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
