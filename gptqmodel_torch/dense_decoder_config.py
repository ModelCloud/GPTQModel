# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint normalization for dense text decoders."""

from .model_config import _positive_int


def doge_config(config):
    config = dict(config)
    if config.get("is_moe", False):
        raise ValueError("Standalone Doge requires the dense checkpoint layout")
    if config.get("sliding_window") is not None:
        raise ValueError("Standalone Doge requires full-history value-dependent attention")
    _positive_int(config.setdefault("keep_window_size", 2048), "keep_window_size")
    config.setdefault("attention_bias", False)
    return config
