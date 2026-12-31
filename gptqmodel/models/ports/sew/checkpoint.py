# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bind the released SEW feature projection and upsampling weights."""

from ..wav2vec2.checkpoint import checkpoint_key as acoustic_checkpoint_key
from ..wav2vec2.checkpoint import encoder_checkpoint_key as acoustic_encoder_checkpoint_key


def checkpoint_key(name, *, prefix="sew"):
    owner, _, leaf = name.rpartition(".")
    if owner == f"{prefix}.layer_norm":
        return f"{prefix}.feature_projection.layernorm.{leaf}"
    if owner == f"{prefix}.feature_projection" and leaf in ("weight", "bias"):
        return f"{prefix}.feature_projection.projection.{leaf}"
    if owner == f"{prefix}.encoder.upsample.projection":
        return f"{prefix}.encoder.upsample.{leaf}"
    return acoustic_checkpoint_key(name)


def encoder_checkpoint_key(name):
    return acoustic_encoder_checkpoint_key(name, prefix="sew", normalize=checkpoint_key)
