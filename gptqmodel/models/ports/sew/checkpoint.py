# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bind the released SEW feature projection and upsampling weights."""

from ..wav2vec2.checkpoint import checkpoint_key as acoustic_checkpoint_key


def checkpoint_key(name):
    if name.startswith("sew.layer_norm."):
        return "sew.feature_projection.layernorm." + name.removeprefix("sew.layer_norm.")
    if name in ("sew.feature_projection.weight", "sew.feature_projection.bias"):
        return "sew.feature_projection.projection." + name.rsplit(".", 1)[-1]
    if name.startswith("sew.encoder.upsample.projection."):
        return "sew.encoder.upsample." + name.removeprefix("sew.encoder.upsample.projection.")
    return acoustic_checkpoint_key(name)
