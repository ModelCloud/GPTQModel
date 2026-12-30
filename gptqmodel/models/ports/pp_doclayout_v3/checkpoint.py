# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Translate V3's mask pyramid and tied decoder projections at ingress."""

from ..pp_doclayout_v2.checkpoint import checkpoint_key as layout_key


def checkpoint_key(name):
    if name.startswith(("model.decoder.class_embed.", "model.decoder.bbox_embed.")):
        name = name.replace("decoder.class_embed.", "enc_score_head.").replace("decoder.bbox_embed.", "enc_bbox_head.")
    if name.startswith("model.encoder.") and "mask" in name:
        return name.replace(".convolution.", ".conv.").replace(".normalization.", ".norm.").replace(".layers.", ".")
    return layout_key(name).replace("decoder_global_pointer.dense.", "fused_qk.")
