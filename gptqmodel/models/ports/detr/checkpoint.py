# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..rt_detr_v2.checkpoint import checkpoint_key as detection_key


def checkpoint_key(name):
    name = name.replace("model.backbone.conv_encoder.model.", "model.backbone.")
    return detection_key(
        name.replace(".encoder_attn.", ".cross_attn.")
        .replace(".cross_attn.out_proj.", ".cross_attn.out.")
        .replace(".encoder_attn_layer_norm.", ".cross_attn_layer_norm.")
    )
