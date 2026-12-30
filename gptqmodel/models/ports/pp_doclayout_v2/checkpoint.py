# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalize released detector and reading-order names."""

from ..d_fine.checkpoint import checkpoint_key as hgnet_key
from ..rt_detr_v2.checkpoint import checkpoint_key as detector_key


def checkpoint_key(name):
    if name.startswith("model.backbone.model."):
        return hgnet_key(name)
    if not name.startswith("reading_order."):
        return detector_key(name)
    for source, target in (
        (".encoder.layer.", ".layers."),
        (".attention.self.query.", ".self_attn.q."),
        (".attention.self.key.", ".self_attn.k."),
        (".attention.self.value.", ".self_attn.v."),
        (".attention.output.dense.", ".self_attn.out."),
        (".attention.output.norm.", ".input_layernorm."),
        (".intermediate.dense.", ".mlp.up."),
        (".output.dense.", ".mlp.down."),
        (".output.norm.", ".pre_mlp_layernorm."),
        (".encoder.rel_bias_module.pos_proj.", ".relation_projection."),
        (".relative_head.dense.", ".fused_qk."),
    ):
        name = name.replace(source, target)
    return name
