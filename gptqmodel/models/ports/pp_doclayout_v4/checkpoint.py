# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Canonical names for the two reading-order heads."""

from ..pp_doclayout_v2.checkpoint import checkpoint_key as layout_key


def checkpoint_key(name):
    for source, target in (
        ("model.decoder.relative_order_head.s2r_fusion.closure_weight", "model.s2r_fusion.a"),
        ("model.decoder.relative_order_head.global_pointer.", "model.relative."),
        ("model.decoder.successor_order_head.global_pointer.", "model.successor."),
        ("model.decoder.relative_order_head.proj.", "model.relative.proj."),
        ("model.decoder.successor_order_head.proj.", "model.successor.proj."),
        ("model.decoder_order_head.", "model.relative.proj."),
        ("model.decoder_global_pointer.", "model.relative."),
        ("model.decoder_roor_order_head.", "model.successor.proj."),
        ("model.decoder_roor_global_pointer.", "model.successor."),
    ):
        if name.startswith(source):
            name = target + name.removeprefix(source)
            return name.replace(".q_proj.", ".q.").replace(".k_proj.", ".k.")
    return layout_key(name)


def feature_key(name):
    """Accept both standalone and detector-prefixed page weights."""
    return checkpoint_key("model." + name.removeprefix("model."))
