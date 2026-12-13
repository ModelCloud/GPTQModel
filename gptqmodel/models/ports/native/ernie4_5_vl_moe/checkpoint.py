# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Scope released Ernie VL router conversion to the text-router owners."""

from dataclasses import replace

from transformers.core_model_loading import WeightConverter


def scope_text_router_conversion(model, load_config):
    # The released text router uses the same gate leaf as the canonical
    # dense FFN. Apply the router transpose only to layers with a router.
    conversions = load_config.weight_mapping or ()
    text_router = next((
        conversion for conversion in conversions
        if isinstance(conversion, WeightConverter) and conversion.target_patterns == ["mlp.text_moe.gate.weight"]
    ), None)
    if text_router is None:
        return load_config

    router_leaf = ".mlp.text_moe.router.weight"
    base_prefix = model.base_model_prefix
    router_owners = sorted(
        key.removesuffix(router_leaf).removeprefix(base_prefix + ".")
        for key in model.state_dict()
        if key.endswith(router_leaf)
    )
    scoped_conversions = []
    for conversion in conversions:
        if conversion is text_router:
            for owner in router_owners:
                scoped = conversion.copy(
                    conversion.source_patterns, conversion.target_patterns, operations=conversion.operations,
                )
                scoped.scope_prefix = owner
                scoped.base_model_prefix = base_prefix
                scoped_conversions.append(scoped)
        else:
            scoped_conversions.append(conversion)
    return replace(load_config, weight_mapping=scoped_conversions)
