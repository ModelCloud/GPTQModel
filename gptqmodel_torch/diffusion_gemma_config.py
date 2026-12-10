# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint shape compatibility for the DiffusionGemma self-conditioning MLP."""

SELF_CONDITIONING_GATE = "model.decoder.self_conditioning.gate_proj.weight"


def self_conditioning_width(configured, intermediate, index=None):
    if configured is not None:
        return configured
    if index is not None:
        gate = index.refs.get(SELF_CONDITIONING_GATE)
        if gate is not None:
            if len(gate.shape) != 2:
                raise ValueError("DiffusionGemma requires a self-conditioning gate matrix")
            return gate.shape[0]
    return intermediate
