# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Tensor operations shared by the Hunyuan text runtimes."""

import math

from .nn import apply_rotary


def hunyuan_rope_parameters(parameters, theta, head_dim):
    """Normalize the released fixed-alpha configuration to a static rotary base."""
    if not isinstance(parameters, dict) or parameters.get("rope_type", parameters.get("type")) != "dynamic":
        return parameters
    alpha = parameters.get("alpha")
    if alpha is None or alpha == 0:
        return {key: value for key, value in parameters.items() if key != "alpha"}
    if type(alpha) not in (int, float) or not math.isfinite(alpha) or alpha <= 0 or head_dim <= 2:
        raise ValueError("Hunyuan fixed-alpha rotary requires a positive alpha and a head dimension above two")
    theta = parameters.get("rope_theta", theta)
    if type(theta) not in (int, float) or not math.isfinite(theta) or theta <= 0:
        raise ValueError("Hunyuan rope_theta must be a positive finite number")
    return {"rope_type": "default", "rope_theta": theta * alpha ** (head_dim / (head_dim - 2))}


def hunyuan_position_qk(query, key, rotations, query_norm, key_norm):
    cos, sin = rotations
    return query_norm(apply_rotary(query, cos, sin)), key_norm(apply_rotary(key, cos, sin))


def hunyuan_route(gate, tokens, top_k):
    logits = gate(tokens.to(gate.weight.dtype))
    weights, indices = logits.float().softmax(dim=-1).topk(top_k, dim=-1)
    return logits, weights / weights.sum(dim=-1, keepdim=True), indices
