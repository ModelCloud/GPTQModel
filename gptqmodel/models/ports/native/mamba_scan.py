# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Shared windowed inference scan for native selective state-space mixers."""

import torch
from torch._higher_order_ops.associative_scan import associative_scan


def should_parallel_mamba_scan(signal, enabled):
    return (
        enabled
        and not torch.is_grad_enabled()
        and signal.device.type == "cuda"
        and torch.version.hip is None
        and signal.size(-1) >= 64
    )


def mamba_steps(signal, delta, spectrum, b):
    transitions = (delta[..., None] * spectrum[:, None, :]).exp()
    injection = delta[..., None] * b.float()[:, None, :, :] * signal.float()[..., None]
    return transitions, injection


def _compose_mamba_steps(left, right):
    left_transition, left_injection = left
    right_transition, right_injection = right
    return right_transition * left_transition, right_transition * left_injection + right_injection


def parallel_mamba_scan(signal, delta, spectrum, b, c, state):
    # Window the prefix scan to bound the temporary state history for long prompts.
    output = []
    block_size = 256
    for start in range(0, signal.size(-1), block_size):
        span = slice(start, start + block_size)
        transition, injection = mamba_steps(signal[:, :, span], delta[:, :, span], spectrum, b[:, span])
        if state is not None:
            first = injection[:, :, 0] + transition[:, :, 0] * state
            injection = torch.cat((first.unsqueeze(2), injection[:, :, 1:]), dim=2)
        states = associative_scan(_compose_mamba_steps, (transition, injection), dim=2, combine_mode="generic")[1]
        output.append((states * c[:, None, span, :].float()).sum(-1))
        # The carried state must not retain the entire prefix workspace.
        state = states[:, :, -1].clone()
        del states, transition, injection
    return torch.cat(output, dim=2), state
