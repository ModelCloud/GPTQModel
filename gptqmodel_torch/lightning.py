# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""FP32 head decay and recurrent updates for Lightning Attention."""

import torch


def lightning_head_rates(heads):
    base = 1 << (heads.bit_length() - 1)
    regular = [8 * head / base for head in range(1, base + 1)]
    additional = [4 * (2 * head + 1) / base for head in range(heads - base)]
    levels = torch.tensor(regular + additional, dtype=torch.float32, device="cpu")
    return torch.exp2(-levels)


def lightning_step(query, key, value, state, decay):
    state = state * decay + key.unsqueeze(-1) * value.unsqueeze(-2)
    return torch.einsum("bhd,bhdv->bhv", query, state), state


def lightning_blocks(query, key, value, state, slope, block_size):
    """Evaluate local and recurrent contributions without a full sequence score matrix."""
    length = query.size(2)
    if state is None:
        state = query.new_zeros((*query.shape[:2], key.size(-1), value.size(-1)))
    if length == 1:
        output, state = lightning_step(query.squeeze(2), key.squeeze(2), value.squeeze(2), state, (-slope).exp())
        return output.unsqueeze(2), state

    steps = torch.arange(min(length, block_size), device=query.device)
    distance = steps[:, None] - steps[None, :]
    local_decay = (-slope * distance.clamp_min(0)).exp().tril()
    incoming_decay = (-slope * (steps[:, None] + 1)).exp()
    outgoing_decay = (-slope * steps.flip(0)[:, None]).exp()
    outputs = []
    for q, k, v in zip(query.split(block_size, dim=2), key.split(block_size, dim=2),
                       value.split(block_size, dim=2), strict=True):
        count = q.size(2)
        local = ((q @ k.transpose(-2, -1)) * local_decay[:, :count, :count]) @ v
        outputs.append(local + (q * incoming_decay[:, :count]) @ state)
        state = state * (-slope * count).exp() + (k * outgoing_decay[:, -count:]).transpose(-2, -1) @ v
    return torch.cat(outputs, dim=2), state
