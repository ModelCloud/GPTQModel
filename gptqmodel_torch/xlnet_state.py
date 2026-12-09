# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""XLNet's prediction query and recurrent segment replay."""

import torch
from torch.nn import functional as F


def xlnet_generation_inputs(input_ids, mems, dtype, use_mems):
    if mems:
        input_ids = input_ids[:, -2:]
        mems = tuple(layer[:-2] for layer in mems)
    tokens = F.pad(input_ids, (0, 1))
    batch, width = tokens.shape
    perm = torch.zeros((batch, width, width), device=tokens.device, dtype=dtype)
    perm[..., -1] = 1
    return {"input_ids": tokens, "perm_mask": perm, "target_mapping": perm[:, :1], "mems": mems, "use_mems": use_mems}


def xlnet_recurrent_step(forward, prepare, cache, input_ids, layer_count):
    mems = None
    if cache.get_seq_length():
        input_ids = torch.cat((cache.get_recurrent_state(0, 1), input_ids), dim=-1)
        mems = tuple(cache.get_recurrent_state(i).transpose(0, 1) for i in range(layer_count))
    output = forward(**prepare(input_ids, mems=mems, use_mems=True))
    cache.update_recurrent_state(input_ids[:, -1:], 0, 1)
    for i, layer in enumerate(output.mems):
        cache.update_recurrent_state(layer.transpose(0, 1), i)
    return output
