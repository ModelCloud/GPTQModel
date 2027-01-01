# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Traceable GPTQ projection group. Every checkpoint operand is an explicit input."""

import torch

from ._numerics import matmul_fp32_reduce


@torch.library.custom_op("gptqmodel::project_int4_group", mutates_args=())
def project_int4_group(x: torch.Tensor, operands: list[torch.Tensor]) -> torch.Tensor:
    """Decode into a single reduction matrix with at most one tile of scratch."""
    k = x.shape[-1]
    n = sum(w.shape[1] for w in operands[::5])
    weight = x.new_empty((k, n))
    shifts = torch.arange(0, 32, 4, device=x.device, dtype=torch.int32)
    start = 0
    for idx in range(0, len(operands), 5):
        packed, zeros, scales, groups, bias = operands[idx:idx+5]
        width = packed.shape[1]
        zero = ((zeros.unsqueeze(-1) >> shifts) & 15).reshape_as(scales).to(torch.int8)
        for row in range(0, k, 256):
            words = packed[row // 8:(row + 256) // 8]
            codes = ((words[:, None, :] >> shifts[:, None]) & 15).reshape(-1, width).to(torch.int8)
            ids = groups[row:row+256].long()
            codes.sub_(zero.index_select(0, ids))
            weight[row:row+256, start:start+width].copy_(codes * scales.index_select(0, ids))
            del codes
        start += width
    bias = torch.cat(operands[4::5])
    flat = x.reshape(-1, k)
    if x.device.type == "cpu":
        with torch.autocast("cpu", enabled=False):
            output = torch.addmm(bias, flat, weight)
    else:
        output = matmul_fp32_reduce(flat, weight, bias=bias, out_dtype=x.dtype)
    return output.reshape(*x.shape[:-1], n)


@project_int4_group.register_fake
def _shape(x, operands):
    return x.new_empty((*x.shape[:-1], sum(w.shape[1] for w in operands[::5])))
