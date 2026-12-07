# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""PyTorch projections and weight-only RTN export for standard INT4 GPTQ checkpoints."""

import torch
from torch import nn

from .awq_quantize import _quantize_affine_groups


def validate_gptq_config(quant):
    for key in ("method", "quant_method"):
        if key in quant and quant[key] != "gptq":
            raise ValueError(f"Unsupported GPTQ {key}={quant[key]!r}")
    fmt = quant.get("checkpoint_format", quant.get("format", "gptq"))
    if fmt not in ("gptq", "gptq_v2") or quant.get("format", fmt) != fmt:
        raise ValueError("Expected a standard gptq or gptq_v2 checkpoint format")
    if type(quant.get("bits")) is not int or quant["bits"] != 4 or quant.get("pack_dtype", "int32") != "int32":
        raise ValueError("Standalone GPTQ requires 4-bit weights packed in int32 words")
    if quant.get("dynamic"):
        raise ValueError("Per-module dynamic GPTQ quantization is unsupported")
    group_size = quant.get("group_size")
    if type(group_size) is not int or (group_size < 1 and group_size != -1):
        raise ValueError("GPTQ group_size must be positive or -1")
    return group_size


def _unpack_last(words):
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=words.device)
    return ((words.unsqueeze(-1) >> shifts) & 15).flatten(-2)


def _pack_last(codes):
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=codes.device)
    return (codes.to(torch.int32).unflatten(-1, (-1, 8)) << shifts).sum(-1, dtype=torch.int32)


class GPTQLinear(nn.Module):
    def __init__(self, in_features, out_features, group_size, bias, *, checkpoint_format="gptq"):
        super().__init__()
        if in_features % 8 or out_features % 8 or checkpoint_format not in ("gptq", "gptq_v2"):
            raise ValueError("Standard INT4 GPTQ requires input and output widths divisible by eight")
        group = in_features if group_size == -1 else group_size
        groups = (in_features + group - 1) // group
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.checkpoint_format = checkpoint_format
        self.register_buffer("qweight", torch.empty(in_features // 8, out_features, dtype=torch.int32))
        self.register_buffer("qzeros", torch.empty(groups, out_features // 8, dtype=torch.int32))
        self.register_buffer("scales", torch.empty(groups, out_features))
        self.register_buffer("g_idx", torch.arange(in_features, dtype=torch.int32) // group)
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

    def forward(self, x):
        # Tile outputs so peak expanded weight memory stays bounded on wide FFNs.
        tile = max(8, 8 * ((2**20 // self.in_features) // 8))
        groups = self.g_idx.long()
        outputs = []
        for start in range(0, self.out_features, tile):
            end = min(start + tile, self.out_features)
            codes = _unpack_last(self.qweight[:, start:end].T)
            zeros = _unpack_last(self.qzeros[:, start // 8 : end // 8])
            if self.checkpoint_format == "gptq":
                zeros = (zeros + 1) & 15
            weight = (codes - zeros[groups].T).to(x.dtype) * self.scales[:, start:end][groups].T
            bias = self.bias[start:end] if self.bias is not None else None
            outputs.append(nn.functional.linear(x, weight, bias))
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=-1)


@torch.no_grad()
def quantize_gptq_weight(weight, *, group_size=128, checkpoint_format="gptq_v2"):
    """Pack groupwise affine RTN weights into GPTQ v1 or v2 on-disk layout."""
    if weight.ndim != 2 or not weight.numel() or weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("Expected a nonempty floating-point [out, in] projection")
    out_features, in_features = weight.shape
    group = in_features if group_size == -1 else group_size
    if type(group_size) is not int or group < 1 or in_features % group or in_features % 8 or out_features % 8:
        raise ValueError("INT4 GPTQ conversion requires aligned projection and group dimensions")
    if checkpoint_format not in ("gptq", "gptq_v2"):
        raise ValueError("Expected gptq or gptq_v2")
    grouped = weight.reshape(-1, group)
    codes, scales, zeros = _quantize_affine_groups(grouped, 4)
    if not (torch.isfinite(grouped) & torch.isfinite((codes - zeros) * scales)).all():
        raise ValueError("Weights and their decoded grid values must be finite")
    zeros = zeros.reshape(out_features, -1).T.int()
    if checkpoint_format == "gptq":
        zeros = (zeros - 1) & 15
    return {
        "qweight": _pack_last(codes.reshape_as(weight)).T.contiguous(),
        "qzeros": _pack_last(zeros).contiguous(),
        "scales": scales.reshape(out_features, -1).T.contiguous(),
        "g_idx": torch.arange(in_features, device=weight.device, dtype=torch.int32) // group,
    }
