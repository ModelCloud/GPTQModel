# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""BitNet online activation and latent-weight quantization."""

import torch


_BITNET_TILE_ELEMENTS = 1 << 21


def ternary_weights(weight):
    if weight.ndim == 0:
        scale = weight.float().abs().mean().clamp_min(1e-5).reciprocal()
        return ((weight.float() * scale).round().clamp(-1, 1) / scale).to(weight.dtype)
    if weight.numel() == 0:
        return torch.empty(weight.shape, dtype=weight.dtype, device=weight.device)
    values = weight.to(torch.float32, copy=True)
    values.abs_()
    scale = values.mean().clamp_min(1e-5).reciprocal()
    del values
    out = torch.empty(weight.shape, dtype=weight.dtype, device=weight.device)
    row_elements = weight.numel() // weight.shape[0]
    chunk_rows = max(1, _BITNET_TILE_ELEMENTS // max(1, row_elements))
    for start in range(0, weight.shape[0], chunk_rows):
        stop = min(weight.shape[0], start + chunk_rows)
        tile = weight[start:stop].to(torch.float32, copy=True)
        tile.mul_(scale).round_().clamp_(-1, 1).div_(scale)
        out[start:stop].copy_(tile)
        del tile
    return out


def bitnet_input(x, online):
    if not online:
        return x
    if x.numel() == 0:
        return x + (x - x).detach() if torch.is_grad_enabled() and x.requires_grad else x.clone()
    with torch.no_grad():
        value = x.to(torch.float32, copy=True)
        scale = 127 / value.abs().amax(-1, keepdim=True).clamp_min(1e-5)
        value.mul_(scale).round_().clamp_(-128, 127).div_(scale)
        out = value.to(x.dtype)
    if torch.is_grad_enabled() and x.requires_grad:
        out.sub_(x.detach())
        out.add_(x)
    return out


def normalize_online_source(config):
    quant = config["quantization_config"]
    if not isinstance(quant, dict) or (
        quant.get("quant_method") != "bitnet" or quant.get("linear_class") != "autobitlinear"
        or quant.get("quantization_mode") != "online" or quant.get("modules_to_not_convert")
        or quant.get("use_rms_norm")
    ):
        raise ValueError("BitNet conversion requires a dense online AutoBitLinear source")
    del config["quantization_config"]
    config["bitnet_online"] = True
