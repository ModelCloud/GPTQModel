# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""BitNet online activation and latent-weight quantization."""

import torch


_BITNET_TILE_ELEMENTS = 1 << 21
# The scale pass runs before the output allocation, so 4M FP32 elements (16 MiB)
# never exceeds the 2M-element output tile plus the returned projection.
_BITNET_SCALE_TILE_ELEMENTS = 1 << 22
# One FP32 activation tile plus the wider-input bound that avoids a second
# abs plane; see bitnet_input.
_BITNET_ACTIVATION_TILE_ELEMENTS = 1 << 23
_BITNET_WIDE_AMAX_ELEMENTS = 1 << 22


def _sum_abs_tile_fp64(tile, mps):
    # Private helper called under torch.no_grad() on a non-negative scratch tile;
    # the MPS branch may rescale `tile` in place to avoid FP32 sum overflow.
    if not mps:
        return tile.sum(dtype=torch.float64)
    peak = tile.amax()
    if torch.isfinite(peak) and peak > 0:
        tile.div_(peak)
        return tile.sum().to(device="cpu", dtype=torch.float64) * peak.to(
            device="cpu", dtype=torch.float64
        )
    return tile.sum().to(device="cpu", dtype=torch.float64)


def ternary_weights(weight):
    if weight.ndim == 0:
        scale = weight.float().abs().mean().clamp_min(1e-5).reciprocal()
        return ((weight.float() * scale).round().clamp(-1, 1) / scale).to(weight.dtype)
    if weight.numel() == 0:
        return torch.empty(weight.shape, dtype=weight.dtype, device=weight.device)
    row_elements = weight.numel() // weight.shape[0]
    scale_rows = max(1, _BITNET_SCALE_TILE_ELEMENTS // max(1, row_elements))
    chunk_rows = max(1, _BITNET_TILE_ELEMENTS // max(1, row_elements))
    mps = weight.device.type == "mps"
    total = torch.zeros((), dtype=torch.float64, device="cpu" if mps else weight.device)
    with torch.no_grad():
        for start in range(0, weight.shape[0], scale_rows):
            stop = min(weight.shape[0], start + scale_rows)
            tile = weight[start:stop].to(torch.float32, copy=True)
            tile.abs_()
            total += _sum_abs_tile_fp64(tile, mps)
            del tile
    scale = (total / weight.numel()).to(
        device=weight.device, dtype=torch.float32
    ).clamp_min(1e-5).reciprocal()
    out = torch.empty(weight.shape, dtype=weight.dtype, device=weight.device)
    for start in range(0, weight.shape[0], chunk_rows):
        stop = min(weight.shape[0], start + chunk_rows)
        tile = weight[start:stop].to(torch.float32, copy=True)
        tile.mul_(scale).round_().clamp_(-1, 1).div_(scale)
        out[start:stop].copy_(tile)
        del tile
    return out


def _quantize_online_tile(tile, use_abs):
    value = tile.to(torch.float32, copy=True)
    if use_abs:
        bound = value.abs().amax(-1, keepdim=True)
    else:
        bound = torch.maximum(value.amax(-1, keepdim=True), -value.amin(-1, keepdim=True))
    scale = 127 / bound.clamp_min(1e-5)
    value.mul_(scale).round_().clamp_(-128, 127).div_(scale)
    return value


def bitnet_input(x, online):
    if not online:
        return x
    if x.numel() == 0:
        return x + (x - x).detach() if torch.is_grad_enabled() and x.requires_grad else x.clone()
    cols = x.shape[-1] if x.ndim else 1
    rows = x.numel() // cols
    chunk_rows = max(1, _BITNET_ACTIVATION_TILE_ELEMENTS // max(1, cols))
    use_abs = x.numel() <= _BITNET_WIDE_AMAX_ELEMENTS

    if rows <= chunk_rows:
        with torch.no_grad():
            out = _quantize_online_tile(x, use_abs).to(x.dtype)
    else:
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        x_rows = x.reshape(rows, cols)
        out_rows = out.view(rows, cols)
        with torch.no_grad():
            for start in range(0, rows, chunk_rows):
                stop = min(rows, start + chunk_rows)
                value = _quantize_online_tile(x_rows[start:stop], use_abs)
                out_rows[start:stop].copy_(value)
                del value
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
