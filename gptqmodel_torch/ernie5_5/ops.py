# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Numeric primitives for the ERNIE 5.5 source and standalone runtimes."""

import math

import torch
from torch.nn import functional as F


_FP8_BLOCK = 128
_MX_BLOCK = 32
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _e8m0_lookup(device):
    values = [2.0 ** (code - 127) for code in range(255)] + [float("nan")]
    return torch.tensor(values, dtype=torch.float32, device=device)


def _raw_bytes(value):
    if value.dtype in (torch.uint8, torch.int8):
        return value.view(torch.uint8)
    return value.view(torch.uint8)


def decode_e8m0(value):
    raw = _raw_bytes(value)
    if (raw == 255).any():
        raise ValueError("E8M0 scale code 255 is invalid")
    return _e8m0_lookup(raw.device)[raw.long()]


def decode_fp8(weight, scale):
    """Decode E4M3 payload with one E8M0 factor per 128x128 tile."""
    if weight.dtype != torch.float8_e4m3fn:
        raise ValueError("FP8 payload must use E4M3")
    factors = decode_e8m0(scale)
    rows, cols = weight.shape
    tile_rows, tile_cols = factors.shape
    if tile_rows != (rows + 127) // 128 or tile_cols != (cols + 127) // 128:
        raise ValueError("FP8 tile scale geometry differs from its payload")
    expanded = (
        factors.repeat_interleave(128, dim=0)[:rows]
        .repeat_interleave(128, dim=1)[:, :cols]
    )
    return weight.float() * expanded


def decode_mxfp4(weight, scale):
    """Decode packed E2M1 rows with one E8M0 factor per 32 inputs per row."""
    raw = _raw_bytes(weight)
    rows, half_cols = raw.shape
    cols = half_cols * 2
    if scale.shape != (rows, cols // _MX_BLOCK):
        raise ValueError("MXFP4 scale geometry differs from its payload")
    factors = decode_e8m0(scale)
    low = raw & 15
    high = (raw >> 4) & 15
    codes = torch.stack((low, high), dim=-1).flatten(-2).long()
    sign = (codes & 8) != 0
    magnitude = torch.tensor(_E2M1, dtype=torch.float32, device=raw.device)[codes & 7]
    values = torch.where(sign, -magnitude, magnitude)
    values = values.unflatten(-1, (-1, _MX_BLOCK))
    return (values * factors[..., None]).flatten(-2)


def fp8_roundtrip(x, block_size=_FP8_BLOCK):
    """Quantize activations in contiguous channel groups of 128 per row."""
    if block_size != _FP8_BLOCK:
        raise ValueError("ERNIE dynamic FP8 activation groups use 128 channels")
    dtype = x.dtype
    values = x.float()
    pad = (-values.shape[-1]) % _FP8_BLOCK
    if pad:
        values = F.pad(values, (0, pad))
    blocks = values.unflatten(-1, (-1, _FP8_BLOCK))
    peak = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-10)
    scale = torch.pow(2.0, torch.ceil(torch.log2(peak / 448.0)))
    codes = (blocks / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    restored = (codes.float() * scale).flatten(-2)
    return restored[..., : x.shape[-1]].to(dtype)


def rms_norm(x, weight, eps, *, out_dtype=None):
    values = x.float()
    normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + eps)
    if weight is not None:
        normalized = normalized * weight.float()
    return normalized.to(x.dtype if out_dtype is None else out_dtype)


def situ(g, u, beta=4.0, linear_beta=25.0):
    gf, uf = g.float(), u.float()
    gate = beta * torch.tanh(gf / beta) * torch.sigmoid(gf)
    up = linear_beta * torch.tanh(uf / linear_beta)
    return (gate * up).to(g.dtype)


def hyper_mix(residual, fn, base, scale, eps, norm_eps, iterations):
    streams = residual.shape[-2]
    flat = residual.flatten(-2).float()
    root = torch.sqrt(flat.square().mean(-1, keepdim=True)) + norm_eps
    # Evaluate the projection and routing weights in float64 before rounding
    # the control tensors to float32.  This keeps the FP32 result stable across
    # BLAS/MKL reduction-order changes without altering the stream dtype.
    mix = (flat.double() @ fn.double().T).float() / root
    pre, post, residual_mix = mix.to(torch.float64).split(
        (streams, streams, streams * streams), dim=-1
    )
    pre = (pre * scale[0] + base[:streams]).sigmoid() + eps
    post = (post * scale[1] + base[streams : 2 * streams]).sigmoid() * 2
    residual_mix = residual_mix * scale[2] + base[2 * streams :]
    residual_mix = residual_mix.unflatten(-1, (streams, streams)).softmax(-1) + eps
    residual_mix = residual_mix / (residual_mix.sum(-2, keepdim=True) + eps)
    for _ in range(iterations - 1):
        residual_mix = residual_mix / (residual_mix.sum(-1, keepdim=True) + eps)
        residual_mix = residual_mix / (residual_mix.sum(-2, keepdim=True) + eps)
    return pre.float(), post.float(), residual_mix.float()


def collapse_streams(residual, pre):
    return (residual.float() * pre.unsqueeze(-1)).sum(-2).to(residual.dtype)


def expand_streams(branch, residual, post, residual_mix):
    mixed = (residual.float().unsqueeze(-2) * residual_mix.unsqueeze(-1)).sum(-3)
    return (mixed + post.unsqueeze(-1) * branch.float().unsqueeze(-2)).to(residual.dtype)


def final_collapse(residual, fn, base, scale, eps, norm_eps):
    flat = residual.flatten(-2).float()
    root = torch.sqrt(flat.square().mean(-1, keepdim=True)) + norm_eps
    mix = (flat.double() @ fn.double().T).float() / root
    pre = (mix * scale[0] + base).sigmoid() + eps
    return (residual.float() * pre.unsqueeze(-1)).sum(-2).to(residual.dtype)


def rotary_frequencies(width, theta, *, yarn=None):
    pairs = width // 2
    index = torch.arange(pairs, dtype=torch.float32)
    frequency = theta ** (-(index * 2.0 / width))
    if yarn is not None:
        original, factor, beta_fast, beta_slow = yarn
        log_base = width / (2.0 * math.log(theta))
        low = max(0, math.floor(log_base * math.log(original / (2.0 * math.pi * beta_fast))))
        high = min(width - 1, math.ceil(log_base * math.log(original / (2.0 * math.pi * beta_slow))))
        ramp = ((index - low) / max(high - low, 1e-3)).clamp(0, 1)
        frequency = frequency * (1.0 - ramp + ramp / factor)
    return frequency


def _cos_sin(positions, width, theta, yarn, inverse):
    freq = rotary_frequencies(width, theta, yarn=yarn).to(positions.device)
    angle = positions.float().unsqueeze(-1) * freq
    cos, sin = torch.cos(angle), torch.sin(angle)
    return cos, (-sin if inverse else sin)


def rotate_adjacent(x, positions, width, theta, *, yarn=None, inverse=False):
    if width <= 0 or width > x.shape[-1] or width % 2:
        raise ValueError("Invalid adjacent rotary geometry")
    cos, sin = _cos_sin(positions, width, theta, yarn, inverse)
    if positions.ndim == 1:
        if x.ndim == 4:
            cos = cos.unsqueeze(-2)
            sin = sin.unsqueeze(-2)
    elif positions.ndim == 2:
        if x.ndim == 4:
            cos = cos.unsqueeze(-2)
            sin = sin.unsqueeze(-2)
        else:
            cos = cos.unsqueeze(-1)
            sin = sin.unsqueeze(-1)
    prefix, tail = x[..., :-width], x[..., -width:]
    real, imag = tail.float().unflatten(-1, (-1, 2)).unbind(-1)
    rotated = torch.stack((real * cos - imag * sin, real * sin + imag * cos), dim=-1)
    return torch.cat((prefix.float(), rotated.flatten(-2)), dim=-1).to(x.dtype)


def rotate_split_leading(x, positions, width, theta):
    """Rotate split halves of the leading ``width`` channels, preserving the tail."""
    if width <= 0 or width > x.shape[-1] or width % 2:
        raise ValueError("Invalid split rotary geometry")
    cos, sin = _cos_sin(positions, width, theta, None, False)
    if positions.ndim == 1:
        if x.ndim == 4:
            cos = cos.unsqueeze(-2)
            sin = sin.unsqueeze(-2)
    elif positions.ndim == 2:
        if x.ndim == 4:
            cos = cos.unsqueeze(2)
            sin = sin.unsqueeze(2)
        else:
            cos = cos.unsqueeze(-1)
            sin = sin.unsqueeze(-1)
    leading = x[..., :width].float()
    first, second = leading.unflatten(-1, (2, width // 2)).unbind(-2)
    rotated = torch.stack((first * cos - second * sin, second * cos + first * sin), dim=-2).flatten(-2)
    return torch.cat((rotated, x[..., width:].float()), dim=-1).to(x.dtype)


def hadamard_transform(x):
    width = x.shape[-1]
    if width & (width - 1):
        raise ValueError("Walsh-Hadamard width must be a power of two")
    values = x.float()
    step = width
    while step > 1:
        shaped = values.unflatten(-1, (-1, 2))
        left = shaped[..., 0]
        right = shaped[..., 1]
        values = torch.stack((left + right, left - right), dim=-1).flatten(-2)
        step //= 2
    return (values / math.sqrt(width)).to(x.dtype)


def vha_mix(attended, u, v):
    """Head mixing A + V U^T A evaluated in FP32 and rounded to the stream dtype."""
    values = attended.float()
    uf, vf = u.float(), v.float()
    projected = torch.einsum("...hd,hr->...rd", values, uf)
    mixed = values + torch.einsum("...rd,hr->...hd", projected, vf)
    return mixed.to(attended.dtype)


def multimax(logits, ranges, ts):
    values = logits
    dtype = values.dtype
    first = (ranges[0] - values).relu().to(dtype)
    values = (values + ts[0] * first).to(dtype)
    second = (values - ranges[1]).relu().to(dtype)
    values = (values + ts[1] * second).to(dtype)
    third = (ranges[2] - values).relu().to(dtype).square()
    values = (values + ts[2] * third).to(dtype)
    fourth = (values - ranges[3]).relu().to(dtype).square()
    return (values + ts[3] * fourth).to(dtype)
