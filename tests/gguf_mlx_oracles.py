# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Torch byte oracles for the Q4_K/Q5_K MLX GGUF packers.

Kept out of the Metal-only test module so the oracles stay importable on
CPU-only hosts (see #7851).
"""

import numpy as np
import torch


def _torch_gguf_q4_k_oracle(weight):
    rows, columns = weight.shape
    blocks = torch.from_numpy(weight).reshape(-1, 8, 32)
    minima = (-blocks.amin(dim=-1)).clamp(min=0)
    scales = (blocks.amax(dim=-1) + minima) / 15.0
    base = scales.amax(dim=-1, keepdim=True) / 63.0
    min_base = minima.amax(dim=-1, keepdim=True) / 63.0
    # `-0.0` survives `clamp(min=0)` in some Torch versions, and serializing
    # it as FP16 emits the negative-zero header `00 00 00 80`. The encoders
    # write a canonical positive zero, so canonicalize before the byte cast.
    min_base = torch.where(min_base == 0, torch.zeros_like(min_base), min_base)
    scale_codes = (
        torch.where(base > 0, torch.round(scales / base), 0)
        .clamp(0, 63)
        .to(torch.uint8)
    )
    min_codes = (
        torch.where(min_base > 0, torch.round(minima / min_base), 0)
        .clamp(0, 63)
        .to(torch.uint8)
    )
    steps = base * scale_codes.float()
    biases = min_base * min_codes.float()
    codes = torch.where(
        steps[..., None] > 0,
        torch.round((blocks + biases[..., None]) / steps[..., None]),
        0,
    ).clamp(0, 15).to(torch.uint8)
    scale_bytes = base.to(torch.float16).numpy().view(np.uint8).reshape(-1, 2)
    min_bytes = min_base.to(torch.float16).numpy().view(np.uint8).reshape(-1, 2)
    packed_scales = torch.cat(
        (
            (scale_codes[:, :4] & 63) | ((scale_codes[:, 4:] & 48) << 2),
            (min_codes[:, :4] & 63) | ((min_codes[:, 4:] & 48) << 2),
            (scale_codes[:, 4:] & 15) | ((min_codes[:, 4:] & 15) << 4),
        ),
        dim=-1,
    ).numpy()
    payload = (codes[:, 0::2] | (codes[:, 1::2] << 4)).reshape(-1, 128).numpy()
    packed = np.concatenate((scale_bytes, min_bytes, packed_scales, payload), axis=-1)
    return packed.reshape(rows, columns // 256 * 144)


def _torch_gguf_q5_k_oracle(weight):
    rows, columns = weight.shape
    blocks = torch.from_numpy(weight).reshape(-1, 8, 32)
    minima = (-blocks.amin(dim=-1)).clamp(min=0)
    scales = (blocks.amax(dim=-1) + minima) / 31.0
    base = scales.amax(dim=-1, keepdim=True) / 63.0
    min_base = minima.amax(dim=-1, keepdim=True) / 63.0
    # See the Q4_K oracle: keep the all-zero header bytes canonical.
    min_base = torch.where(min_base == 0, torch.zeros_like(min_base), min_base)
    scale_codes = torch.where(
        base > 0, torch.round(scales / base), 0
    ).clamp(0, 63).to(torch.uint8)
    min_codes = torch.where(
        min_base > 0, torch.round(minima / min_base), 0
    ).clamp(0, 63).to(torch.uint8)
    steps = base * scale_codes.float()
    biases = min_base * min_codes.float()
    codes = torch.where(
        steps[..., None] > 0,
        torch.round((blocks + biases[..., None]) / steps[..., None]),
        0,
    ).clamp(0, 31).to(torch.uint8)
    scale_bytes = base.to(torch.float16).numpy().view(np.uint8).reshape(-1, 2)
    min_bytes = min_base.to(torch.float16).numpy().view(np.uint8).reshape(-1, 2)
    packed_scales = torch.cat(
        (
            (scale_codes[:, :4] & 63) | ((scale_codes[:, 4:] & 48) << 2),
            (min_codes[:, :4] & 63) | ((min_codes[:, 4:] & 48) << 2),
            (scale_codes[:, 4:] & 15) | ((min_codes[:, 4:] & 15) << 4),
        ), dim=-1,
    ).numpy()
    bit_positions = torch.arange(8, dtype=torch.uint8).reshape(1, 8, 1)
    high = (((codes >> 4) & 1) << bit_positions).sum(dim=1).to(torch.uint8).numpy()
    low = ((codes[:, 0::2] & 15) | ((codes[:, 1::2] & 15) << 4))
    payload = low.reshape(-1, 128).numpy()
    packed = np.concatenate(
        (scale_bytes, min_bytes, packed_scales, high, payload), axis=-1
    )
    return packed.reshape(rows, columns // 256 * 176)


def _torch_gguf_q6_k_oracle(weight):
    rows, columns = weight.shape
    blocks = torch.from_numpy(weight).reshape(-1, 16, 16)
    scales = blocks.abs().amax(dim=-1) / 31.0
    base_f32 = scales.amax(dim=-1, keepdim=True) / 127.0
    # Match the CPU encoder: floor a nonzero base that rounds to zero in FP16
    # and rebuild the scale codes against the stored subnormal (#7850).
    stored = base_f32.to(torch.float16)
    underflow = (base_f32 > 0) & (stored == 0)
    base = torch.where(
        underflow, torch.full_like(base_f32, 2.0**-24), base_f32
    )
    scale_codes = torch.where(
        base_f32 > 0, torch.round(scales / base_f32), 0
    ).clamp(0, 127).to(torch.uint8)
    if bool(underflow.any()):
        underflow_rows = underflow.reshape(-1).nonzero(as_tuple=True)[0]
        subblocks = blocks[underflow_rows]
        row_base = base[underflow_rows]
        best_error = torch.full(
            (subblocks.shape[0], subblocks.shape[1]), float("inf")
        )
        best_code = torch.ones(
            (subblocks.shape[0], subblocks.shape[1]), dtype=torch.int64
        )
        for candidate in range(1, 128):
            effective = row_base[:, :, None] * float(candidate)
            q = torch.clamp(
                torch.round(subblocks / effective), -32, 31
            )
            error = (q * effective - subblocks).abs().sum(dim=-1)
            better = error < best_error
            best_error[better] = error[better]
            best_code[better] = candidate
        scale_codes[underflow_rows] = best_code.to(torch.uint8)
    effective_base = torch.where(underflow, base, base_f32)
    steps = effective_base * scale_codes.float()
    codes = torch.where(
        steps[..., None] > 0,
        torch.round(blocks / steps[..., None]),
        0,
    ).clamp(-32, 31).to(torch.int16)
    raw = (codes + 32).to(torch.uint8).reshape(-1, 2, 4, 32)
    low = torch.cat(
        (
            (raw[:, :, 0] & 15) | ((raw[:, :, 2] & 15) << 4),
            (raw[:, :, 1] & 15) | ((raw[:, :, 3] & 15) << 4),
        ), dim=-1,
    ).reshape(-1, 128).numpy()
    high = torch.zeros((raw.shape[0], 2, 32), dtype=torch.uint8)
    for lane in range(4):
        high |= ((raw[:, :, lane] >> 4) & 3) << (2 * lane)
    scale_bytes = scale_codes.reshape(-1, 16).numpy()
    base_bytes = base.to(torch.float16).numpy().view(np.uint8).reshape(-1, 2)
    packed = np.concatenate(
        (low, high.reshape(-1, 64).numpy(), scale_bytes, base_bytes), axis=-1
    )
    return packed.reshape(rows, columns // 256 * 210)


def _torch_gguf_tq1_0_oracle(weight):
    rows, columns = weight.shape
    blocks = torch.from_numpy(weight).reshape(-1, 256)
    scale = blocks.abs().amax(dim=-1, keepdim=True)
    # A nonzero scale below the smallest FP16 subnormal would serialize as
    # zero and erase the block; floor it like the CPU encoder (#7850).
    scale = torch.where(
        (scale > 0) & (scale < 2.0**-24),
        torch.full_like(scale, 2.0**-24),
        scale,
    )
    inverse = torch.where(scale == 0, 0, 1.0 / scale)
    normalized = blocks * inverse
    magnitude = normalized.abs()
    whole = torch.floor(magnitude)
    rounded = torch.sign(normalized) * (
        whole + torch.floor(2 * (magnitude - whole))
    )
    codes = (rounded.to(torch.int8) + 1).to(torch.int32)
    powers = torch.tensor([81, 27, 9, 3, 1], dtype=torch.int32)
    first = (
        codes[:, :160].reshape(-1, 5, 32) * powers.reshape(1, 5, 1)
    ).sum(dim=1)
    second = (
        codes[:, 160:240].reshape(-1, 5, 16) * powers.reshape(1, 5, 1)
    ).sum(dim=1)
    last = (
        codes[:, 240:].reshape(-1, 4, 4) * powers[:4].reshape(1, 4, 1)
    ).sum(dim=1)
    trits = torch.cat((first, second, last), dim=1)
    payload = ((trits * 256 + 242) // 243).to(torch.uint8).numpy()
    scale_bytes = scale.to(torch.float16).numpy().view(np.uint8).reshape(-1, 2)
    packed = np.concatenate((payload, scale_bytes), axis=-1)
    return packed.reshape(rows, columns // 256 * 54)


def _torch_gguf_tq2_0_oracle(weight):
    rows, columns = weight.shape
    blocks = torch.from_numpy(weight).reshape(-1, 256)
    scale = blocks.abs().amax(dim=-1, keepdim=True)
    # A nonzero scale below the smallest FP16 subnormal would serialize as
    # zero and erase the block; floor it like the CPU encoder (#7850).
    scale = torch.where(
        (scale > 0) & (scale < 2.0**-24),
        torch.full_like(scale, 2.0**-24),
        scale,
    )
    inverse = torch.where(scale == 0, 0, 1.0 / scale)
    normalized = blocks * inverse
    magnitude = normalized.abs()
    whole = torch.floor(magnitude)
    rounded = torch.sign(normalized) * (
        whole + torch.floor(2 * (magnitude - whole))
    )
    codes = (rounded.to(torch.int8) + 1).to(torch.int32).reshape(-1, 2, 4, 32)
    powers = (1 << (2 * torch.arange(4, dtype=torch.int32))).reshape(1, 1, 4, 1)
    payload = (codes * powers).sum(dim=2).to(torch.uint8).reshape(-1, 64).numpy()
    scale_bytes = scale.to(torch.float16).numpy().view(np.uint8).reshape(-1, 2)
    packed = np.concatenate((payload, scale_bytes), axis=-1)
    return packed.reshape(rows, columns // 256 * 66)
