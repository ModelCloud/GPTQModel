# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CPU-importable Torch byte oracles for the MLX GGUF packers.

The Metal kernels only run on macOS, but their byte contract must stay
comparable on every host. Keeping these oracles out of the Metal-only test
module lets CPU-only regressions import them (see #7851 and #7901).
"""

import numpy as np
import torch


_FP16_MIN_SUBNORMAL = 2.0**-24


def _torch_gguf_q4_0_oracle(weight):
    rows, columns = weight.shape
    blocks = torch.from_numpy(weight).reshape(-1, 32)
    selected = blocks.gather(1, blocks.abs().argmax(dim=1, keepdim=True))
    scale = selected / -8.0
    # A nonzero signed scale below the smallest FP16 subnormal casts to zero
    # and erases the block; floor its magnitude before deriving the codes.
    underflow = (scale != 0) & (scale.abs() < _FP16_MIN_SUBNORMAL)
    scale = torch.where(
        underflow, torch.sign(scale) * _FP16_MIN_SUBNORMAL, scale
    )
    reciprocal = torch.where(scale == 0, 0, 1.0 / scale)
    # GGUF's Q4_0 reference multiplies in float64 after float32 scale
    # selection and reciprocal calculation.
    codes = torch.trunc(blocks.double() * reciprocal.double() + 8.5)
    codes = codes.clamp(0, 15).to(torch.uint8)
    payload = codes[:, :16] | (codes[:, 16:] << 4)
    scale_bytes = scale.to(torch.float16).numpy().view(np.uint8).reshape(-1, 2)
    packed = np.concatenate((scale_bytes, payload.numpy()), axis=1)
    return packed.reshape(rows, columns // 32 * packed.shape[1])


def _torch_gguf_q8_0_oracle(weight):
    rows, columns = weight.shape
    blocks = torch.from_numpy(weight).reshape(-1, 32)
    scale = blocks.abs().amax(dim=1, keepdim=True) / 127.0
    # See the Q4_0 oracle: keep a nonzero block scale representable in FP16.
    underflow = (scale != 0) & (scale < _FP16_MIN_SUBNORMAL)
    scale = torch.where(underflow, torch.full_like(scale, _FP16_MIN_SUBNORMAL), scale)
    reciprocal = torch.where(scale == 0, 0, 1.0 / scale)
    codes = torch.round(blocks * reciprocal).clamp(-128, 127).to(torch.int8)
    scale_bytes = scale.to(torch.float16).numpy().view(np.uint8).reshape(-1, 2)
    packed = np.concatenate((scale_bytes, codes.view(torch.uint8).numpy()), axis=1)
    return packed.reshape(rows, columns // 32 * 34)


def _torch_gguf_k_oracle(weight, *, maxq, type_size):
    rows, columns = weight.shape
    blocks = torch.from_numpy(weight).reshape(-1, 8, 32)
    minima = (-blocks.amin(dim=-1)).clamp(min=0)
    scales = (blocks.amax(dim=-1) + minima) / float(maxq)
    base_f32 = scales.amax(dim=-1, keepdim=True) / 63.0
    min_base_f32 = minima.amax(dim=-1, keepdim=True) / 63.0

    # A nonzero base below the smallest FP16 subnormal casts to zero and
    # erases the block. Floor it to 2^-24 and rebuild the codes against the
    # stored base, matching the CPU encoder.
    base_stored = base_f32.to(torch.float16).to(torch.float32)
    min_base_stored = min_base_f32.to(torch.float16).to(torch.float32)
    base_underflow = (base_f32 > 0) & (base_stored == 0)
    min_underflow = (min_base_f32 > 0) & (min_base_stored == 0)
    floor = torch.tensor(_FP16_MIN_SUBNORMAL, dtype=torch.float32)
    base = torch.where(base_underflow, floor, base_f32)
    min_base = torch.where(min_underflow, floor, min_base_f32)

    scale_codes = torch.where(
        base_f32 > 0, torch.round(scales / base_f32), torch.zeros_like(scales)
    ).clamp(0, 63).to(torch.uint8)
    min_codes = torch.where(
        min_base_f32 > 0, torch.round(minima / min_base_f32), torch.zeros_like(minima)
    ).clamp(0, 63).to(torch.uint8)
    min_rows = min_underflow.squeeze(-1)
    if min_rows.any():
        rebuilt = torch.where(
            min_base[min_rows] > 0,
            torch.round(minima[min_rows] / min_base[min_rows]),
            torch.zeros_like(minima[min_rows]),
        )
        min_codes[min_rows] = rebuilt.clamp(0, 63).to(torch.uint8)

    eff_min = min_base * min_codes.float()
    if base_underflow.any():
        rows_under = base_underflow.squeeze(-1)
        sub = blocks[rows_under]
        em = eff_min[rows_under]
        b = base[rows_under]
        best_error = torch.full(sub.shape[:2], float("inf"))
        best_code = torch.ones(sub.shape[:2], dtype=torch.uint8)
        for code in range(1, 64):
            effective = b * float(code)
            q = torch.clamp(
                torch.round((sub + em[..., None]) / effective[..., None]),
                0,
                maxq,
            )
            reconstructed = q * effective[..., None] - em[..., None]
            error = (reconstructed - sub).abs().sum(dim=-1)
            better = error < best_error
            best_error[better] = error[better]
            best_code[better] = code
        scale_codes[rows_under] = best_code

    effective_scale = base * scale_codes.float()
    codes = torch.where(
        effective_scale[..., None] > 0,
        torch.round(
            (blocks + eff_min[..., None]) / effective_scale[..., None]
        ),
        torch.zeros_like(blocks),
    ).clamp(0, maxq).to(torch.uint8)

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
    if maxq == 15:
        payload = (codes[:, 0::2] | (codes[:, 1::2] << 4)).reshape(-1, 128).numpy()
        packed = np.concatenate(
            (scale_bytes, min_bytes, packed_scales, payload), axis=-1
        )
    else:
        bit_positions = torch.arange(8, dtype=torch.uint8).reshape(1, 8, 1)
        high = (
            (((codes >> 4) & 1) << bit_positions).sum(dim=1).to(torch.uint8).numpy()
        )
        low = (codes[:, 0::2] & 15) | ((codes[:, 1::2] & 15) << 4)
        payload = low.reshape(-1, 128).numpy()
        packed = np.concatenate(
            (scale_bytes, min_bytes, packed_scales, high, payload), axis=-1
        )
    return packed.reshape(rows, columns // 256 * type_size)


def _torch_gguf_q4_k_oracle(weight):
    return _torch_gguf_k_oracle(weight, maxq=15, type_size=144)


def _torch_gguf_q5_k_oracle(weight):
    return _torch_gguf_k_oracle(weight, maxq=31, type_size=176)
