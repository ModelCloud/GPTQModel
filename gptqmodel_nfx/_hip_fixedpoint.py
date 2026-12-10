# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""RDNA4 NF57 inference for 4096-by-4096 weights.

Eligible magnitudes are exact 84-bit unsigned integers times 2**-80.
The 128-column panel uses 6 MiB for weight digits, 4 MiB for decoded weights
and 18 MiB for int32 products. Blocks of up to 256 activation rows use at most 12 MiB for their digits.
The measured Torch allocator peak beyond output was 116.001 MiB on R9700,
including ROCm library temporaries. All allocations are scoped to the call.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _split(values, digits, invalid, count: tl.constexpr):
    idx = tl.program_id(0) * 256 + tl.arange(0, 256)
    bits = tl.load(values + idx).to(tl.uint64, bitcast=True)
    magnitude = bits & 0x7FFFFFFFFFFFFFFF
    exponent = (magnitude >> 52).to(tl.int32)
    bad = (magnitude != 0) & ((exponent < 995) | (exponent > 1026))
    if tl.sum(bad.to(tl.int32), 0) != 0:
        tl.atomic_or(invalid, 1)
    mantissa = (magnitude & 0xFFFFFFFFFFFFF) | 0x10000000000000
    for limb in tl.static_range(12):
        shift = exponent - 995 - limb * 7
        left = mantissa << tl.maximum(0, tl.minimum(shift, 63))
        right = mantissa >> tl.maximum(0, tl.minimum(-shift, 63))
        digit = (tl.where(shift >= 0, left, right) & 127).to(tl.int32)
        digit = tl.where((shift >= 7) | (shift < -52), 0, digit)
        signed = tl.where((bits >> 63) != 0, -digit, digit)
        tl.store(digits + limb * count + idx, signed.to(tl.int8))


@triton.jit
def _combine(products, output, panel_start, rows: tl.constexpr, width: tl.constexpr, total: tl.constexpr):
    idx = tl.program_id(0) * 128 + tl.arange(0, 128)
    row = idx // width
    col = idx % width
    low = tl.full((128,), 0, tl.int64)
    middle = tl.full((128,), 0, tl.int64)
    upper = tl.full((128,), 0, tl.int64)
    high = tl.full((128,), 0, tl.int64)
    carry = tl.full((128,), 0, tl.int32)
    for diagonal in tl.static_range(23):
        # Even the longest diagonal is <= 12 * 4096 * 127**2 < 2**30.
        subtotal = carry
        for i in tl.static_range(max(0, diagonal - 11), min(11, diagonal) + 1):
            offset = ((i * rows + row) * 12 + diagonal - i) * width + col
            subtotal += tl.load(products + offset)
        carry = subtotal >> 7
        digit = (subtotal & 127).to(tl.int64) << ((diagonal % 7) * 7)
        if diagonal < 7:
            low |= digit
        elif diagonal < 14:
            middle |= digit
        elif diagonal < 21:
            upper |= digit
        else:
            high |= digit
    high += carry.to(tl.int64) << 14
    # Form the absolute magnitude before FP64 conversion. Unsigned 49-bit
    # words convert exactly, preserving a one-hot product and small residuals.
    negative = high < 0
    mask = (1 << 49) - 1
    low_mag = tl.where(negative, -low & mask, low)
    middle_mag = tl.where(negative, (-middle - (low != 0).to(tl.int64)) & mask, middle)
    lower_nonzero = (low | middle) != 0
    upper_mag = tl.where(negative, (-upper - lower_nonzero.to(tl.int64)) & mask, upper)
    high_mag = tl.where(negative, -high - ((low | middle | upper) != 0).to(tl.int64), high)
    value = low_mag.to(tl.float64) * 2.0**-160 + middle_mag.to(tl.float64) * 2.0**-111
    value += upper_mag.to(tl.float64) * 2.0**-62
    value += high_mag.to(tl.float64) * 2.0**-13
    value = tl.where(negative, -value, value)
    tl.store(output + row * total + panel_start + col, value)


def _accumulate(layer, x, output, invalid, width, decode):
    rows, k = x.shape
    n = layer.out_features
    a = torch.empty((12 * rows, k), dtype=torch.int8, device=x.device)
    b = a.new_empty(12 * width, k)
    _split[(rows * k // 256,)](x, a, invalid, rows * k)
    for start in range(0, n, width):
        packed = layer.packed[start:start + width]
        panel = decode(packed, layer.escapes, layer.exp_base, width, k).view(torch.float64)
        _split[(width * k // 256,)](panel, b, invalid, width * k)
        del panel
        products = torch._int_mm(a, b.T)
        _combine[(rows * width // 128,)](products, output, start, rows, width, n)
        del products


def linear(layer, x):
    rows, k = x.shape
    n = layer.out_features
    width = 128
    decode = layer.load_kernel().decode57_bits
    invalid = torch.zeros(1, dtype=torch.int32, device=x.device)
    output = x.new_empty(rows, n)
    for inputs, part in zip(x.split(256), output.split(256)):
        _accumulate(layer, inputs, part, invalid, width, decode)
    if invalid.item():
        # Recompute all columns in native FP64 using the same panel bound.
        for start in range(0, n, width):
            packed = layer.packed[start:start + width]
            panel = decode(packed, layer.escapes, layer.exp_base, width, k).view(torch.float64)
            bias = None if layer.bias is None else layer.bias[start:start + width]
            output[:, start:start + width] = torch.nn.functional.linear(x, panel, bias)
            del panel
    elif layer.bias is not None:
        output.add_(layer.bias)
    return output
