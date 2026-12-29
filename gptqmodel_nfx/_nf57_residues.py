# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bounded NF57 projection using residue-number GEMMs (Ozaki Scheme II).

See Ozaki, Uchino and Imamura, https://arxiv.org/abs/2504.08009 and related tuning by
Mazumder, Calotoiu and Hoefler, https://arxiv.org/abs/2609.37693. Here both
operands have an exact common binary scale and the CRT is evaluated in limbs.
"""
from math import prod

import torch
import triton
import triton.language as tl

from ._cuda_fixedpoint import _module


_PRIMES = (251, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193, 191, 181,
           179, 173, 167, 163, 157, 151, 149, 139, 137, 131, 127, 113)
_PRODUCT = prod(_PRIMES)
_MOD = tuple(tuple(pow(2, 16*i, p) for i in range(6)) for p in _PRIMES)
_INV = tuple(pow(_PRODUCT // p, -1, p) for p in _PRIMES)


def _limbs(value):
    return tuple((value >> (18*i)) & 0x3ffff for i in range(11))


_BASIS = tuple(_limbs(_PRODUCT // p) for p in _PRIMES)
_P = _limbs(_PRODUCT)


@triton.jit
def cutlass_encode(X, R, BAD, count: tl.constexpr, primes: tl.constexpr, mods: tl.constexpr):
    idx = tl.program_id(0)*128 + tl.arange(0, 128)
    bits = tl.load(X + idx).to(tl.uint64, bitcast=True)
    absolute = bits & 0x7fffffffffffffff
    exponent = (absolute >> 52).to(tl.int32)
    invalid = (absolute != 0) & ((exponent < 995) | (exponent > 1026))
    if tl.sum(invalid.to(tl.int32), 0) > 0:
        tl.atomic_or(BAD, 1)
    # Within this exponent window every operand equals an 84-bit integer times 2^-80.
    mantissa = tl.where(absolute == 0, 0, (absolute & 0xfffffffffffff) | 0x10000000000000)
    shift = tl.maximum(0, tl.minimum(31, exponent - 995))
    lo = mantissa << shift
    hi = (mantissa >> 32) >> (32-shift)
    for j in tl.static_range(25):
        total = tl.full((128,), 0, tl.int32)
        for i in tl.static_range(6):
            if i < 4:
                word = lo >> (16*i)
            else:
                word = hi >> (16*(i-4))
            total += (word & 65535).to(tl.int32) * mods[j][i]
        value = total % primes[j]
        value = tl.where(value > primes[j]//2, value-primes[j], value)
        tl.store(R + j*count + idx, tl.where(bits >> 63 != 0, -value, value).to(tl.int8))


@triton.jit
def cutlass_merge(C, Y, start, m: tl.constexpr, width: tl.constexpr, n: tl.constexpr,
           primes: tl.constexpr, inverses: tl.constexpr, basis: tl.constexpr, product: tl.constexpr):
    idx = tl.program_id(0)*128 + tl.arange(0, 128)
    fraction = tl.full((128,), 0, tl.float32)
    limbs = ()
    for _ in tl.static_range(11):
        limbs += (tl.full((128,), 0, tl.int32),)
    for j in tl.static_range(25):
        residue = tl.load(C + j*m*width + idx) % primes[j]
        residue = tl.where(residue < 0, residue + primes[j], residue)
        coeff = (residue * inverses[j]) % primes[j]
        fraction += coeff.to(tl.float32) * (1.0/primes[j])
        updated = ()
        for i in tl.static_range(11):
            updated += (limbs[i] + coeff*basis[j][i],)
        limbs = updated
    # |dot| < 4096*2^168, and the modulus product exceeds 2^187.
    # The quotient lies within 1/128 of an integer, so FP32 suffices for
    # its nearest-integer estimate. All limb arithmetic below is exact.
    quotient = (fraction + 0.5).to(tl.int32)
    carry = tl.full((128,), 0, tl.int32)
    words = ()
    for i in tl.static_range(11):
        word = limbs[i] + carry - quotient*product[i]
        if i < 10:
            words += (word & 0x3ffff,)
            carry = word >> 18
        else:
            words += (word,)
    negative = words[10] < 0
    lower_nonzero = tl.full((128,), 0, tl.int32)
    value = tl.full((128,), 0, tl.float64)
    for i in tl.static_range(11):
        magnitude = -words[i] - lower_nonzero
        if i < 10:
            magnitude = magnitude & 0x3ffff
        magnitude = tl.where(negative, magnitude, words[i])
        lower_nonzero = lower_nonzero | (words[i] != 0).to(tl.int32)
        value += magnitude.to(tl.float64) * (2.0**(18*i - 160))
    tl.store(Y + idx//width*n + start + idx%width, tl.where(negative, -value, value))


def residue_linear(layer, x):
    """Return None when either operand exceeds the exact fixed-scale domain."""
    x = x.resolve_neg().contiguous()
    m, k = x.shape
    n = layer.out_features
    batch = min(m, 256 if m == 512 else 512)
    width = 128
    invalid = x.new_zeros(1, dtype=torch.int32)
    a = x.new_empty((25, batch, k), dtype=torch.int8)
    b = x.new_empty((25, width, k), dtype=torch.int8)
    products = x.new_empty((25, batch, width), dtype=torch.int32)
    output = x.new_empty((m, n))
    decode = layer.load_kernel().decode57_bits
    matmul = _module().residue_mm
    for inputs, result in zip(x.split(batch), output.split(batch)):
        cutlass_encode[(batch*k//128,)](inputs, a, invalid, batch*k, _PRIMES, _MOD)
        for start in range(0, n, width):
            panel = decode(layer.packed[start:start+width], layer.escapes, layer.exp_base, width, k)
            cutlass_encode[(width*k//128,)](panel.view(torch.float64), b, invalid, width*k, _PRIMES, _MOD)
            del panel
            if not matmul(a, b, products):
                return None
            cutlass_merge[(batch*width//128,)](products, result, start, batch, width, n, _PRIMES, _INV, _BASIS, _P)
    if invalid.item():
        return None
    return output if layer.bias is None else output.add_(layer.bias)
