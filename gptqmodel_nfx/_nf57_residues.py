# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bounded NF57 projection using residue-number GEMMs (Ozaki Scheme II).

See Ozaki, Uchino and Imamura, https://arxiv.org/abs/2504.08009 and related tuning by
Mazumder, Calotoiu and Hoefler, https://arxiv.org/abs/2609.37693. Here both
operands have an exact common binary scale and the CRT is evaluated in limbs.
"""
from functools import cache
from math import prod

import torch

from gptqmodel_torch._nvrtc import _check, compile_cuda, driver

from ._cuda_fixedpoint import _module
from ._ext import source_root
from ._nf57_cuda import _encode, _encode_packed, _merge


_PRIMES = (251, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193, 191, 181,
           179, 173, 167, 163, 157, 151, 149, 139, 137, 131, 127, 113)
_PRODUCT = prod(_PRIMES)
_MOD = tuple(tuple(pow(2, 16*i, p) for i in range(6)) for p in _PRIMES)
_INV = tuple(pow(_PRODUCT // p, -1, p) for p in _PRIMES)


def _limbs(value):
    return tuple((value >> (18*i)) & 0x3ffff for i in range(11))


_BASIS = tuple(_limbs(_PRODUCT // p) for p in _PRIMES)
_P = _limbs(_PRODUCT)


def _define(name, values):
    return f"-D{name}=" + str(values).replace("(", "{").replace(")", "}").replace(" ", "")


@cache
def _kernels(device):
    major, minor = torch.cuda.get_device_capability(device)
    module, encode = compile_cuda(source_root() / "nf57_residues.cu", b"cutlass_encode", [
        f"-arch=sm_{major}{minor}", _define("PRIMES", _PRIMES), _define("MODS", _MOD),
        _define("INVERSES", _INV), _define("BASIS", _BASIS), _define("PRODUCT", _P),
    ])
    return module, encode, _check(driver.cuModuleGetFunction(module, b"cutlass_merge"))


@cache
def _packed_encode_kernel(device):
    module, _, _ = _kernels(device)
    return _check(driver.cuModuleGetFunction(module, b"cutlass_encode_packed"))


def residue_linear(layer, x):
    """Return None when either operand exceeds the exact fixed-scale domain."""
    x = x.resolve_neg().contiguous()
    m, k = x.shape
    n = layer.out_features
    batch = min(m, 256)
    width = 128
    invalid = x.new_zeros(1, dtype=torch.int32)
    a = x.new_empty((25, batch, k), dtype=torch.int8)
    b = x.new_empty((25, width, k), dtype=torch.int8)
    products = x.new_empty((25, batch, width), dtype=torch.int32)
    output = x.new_empty((m, n))
    matmul = _module().residue_mm
    _, encode, merge = _kernels(x.device)
    encode_packed = _packed_encode_kernel(x.device)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    for inputs, result in zip(x.split(batch), output.split(batch)):
        _encode(encode, stream, inputs, a, invalid)
        for start in range(0, n, width):
            _encode_packed(encode_packed, stream, layer.packed[start:start+width], layer.escapes,
                           layer.exp_base, width, k, b, invalid)
            if not matmul(a, b, products):
                return None
            _merge(merge, stream, products, result, start, width)
    if invalid.item():
        return None
    return output if layer.bias is None else output.add_(layer.bias)
