# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Byte codes install without a full-width integer scratch copy (#8979)."""

import torch
from torch.profiler import ProfilerActivity, profile

from gptqmodel.nn_modules.qlinear.tt_blockfloat import TTBlockfloatLinear
from gptqmodel.utils.backend import BACKEND


def _layer(bits: int, size: int) -> TTBlockfloatLinear:
    return TTBlockfloatLinear(
        bits=bits,
        in_features=size,
        out_features=size,
        bias=False,
        backend=BACKEND.TT_BLOCKFLOAT,
        dtype=torch.float32,
    ).eval()


def _codes(bits: int, size: int, seed: int = 3) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    values = torch.randint(0, 256, (size, size), generator=generator, dtype=torch.uint8)
    return values % 16 if bits == 4 else values


def test_byte_codes_install_without_a_full_width_scratch_copy():
    size = 512
    bits = 4
    codes = _codes(bits, size)
    exponents = torch.zeros((size, size // 16), dtype=torch.int8)
    layer = _layer(bits, size)

    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        layer.set_quantized_state(codes, exponents)

    largest = max((event.cpu_memory_usage or 0) for event in prof.events())
    assert largest < codes.numel() * 4


def test_installed_byte_state_does_not_alias_the_caller():
    size = 64
    bits = 8
    codes = _codes(bits, size)
    exponents = torch.zeros((size, size // 16), dtype=torch.int8)
    layer = _layer(bits, size)

    layer.set_quantized_state(codes, exponents)
    installed = layer.codes.clone()
    codes.fill_(0)

    assert torch.equal(layer.codes, installed)
