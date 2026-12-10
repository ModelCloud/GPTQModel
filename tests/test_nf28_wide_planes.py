# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Multiple NF28 outlier index banks preserve canonical bits on CPU and GPU."""

import pytest
import torch

from gptqmodel_nfx import nf28
from gptqmodel_nfx._nf28_planes import NF28Planes, prepare_nf28_planes


@pytest.mark.parametrize("count", [4096, 4097, 5101])
def test_outlier_bank_boundary_and_special_bits(count):
    weight = torch.ones(256, 256)
    # Use distinct mantissas to detect wrapping between index 4095 and 4096.
    bits = weight.view(torch.int32).flatten()
    bits[:count] = (94 << 23) | torch.arange(count, dtype=torch.int32)
    bits[0] = -2147483648  # negative zero
    bits[4095] = 0x7fc01234
    bits[count - 1] = 1  # IEEE subnormal
    packed, escapes, base = nf28.encode(weight, 60)
    planes = prepare_nf28_planes(packed, escapes, base, *weight.shape)
    assert planes is not None and not planes.wmma_safe
    assert (planes.tag >= 65536) == (count > 4096)
    assert torch.equal(planes.decode().view(torch.int32), weight.view(torch.int32))
    p, e, b = planes.canonical()
    assert b == base and torch.equal(p, packed) and torch.equal(e, escapes)

    if torch.cuda.is_available() and count > 4096:
        device = torch.device("cuda")
        # Moving a prepared CPU layer preserves the unretiled multi-bank layout.
        moved = NF28Planes(planes.high.to(device), planes.mid.to(device), planes.tail.to(device),
                           planes.outliers.to(device), planes.tag, planes.exp_base, planes.wmma_safe,
                           planes.weight_scale)
        assert torch.equal(moved.decode().view(torch.int32).cpu(), weight.view(torch.int32))
        native = prepare_nf28_planes(packed.to(device), escapes.to(device), base, *weight.shape)
        assert torch.equal(native.decode().view(torch.int32).cpu(), weight.view(torch.int32))


def test_wide_outliers_fall_back_if_no_contiguous_banks_are_free():
    weight = torch.ones(256, 256)
    raw = weight.view(torch.int32).flatten()
    # Occupy every other upper code, leaving single-code holes only.
    high = torch.arange(0, 65536, 2, dtype=torch.int32)
    raw[:high.numel()] = ((high & 32768) << 16) | ((120 + ((high >> 11) & 15)) << 23) | ((high & 2047) << 12)
    raw[-4100:] = 1
    packed, escapes, base = nf28.encode(weight, 60)
    assert prepare_nf28_planes(packed, escapes, base, *weight.shape) is None
    assert torch.equal(nf28.decode(packed, escapes, base).view(torch.int32), weight.view(torch.int32))
