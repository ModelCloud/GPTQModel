# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch

from gptqmodel_nfx import nf28
from gptqmodel_nfx._nf28_planes import prepare_nf28_planes


def test_nf28_planes_restore_special_values_and_canonical_checkpoint():
    # Include signed subnormals, both signs of zero, infinities and distinct NaN payloads.
    raw = torch.tensor([0, 0x80000000, 1, 0x80000001, 0x7f800000, 0xff800000, 0x7fc01234, 0xff812345],
                       dtype=torch.int64).int()
    weight = torch.ones(66, 24)
    weight[-1, -8:] = raw.view(torch.float32)
    packed, escapes, base = nf28.encode(weight, 60)
    planes = prepare_nf28_planes(packed, escapes, base, *weight.shape)
    assert planes is not None and not planes.wmma_safe
    assert torch.equal(planes.decode().view(torch.int32), weight.view(torch.int32))
    actual_packed, actual_escapes, actual_base = planes.canonical()
    assert actual_base == base
    assert torch.equal(actual_packed, packed)
    assert torch.equal(actual_escapes, escapes)


def test_nf28_planes_dense_window_and_ineligible_shapes():
    weight = torch.ones(64, 16)
    packed, escapes, base = nf28.encode(weight, 60)
    planes = prepare_nf28_planes(packed, escapes, base, *weight.shape)
    assert planes is not None and planes.wmma_safe and planes.tag == -1
    assert planes.outliers.numel() == 0
    assert torch.equal(planes.decode(), weight)
    assert prepare_nf28_planes(packed[:-1], escapes, base, 63, 16) is None
    weight = torch.zeros(64, 72)
    packed, escapes, base = nf28.encode(weight, 60)
    assert prepare_nf28_planes(packed, escapes, base, *weight.shape) is None


def test_gfx12_split_k_guards_and_applies_bias_once():
    import pytest

    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires RDNA4")
    if torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0] not in ("gfx1200", "gfx1201"):
        pytest.skip("requires RDNA4")
    pytest.importorskip("triton")
    from gptqmodel_nfx._nf28_triton import try_linear

    weight = torch.ones((64, 256), device="cuda")
    weight[0, 0] = 2.0 ** -24
    packed, escapes, base = nf28.encode(weight, 60)
    planes = prepare_nf28_planes(packed, escapes, base, *weight.shape)
    assert planes.wmma_safe and planes.tag >= 0
    bias = torch.arange(64, device="cuda", dtype=torch.float32)
    x = torch.ones((65, 256), device="cuda")
    x[0, 0] = 2.0 ** 60
    x[1, 0] = 2.0 ** -80
    x[2, 0] = float("inf")
    x[3, 0] = float("nan")
    y = try_linear(x, planes, bias)
    expected = torch.nn.functional.linear(x, weight, bias)
    torch.testing.assert_close(y, expected, rtol=1e-6, atol=1e-6, equal_nan=True)
    weight[0, 0] = 2.0 ** 60
    weight[1, 0] = float("inf")
    weight[2, 0] = float("nan")
    packed, escapes, base = nf28.encode(weight, 60)
    wide = prepare_nf28_planes(packed, escapes, base, *weight.shape)
    assert wide is not None and not wide.wmma_safe
    assert torch.equal(wide.decode().view(torch.int32), weight.view(torch.int32))
    actual = try_linear(x[-1:], wide, bias)
    torch.testing.assert_close(actual, torch.nn.functional.linear(x[-1:], weight, bias), equal_nan=True)
