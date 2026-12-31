# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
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

    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires RDNA4")
    if torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0] not in ("gfx1200", "gfx1201"):
        pytest.skip("requires RDNA4")
    pytest.importorskip("triton")
    from gptqmodel_nfx._nf28_splitk import cutlass_partial, cutlass_row_flags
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
    # Exercise single-partition bias and the packed activation layout on a partial M tile.
    x[-1] = torch.linspace(0.1, 1.2, 256, device=x.device)
    flags = torch.empty(65, dtype=torch.int32, device=x.device)
    limbs = torch.empty_like(x, dtype=torch.uint32)
    cutlass_row_flags[(65,)](x, flags, 256, 256, limbs)
    direct = torch.empty_like(y)
    cutlass_partial[(2, 1, 1)](
        x, planes.high, planes.mid, planes.tail, planes.outliers, flags, direct,
        65, 64, 256, planes.exp_base, planes.tag, 64, 64, 32, 1, planes.weight_scale,
        Limbs=limbs, DirectBias=bias, num_warps=4, num_stages=1,
    )
    torch.testing.assert_close(direct, torch.nn.functional.linear(x, weight, bias), rtol=1e-6, atol=2e-5, equal_nan=True)
    weight[0, 0] = 2.0 ** 60
    weight[1, 0] = float("inf")
    weight[2, 0] = float("nan")
    packed, escapes, base = nf28.encode(weight, 60)
    wide = prepare_nf28_planes(packed, escapes, base, *weight.shape)
    assert wide is not None and not wide.wmma_safe
    assert torch.equal(wide.decode().view(torch.int32), weight.view(torch.int32))
    actual = try_linear(x[-1:], wide, bias)
    torch.testing.assert_close(actual, torch.nn.functional.linear(x[-1:], weight, bias), equal_nan=True)


@pytest.mark.parametrize("pack_limbs", [False, True])
def test_cuda_split_k_flags_and_compensated_limbs(pack_limbs):

    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("requires NVIDIA CUDA")
    if pack_limbs:
        pytest.importorskip("triton")
    pytest.importorskip("cuda.bindings")
    from gptqmodel_nfx._nf28_cuda import _row_flags

    x = torch.linspace(-1., 1., 8 * 4096, device="cuda").reshape(8, 4096)
    x[:, -1] = x.new_tensor([0., 2.**-26, 15., 2.**-27, -16., float("inf"), float("nan"), -15.])
    expected = x.new_tensor([0, 0, 0, 1, 1, 1, 1, 0], dtype=torch.int32)
    limbs = torch.empty_like(x, dtype=torch.uint32) if pack_limbs else None
    flags = torch.empty_like(expected)
    _row_flags(x, flags, limbs)
    assert torch.equal(flags, expected)
    if limbs is not None:
        scaled = x[:3] * 4096.
        high = scaled.half()
        low = ((scaled - high.float()) * 2048.).half()
        assert torch.equal(limbs[:3].view(torch.float16).reshape(3, 4096, 2),
                           torch.stack((high, low), dim=-1))
