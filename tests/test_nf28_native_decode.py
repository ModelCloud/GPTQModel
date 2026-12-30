# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA restoration of tiled and flat NF28 planes."""

import sys

import pytest
import torch

from gptqmodel_nfx import _nf28_cuda, nf28
from gptqmodel_nfx._nf28_pack_tiles import prepare_tiles
from gptqmodel_nfx._nf28_planes import NF28Planes, prepare_nf28_planes


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None or _nf28_cuda.driver is None
    or torch.cuda.get_device_capability() < (8, 0),
    reason="requires NVIDIA CUDA and NVRTC",
)


@pytest.mark.parametrize("count", [0, 3, 4097])
def test_decode_without_triton_restores_raw_flat_banks(monkeypatch, count):
    # The second bank starts at index 4096. Use distinct NaN payloads to
    # catch index truncation and preserve the sign and zero bit patterns.
    weight = torch.ones((192, 256))
    bits = weight.view(torch.int32).flatten()
    if count:
        bits[:count] = torch.arange(count, dtype=torch.int32) + 0x7FC00000
        bits[0], bits[1] = -2147483648, 1
    packed, escapes, base = nf28.encode(weight, 57)
    host = prepare_nf28_planes(packed, escapes, base, *weight.shape)
    planes = NF28Planes(*host.upload(torch.device("cuda")), host.tag, base, host.wmma_safe)
    monkeypatch.setitem(sys.modules, "triton", None)
    monkeypatch.setitem(sys.modules, "gptqmodel_nfx._nf28_triton", None)
    assert torch.equal(planes.decode().view(torch.int32).cpu(), weight.view(torch.int32))


@pytest.mark.parametrize("use_bias", [False, True])
def test_finish_repairs_only_unsafe_rows_and_preserves_reduction_order(use_bias):
    weight = torch.ones((128, 128), device="cuda")
    weight[1, 3] = 2.**-24
    packed, escapes, base = nf28.encode(weight, 57)
    planes = prepare_tiles(packed, escapes, base, *weight.shape)
    x = torch.ones(5, 128, device="cuda")
    x[3, 3] = 2.**24
    flags = torch.zeros((8, 5), device="cuda", dtype=torch.int32)
    flags[-1, 3] = 1
    bias = torch.arange(128, device="cuda", dtype=torch.float32) if use_bias else None
    p = torch.randn(8, 5, 128, device="cuda")
    expected = ((p[0] + p[1]) + (p[4] + p[5])) + ((p[2] + p[3]) + (p[6] + p[7]))
    expected[3].zero_()
    for k in range(128):
        expected[3].addcmul_(x[3, k], weight[:, k])
    if bias is not None:
        expected += bias
    output = torch.empty_like(expected)
    _nf28_cuda.finish_small_prefill(x, planes, p, flags, bias, output)
    assert torch.equal(output, expected)


@pytest.mark.parametrize("escapes_count", [0, 1, 4097, None])
def test_plane_load_preserves_fraction_and_exponent_across_layouts(escapes_count):
    pytest.importorskip("triton")
    from gptqmodel_nfx._nf28_triton import decode_planes

    # Exercise both nibbles of every tail byte with distinct FP32 fractions.
    weight = (torch.arange(192 * 256, dtype=torch.int32) + 0x3F800000).view(torch.float32).view(192, 256)
    if escapes_count is None:
        weight[65, 129] = -(2.**-22)
        packed, escapes, base = nf28.encode(weight.cuda(), 57)
        planes = prepare_tiles(packed, escapes, base, *weight.shape)
        assert planes.tag == -2
    else:
        weight.flatten()[:escapes_count] = -(2.**-22)
        packed, escapes, base = nf28.encode(weight, 57)
        host = prepare_nf28_planes(packed, escapes, base, *weight.shape)
        planes = NF28Planes(*host.upload(torch.device("cuda")), host.tag, base, host.wmma_safe)
    assert torch.equal(decode_planes(planes).view(torch.int32).cpu(), weight.view(torch.int32))
