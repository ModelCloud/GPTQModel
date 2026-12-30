# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Direct tiled preparation preserves canonical bits and checks raw escape indices."""

import pytest
import torch

from gptqmodel_nfx import nf28


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")


def test_pack_strided_canonical_groups_into_tiles():
    if torch.version.hip:
        pytest.importorskip("triton")
    from gptqmodel_nfx._nf28_pack_tiles import prepare_tiles

    weight = torch.ones((128, 128), dtype=torch.float32, device="cuda")
    for n, k in ((0, 0), (15, 7), (16, 8), (63, 63), (64, 64), (127, 127)):
        weight[n, k] = -(2. ** -24)
    packed, escapes, base = nf28.encode(weight, 57)
    # Non-unit byte strides exercise the byte decoder at an unaligned address.
    p = packed.new_empty((128, packed.shape[1] * 2 + 1))[:, 1::2]
    e = escapes.new_empty((escapes.shape[0], 16))[:, ::2]
    p.copy_(packed)
    e.copy_(escapes)
    planes = prepare_tiles(p, e, base, 128, 128)
    assert planes is not None and planes.tag == -2 and planes.wmma_safe
    assert torch.equal(planes.decode().view(torch.int32), weight.view(torch.int32))
    actual, raw, saved_base = planes.canonical()
    assert saved_base == base and torch.equal(actual, packed) and torch.equal(raw, escapes)


def test_pack_rejects_invalid_escape_before_final_allocation():
    if torch.version.hip:
        pytest.importorskip("triton")
    from gptqmodel_nfx._nf28_pack_tiles import prepare_tiles

    packed = torch.zeros((64, 64 // 8 * nf28.GROUP_BYTES), dtype=torch.uint8, device="cuda")
    escapes = torch.zeros((1, 8), dtype=torch.int32, device="cuda")
    packed[-1, -nf28.GROUP_BYTES + 5:-nf28.GROUP_BYTES + 9] = 255
    with pytest.raises(ValueError, match="escape index out of range"):
        prepare_tiles(packed, escapes, 57, 64, 64)


def test_pack_host_slabs_preserve_global_correction_indices():
    if torch.version.hip:
        pytest.importorskip("triton")
    from gptqmodel_nfx._nf28_pack_tiles import prepare_tiles, prepare_tiles_host

    # Cross the 64-tile staging boundary and leave the middle slab without corrections.
    weight = torch.ones((192, 64 * 43), dtype=torch.float32, device="cuda")
    weight[0, 0] = weight[-1, -1] = -(2. ** -24)
    packed, escapes, base = nf28.encode(weight, 57)
    args = packed, escapes, base, *weight.shape
    direct = prepare_tiles(*args)
    staged = prepare_tiles_host(*args)
    for name in ("high", "mid", "tail", "outliers"):
        result = getattr(staged, name)
        assert result.device.type == "cpu" and torch.equal(result, getattr(direct, name).cpu())
    assert torch.equal(staged.decode().view(torch.int32), weight.cpu().view(torch.int32))

@pytest.mark.skipif(bool(torch.version.hip), reason="NVIDIA CUDA packing")
def test_pack_unsafe_nonfinite_payloads_and_adjacent_corrections():
    from gptqmodel_nfx._nf28_pack_tiles import prepare_tiles

    weight = torch.ones((128, 128), device="cuda")
    raw = weight.view(torch.int32)
    raw[15, 7] = 0x7FC00011
    raw[16, 7] = -2147483648
    raw[63, 63] = 1
    raw[127, 127] = 0x7F800000
    packed, escapes, base = nf28.encode(weight, 57)
    planes = prepare_tiles(packed, escapes, base, 128, 128)
    assert not planes.wmma_safe
    assert torch.equal(planes.decode().view(torch.int32), raw)


@pytest.mark.skipif(bool(torch.version.hip), reason="NVIDIA CUDA packing")
def test_prepare_tiles_without_triton(monkeypatch):
    import sys

    from gptqmodel_nfx._nf28_pack_tiles import prepare_tiles
    from gptqmodel_nfx._nf28_planes import prepare_nf28_planes

    pytest.importorskip("cuda.bindings")
    weight = torch.ones(64, 64, device="cuda")
    packed, escapes, base = nf28.encode(weight, 57)
    monkeypatch.setitem(sys.modules, "triton", None)
    monkeypatch.setitem(sys.modules, "gptqmodel_nfx._nf28_pack_triton", None)
    # The consumer currently selects the tiled layout only on Ada.
    pack = prepare_nf28_planes if torch.cuda.get_device_capability() == (8, 9) else prepare_tiles
    planes = pack(packed, escapes, base, 64, 64)
    assert planes.tag == -2 and torch.equal(planes.decode(), weight)


@pytest.mark.skipif(bool(torch.version.hip), reason="NVIDIA CUDA packing")
def test_missing_cuda_bindings_skip_tiled_pack_without_triton(monkeypatch):
    import sys

    from gptqmodel_nfx import _nf28_pack_tiles as pack

    weight = torch.ones(64, 64, device="cuda")
    packed, escapes, base = nf28.encode(weight, 57)
    monkeypatch.setattr(pack, "driver", None)
    monkeypatch.setitem(sys.modules, "gptqmodel_nfx._nf28_pack_triton", None)
    assert pack.prepare_tiles(packed, escapes, base, 64, 64) is None
    assert pack.prepare_tiles_host(packed, escapes, base, 64, 64) is None
