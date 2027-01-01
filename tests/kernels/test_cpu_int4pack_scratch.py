# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CPU GPTQ repack must only need one full int32 matrix alongside the packed output."""

import pytest
import torch

from tests.kernels.test_cpu_int4_mmap_detach_4785 import (
    TorchAtenLinear,
    TorchFusedLinear,
    _aten_available,
    _packed_module,
)
from tests.kernels.test_torch_int8_repack_scratch import _LiveBytesProbe


@pytest.mark.skipif(not _aten_available(), reason="ATen CPU int4pack ops are unavailable")
@pytest.mark.parametrize("cls", [TorchAtenLinear, TorchFusedLinear])
@pytest.mark.parametrize("reorder", [False, True])
def test_cpu_int4pack_scratch(cls, reorder):
    module = _packed_module(cls)
    if reorder:
        module.g_idx = module.g_idx.flip(0)
    words = module.qweight
    shifts = torch.arange(0, 32, 4)
    codes = ((words.unsqueeze(1) >> shifts[:, None]) & 15).flatten(0, 1)
    order = torch.argsort(module.g_idx, stable=True)
    expected = torch.ops.aten._convert_weight_to_int4pack_for_cpu(codes[order].t().int().contiguous(), 1)
    probe = _LiveBytesProbe(ignore=module.buffers())
    with probe:
        module.transform_cpu(torch.bfloat16)
    assert torch.equal(module.qweight, expected)
    assert probe.peak < 5 * codes.numel()


@pytest.mark.skipif(not _aten_available(), reason="ATen CPU int4pack ops are unavailable")
@pytest.mark.parametrize("cls", [TorchAtenLinear, TorchFusedLinear])
@pytest.mark.parametrize("reorder", [False, True])
def test_cpu_int4pack_checkpoint_scratch(cls, reorder):
    from gptqmodel.nn_modules.qlinear._cpu_int4pack_layout import rebuild_gptq_qweight

    module = _packed_module(cls)
    if reorder:
        module.g_idx = module.g_idx.flip(0)
    original = module.qweight.clone()
    module.transform_cpu(torch.bfloat16)
    probe = _LiveBytesProbe(ignore=module.buffers())
    with probe:
        rebuilt = rebuild_gptq_qweight(module)
    assert torch.equal(rebuilt, original)
    # Include the result, inverse permutation and a single widened lane.
    assert probe.peak < 3 * module.in_features * module.out_features, probe.peak


@pytest.mark.parametrize("block_size", [4, 8, 16, 32, 64])
def test_int4pack_unpack_only_allocates_output(block_size):
    from gptqmodel.nn_modules.qlinear._cpu_int4pack_layout import int4pack_to_codes

    # Full vector blocks pair row halves. Other blocks pair adjacent rows.
    codes = torch.randint(0, 16, (block_size + 2, 256), dtype=torch.uint8)
    blocks = []
    for block in codes.split(block_size):
        if block_size >= 32 and len(block) == block_size:
            low, high = block.chunk(2)
        else:
            low, high = block[::2], block[1::2]
        blocks.append((low | (high << 4)).t().flatten())
    packed = torch.cat(blocks).view(len(codes), -1)
    with _LiveBytesProbe(ignore=(packed,)) as probe:
        actual = int4pack_to_codes(packed, block_size)
    assert torch.equal(actual, codes)
    assert probe.peak == codes.nbytes


def test_int4pack_unpack_compiles_with_partial_block():
    from gptqmodel.nn_modules.qlinear._cpu_int4pack_layout import int4pack_to_codes

    packed = torch.randint(0, 256, (80, 64), dtype=torch.uint8)
    compiled = torch.compile(int4pack_to_codes, backend="aot_eager", fullgraph=True)
    assert torch.equal(compiled(packed, 64), int4pack_to_codes(packed, 64))


@pytest.mark.skipif(not _aten_available(), reason="ATen CPU int4pack ops are unavailable")
@pytest.mark.parametrize("reorder", [False, True])
def test_gptq_checkpoint_inverse_bounds_large_planes(reorder):
    from types import SimpleNamespace

    from gptqmodel.nn_modules.qlinear._cpu_int4pack_layout import rebuild_gptq_qweight

    # Two 1024-row tiles and a short final tile.
    n, k = 2112, 2048
    generator = torch.Generator().manual_seed(5013)
    codes = torch.randint(16, (n, k), generator=generator, dtype=torch.int32)
    order = torch.randperm(k, generator=generator) if reorder else torch.arange(k)
    packed = torch.ops.aten._convert_weight_to_int4pack_for_cpu(codes[:, order], 1)
    module = SimpleNamespace(
        qweight=packed, out_features=n, pack_factor=8, bits=4,
        _ret_idx_is_identity=lambda: not reorder, _build_ret_idx=lambda: order,
    )
    with _LiveBytesProbe(ignore=(packed, order)) as probe:
        actual = rebuild_gptq_qweight(module)
    fields = codes.view(n, -1, 8) << (4 * torch.arange(8))
    expected = fields.sum(-1).int().t()
    assert torch.equal(actual, expected)
    assert probe.peak <= actual.nbytes + 4 * 1024 * 1024, probe.peak


@pytest.mark.skipif(not _aten_available(), reason="ATen CPU int4pack ops are unavailable")
@pytest.mark.parametrize("reorder", [False, True])
def test_gptq_cpu_pack_bounds_large_planes(reorder):
    from types import SimpleNamespace

    from gptqmodel.nn_modules.qlinear._cpu_int4pack_layout import int4pack_block_size, pack_gptq_int4_cpu

    # Two tiles followed by a partial vector block on AVX2 and AVX512.
    n, k = 2064, 2048
    generator = torch.Generator().manual_seed(845)
    words = torch.randint(-(2**31), 2**31, (k // 8, n), generator=generator, dtype=torch.int32)
    shifts = torch.arange(0, 32, 4, dtype=torch.int32)
    order = torch.randperm(k, generator=generator) if reorder else torch.arange(k)
    module = SimpleNamespace(
        qweight=words, wf_unsqueeze_neg_one=shifts[:, None], maxq=15, pack_factor=8,
        _ret_idx_is_identity=lambda: not reorder, _build_ret_idx=lambda: order,
    )
    codes = ((words.t().unsqueeze(-1) >> shifts) & 15).flatten(1)
    expected = torch.ops.aten._convert_weight_to_int4pack_for_cpu(codes[:, order], 1)
    with _LiveBytesProbe(ignore=(words, order, shifts)) as probe:
        actual = pack_gptq_int4_cpu(module)
    assert torch.equal(actual, expected)
    if int4pack_block_size() is not None:
        assert probe.peak <= actual.nbytes + 10 * 1024 * 1024, probe.peak
