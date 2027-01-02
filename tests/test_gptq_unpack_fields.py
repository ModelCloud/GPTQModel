# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from gptqmodel.utils.model_dequant import unpack_cols, unpack_rows


@pytest.mark.parametrize("decode", [unpack_rows, unpack_cols])
@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("dtype", [torch.int8, torch.int16, torch.int32, torch.int64])
def test_unpack_signed_fields(decode, bits, dtype):
    packed = torch.tensor([[-1, -128, 21], [37, -63, 0]], dtype=dtype).t()
    original = packed.clone()
    lanes = [(packed.long() >> shift) & ((1 << bits) - 1)
             for shift in range(0, packed.element_size() * 8, bits)]
    axis = 0 if decode is unpack_rows else 1
    expected = torch.stack(lanes, dim=axis + 1).flatten(axis, axis + 1).int()
    torch.testing.assert_close(decode(packed, bits), expected, rtol=0, atol=0)
    assert torch.equal(original, packed)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA allocator statistics")
@pytest.mark.parametrize("decode", [unpack_rows, unpack_cols])
def test_unpack_single_field_plane(decode):
    packed = torch.full((512, 1024), -1, device="cuda", dtype=torch.int32)
    decode(packed, 4)
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fields = decode(packed, 4)
    peak = torch.cuda.max_memory_allocated() - baseline
    assert peak <= fields.nbytes + 1024 * 1024
    assert (fields == 15).all()
    assert (packed == -1).all()
