# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from gptqmodel.utils.model_dequant import _shift_gptq_qzeros, pack_cols, unpack_cols, unpack_rows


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


@pytest.mark.parametrize("bits,planar", [(2, False), (3, False), (3, True), (4, False),
                                         (5, True), (6, True), (7, True), (8, False)])
@pytest.mark.parametrize("delta", [-1, 1])
def test_shift_qzeros_wraparound(bits, planar, delta):
    mask = (1 << bits) - 1
    values = torch.tensor([0, 1, mask - 1, mask], dtype=torch.int32).repeat(3, 16)
    source = values.clone()
    words = pack_cols(values, bits, pack_dtype=torch.int32, planar=planar)
    assert torch.equal(source, values)
    original = words.clone()
    shifted = _shift_gptq_qzeros(words, bits, delta=delta, planar=planar)
    assert torch.equal(unpack_cols(shifted, bits, planar=planar), (values + delta) & mask)
    assert torch.equal(words, original)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA allocator statistics")
def test_shift_qzeros_peak():
    words = torch.full((512, 1024), -1, device="cuda", dtype=torch.int32)
    _shift_gptq_qzeros(words, 4, delta=1)
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    shifted = _shift_gptq_qzeros(words, 4, delta=1)
    peak = torch.cuda.max_memory_allocated() - baseline
    # Two decoded planes and two packed OR accumulators, plus allocator slack.
    assert peak <= 18 * words.nbytes + 1024 * 1024
    assert (shifted == 0).all()
    assert (words == -1).all()


def test_split_three_bit_signed_word_boundaries():
    # Build each 96-bit block as a Python integer, including both split lanes.
    values = torch.arange(-96, 96, dtype=torch.int32).reshape(64, 3).t()
    expected = []
    for row in values.tolist():
        words = []
        for start in range(0, len(row), 32):
            block = sum((value & 7) << (3 * i) for i, value in enumerate(row[start:start + 32]))
            words.extend((block >> shift) & 0xFFFFFFFF for shift in (0, 32, 64))
        expected.append(words)
    packed = torch.tensor(expected, dtype=torch.int64).int()
    assert torch.equal(pack_cols(values, 3, pack_dtype=torch.int32), packed)
    assert torch.equal(unpack_cols(packed, 3), values & 7)
    assert torch.equal(unpack_rows(packed.t(), 3), values.t() & 7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA allocator statistics")
@pytest.mark.parametrize("operation", ["pack", "rows", "cols"])
def test_split_three_bit_scratch(operation):
    words = torch.full((512, 384), -1, device="cuda", dtype=torch.int32)
    fields = torch.full((512, 4096), 7, device="cuda", dtype=torch.int32)
    if operation == "pack":
        def run():
            return pack_cols(fields, 3, pack_dtype=torch.int32)
        expected = words
    elif operation == "rows":
        def run():
            return unpack_rows(words.t(), 3)
        expected = fields.t()
    else:
        def run():
            return unpack_cols(words, 3)
        expected = fields
    run()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = run()
    peak = torch.cuda.max_memory_allocated() - baseline
    assert torch.equal(result, expected)
    assert peak <= fields.nbytes + 2 * 1024 * 1024
