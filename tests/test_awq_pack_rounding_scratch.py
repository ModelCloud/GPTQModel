# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AWQ packing, affine rounding and repack scratch: exact results, bounded peaks.

Every packed, rounded, gathered and repaired value is pinned against an
independent scalar or full-plane oracle. The memory bounds pin the absence of
the previous full-width INT32/INT64/FP32 transient planes on CPU and CUDA.
"""

from __future__ import annotations

import math
import sys
import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization.awq.utils.packing_utils import pack_exllama, unpack_reorder_pack
from gptqmodel_torch.awq import (
    AWQ_ORDER,
    _pack_contiguous,
    awq_affine_codes,
    pack_awq_columns,
)
from gptqmodel_torch.awq_quantize import (
    _awq_bound_affine_codes,
    _awq_round_affine_codes,
    quantize_awq_weight,
)


pytestmark = [pytest.mark.cpu, pytest.mark.gpu]


class _AllocationProbe(TorchDispatchMode):
    """Record every newly allocated storage and its peak live byte total."""

    def __init__(self, inputs=()):
        super().__init__()
        self._existing = {tensor.untyped_storage().data_ptr() for tensor in inputs if isinstance(tensor, torch.Tensor)}
        self._live = {}
        self.peak_bytes = 0
        self.max_bytes = 0
        self.max_int64_numel = 0

    def _live_bytes(self):
        total = 0
        dead = []
        for ptr, (ref, nbytes) in self._live.items():
            if ref() is None:
                dead.append(ptr)
            else:
                total += nbytes
        for ptr in dead:
            del self._live[ptr]
        return total

    def _record(self, value):
        if not isinstance(value, torch.Tensor):
            return
        storage = value.untyped_storage()
        ptr = storage.data_ptr()
        if ptr in self._existing:
            return
        if ptr not in self._live:
            nbytes = storage.nbytes()
            self._live[ptr] = (weakref.ref(storage), nbytes)
            self.max_bytes = max(self.max_bytes, nbytes)
            if value.dtype == torch.int64:
                self.max_int64_numel = max(self.max_int64_numel, value.numel())
        self.peak_bytes = max(self.peak_bytes, self._live_bytes())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        values = out if isinstance(out, tuple) else (out,)
        for value in values:
            self._record(value)
        self.peak_bytes = max(self.peak_bytes, self._live_bytes())
        return out


def _signed32(value: int) -> int:
    value &= 0xFFFFFFFF
    return value - 0x100000000 if value >= 0x80000000 else value


def _pack_contiguous_oracle(values: torch.Tensor, bits: int) -> torch.Tensor:
    count = values.shape[-1]
    if count == 0:
        return torch.empty((*values.shape[:-1], 0), dtype=torch.int32, device=values.device)
    mask = (1 << bits) - 1
    word_count = math.ceil(count * bits / 32)
    rows = values.reshape(-1, count).tolist()
    packed_rows = []
    for row in rows:
        codes = [int(value) & mask for value in row]
        words = []
        for word in range(word_count):
            word_value = 0
            for bit_position in range(word * 32, word * 32 + 32):
                code_index = bit_position // bits
                if code_index >= count:
                    break
                bit = (codes[code_index] >> (bit_position % bits)) & 1
                word_value |= bit << (bit_position - word * 32)
            words.append(_signed32(word_value))
        packed_rows.append(words)
    result = torch.tensor(packed_rows, dtype=torch.int32, device=values.device)
    return result.reshape(*values.shape[:-1], word_count)


def _pack_columns_oracle(codes: torch.Tensor, bits: int, order=None) -> torch.Tensor:
    pack_num = 32 // bits
    columns = codes.shape[-1] // pack_num
    mask = (1 << bits) - 1
    rows = codes.reshape(-1, codes.shape[-1]).tolist()
    packed_rows = []
    for row in rows:
        words = []
        for column in range(columns):
            word = 0
            for index in range(pack_num):
                lane = index if order is None else order[index]
                value = int(row[column * pack_num + lane]) & mask
                word |= value << (index * bits)
            words.append(_signed32(word))
        packed_rows.append(words)
    result = torch.tensor(packed_rows, dtype=torch.int32, device=codes.device)
    return result.reshape(*codes.shape[:-1], columns)


def _unpack_natural_oracle(packed: torch.Tensor, bits: int, count: int | None) -> torch.Tensor:
    rows, words = packed.shape
    raw = (packed.cpu().to(torch.int64) & 0xFFFFFFFF).tolist()
    if bits == 4:
        count = count if count is not None else words * 8
        result = torch.zeros((rows, count), dtype=torch.int64)
        for row in range(rows):
            for word_index in range(words):
                word = raw[row][word_index]
                for lane in range(8):
                    column = word_index * 8 + AWQ_ORDER[lane]
                    if column < count:
                        result[row, column] = (word >> (4 * lane)) & 15
        return result.to(packed.device)

    count = count if count is not None else words * 32 // bits
    mask = (1 << bits) - 1
    result = torch.zeros((rows, count), dtype=torch.int64)
    for row in range(rows):
        for code_index in range(count):
            bit = code_index * bits
            word, shift = divmod(bit, 32)
            value = raw[row][word] >> shift
            if shift + bits > 32:
                value |= raw[row][word + 1] << (32 - shift)
            result[row, code_index] = value & mask
    return result.to(packed.device)


def _pack_exllama_oracle(codes: torch.Tensor, zeros: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    if bits != 4:
        return (
            _pack_contiguous_oracle(codes.T.contiguous(), bits).T.contiguous(),
            _pack_contiguous_oracle(zeros, bits),
        )

    rows, columns = codes.shape
    code_rows = codes.cpu().tolist()
    qweight = torch.zeros((math.ceil(rows / 8), columns), dtype=torch.int32, device=codes.device)
    for group in range(math.ceil(rows / 8)):
        for column in range(columns):
            word = 0
            for lane in range(min(8, rows - group * 8)):
                word |= (int(code_rows[group * 8 + lane][column]) & 15) << (4 * lane)
            qweight[group, column] = _signed32(word)

    zero_rows = zeros.cpu().tolist()
    qzeros = torch.zeros((zeros.shape[0], columns // 8), dtype=torch.int32, device=zeros.device)
    for group in range(zeros.shape[0]):
        for word_index in range(columns // 8):
            word = 0
            for lane in range(8):
                word |= (int(zero_rows[group][word_index * 8 + lane]) & 15) << (4 * lane)
            qzeros[group, word_index] = _signed32(word)
    return qweight, qzeros


def _round_quotient_reference(numerator, divisor):
    dtype = torch.promote_types(torch.promote_types(numerator.dtype, divisor.dtype), torch.float32)
    if dtype != torch.float32 or torch.float32 not in (numerator.dtype, divisor.dtype):
        quotient = numerator.to(dtype=dtype, copy=True)
        return quotient.div_(divisor).round_()
    quotient = numerator.to(device=divisor.device, dtype=torch.float64)
    quotient.div_(divisor.to(device=numerator.device, dtype=torch.float64))
    return quotient.round_().to(device=numerator.device, dtype=dtype)


def _round_affine_reference(weight, scales, zeros, max_code):
    codes = _round_quotient_reference(weight, scales)
    return codes.add_(zeros.to(codes.dtype)).clamp_(0, max_code).to(weight.dtype)


def _bound_affine_reference(codes, zeros, scales, max_code):
    decoded = (codes - zeros).mul_(scales).to(codes.dtype)
    bounded = torch.where(decoded == -float("inf"), codes + 1, codes)
    bounded = torch.where(decoded == float("inf"), bounded - 1, bounded)
    return bounded.clamp_(0, max_code)


def _affine_irregular_reference(weight, scales, zeros, group_index, max_code):
    dtype = torch.promote_types(torch.promote_types(weight.dtype, scales.dtype), torch.float32)
    divisor = scales.index_select(1, group_index)
    codes = _round_quotient_reference(weight, divisor).to(dtype=dtype)
    return codes.add_(zeros.to(dtype).index_select(1, group_index)).clamp_(0, max_code)


def _quantize_reference(weight, bits, group_size):
    out_features, in_features = weight.shape
    max_code = (1 << bits) - 1
    groups = weight.reshape(-1, group_size)
    zero = torch.zeros_like(groups[:, :1])
    minimum = torch.minimum(groups.amin(dim=1, keepdim=True), zero)
    maximum = torch.maximum(groups.amax(dim=1, keepdim=True), zero)
    info = torch.finfo(weight.dtype)
    floor = float(info.smallest_normal) * float(info.eps)
    span = maximum.float() - minimum.float()
    scales = (span / max_code).clamp(min=floor).to(weight.dtype)
    zeros = (-(minimum.float() / scales.float()).round()).clamp(0, max_code)
    zeros = zeros.to(weight.dtype)
    codes = ((groups.float() / scales.float()).round() + zeros.float()).clamp_(0, max_code).to(weight.dtype)
    codes_t = codes.reshape_as(weight).T
    zeros_t = zeros.reshape(out_features, -1).T.to(torch.int32)
    if bits == 4:
        qweight = _pack_columns_oracle(codes_t, bits, AWQ_ORDER)
        qzeros = _pack_columns_oracle(zeros_t, bits, AWQ_ORDER)
    else:
        qweight = _pack_contiguous_oracle(codes_t, bits)
        qzeros = _pack_contiguous_oracle(zeros_t, bits)
    return {
        "qweight": qweight,
        "qzeros": qzeros,
        "scales": scales.reshape(out_features, -1).T.contiguous(),
    }


@pytest.mark.parametrize("bits", [2, 3, 5, 6, 7, 8])
@pytest.mark.parametrize("shape", [(4, 64), (3, 37), (2, 17), (1, 1), (2, 0)])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64, torch.float16])
def test_pack_contiguous_matches_scalar_bit_oracle(bits, shape, dtype):
    torch.manual_seed(0)
    rows, columns = shape
    values = torch.randint(-20, 300, (rows, columns), dtype=torch.int32).to(dtype)
    actual = _pack_contiguous(values, bits)
    expected = _pack_contiguous_oracle(values, bits)
    assert torch.equal(actual, expected)
    # A non-contiguous transpose must use the same stride-aware packing.
    transposed = values.T.contiguous().T
    if transposed.stride(-1) != 1:
        assert torch.equal(_pack_contiguous(transposed, bits), expected)


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64, torch.float16])
def test_pack_awq_columns_matches_scalar_oracle(bits, dtype):
    torch.manual_seed(1)
    pack_num = 32 // bits
    columns = pack_num * 3 + 2
    values = torch.randint(-4, 1 << bits, (7, columns), dtype=torch.int32).to(dtype)
    orders = (None, AWQ_ORDER) if bits == 4 else (None,)
    for order in orders:
        actual = pack_awq_columns(values, bits, order=order)
        expected = _pack_columns_oracle(values, bits, order=order)
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 7, 8])
def test_unpack_reorder_pack_matches_reference(bits):
    torch.manual_seed(2)
    rows, columns = 32, 24
    words = math.ceil(columns * bits / 32)
    if bits == 4:
        words = columns // 8
    qweight = torch.randint(-(2**31), 2**31 - 1, (rows, words), dtype=torch.int32)
    qzeros = torch.randint(-(2**31), 2**31 - 1, (4, words), dtype=torch.int32)

    expected_weight, expected_zeros = _pack_exllama_oracle(
        _unpack_natural_oracle(qweight, bits, None),
        _unpack_natural_oracle(qzeros, bits, None),
        bits,
    )
    actual_weight, actual_zeros = unpack_reorder_pack(qweight, qzeros, bits)

    assert torch.equal(actual_weight, expected_weight)
    assert torch.equal(actual_zeros, expected_zeros)


@pytest.mark.parametrize("bits", [3, 4, 8])
def test_pack_exllama_matches_reference(bits):
    torch.manual_seed(3)
    rows, columns = 24, 32
    if bits == 4:
        rows, columns = 32, 32
    codes = torch.randint(0, 1 << bits, (rows, columns), dtype=torch.int32)
    zeros = torch.randint(0, 1 << bits, (4, columns), dtype=torch.int32)

    actual_weight, actual_zeros = pack_exllama(codes, zeros, bits)
    expected_weight, expected_zeros = _pack_exllama_oracle(codes, zeros, bits)

    assert torch.equal(actual_weight, expected_weight)
    assert torch.equal(actual_zeros, expected_zeros)


@pytest.mark.parametrize("bits,rows", [(4, 1), (4, 9), (4, 17), (2, 10), (8, 10), (2, 33), (8, 33)])
def test_pack_exllama_partial_tail_matches_reference(bits, rows):
    torch.manual_seed(22)
    columns = 24
    codes = torch.randint(0, 1 << bits, (rows, columns), dtype=torch.int32)
    zeros = torch.randint(0, 1 << bits, (4, columns), dtype=torch.int32)

    actual_weight, actual_zeros = pack_exllama(codes, zeros, bits)
    expected_weight, expected_zeros = _pack_exllama_oracle(codes, zeros, bits)

    assert torch.equal(actual_weight, expected_weight)
    assert torch.equal(actual_zeros, expected_zeros)


@pytest.mark.parametrize("bits,rows", [(4, 1), (4, 9), (4, 17), (2, 33), (3, 33), (5, 33), (8, 33)])
def test_unpack_reorder_pack_partial_tail_matches_reference(bits, rows):
    torch.manual_seed(23)
    columns = 24
    words = math.ceil(columns * bits / 32)
    qweight = torch.randint(-(2**31), 2**31 - 1, (rows, words), dtype=torch.int32)
    qzeros = torch.randint(-(2**31), 2**31 - 1, (4, words), dtype=torch.int32)

    expected_weight, expected_zeros = _pack_exllama_oracle(
        _unpack_natural_oracle(qweight, bits, None),
        _unpack_natural_oracle(qzeros, bits, None),
        bits,
    )
    actual_weight, actual_zeros = unpack_reorder_pack(qweight, qzeros, bits)

    assert torch.equal(actual_weight, expected_weight)
    assert torch.equal(actual_zeros, expected_zeros)


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_unpack_reorder_pack_accepts_missing_qzeros(bits):
    torch.manual_seed(24)
    rows, columns = 32, 24
    words = math.ceil(columns * bits / 32)
    if bits == 4:
        words = columns // 8
    qweight = torch.randint(-(2**31), 2**31 - 1, (rows, words), dtype=torch.int32)

    actual_weight, actual_zeros = unpack_reorder_pack(qweight, None, bits)
    dummy_zeros = torch.zeros((4, columns), dtype=torch.int32, device=qweight.device)
    expected_weight, _ = _pack_exllama_oracle(
        _unpack_natural_oracle(qweight, bits, None),
        dummy_zeros,
        bits,
    )

    assert actual_zeros is None
    assert torch.equal(actual_weight, expected_weight)


@pytest.mark.parametrize(
    "weight_dtype,scale_dtype",
    [
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.float32),
        (torch.float16, torch.float32),
    ],
)
@pytest.mark.parametrize("shape", [(4, 128), (4096, 2048)])
def test_awq_round_affine_codes_matches_full_plane_reference(weight_dtype, scale_dtype, shape):
    if shape[0] * shape[1] > 1 << 20 and weight_dtype is torch.bfloat16:
        pytest.skip("large BF16 case covered by FP16/FP32 matrix")
    torch.manual_seed(4)
    weight = torch.randn(shape, dtype=weight_dtype) * 3
    scales = torch.rand(shape[0], 1, dtype=scale_dtype) + 0.5
    zeros = torch.randint(0, 16, (shape[0], 1), dtype=torch.int32).to(weight_dtype)

    actual = _awq_round_affine_codes(weight, scales, zeros, 15)
    expected = _round_affine_reference(weight, scales, zeros, 15)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(2, 128), (4096, 2048)])
def test_awq_bound_affine_codes_matches_full_plane_reference(dtype, shape):
    torch.manual_seed(5)
    codes = torch.randint(0, 16, shape, dtype=torch.int32).to(dtype)
    zeros = torch.randint(0, 16, (shape[0], 1), dtype=torch.int32).to(dtype)
    scales = torch.rand(shape[0], 1, dtype=dtype) * 0.5 + 0.5
    scales[::5] = torch.tensor(torch.finfo(dtype).max / 4, dtype=dtype)

    actual = _awq_bound_affine_codes(codes, zeros, scales, 15)
    expected = _bound_affine_reference(codes, zeros, scales, 15)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    "weight_dtype,scale_dtype",
    [
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.float32),
    ],
)
@pytest.mark.parametrize("shape", [(32, 128), (2048, 2048)])
def test_awq_affine_codes_irregular_matches_full_gather(weight_dtype, scale_dtype, shape):
    torch.manual_seed(6)
    rows, columns = shape
    groups = columns // 32
    weight = torch.randn(shape, dtype=weight_dtype) * 3
    scales = torch.rand(rows, groups, dtype=scale_dtype) + 0.5
    zeros = torch.randint(0, 16, (rows, groups), dtype=torch.int32).to(weight_dtype)
    group_index = torch.randint(0, groups, (columns,), dtype=torch.int64)

    actual = awq_affine_codes(weight, scales, zeros, group_index, 15)
    expected = _affine_irregular_reference(weight, scales, zeros, group_index, 15)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 8])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "shape,group_size",
    [((16, 128), 32), ((24, 256), 128)],
)
def test_quantize_awq_weight_matches_independent_reference(bits, dtype, shape, group_size):
    torch.manual_seed(7)
    weight = torch.randn(shape, dtype=dtype)
    actual = quantize_awq_weight(weight, bits=bits, group_size=group_size)
    expected = _quantize_reference(weight, bits, group_size)

    for name in ("qweight", "qzeros", "scales"):
        assert torch.equal(actual[name], expected[name]), name


def test_quantize_awq_weight_bounds_full_code_planes():
    torch.manual_seed(8)
    weight = torch.randn(2048, 4096, dtype=torch.float16)
    with _AllocationProbe([weight]) as probe:
        quantize_awq_weight(weight, bits=4, group_size=128)

    assert probe.max_bytes <= weight.nbytes
    assert probe.peak_bytes < 1.8 * weight.nbytes


@pytest.mark.parametrize("bits", [4, 8])
def test_quantize_awq_weight_keeps_codes_uint8_and_bounds_scratch(bits):
    torch.manual_seed(16)
    weight = torch.randn(4096, 3072, dtype=torch.float16)
    with _AllocationProbe([weight]) as probe:
        quantize_awq_weight(weight, bits=bits, group_size=128)

    # The full code plane is uint8 (no float code plane) and the only
    # FP32 tile is the 4M-element affine-rounding tile.
    assert probe.max_bytes < weight.nbytes
    assert probe.peak_bytes < 1.3 * weight.nbytes


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_bound_affine_codes_uint8_matches_wide_reference(dtype):
    torch.manual_seed(17)
    codes = torch.randint(0, 16, (64, 128), dtype=torch.int32).to(torch.uint8)
    zeros = torch.randint(0, 16, (64, 1), dtype=torch.int32).to(dtype)
    scales = torch.rand(64, 1, dtype=dtype) * 0.5 + 0.5
    scales[::5] = torch.tensor(torch.finfo(dtype).max / 4, dtype=dtype)

    actual = _awq_bound_affine_codes(codes, zeros, scales, 15)
    expected = _bound_affine_reference(codes.to(dtype), zeros, scales, 15).to(torch.uint8)
    assert torch.equal(actual, expected)


def test_pack_contiguous_bounds_int32_code_plane():
    torch.manual_seed(9)
    values = torch.randint(0, 256, (2048, 2048), dtype=torch.int32).to(torch.float16)
    with _AllocationProbe([values]) as probe:
        _pack_contiguous(values, 8)

    assert probe.max_bytes < values.nbytes
    assert probe.peak_bytes <= values.nbytes


def test_unpack_reorder_pack_avoids_full_int64_code_plane():
    torch.manual_seed(10)
    rows = columns = 2048
    qweight = torch.randint(-(2**31), 2**31 - 1, (rows, columns // 8), dtype=torch.int32)
    qzeros = torch.randint(-(2**31), 2**31 - 1, (32, columns // 8), dtype=torch.int32)
    code_plane_bytes = rows * columns * 4
    with _AllocationProbe([qweight, qzeros]) as probe:
        unpack_reorder_pack(qweight, qzeros, 4)

    assert probe.max_int64_numel <= 1024
    assert probe.peak_bytes <= 2 * code_plane_bytes


def test_pack_exllama_avoids_full_int64_code_plane():
    torch.manual_seed(11)
    rows = columns = 2048
    codes = torch.randint(0, 16, (rows, columns), dtype=torch.int32)
    zeros = torch.randint(0, 16, (32, columns), dtype=torch.int32)
    with _AllocationProbe([codes, zeros]) as probe:
        pack_exllama(codes, zeros, 4)

    assert probe.max_int64_numel <= 1024
    assert probe.peak_bytes <= codes.nbytes


@pytest.mark.parametrize("bits", [3, 5, 6, 7])
@pytest.mark.parametrize("columns", [1, 17, 33, 63])
def test_pack_awq_partial_blocks_avoid_padding_planes(bits, columns):
    codes = torch.randint(-128, 256, (columns, 2048), dtype=torch.int32).T
    with _AllocationProbe([codes]) as probe:
        packed = _pack_contiguous(codes, bits)
    assert packed.is_contiguous()
    assert packed.untyped_storage().nbytes() == packed.nbytes
    assert torch.equal(packed[:4], _pack_contiguous_oracle(codes[:4], bits))
    # One word's fields and the small shift vectors coexist with the result.
    assert probe.peak_bytes <= packed.nbytes + 12 * codes.size(0) * 4 + 1024


@pytest.mark.parametrize("bits", [2, 4])
@pytest.mark.parametrize("columns", [2048, 2049])
def test_pack_contiguous_direct_widths_bound_output_plane(bits, columns):
    torch.manual_seed(18)
    rows = 2048
    values = torch.randint(0, 256, (columns, rows), dtype=torch.uint8).T
    packed_bytes = rows * math.ceil(columns * bits / 32) * 4
    with _AllocationProbe([values]) as probe:
        packed = _pack_contiguous(values, bits)

    assert packed.shape == (rows, math.ceil(columns * bits / 32))
    assert probe.peak_bytes <= 2 * packed_bytes
    assert torch.equal(packed[:2], _pack_contiguous_oracle(values[:2], bits))


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_pack_exllama_bounds_output_and_lane_scratch(bits):
    torch.manual_seed(19)
    rows = columns = 4096
    codes = torch.randint(0, 1 << bits, (rows, columns), dtype=torch.int32)
    zeros = torch.randint(0, 1 << bits, (32, columns), dtype=torch.int32)
    pack_num = 32 // bits
    groups = rows // pack_num if bits == 4 else math.ceil(rows / pack_num)
    zero_words = columns // pack_num if bits == 4 else math.ceil(columns * bits / 32)
    packed_bytes = (groups * columns + 32 * zero_words) * 4
    with _AllocationProbe([codes, zeros]) as probe:
        qweight, qzeros = pack_exllama(codes, zeros, bits)

    assert qweight.shape == (groups, columns)
    assert qzeros.shape == (32, zero_words)
    assert probe.peak_bytes <= {2: 2.5, 4: 1.6, 8: 1.4}[bits] * packed_bytes


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_unpack_reorder_pack_direct_widths_bound_scratch(bits):
    torch.manual_seed(20)
    rows = columns = 2048
    words = math.ceil(columns * bits / 32)
    if bits == 4:
        words = columns // 8
    qweight = torch.randint(-(2**31), 2**31 - 1, (rows, words), dtype=torch.int32)
    qzeros = torch.randint(-(2**31), 2**31 - 1, (32, words), dtype=torch.int32)
    pack_num = 32 // bits
    out_rows = rows // pack_num if bits == 4 else math.ceil(rows / pack_num)
    packed_bytes = (out_rows * words * pack_num + 32 * words) * 4
    with _AllocationProbe([qweight, qzeros]) as probe:
        unpack_reorder_pack(qweight, qzeros, bits)

    assert probe.peak_bytes <= 2.25 * packed_bytes


@pytest.mark.parametrize("bits", [3, 5, 6, 7])
def test_unpack_reorder_pack_generic_widths_bound_scratch(bits):
    torch.manual_seed(21)
    rows = columns = 2048
    words = math.ceil(columns * bits / 32)
    qweight = torch.randint(-(2**31), 2**31 - 1, (rows, words), dtype=torch.int32)
    qzeros = torch.randint(-(2**31), 2**31 - 1, (32, words), dtype=torch.int32)
    with _AllocationProbe([qweight, qzeros]) as probe:
        unpack_reorder_pack(qweight, qzeros, bits)

    assert probe.peak_bytes <= 22 * 1024 * 1024


def test_bound_affine_codes_peak_below_full_plane():
    torch.manual_seed(12)
    rows = columns = 4096
    codes = torch.randint(0, 16, (rows, columns), dtype=torch.float16)
    zeros = torch.randint(0, 1, (rows, 1), dtype=torch.float16)
    scales = torch.rand(rows, 1, dtype=torch.float16) + 0.5
    scales[::7] = torch.tensor(65504, dtype=torch.float16) / 15
    with _AllocationProbe([codes, zeros, scales]) as probe:
        _awq_bound_affine_codes(codes, zeros, scales, 15)

    assert probe.peak_bytes <= 3 * codes.nbytes


def test_affine_codes_irregular_peak_bounded():
    torch.manual_seed(13)
    rows = columns = 4096
    groups = columns // 128
    weight = torch.randn(rows, columns, dtype=torch.float16)
    scales = torch.rand(rows, groups, dtype=torch.float16) + 0.5
    zeros = torch.randint(0, 1, (rows, groups), dtype=torch.int32).half()
    group_index = torch.randint(0, groups, (columns,), dtype=torch.int64)
    output_bytes = rows * columns * 4
    with _AllocationProbe([weight, scales, zeros, group_index]) as probe:
        awq_affine_codes(weight, scales, zeros, group_index, 15)

    assert probe.peak_bytes <= 1.5 * output_bytes


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA peak test")
def test_quantize_awq_weight_cuda_peak_below_full_code_planes():
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(14)
    weight = torch.randn(4096, 4096, dtype=torch.float16, device=device)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    quantize_awq_weight(weight, bits=4, group_size=128)
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - baseline
    assert peak <= 1.15 * weight.nbytes


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA peak test")
def test_unpack_reorder_pack_cuda_peak_bounded():
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(15)
    rows = columns = 4096
    qweight = torch.randint(-(2**31), 2**31 - 1, (rows, columns // 8), dtype=torch.int32, device=device)
    qzeros = torch.randint(-(2**31), 2**31 - 1, (32, columns // 8), dtype=torch.int32, device=device)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    unpack_reorder_pack(qweight, qzeros, 4)
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - baseline
    packed_bytes = ((rows // 8) * columns + 32 * (columns // 8)) * 4
    assert peak <= 2.5 * packed_bytes


@pytest.mark.parametrize("bits", [2, 3, 5, 6, 7, 8])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_repacked_zero_words_are_contiguous_int32(bits, dtype):
    # A checkpoint view may be transposed or carry unsigned words in int64.
    source = torch.tensor([[0xFFFFFFFF, 3], [4, 5], [7, 9]], dtype=torch.int64).to(dtype).T
    weight = torch.zeros((32, 3), dtype=torch.int32)
    expected = _pack_contiguous_oracle(_unpack_natural_oracle(source, bits, None), bits)
    _, actual = unpack_reorder_pack(weight, source, bits)

    assert actual.is_contiguous()
    assert actual.dtype == torch.int32
    assert torch.equal(actual, expected)
    assert actual.data_ptr() != source.data_ptr()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable",
))])
def test_gemm_pack_bounds_affine_scratch_and_preserves_words(device):
    from gptqmodel.nn_modules.qlinear.gemm_awq import AwqGEMMLinear

    # Two full tiles and a short tail, with different scales at group boundaries.
    n, k, group = 2176, 1024, 128
    linear = torch.nn.Linear(k, n, bias=False, dtype=torch.float16)
    gen = torch.Generator().manual_seed(19)
    with torch.no_grad():
        linear.weight.uniform_(-5, 5, generator=gen)
    scales = torch.rand(n, k // group, generator=gen, dtype=torch.float16) + 0.125
    zeros = torch.randint(0, 16, scales.shape, generator=gen, dtype=torch.int32)
    # Exercise packing without requiring the inference extension on CPU.
    module = torch.nn.Module()
    module.bits = 4
    module.group_size = group
    linear = linear.to(device)
    scales, zeros = scales.to(device), zeros.to(device)
    with _AllocationProbe((linear.weight, scales, zeros)) as probe:
        AwqGEMMLinear.pack(module, linear, scales, zeros)

    quotient = linear.weight.detach().double().reshape(n, -1, group) / scales.double().unsqueeze(-1)
    codes = (quotient.round() + zeros.unsqueeze(-1)).clamp(0, 15).int().reshape(n, k)
    for actual, source in ((module.qweight, codes), (module.qzeros, zeros)):
        lanes = source.T.reshape(source.shape[1], -1, 8)[..., [0, 2, 4, 6, 1, 3, 5, 7]]
        expected = (lanes << (4 * torch.arange(8, device=device))).sum(-1).int()
        assert torch.equal(actual, expected)
    assert torch.equal(module.scales, scales.T)
    assert probe.peak_bytes <= (5 << 20) + module.qweight.nbytes
    assert probe.max_bytes <= 4 << 20, probe.peak_bytes


@pytest.mark.parametrize("field", ["scales", "zeros"])
@pytest.mark.parametrize("bad_shape", [(1, 2), (128, 3)])
@pytest.mark.parametrize("backend", ["gemm", "gemv", "torch"])
def test_pack_rejects_malformed_affine_grid_before_replacing_buffers(field, bad_shape, backend):
    from gptqmodel.nn_modules.qlinear.gemm_awq import AwqGEMMLinear
    from gptqmodel.nn_modules.qlinear.gemv_awq import AwqGEMVLinear
    from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear

    pack = {"gemv": AwqGEMVLinear.pack, "gemm": AwqGEMMLinear.pack, "torch": AwqTorchLinear.pack}[backend]
    linear = torch.nn.Linear(256, 128, bias=False, dtype=torch.float16)
    module = torch.nn.Module()
    module.bits = 4
    module.in_features = linear.in_features
    module.group_size = 128
    grid = {
        "scales": torch.ones(128, 2, dtype=torch.float16),
        "zeros": torch.zeros(128, 2, dtype=torch.int32),
    }
    pack(module, linear, **grid)
    original = dict(module.named_buffers())
    grid[field] = grid[field].new_ones(bad_shape)
    with pytest.raises(ValueError, match=rf"{field}.*shape"):
        pack(module, linear, **grid)
    for name, tensor in original.items():
        assert getattr(module, name) is tensor


@pytest.mark.parametrize("group_size", [64, 128])
@pytest.mark.parametrize("rows", [1, 128])
def test_portable_gemv_bounds_decode_scratch(group_size, rows):
    from gptqmodel.nn_modules.qlinear.gemv_awq import AwqGEMVTorchLinear

    # Two full output tiles and a short final tile.
    n, k = 2176, 1024
    layer = AwqGEMVTorchLinear(
        bits=4, group_size=group_size, sym=False, desc_act=False, in_features=k,
        out_features=n, bias=True, register_buffers=True,
    )
    gen = torch.Generator().manual_seed(19)
    layer.qweight.random_(-(1 << 31), 1 << 31, generator=gen)
    layer.qzeros.random_(-(1 << 31), 1 << 31, generator=gen)
    layer.scales.random_(1, 4, generator=gen)
    layer.bias.random_(0, 8, generator=gen)
    x = torch.randint(-1, 2, (rows, k), generator=gen).half()
    with _AllocationProbe((x, *layer.buffers())) as probe:
        actual = layer(x)

    # Independent word and lane addressing. Integer operands keep all sums exact.
    def unpack(words, column):
        return ((words[:, column // 8] >> (4 * (column % 8))) & 15).double()

    columns = torch.arange(k)
    groups = columns // group_size
    weight = (unpack(layer.qweight, columns) - unpack(layer.qzeros, groups)) * layer.scales[:, groups]
    expected = x.double() @ weight.T + layer.bias.double()
    assert torch.equal(actual, expected.half())
    assert probe.peak_bytes < 11 << 20


@pytest.mark.parametrize("field", ["scales", "qzeros"])
def test_portable_gemv_rejects_short_group_metadata(field):
    from gptqmodel.nn_modules.qlinear.gemv_awq import AwqGEMVTorchLinear

    layer = AwqGEMVTorchLinear(
        bits=4, group_size=64, sym=False, desc_act=False, in_features=1024,
        out_features=128, bias=False, register_buffers=True,
    )
    setattr(layer, field, getattr(layer, field)[:, :1])
    with pytest.raises(RuntimeError):
        layer(torch.ones(1, 1024, dtype=torch.float16))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable",
))])
def test_gemv_pack_bounds_affine_scratch_and_preserves_words(device):
    from gptqmodel.nn_modules.qlinear.gemv_awq import AwqGEMVTorchLinear

    n, k, group = 2176, 1024, 128
    module = AwqGEMVTorchLinear(
        bits=4, group_size=group, sym=False, desc_act=False, in_features=k,
        out_features=n, bias=False, register_buffers=False,
    )
    linear = torch.nn.Linear(k, n, bias=False, dtype=torch.float16, device=device)
    scales = torch.full((n, k // group), 0.125, dtype=torch.float16, device=device)
    zeros = torch.arange(n * 8, device=device, dtype=torch.int32).view(n, 8) % 16
    with torch.no_grad():
        linear.weight.uniform_(-2, 2)
    with _AllocationProbe((linear.weight, scales, zeros)) as probe:
        module.pack(linear, scales, zeros)

    quotient = linear.weight.detach().double().reshape(n, -1, group) / scales.double().unsqueeze(-1)
    codes = (quotient.round() + zeros.unsqueeze(-1)).clamp(0, 15).int().reshape(n, k)
    for actual, source in ((module.qweight, codes), (module.qzeros, zeros)):
        expected = (source.reshape(n, -1, 8) << (4 * torch.arange(8, device=device))).sum(-1).int()
        assert torch.equal(actual, expected)
    assert torch.equal(module.scales, scales)
    assert probe.peak_bytes < 8 << 20, probe.peak_bytes


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable",
))])
@pytest.mark.parametrize("bits", range(2, 9))
def test_torch_awq_pack_bounds_affine_scratch(device, bits):
    from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
    from gptqmodel_torch.awq import pack_awq

    # Two tiles plus a tail. Odd bit widths cross word boundaries.
    n, k, group = 2184, 1024, 128
    linear = torch.nn.Linear(k, n, bias=False, dtype=torch.float16, device=device)
    with torch.no_grad():
        linear.weight.uniform_(-32, 32)
    scales = torch.rand(n, k // group, device=device) + 0.25
    zeros = torch.randint(0, 1 << bits, scales.shape, device=device, dtype=torch.int32)
    module = torch.nn.Module()
    module.bits = bits
    module.group_size = group
    with _AllocationProbe((linear.weight, scales, zeros)) as probe:
        AwqTorchLinear.pack(module, linear, scales, zeros)
    quotient = linear.weight.detach().double().reshape(n, -1, group) / scales.double().unsqueeze(-1)
    codes = (quotient.round() + zeros.unsqueeze(-1)).clamp(0, (1 << bits) - 1).int().reshape(n, k)
    expected = pack_awq(codes.T.contiguous(), zeros.T.contiguous(), bits)
    assert torch.equal(module.qweight, expected[0])
    assert torch.equal(module.qzeros, expected[1])
    assert torch.equal(module.scales, scales.T)
    assert probe.peak_bytes <= (13 << 20) + module.qweight.nbytes, probe.peak_bytes


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable",
))])
def test_allspark_pack_bounds_affine_scratch(device):
    from gptqmodel.nn_modules.qlinear.allspark_awq import AllSparkAwqLinear

    n, k, group = 4224, 1024, 128
    linear = torch.nn.Linear(k, n, bias=False, dtype=torch.float16, device=device)
    with torch.no_grad():
        linear.weight.uniform_(-64, 64)
    scales = torch.rand(n, k // group, device=device) + 0.25
    zeros = torch.randint(0, 256, scales.shape, device=device, dtype=torch.int32)
    module = AllSparkAwqLinear(
        bits=8, group_size=group, sym=False, desc_act=False, in_features=k, out_features=n,
    )
    with _AllocationProbe((linear.weight, scales, zeros)) as probe:
        module.pack(linear, scales, zeros)
    quotient = linear.weight.detach().double().reshape(n, -1, group) / scales.half().double().unsqueeze(-1)
    codes = (quotient.round() + zeros.unsqueeze(-1)).clamp(0, 255).int().reshape(n, k)
    for source, packed in ((codes, module.qweight), (zeros, module.qzeros)):
        words = (source.T.reshape(-1, n // 4, 4).long() << torch.arange(0, 32, 8, device=device)).sum(-1)
        assert torch.equal(words.int(), packed)
    assert torch.equal(module.scales, scales.half().T)
    assert probe.peak_bytes < 16 << 20


@pytest.mark.parametrize("field", ["scales", "zeros"])
def test_allspark_pack_rejects_broadcast_grid(field):
    from gptqmodel.nn_modules.qlinear.allspark_awq import AllSparkAwqLinear

    module = AllSparkAwqLinear(
        bits=8, group_size=128, sym=False, desc_act=False, in_features=256, out_features=128,
    )
    linear = torch.nn.Linear(256, 128, bias=False, dtype=torch.float16)
    grid = {"scales": torch.ones(128, 2), "zeros": torch.zeros(128, 2, dtype=torch.int32)}
    module.pack(linear, **grid)
    original = dict(module.named_buffers())
    grid[field] = grid[field][:1]
    with pytest.raises(ValueError, match=rf"{field}.*shape"):
        module.pack(linear, **grid)
    for name, tensor in original.items():
        assert getattr(module, name) is tensor


@pytest.mark.skipif(sys.byteorder != "little", reason="direct byte packing requires little-endian storage")
@pytest.mark.parametrize("width", [31, 32, 33, 2048])
@pytest.mark.parametrize("dtype", [torch.int32, torch.uint8])
def test_pack_awq_bytes_allocates_only_packed_storage(width, dtype):
    codes = torch.randint(-256, 512, (width, 16), dtype=torch.int32).to(dtype).T
    expected = _pack_contiguous_oracle(codes, 8)
    with _AllocationProbe([codes]) as probe:
        packed = _pack_contiguous(codes, 8)
    assert torch.equal(packed, expected)
    assert probe.peak_bytes == packed.nbytes


@pytest.mark.parametrize("bits", [4, 8])
def test_machete_awq_zero_unpack_uses_one_int32_plane(bits):
    from gptqmodel.utils.marlin import unpack_cols

    words = torch.randint(-(1 << 31), 1 << 31, (64, 128), dtype=torch.int32)
    words[0].fill_(-1)
    original = words.clone()
    lanes = 32 // bits
    expected = torch.stack(
        [(original.long() >> (bits * lane)) & ((1 << bits) - 1) for lane in range(lanes)], dim=-1
    ).flatten(1).int()
    with _AllocationProbe([words]) as probe:
        actual = unpack_cols(words, bits, words.shape[0], words.shape[1] * lanes)
    assert torch.equal(words, original)
    assert torch.equal(actual, expected)
    assert probe.peak_bytes <= actual.nbytes + lanes * actual.element_size()


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("groups,limit,peak", [(7, 2, 2), (9, 8, 5)])
def test_unpack_reorder_pack_tiles_full_groups_before_tail(bits, groups, limit, peak, monkeypatch):
    from gptqmodel.quantization.awq.utils import packing_utils

    columns = 128
    lanes = 32 // bits
    # Nine groups fit in two passes of five and four before the partial tail.
    tile_bytes = limit * columns * 4
    monkeypatch.setattr(packing_utils, "_AWQ_REPACK_TILE_BYTES", tile_bytes)
    qweight = torch.randint(-(2**31), 2**31 - 1, (columns // lanes, groups * lanes + 1), dtype=torch.int32).t()
    codes = _unpack_natural_oracle(qweight, bits, None)
    expected, _ = _pack_exllama_oracle(codes, codes[:1], bits)
    with _AllocationProbe([qweight]) as probe:
        actual, _ = unpack_reorder_pack(qweight, None, bits)

    assert torch.equal(actual, expected)
    assert probe.peak_bytes <= actual.nbytes + peak * columns * 4 + 256


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_pack_awq_columns_bounds_lane_scratch(bits, monkeypatch):
    from gptqmodel_torch import awq

    lanes = 32 // bits
    order = AWQ_ORDER if bits == 4 else None
    values = torch.randint(-512, 512, (lanes * 32 + 1, 11), dtype=torch.int32).t()
    expected = _pack_columns_oracle(values, bits, order=order)
    tile_bytes = 3 * 32 * 4
    monkeypatch.setattr(awq, "_AWQ_COLUMN_TILE_BYTES", tile_bytes)
    with _AllocationProbe([values]) as probe:
        actual = pack_awq_columns(values, bits, order=order)

    assert torch.equal(actual, expected)
    assert probe.peak_bytes <= actual.nbytes + tile_bytes


@pytest.mark.parametrize("bits", [2, 4])
def test_pack_contiguous_aligned_reuses_bounded_column_scratch(bits, monkeypatch):
    from gptqmodel_torch import awq

    tile_bytes = 3 * 16 * 4
    monkeypatch.setattr(awq, "_AWQ_COLUMN_TILE_BYTES", tile_bytes)
    values = torch.randint(-512, 512, (16 * (32 // bits), 11), dtype=torch.int32).t()
    expected = _pack_contiguous_oracle(values, bits)
    assert torch.equal(_pack_contiguous(values[0], bits), expected[0])
    with _AllocationProbe([values]) as probe:
        packed = _pack_contiguous(values, bits)

    assert torch.equal(packed, expected)
    assert probe.peak_bytes <= packed.nbytes + tile_bytes


@pytest.mark.parametrize("bits", [2, 4])
@pytest.mark.parametrize("extra", [1, 3])
def test_pack_contiguous_partial_words_bound_byte_scratch(bits, extra, monkeypatch):
    from gptqmodel_torch import awq

    tile_bytes = 11 * 17
    monkeypatch.setattr(awq, "_AWQ_COLUMN_TILE_BYTES", tile_bytes)
    values = torch.randint(-512, 512, (16 * (32 // bits) + extra, 11), dtype=torch.int32).t()
    expected = _pack_contiguous_oracle(values, bits)
    with _AllocationProbe([values]) as probe:
        packed = _pack_contiguous(values, bits)

    assert torch.equal(packed, expected)
    assert probe.peak_bytes <= packed.nbytes + tile_bytes
