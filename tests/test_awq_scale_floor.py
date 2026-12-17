# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AWQ scale floors must follow the checkpoint storage dtype.

A fixed absolute floor such as ``1e-5`` lifts a tiny finite group far above its
span, so every code collapses to the zero point.  Each storage dtype can
represent scales down to its smallest positive subnormal; that is the only
floor the grid needs to keep a dead or tiny group storable.
"""

import pytest
import torch

from gptqmodel.looper.awq_processor import AWQProcessor
from gptqmodel.quantization.config import FORMAT, AWQConfig, FallbackStrategy
from gptqmodel_torch.awq_quantize import (
    _awq_affine_qparams,
    _awq_round_affine_codes,
)


pytestmark = [pytest.mark.cpu]

BITS = 4
MAX_CODE = (1 << BITS) - 1
GROUP_SIZE = 32


def _floor(dtype: torch.dtype) -> float:
    zero = torch.zeros((), dtype=dtype)
    one = torch.ones((), dtype=dtype)
    return torch.nextafter(zero, one).item()


def _tiny(dtype: torch.dtype) -> float:
    # FP16 cannot represent 1e-8; use the smallest subnormal for that dtype.
    return 2.0**-24 if dtype == torch.float16 else 1e-8


def _affine_decode(weight, scales, zeros):
    codes = _awq_round_affine_codes(weight, scales, zeros, MAX_CODE)
    return codes, (codes - zeros) * scales


class _Stub:
    """Exercise the processor's staging paths without a full quantizer."""

    pseudo_quantize_tensor = AWQProcessor.pseudo_quantize_tensor
    _pseudo_quantize_tensor_into = AWQProcessor._pseudo_quantize_tensor_into

    def __init__(self, fmt: FORMAT, *, sym: bool, group_size: int = GROUP_SIZE):
        self.qcfg = AWQConfig(
            bits=BITS, group_size=group_size, sym=sym, format=fmt
        )


@pytest.mark.parametrize(
    "dtype,low,high",
    [
        (torch.float32, -1e-8, 1e-8),
        (torch.bfloat16, -1e-8, 1e-8),
        (torch.float16, -(2.0**-24), 2.0**-24),
    ],
    ids=["fp32", "bf16", "fp16"],
)
def test_affine_tiny_range_keeps_a_representable_scale(dtype, low, high):
    weight = torch.tensor([[low, high]], dtype=dtype)
    floor = _floor(dtype)

    scales, zeros, repair = _awq_affine_qparams(weight, BITS)
    codes, decoded = _affine_decode(weight, scales, zeros)

    assert not repair
    assert scales.isfinite().all()
    assert float(scales.item()) >= floor
    assert float(scales.item()) < 1e-6
    # The source span must be fitted, not lifted to a fixed 1e-5 floor.
    span = float(high) - float(low)
    expected_scale = max(span / MAX_CODE, floor)
    assert float(scales.item()) == pytest.approx(expected_scale, rel=0.02, abs=0)
    assert torch.isfinite(decoded).all()
    assert codes[0, 0].item() < codes[0, 1].item()
    assert decoded[0, 0].item() < 0.0 < decoded[0, 1].item()
    torch.testing.assert_close(
        decoded, weight, rtol=0, atol=float(scales.item())
    )


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.bfloat16, torch.float16],
    ids=["fp32", "bf16", "fp16"],
)
def test_affine_all_zero_group_uses_storage_floor(dtype):
    weight = torch.zeros((1, 4), dtype=dtype)
    floor = _floor(dtype)

    scales, zeros, repair = _awq_affine_qparams(weight, BITS)
    codes, decoded = _affine_decode(weight, scales, zeros)

    assert not repair
    assert scales.item() == floor
    assert zeros.item() == 0.0
    assert torch.isfinite(scales).all()
    assert torch.equal(codes, torch.zeros_like(codes))
    assert torch.equal(decoded, torch.zeros_like(decoded))


@pytest.mark.parametrize(
    "dtype,magnitude",
    [
        (torch.float32, 1e-8),
        (torch.bfloat16, 1e-8),
        (torch.float16, 2.0**-24),
    ],
    ids=["fp32", "bf16", "fp16"],
)
@pytest.mark.parametrize("sign", [-1, 1], ids=["negative", "positive"])
def test_affine_one_sided_range_is_preserved(dtype, magnitude, sign):
    values = [-magnitude, 0.0] if sign < 0 else [0.0, magnitude]
    weight = torch.tensor([values], dtype=dtype)
    floor = _floor(dtype)

    scales, zeros, repair = _awq_affine_qparams(weight, BITS)
    codes, decoded = _affine_decode(weight, scales, zeros)
    scale = float(scales.item())

    assert not repair
    assert scale >= floor
    assert scale < 1e-6
    nonzero = 0 if sign < 0 else 1
    assert decoded[0, nonzero].item() * sign > 0.0
    assert decoded[0, 1 - nonzero].item() == 0.0
    expected_zero = min(MAX_CODE, round(-min(values) / scale))
    expected_codes = torch.tensor(
        [[
            min(MAX_CODE, max(0, round(value / scale) + expected_zero))
            for value in values
        ]],
        dtype=dtype,
    )
    assert zeros.item() == expected_zero
    assert torch.equal(codes, expected_codes)
    torch.testing.assert_close(decoded, weight, rtol=0, atol=scale)


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.bfloat16, torch.float16],
    ids=["fp32", "bf16", "fp16"],
)
def test_affine_near_subnormal_weights_round_trip(dtype):
    smallest = _floor(dtype)
    weight = torch.tensor([[smallest, 2.0 * smallest]], dtype=dtype)

    scales, zeros, repair = _awq_affine_qparams(weight, BITS)
    codes, decoded = _affine_decode(weight, scales, zeros)

    assert not repair
    assert scales.item() == smallest
    assert zeros.item() == 0.0
    assert torch.equal(codes, torch.tensor([[1.0, 2.0]], dtype=dtype))
    assert torch.equal(decoded, weight)


@pytest.mark.parametrize(
    "dtype,low,high",
    [
        (torch.float32, -1e-8, 1e-8),
        (torch.bfloat16, -1e-8, 1e-8),
        (torch.float16, -(2.0**-24), 2.0**-24),
    ],
    ids=["fp32", "bf16", "fp16"],
)
def test_standalone_awq_quantize_keeps_a_tiny_group(dtype, low, high):
    from gptqmodel_torch.awq import dequantize_gemm
    from gptqmodel_torch.awq_quantize import quantize_awq_weight

    row = torch.zeros(32, dtype=dtype)
    row[0], row[1] = low, high
    weight = row.repeat(8, 1)
    floor = _floor(dtype)

    packed = quantize_awq_weight(weight, bits=BITS, group_size=-1)
    scale = packed["scales"][0, 0].item()
    decoded = dequantize_gemm(**packed, bits=BITS, group_size=-1).T

    assert floor <= scale < 1e-6
    assert decoded[0, 0].item() < 0.0 < decoded[0, 1].item()
    assert decoded.abs().max().item() > 0.5 * max(abs(low), abs(high))
    torch.testing.assert_close(decoded, weight, rtol=0, atol=scale)


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"]
)
def test_affine_storage_dtype_sets_the_floor(dtype):
    weight = torch.tensor([[-1e-8, 1e-8]], dtype=dtype)
    fp16_floor = _floor(torch.float16)

    scales, zeros, repair = _awq_affine_qparams(
        weight, BITS, storage_dtype=torch.float16
    )

    assert not repair
    assert scales.item() == fp16_floor
    assert zeros.item() == 0.0
    assert torch.isfinite(scales).all()


@pytest.mark.parametrize(
    "scaled_zero_offset", [False, True], ids=["gemm", "gemv_fast"]
)
@pytest.mark.parametrize(
    "storage_dtype", [torch.bfloat16, torch.float16], ids=["bf16-scale", "fp16-scale"]
)
def test_affine_repair_branch_keeps_scales_positive_and_finite(
    storage_dtype, scaled_zero_offset
):
    largest = torch.finfo(torch.bfloat16).max
    weight = torch.tensor(
        [
            [-largest, largest],
            [-1e-8, 1e-8],
            [0.0, 0.0],
        ],
        dtype=torch.bfloat16,
    )
    floor = _floor(storage_dtype)

    scales, zeros, repair = _awq_affine_qparams(
        weight,
        BITS,
        scaled_zero_offset=scaled_zero_offset,
        storage_dtype=storage_dtype,
    )

    assert repair
    assert torch.isfinite(scales).all()
    assert (scales > 0).all()
    assert (scales >= floor).all()
    assert torch.isfinite(zeros).all()
    assert ((zeros >= 0) & (zeros <= MAX_CODE)).all()


@pytest.mark.parametrize("sym", [False, True], ids=["affine", "symmetric"])
@pytest.mark.parametrize(
    "fmt",
    [FORMAT.BITBLAS, FORMAT.GEMM, FORMAT.GEMV, FORMAT.GEMV_FAST],
    ids=["source-scale", "gemm-scale", "gemv-scale", "gemv-fast-scale"],
)
@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.bfloat16, torch.float16],
    ids=["fp32", "bf16", "fp16"],
)
def test_processor_tiny_groups_follow_storage_dtype(dtype, fmt, sym):
    if fmt is FORMAT.BITBLAS:
        storage_dtype = dtype
    elif fmt is FORMAT.GEMM and dtype is torch.bfloat16:
        storage_dtype = torch.bfloat16
    else:
        storage_dtype = torch.float16
    floor = _floor(storage_dtype)
    tiny = max(_tiny(dtype), 4.0 * floor)
    weight = torch.zeros((4, GROUP_SIZE), dtype=dtype)
    weight[0, 0], weight[0, 1] = -tiny, tiny
    weight[1, 0], weight[1, 1] = 0.0, tiny
    weight[3, 0], weight[3, 1] = tiny, 2.0 * tiny

    stub = _Stub(fmt, sym=sym)
    staged, scales, zeros = stub.pseudo_quantize_tensor(
        weight.clone(), sym=sym, group_size=GROUP_SIZE
    )
    in_place = torch.empty_like(weight)
    stub._pseudo_quantize_tensor_into(
        weight.clone(), in_place, sym=sym, group_size=GROUP_SIZE
    )

    assert torch.isfinite(scales).all()
    assert torch.isfinite(zeros).all()
    assert (scales > 0).all()
    assert (scales >= floor).all()
    assert scales[2].item() == pytest.approx(floor, rel=0, abs=0)
    assert torch.isfinite(staged).all()
    assert torch.equal(staged, in_place)
    assert staged[0].abs().max().item() > 0.0
    assert staged[1].abs().max().item() > 0.0
    assert torch.equal(staged[2], torch.zeros_like(staged[2]))


@pytest.mark.parametrize("sym", [False, True], ids=["affine", "symmetric"])
@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.bfloat16, torch.float16],
    ids=["fp32", "bf16", "fp16"],
)
def test_processor_near_subnormal_groups(dtype, sym):
    smallest = _floor(dtype)
    weight = torch.zeros((2, GROUP_SIZE), dtype=dtype)
    weight[0, 0], weight[0, 1] = smallest, 2.0 * smallest
    weight[1, 0], weight[1, 1] = -smallest, smallest

    stub = _Stub(FORMAT.BITBLAS, sym=sym)
    staged, scales, zeros = stub.pseudo_quantize_tensor(
        weight.clone(), sym=sym, group_size=GROUP_SIZE
    )
    in_place = torch.empty_like(weight)
    stub._pseudo_quantize_tensor_into(
        weight.clone(), in_place, sym=sym, group_size=GROUP_SIZE
    )

    assert torch.isfinite(scales).all()
    assert (scales == smallest).all()
    assert torch.isfinite(zeros).all()
    assert torch.equal(staged, weight)
    assert torch.equal(staged, in_place)


def test_processor_symmetric_skip_bounds_still_applies_floor():
    stub = _Stub(FORMAT.BITBLAS, sym=True)
    weight = torch.zeros((4, GROUP_SIZE), dtype=torch.float32)
    out = torch.empty_like(weight)

    stub._pseudo_quantize_tensor_into(
        weight.clone(),
        out,
        sym=True,
        group_size=GROUP_SIZE,
        skip_symmetric_bounds=True,
    )

    assert torch.equal(out, torch.zeros_like(out))
    assert torch.isfinite(out).all()


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.bfloat16, torch.float16],
    ids=["fp32", "bf16", "fp16"],
)
def test_processor_symmetric_strategy_uses_storage_floor(dtype):
    tiny = _tiny(dtype)
    weight = torch.tensor(
        [[-tiny, tiny] + [0.0] * (GROUP_SIZE - 2)], dtype=dtype
    )
    stub = _Stub(FORMAT.BITBLAS, sym=True)

    staged, scales, zeros = stub.pseudo_quantize_tensor(
        weight.clone(),
        sym=True,
        group_size=GROUP_SIZE,
        strategy=FallbackStrategy.MIDPOINT,
    )

    assert torch.isfinite(scales).all()
    assert float(scales.item()) >= _floor(dtype)
    assert float(scales.item()) < 1e-7
    assert staged.abs().max().item() > 0.0
    assert zeros.item() == 2 ** (BITS - 1)


def test_scale_storage_floor_matches_the_dtype_subnormal():
    from gptqmodel.quantization.quantizer import SCALE_STORAGE_FLOOR
    from gptqmodel_torch.scale_storage import scale_storage_floor

    assert SCALE_STORAGE_FLOOR == 2.0**-24
    for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        assert scale_storage_floor(dtype) == _floor(dtype)
    with pytest.raises(TypeError, match="floating dtype"):
        scale_storage_floor(torch.int32)
