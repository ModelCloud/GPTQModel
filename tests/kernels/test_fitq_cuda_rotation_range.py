# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import math
from dataclasses import replace

import pytest
import torch

from gptqmodel.nn_modules.qlinear.fitq import FITQCudaLinear
from gptqmodel.quantization import fitq_codec as codec
from tests.kernels.test_fitq_kernels import _ops, _result


def test_fitq_cuda_fp16_prefill_keeps_wide_rotated_activations():
    _ops()
    k = n = 128
    result = replace(_result("t3", n, k), s_row=torch.full((n,), 2.0**-14, dtype=torch.float16))
    module = FITQCudaLinear(bits=3, in_features=k, out_features=n, bias=False)
    module.pack(torch.nn.Linear(k, n, bias=False), fitq_result=result)
    module.cuda().eval()
    signs = module.signs("in")
    x = signs.float().unsqueeze(0).expand(65, -1).clone().half() * 32768.0
    x[1::2].mul_(2.0**-10)
    dense = codec.dequantize_rotated_rows(
        result.streams, codec.get_code(result.code), result.unit, result.s_row, n, k, 0, n
    ).to(device=x.device, dtype=torch.float64)
    # Each row is aligned with the rotation signs, so only the DC basis
    # coordinate survives the input Hadamard. Decode and inverse-rotate in FP64.
    hadamard = torch.tensor(
        [[(-1) ** ((i & j).bit_count()) for j in range(n)] for i in range(n)],
        dtype=torch.float64,
        device=x.device,
    ) / math.sqrt(n)
    coefficients = x[:, 0].double() * signs[0].double() * math.sqrt(k)
    assert coefficients[0].item() > torch.finfo(torch.float16).max
    assert coefficients[1].item() < torch.finfo(torch.float16).max
    expected = ((coefficients[:, None] * dense[:, 0]) @ hadamard) * module.signs("out")
    expected = expected.half()
    assert expected.isfinite().all()

    with torch.inference_mode():
        for rows in (8, 9, 64, 65):
            actual = module(x[:rows])
            assert actual.dtype == x.dtype
            torch.testing.assert_close(actual, expected[:rows], rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("input_steps", (1, 8), ids=("rounds-to-zero", "rounds-to-subnormal"))
@pytest.mark.parametrize(
    ("dtype", "unit", "x_underflow", "rtol"),
    (
        (torch.float16, 2.0**-8, 2.0**-24, 2e-3),
        (torch.bfloat16, 1e30, 2.0**-133, 1e-2),
    ),
)
def test_fitq_cuda_repairs_underflowed_rotated_activations(dtype, unit, x_underflow, rtol, input_steps):
    _ops()
    k = n = 128
    result = replace(
        _result("t3", n, k),
        unit=unit,
        s_row=torch.full((n,), 65504.0, dtype=torch.float16),
        sign_in=codec.pack_signs(torch.ones(k)),
        rot_in=k,
    )
    module = FITQCudaLinear(bits=3, in_features=k, out_features=n, bias=False)
    module.pack(torch.nn.Linear(k, n, bias=False), fitq_result=result)
    module.cuda().eval()

    x = torch.zeros((65, k), dtype=dtype, device="cuda")
    x[::2, 0] = input_steps * x_underflow
    x[1::2, 0] = 0.25
    signs = torch.ones(k, device=x.device)
    rotated = codec.rotate(x[:1].float(), signs, k)
    assert bool((rotated != 0).any())
    narrowed = rotated.to(dtype).float()
    assert bool((narrowed != 0).any()) == (input_steps > 1)
    assert bool((narrowed.abs() < torch.finfo(dtype).tiny).all())
    assert ((narrowed - rotated).double().norm() / rotated.double().norm()).item() > 0.4
    rotated_control = codec.rotate(x[1:2].float(), signs, k)
    assert bool((rotated_control.to(dtype) != 0).any())

    dense = codec.dequantize_rotated_rows(
        result.streams, codec.get_code(result.code), result.unit, result.s_row, n, k, 0, n
    ).to(device=x.device, dtype=torch.float64)
    xr = codec.rotate(x.double(), signs.double(), k)
    expected = codec.unrotate(xr @ dense.t(), module.signs("out").double(), module.rot_out).to(dtype)
    assert expected.isfinite().all()
    assert expected[::2].abs().max().item() > 0

    with torch.inference_mode():
        for rows in (8, 9, 64, 65):
            actual = module(x[:rows])
            assert actual.dtype == dtype
            expected_rows = expected[:rows]
            assert actual.isfinite().all()
            # Underflowed rows are repaired from the FP32 rotation.
            torch.testing.assert_close(actual[::2], expected_rows[::2], rtol=rtol, atol=1e-5)
            for actual_rows, reference_rows in (
                (actual[::2], expected_rows[::2]),
                (actual[1::2], expected_rows[1::2]),
            ):
                rel = (actual_rows.double() - reference_rows.double()).norm() / reference_rows.double().norm()
                assert rel.item() < rtol, (rows, rel.item())
    assert module._native_state is not None and "ops" in module._native_state


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
def test_fitq_cuda_prefill_adds_bias_before_output_rounding(dtype):
    _ops()
    k = n = 16
    result = replace(
        _result("t4", n, k), unit=2.0**-8, s_row=torch.ones(n, dtype=torch.float16), rot_in=1, rot_out=1
    )
    weight = codec.dequantize_rotated_rows(result.streams, result.code, result.unit, result.s_row, n, k, 0, n)
    assert torch.equal(weight.to(dtype).float(), weight)
    activation = 1.0 + torch.finfo(dtype).eps
    product = activation * weight[:, 0].double()
    assert not torch.equal(product.to(dtype).double(), product)
    source = torch.nn.Linear(k, n, bias=True)
    with torch.no_grad():
        source.bias.copy_(-product)
    module = FITQCudaLinear(bits=4, in_features=k, out_features=n, bias=True)
    module.pack(source, fitq_result=result)
    module.cuda().eval()

    x = torch.zeros((65, k), dtype=dtype, device="cuda")
    x[:, 0] = activation
    with torch.inference_mode():
        for rows in (8, 64, 65):
            actual = module(x[:rows])
            assert actual.dtype == dtype
            torch.testing.assert_close(actual, torch.zeros_like(actual), rtol=0, atol=0)
    assert module._native_state is not None and "ops" in module._native_state


def test_fitq_cuda_recovers_subnormal_terms_in_a_mixed_activation_row():
    _ops()
    n, k = 16, 80
    result = replace(
        _result("t4", n, k),
        unit=1.0,
        s_row=torch.full((n,), 128.0, dtype=torch.float16),
        sign_in=codec.pack_signs(torch.ones(k)),
        rot_in=16,
        rot_out=1,
    )
    weight = codec.dequantize_rotated_rows(result.streams, result.code, result.unit, result.s_row, n, k, 0, n)
    assert torch.equal(weight.half().float(), weight)
    source = torch.nn.Linear(k, n, bias=True)
    with torch.no_grad():
        source.bias.copy_(-0.25 * weight[:, 0])
    module = FITQCudaLinear(bits=4, in_features=k, out_features=n, bias=True)
    module.pack(source, fitq_result=result)
    module.cuda().eval()

    x = torch.zeros((65, k), dtype=torch.float16)
    x[:, :16] = 2.0**-4
    x[::2, 64] = 3.0 * 2.0**-24
    xr = codec.rotate(x.double(), torch.ones(k, dtype=torch.float64), 16)
    # The normal DC term cancels with bias. The small coefficients live in the
    # last half-warp of the packed correction mask.
    expected = ((xr @ weight.double().t()).float() + source.bias.detach()).half().cuda()
    assert expected[::2].abs().max().item() > 0
    assert torch.count_nonzero(expected[1::2]) == 0
    with torch.inference_mode():
        for rows in (9, 65):
            actual = module(x[:rows].cuda())
            torch.testing.assert_close(actual, expected[:rows], rtol=0, atol=0)
    assert module._native_state is not None and "ops" in module._native_state


@pytest.mark.parametrize(
    ("dtype", "unit", "activation"),
    (
        (torch.float16, 2.0**-32, 2.0**15),
        (torch.float16, 2.0**13, 2.0**-7),
        (torch.bfloat16, None, 2.0**-126),
        (torch.bfloat16, 2.0**-126, 2.0**125),
    ),
    ids=("fp16-weight-underflow", "fp16-weight-overflow", "bf16-weight-overflow", "bf16-reduction-overflow"),
)
def test_fitq_cuda_prefill_preserves_decoded_weight_range(dtype, unit, activation):
    _ops()
    n = k = 16
    result = replace(
        _result("t4", n, k), unit=unit, s_row=torch.ones(n, dtype=torch.float16), rot_in=1, rot_out=1
    )
    if unit is None:
        # Zero streams decode to -centre everywhere. Choose a magnitude in
        # the finite FP32 interval that rounds to infinity in BF16.
        unit = float.fromhex("0x1.ff8p127") / codec.get_code("t4").centre
        result = replace(result, unit=unit, streams=torch.zeros_like(result.streams))
    unscaled = codec.dequantize_rotated_rows(result.streams, result.code, 1.0, result.s_row, n, k, 0, n)
    dense = unscaled.double() * unit
    assert dense.float().isfinite().all()
    if dtype == torch.bfloat16 and activation < 1.0:
        assert dense.to(dtype).isinf().all()
    weight = dense[:, 0]
    expected = (weight * activation).to(dtype).cuda()
    assert expected.isfinite().all()
    assert torch.count_nonzero(expected)
    narrow_weight_changes = not torch.equal(weight.to(dtype).double(), weight)
    unscaled_product = unscaled[:, 0].double() * activation
    assert narrow_weight_changes or unscaled_product.abs().max() > torch.finfo(torch.float32).max

    module = FITQCudaLinear(bits=4, in_features=k, out_features=n, bias=False)
    module.pack(torch.nn.Linear(k, n, bias=False), fitq_result=result)
    module.cuda().eval()
    x = torch.zeros((65, k), dtype=dtype, device="cuda")
    x[::2, 0] = activation
    with torch.inference_mode():
        for rows in (8, 64, 65):
            actual = module(x[:rows])
            torch.testing.assert_close(actual[::2], expected.expand((rows + 1) // 2, -1), rtol=0, atol=0)
            torch.testing.assert_close(actual[1::2], torch.zeros_like(actual[1::2]), rtol=0, atol=0)
    assert module._native_state is not None and "ops" in module._native_state


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
@pytest.mark.parametrize("rows", (8, 9, 65))
def test_fitq_cuda_extreme_finite_activation_stays_finite(dtype, rows):
    _ops()
    n = k = 64
    result = replace(
        _result("t3", n, k),
        # The rotated pre-output peak exceeds the unnormalized butterfly range
        # even though the final inverse-rotated activation stays finite.
        s_row=torch.full((n,), 0.05, dtype=torch.float16),
    )
    module = FITQCudaLinear(bits=3, in_features=k, out_features=n, bias=False)
    module.pack(torch.nn.Linear(k, n, bias=False), fitq_result=result)
    module.cuda().eval()

    signs = module.signs("in").float()
    x = (signs.unsqueeze(0).expand(rows, -1).clone() * 2.0**123).to(dtype=dtype).cuda()
    weight = module.dequantize_weight().to(dtype=torch.float64)
    expected = x.double() @ weight.t()
    assert torch.isfinite(expected).all()

    with torch.inference_mode():
        actual = module(x)
    assert actual.dtype == dtype
    assert torch.isfinite(actual).all()
    rel = ((actual.double() - expected).norm() / expected.norm()).item()
    assert rel < (1e-4 if dtype == torch.float32 else 2e-2), rel
    assert module._native_state is not None and "ops" in module._native_state


@pytest.mark.parametrize("unit", (2.0**-145, 2.0**-12), ids=("subnormal-unit", "ordinary-unit"))
@pytest.mark.parametrize("rows", (1, 9, 65))
def test_fitq_cuda_output_rotation_preserves_small_checkpoint_unit(unit, rows):
    _ops()
    n, k = 64, 16
    result = _result("t4", n, k)
    result = replace(
        result,
        unit=unit,
        streams=torch.zeros_like(result.streams),
        s_row=torch.ones(n, dtype=torch.float16),
        rot_in=1,
        rot_out=n,
    )
    module = FITQCudaLinear(bits=4, in_features=k, out_features=n, bias=False)
    module.pack(torch.nn.Linear(k, n, bias=False), fitq_result=result)
    module.cuda().eval()

    x = torch.zeros((rows, k), dtype=torch.bfloat16, device="cuda")
    x[:, 0] = 2.0**20
    # Zero rings decode to code zero in every lane. A constant rotated output
    # becomes a single DC coefficient, with the stored sign applied afterward.
    expected = torch.zeros((rows, n), dtype=x.dtype, device=x.device)
    magnitude = -codec.get_code("t4").centre * unit * 2.0**20 * math.sqrt(n)
    expected[:, 0] = magnitude * module.signs("out")[0].item()
    assert expected[0, 0].abs() >= torch.finfo(x.dtype).tiny
    torch.testing.assert_close(module(x), expected, rtol=0, atol=0)
    assert module._native_state is not None and "ops" in module._native_state


@pytest.mark.parametrize("chunk", (64, 512, 1024, 4096))
def test_fitq_cuda_rotation_range_across_warps(chunk):
    ops = _ops()
    norm = math.sqrt(chunk)
    signs = torch.zeros((chunk // 32,), dtype=torch.int32, device="cuda")
    x = torch.full((1, chunk), 2.0**126 / norm, device="cuda")
    xr, sums = ops.rotate_in(x, signs, chunk, True)
    expected_xr = torch.zeros_like(x)
    expected_xr[:, 0] = x[0, 0].double() * norm
    torch.testing.assert_close(xr, expected_xr, rtol=1e-6, atol=0)
    torch.testing.assert_close(sums, expected_xr[:, :1], rtol=1e-6, atol=0)
    scales = torch.ones(chunk, dtype=torch.float16, device="cuda")
    bias = torch.zeros(chunk, device="cuda")
    nonraw = ops.finish(x.unsqueeze(0), sums, scales, signs, bias, chunk, True, False, 0.0, 1.0, torch.float32)
    torch.testing.assert_close(nonraw, expected_xr, rtol=1e-6, atol=0)

    partial = torch.zeros((1, 2, chunk), device="cuda")
    partial[0, 0, 0] = 2.0**127
    partial[0, 1, 0] = 2.0**-145
    unit = 4.0
    expected = (partial[0, :, :1].double().expand(2, chunk) * (unit / norm)).float()
    assert expected.isfinite().all() and expected.count_nonzero() == 2 * chunk
    actual = ops.finish(partial, torch.zeros((2, 1), device="cuda"), scales, signs, bias,
                        chunk, True, True, 0.0, unit, torch.float32)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=0)
