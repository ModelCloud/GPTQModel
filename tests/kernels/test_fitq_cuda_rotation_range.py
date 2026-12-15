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


@pytest.mark.parametrize(
    ("dtype", "unit", "x_underflow", "rtol"),
    (
        (torch.float16, 2.0**-8, 2.0**-24, 2e-3),
        (torch.bfloat16, 1e30, 2.0**-133, 1e-2),
    ),
)
def test_fitq_cuda_repairs_underflowed_rotated_activations(dtype, unit, x_underflow, rtol):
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
    x[::2, 0] = x_underflow
    x[1::2, 0] = 0.25
    signs = torch.ones(k, device=x.device)
    rotated = codec.rotate(x[:1].float(), signs, k)
    assert bool((rotated != 0).any())
    assert not bool((rotated.to(dtype) != 0).any())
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
            # Control rows keep using the narrow tensor-core path.
            rel = (actual.double() - expected_rows.double()).norm() / expected_rows.double().norm()
            assert rel.item() < rtol, (rows, rel.item())
