# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import math
from dataclasses import replace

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
