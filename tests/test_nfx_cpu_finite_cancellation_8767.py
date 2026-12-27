# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel_nfx import cpu


pytestmark = pytest.mark.skipif(not cpu.available(), reason="no NFX CPU toolchain")


@pytest.mark.parametrize(("dtype", "tail_power"), [(torch.float32, 95), (torch.float64, 985)])
@pytest.mark.parametrize("force_scalar", [False, True])
@pytest.mark.parametrize("rows", [1, 2])
def test_nfx_cpu_native_dot_recovers_finite_extreme_cancellation(dtype, tail_power, force_scalar, rows):
    weight = torch.zeros(16, 64, dtype=dtype)
    weight[:, 0] = torch.finfo(dtype).max
    weight[:, 1] = -torch.finfo(dtype).max
    weight[:, 2] = 2.0 ** tail_power
    bias = torch.full((16,), 2.0 ** (tail_power - 1), dtype=dtype)
    layer = cpu.NfxCpuLinear.from_weight(weight, bias, force_scalar=force_scalar).eval()
    x = torch.ones(rows, 64, dtype=dtype)
    x[0, :2] = 2.0
    x[1:, :2] = 0.0
    cancelling = (x.double()[:, :2] @ (weight.double()[:, :2] * 0.5).T) * 2
    exact = (cancelling + x.double()[:, 2:3] * 2.0 ** tail_power + bias.double()).to(dtype)
    with torch.inference_mode():
        assert torch.equal(layer.decode(), weight)
        actual = layer(x)
    torch.testing.assert_close(actual, exact, rtol=0, atol=0)
