# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from transformers.activations import ACT2FN as reference

from gptqmodel_torch.activations import ACT2FN


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_activation_forward_gradient_and_state(device, dtype):
    assert set(ACT2FN) == set(reference)
    for name in reference:
        actual, expected = ACT2FN[name].to(device, dtype), reference[name].to(device, dtype)
        torch.testing.assert_close(actual.state_dict(), expected.state_dict(), rtol=0, atol=0)
        x = torch.linspace(-12, 12, 65, device=device, dtype=dtype).reshape(1, 5, 13).requires_grad_()
        y = x.detach().clone().requires_grad_()
        out, ref = actual(x), expected(y)
        torch.testing.assert_close(out, ref, atol=0, rtol=0, msg=name)
        out.sum().backward()
        ref.sum().backward()
        torch.testing.assert_close(x.grad, y.grad, atol=0, rtol=0, msg=name)
        for param, target in zip(actual.parameters(), expected.parameters()):
            torch.testing.assert_close(param.grad, target.grad, atol=0, rtol=0, msg=name)


def test_activations_load_without_model_frameworks():
    program = """
import sys
class Guard:
    def find_spec(self, name, *args):
        if name.split('.')[0] in ('gptqmodel', 'transformers'):
            raise AssertionError(name)
sys.meta_path.insert(0, Guard())
from gptqmodel_torch.activations import ACT2FN
for name in ACT2FN:
    assert ACT2FN[name] is not ACT2FN[name]
"""
    subprocess.run([sys.executable, "-c", program], check=True, cwd=Path(__file__).resolve().parents[1])


def test_awq_folding_recognizes_native_and_external_gelu_variants():
    from gptqmodel.quantization.awq.quantize.scale import _is_fold_activation

    for name in ACT2FN:
        assert _is_fold_activation(ACT2FN[name]) == _is_fold_activation(reference[name]), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_xielu_optional_operator_receives_checkpoint_parameters():
    from gptqmodel_torch.activations import XIELUActivation

    act = XIELUActivation(beta=0.25, eps=-0.125, with_vector_loads=True).cuda()
    seen = []

    class Operator:
        def forward(self, x, positive, negative, beta, eps, vector):
            seen.append(x.shape)
            assert x.dtype == positive.dtype == negative.dtype
            assert (beta, eps, vector) == (0.25, -0.125, True)
            return x

    act._xielu_cuda_obj = Operator()
    for shape in ((8,), (2, 8), (4, 3, 2, 8)):
        x = torch.randn(shape, device="cuda")
        torch.testing.assert_close(act(x), x, rtol=0, atol=0)
    assert seen == [(1, 1, 8), (1, 2, 8), (24, 1, 8)]
