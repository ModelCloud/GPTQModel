# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from transformers.activations import ACT2FN as reference

from gptqmodel_torch.activations import ACT2FN, XIELUActivation


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_activation_forward_gradient_and_state(device, dtype):
    assert set(ACT2FN) == set(reference)
    for name in reference:
        if name == "gelu_accurate":
            # Intentional deviation: Transformers 5.26's AccurateGELUActivation
            # is the tanh approximation, while this entry promises exact erf
            # GELU. Covered by test_gelu_accurate_uses_exact_erf_gelu.
            continue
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


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_gelu_accurate_uses_exact_erf_gelu(dtype):
    x = torch.linspace(-12, 12, 20001, dtype=dtype)
    actual = ACT2FN["gelu_accurate"](x)
    expected = torch.nn.functional.gelu(x)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    oracle = torch.nn.functional.gelu(x.double()).to(dtype)
    max_abs = (actual.float() - oracle.float()).abs().max().item()
    # The float32 op differs from the correctly rounded float64 result by at
    # most one ULP of the largest output in this range; half dtypes stay within
    # two ULP because the kernel widens internally.
    limits = {torch.float32: 2e-6, torch.float16: 4e-5, torch.bfloat16: 2e-5}
    assert max_abs <= limits[dtype]

    if dtype == torch.float32:
        # The two public entries must not collapse onto the same formula.
        tanh_gelu = ACT2FN["gelu_pytorch_tanh"](x)
        assert not torch.allclose(tanh_gelu, actual, rtol=0, atol=1e-6)

        worst = torch.tensor([2.694], dtype=torch.float32)
        tanh_error = (
            torch.nn.functional.gelu(worst, approximate="tanh") - torch.nn.functional.gelu(worst)
        ).abs().item()
        assert tanh_error > 4e-4


def _activation_oracles():
    sqrt2 = math.sqrt(2.0)
    sqrt_2_over_pi = math.sqrt(2.0 / math.pi)

    def erf_gelu(x):
        return 0.5 * x * (1.0 + torch.erf(x / sqrt2))

    def tanh_gelu(x):
        return 0.5 * x * (1.0 + torch.tanh(sqrt_2_over_pi * (x + 0.044715 * x.pow(3))))

    def fast_gelu(x):
        return 0.5 * x * (1.0 + torch.tanh(x * 0.7978845608 * (1.0 + 0.044715 * x * x)))

    def quick_gelu(x):
        return x * torch.sigmoid(1.702 * x)

    def laplace(x):
        return 0.5 * (1.0 + torch.erf((x - 0.707107) / (0.282095 * sqrt2)))

    def mish(x):
        return x * torch.tanh(torch.nn.functional.softplus(x))

    def hardswish(x):
        return x * torch.clamp(x + 3.0, 0.0, 6.0) / 6.0

    def sqrtsoftplus(x):
        return torch.nn.functional.softplus(x).sqrt()

    def xielu(x):
        alpha_p, alpha_n, beta, eps = 0.8, 0.8, 0.5, -1e-6
        positive = alpha_p * x * x + beta * x
        negative = (torch.expm1(torch.minimum(x, torch.tensor(eps, dtype=x.dtype))) - x) * (
            beta + (alpha_n - beta)
        ) + beta * x
        return torch.where(x > 0, positive, negative)

    return {
        "gelu": erf_gelu,
        "gelu_10": lambda x: erf_gelu(x).clamp(-10.0, 10.0),
        "gelu_fast": fast_gelu,
        "gelu_new": tanh_gelu,
        "gelu_python": erf_gelu,
        "gelu_pytorch_tanh": tanh_gelu,
        "gelu_python_tanh": tanh_gelu,
        "gelu_accurate": erf_gelu,
        "hardswish": hardswish,
        "laplace": laplace,
        "leaky_relu": torch.nn.functional.leaky_relu,
        "linear": lambda x: x,
        "mish": mish,
        "quick_gelu": quick_gelu,
        "relu": torch.relu,
        "relu2": lambda x: torch.relu(x).square(),
        "relu6": torch.nn.functional.relu6,
        "sigmoid": torch.sigmoid,
        "silu": torch.nn.functional.silu,
        "sqrtsoftplus": sqrtsoftplus,
        "swish": torch.nn.functional.silu,
        "tanh": torch.tanh,
        "prelu": lambda x: torch.where(x > 0, x, 0.25 * x),
        "xielu": xielu,
    }


def test_activation_registry_matches_independent_oracles():
    oracles = _activation_oracles()
    assert set(oracles) == set(ACT2FN)

    x = torch.cat(
        (
            torch.linspace(-20.0, 20.0, 400001, dtype=torch.float64),
            torch.tensor([-1e4, -100.0, -1e-8, 0.0, 1e-8, 100.0, 1e4], dtype=torch.float64),
        )
    ).sort().values

    for name, oracle in oracles.items():
        module = XIELUActivation(dtype=torch.float64) if name == "xielu" else ACT2FN[name].double()
        with torch.no_grad():
            actual = module(x)
        expected = oracle(x)
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12, msg=name)

    # Pin the relationships the names promise.
    exact = ACT2FN["gelu_accurate"](x)
    torch.testing.assert_close(exact, torch.nn.functional.gelu(x), rtol=0, atol=0)
    assert not torch.allclose(ACT2FN["gelu_pytorch_tanh"](x), exact, rtol=0, atol=1e-6)
    torch.testing.assert_close(ACT2FN["silu"](x), ACT2FN["swish"](x), rtol=0, atol=0)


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


def test_awq_folding_recognizes_native_gelu_variants():
    from gptqmodel.quantization.awq.quantize.scale import _is_fold_activation

    assert _is_fold_activation(ACT2FN["gelu"])
    assert not _is_fold_activation(reference["gelu"])
    assert not _is_fold_activation(ACT2FN["silu"])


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
