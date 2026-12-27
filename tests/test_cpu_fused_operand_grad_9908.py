# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""CPU fused qlinear kernels must not drop operand gradients in eval mode (#9908).

The fused CPU kernels run under ``@torch.no_grad``. A forward must therefore
take the differentiable dense path whenever a floating operand consumed by the
fused kernel requires grad: ``x``, ``scales``, or ``bias`` for kernels that fold
the bias into the fused op. The gate also has to cover a module already latched
to the inference layout by an earlier ``no_grad``/``inference_mode`` forward.
"""

import pytest
import torch

from gptqmodel.nn_modules.qlinear.torch_aten_kernel import (
    TorchAtenLinear,
    _has_local_int4pack_cpu_ops,
)
from gptqmodel.nn_modules.qlinear.torch_aten_kernel_awq import TorchAtenAwqLinear
from gptqmodel.nn_modules.qlinear.torch_cpu_avx512 import TorchCpuAvx512Linear
from gptqmodel.nn_modules.qlinear.torch_cpu_avx512_awq import TorchCpuAvx512AwqLinear
from gptqmodel.nn_modules.qlinear.torch_fused import TorchFusedLinear
from gptqmodel.nn_modules.qlinear.torch_fused_awq import TorchFusedAwqLinear
from gptqmodel.utils.cpu_features import avx512_bf16_error, has_avx512_bf16
from gptqmodel.utils.torch import TORCH_HAS_FUSED_OPS
from tests.test_cpu_trainable_kernels_grad_after_inference_5314 import (
    BUILDERS,
    IN_FEATURES,
    _awq_layer,
    _gptq_layer,
    _skip_unless,
    _skip_unless_valid,
)


pytestmark = [pytest.mark.cpu]


def _fused_gptq_bias():
    _skip_unless(TORCH_HAS_FUSED_OPS, "Torch fused ops are unavailable")
    _skip_unless_valid(TorchFusedLinear)
    return _gptq_layer(TorchFusedLinear, bias=True)


def _aten_gptq_bias():
    _skip_unless(_has_local_int4pack_cpu_ops(), "ATen CPU int4pack ops are unavailable")
    _skip_unless_valid(TorchAtenLinear)
    return _gptq_layer(TorchAtenLinear, bias=True)


def _avx512_gptq_bias():
    _skip_unless(has_avx512_bf16(), avx512_bf16_error())
    _skip_unless_valid(TorchCpuAvx512Linear)
    return _gptq_layer(TorchCpuAvx512Linear, bias=True)


def _fused_awq_bias():
    _skip_unless(TORCH_HAS_FUSED_OPS, "Torch fused ops are unavailable")
    _skip_unless_valid(TorchFusedAwqLinear)
    return _awq_layer(TorchFusedAwqLinear, bias=True)


def _aten_awq_bias():
    _skip_unless(_has_local_int4pack_cpu_ops(), "ATen CPU int4pack ops are unavailable")
    _skip_unless_valid(TorchAtenAwqLinear)
    return _awq_layer(TorchAtenAwqLinear, bias=True)


def _avx512_awq_bias():
    _skip_unless(has_avx512_bf16(), avx512_bf16_error())
    _skip_unless_valid(TorchCpuAvx512AwqLinear)
    return _awq_layer(TorchCpuAvx512AwqLinear, bias=True)


BIAS_BUILDERS = [
    ("gptq-fused", _fused_gptq_bias),
    ("gptq-aten", _aten_gptq_bias),
    ("gptq-avx512", _avx512_gptq_bias),
    ("awq-fused", _fused_awq_bias),
    ("awq-aten", _aten_awq_bias),
    ("awq-avx512", _avx512_awq_bias),
]


def _mode(layer):
    mode = getattr(layer, "linear_mode", None)
    return getattr(mode, "value", mode)


def _assert_grads_close(actual, expected, *, rel_l2=None):
    actual = actual.float()
    expected = expected.float()
    if rel_l2 is not None:
        error = (actual - expected).norm()
        scale = expected.norm()
        assert error <= rel_l2 * max(scale.item(), 1e-12), (
            f"gradient relative L2 error {error.item() / max(scale.item(), 1e-12):.4f} "
            f"exceeds {rel_l2}"
        )
    else:
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


def _assert_grad_matches_train(subject, reference, x, *, attr, rel_l2=None):
    """Backprop the same input through an eval and a train module."""
    getattr(subject, attr).requires_grad_(True)
    getattr(reference, attr).requires_grad_(True)

    out = subject(x)
    ref_out = reference(x)
    assert out.requires_grad, "the eval forward detached the grad-requiring operand"
    assert out.grad_fn is not None

    grad_out = torch.randn_like(out)
    out.backward(grad_out)
    ref_out.backward(grad_out)

    actual = getattr(subject, attr).grad
    expected = getattr(reference, attr).grad
    assert actual is not None, f"{attr}.grad was dropped by the eval forward"
    assert expected is not None
    _assert_grads_close(actual, expected, rel_l2=rel_l2)


@pytest.mark.parametrize(
    "builder", [builder for _, builder in BUILDERS], ids=[name for name, _ in BUILDERS]
)
def test_eval_scale_grad_matches_dense(builder):
    subject = builder().eval()
    reference = builder().train()
    x = torch.randn(4, IN_FEATURES, dtype=torch.bfloat16)
    _assert_grad_matches_train(subject, reference, x, attr="scales")


@pytest.mark.parametrize(
    "builder", [builder for _, builder in BIAS_BUILDERS], ids=[name for name, _ in BIAS_BUILDERS]
)
def test_eval_bias_grad_matches_dense(builder):
    subject = builder().eval()
    reference = builder().train()
    x = torch.randn(4, IN_FEATURES, dtype=torch.bfloat16)
    _assert_grad_matches_train(subject, reference, x, attr="bias")


@pytest.mark.parametrize(
    "builder", [builder for _, builder in BUILDERS], ids=[name for name, _ in BUILDERS]
)
def test_latched_inference_still_yields_for_scale_grad(builder):
    subject = builder().eval()
    reference = builder().train()
    with torch.no_grad():
        subject(torch.randn(2, IN_FEATURES, dtype=torch.bfloat16))
    assert _mode(subject) == "inference"

    x = torch.randn(2, IN_FEATURES, dtype=torch.bfloat16)
    # The runtime decode and the checkpoint dense decode accumulate the scale
    # gradient in different orders; compare the gradient direction/magnitude.
    _assert_grad_matches_train(subject, reference, x, attr="scales", rel_l2=2e-2)


@pytest.mark.parametrize(
    "builder", [builder for _, builder in BUILDERS], ids=[name for name, _ in BUILDERS]
)
def test_compiled_latched_inference_still_yields_for_scale_grad(builder):
    subject = builder().eval()
    reference = builder().train()
    with torch.no_grad():
        subject(torch.randn(2, IN_FEATURES, dtype=torch.bfloat16))
    assert _mode(subject) == "inference"

    torch._dynamo.reset()
    try:
        compiled = torch.compile(subject, backend="eager", fullgraph=True)
        x = torch.randn(2, IN_FEATURES, dtype=torch.bfloat16)
        subject.scales.requires_grad_(True)
        reference.scales.requires_grad_(True)
        out = compiled(x)
        ref_out = reference(x)
        assert out.requires_grad, "the compiled eval forward detached the scale gradient"
        grad_out = torch.randn_like(out)
        out.backward(grad_out)
        ref_out.backward(grad_out)
        assert subject.scales.grad is not None
        _assert_grads_close(subject.scales.grad, reference.scales.grad, rel_l2=2e-2)
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize(
    "builder", [builder for _, builder in BUILDERS], ids=[name for name, _ in BUILDERS]
)
def test_no_grad_still_uses_fused_path_with_scale_grad_enabled(builder):
    layer = builder().eval()
    layer.scales.requires_grad_(True)
    x = torch.randn(2, IN_FEATURES, dtype=torch.bfloat16)
    with torch.no_grad():
        out = layer(x)
    assert not out.requires_grad
    assert _mode(layer) == "inference"
